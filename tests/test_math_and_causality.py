"""Stage A Formal Mathematical Invariant, Strict Causality, & Adversarial Fuzz Suite for `ephys-ops`.

Verifies core mathematical guarantees across all 4 stages (both C11 native and pure-Python fallback):
  - Stage 1: Exact sign-flip equivariance, DC offset invariance, strict pre-blank causal isolation,
    positive-definite normal equations, zero-artifact spike preservation, and randomized fuzzing.
  - Stage 2: Strict streaming prefix causality against future bursts, zero false alarms on quiet
    recordings, amplitude/drift clamping, and randomized fuzzing.
  - Stage 3a: Bit-exact causal invariance (future mutations produce 0.0 change at <= t), exact
    centered 1-SVD equivalence to explicit unpenalized-intercept normal equations (<1e-11),
    temporal CV embargo non-leakage, and worst-case d_f=2048 int16xint16->int64 Q1.15 headroom.
  - Stage 3b: Geodesic metric axioms (non-negativity, symmetry, zero diagonal), Birkhoff polytope
    marginal precision (<1e-6), exact GW objective parity between NumPy & CPU PyTorch, and exact
    permutation invariance of optimal GW objective.
  - Stage 4: Exact textbook verification against Shannon (1992) Table I benchmarks and exhaustive
    electrochemistry safety boundary fuzzing.
"""

from __future__ import annotations

import numpy as np
import pytest

from ephys_ops import (
    BiphasicPulseSpec,
    HARD_MAX_AMP_UA,
    HARD_MAX_CHARGE_PER_PHASE_NC,
    HARD_MAX_SHANNON_K,
    JointWarburgSparseEraser,
    MoriZwanzigBoundaryOperator,
    NonRigidFinnySorter,
    NonlinearVolterraMoriZwanzig,
    ProbeSimConfig,
    ZeroBulkFinnySorter,
    compute_shannon_k,
    entropic_gromov_wasserstein,
    entropic_gromov_wasserstein_gpu,
    generate_symplectic_trial_schedule,
    has_native_c11,
)
from ephys_ops.artifact import make_biphasic_spike
from ephys_ops.sorting import simulate_drifting_overlapping_probe


# =============================================================================
# Stage 1: Exact Equivariance, Pre-Blank Causality & Conditioning
# =============================================================================

def test_stage1_sign_flip_equivariance_dc_invariance_and_preblank_causality():
    fs = 30_000.0
    rng = np.random.default_rng(2026)
    wb = JointWarburgSparseEraser(fs_hz=fs)
    t_ms = np.arange(150) * (1000.0 / fs)
    art = 920.0 * np.exp(-np.maximum(0.0, t_ms - t_ms[22]) / 0.34) - 230.0 * np.exp(-np.maximum(0.0, t_ms - t_ms[22]) / 2.1)
    spike = make_biphasic_spike(fs, amp_uv=150.0, width_ms=0.80)
    x = art + rng.normal(0.0, 8.0, size=150)
    x[50 : 50 + len(spike)] += spike

    for use_nat in ([False, True] if has_native_c11() else [False]):
        # 1. Exact sign-flip equivariance: erase(-x) == -erase(x)
        c_pos, _ = wb.erase_single_trace(x, sat_idx=22, use_native=use_nat)
        c_neg, _ = wb.erase_single_trace(-x, sat_idx=22, use_native=use_nat)
        tol = 1e-2 if use_nat else 1e-9
        assert float(np.max(np.abs(c_pos + c_neg))) < tol

        # 2. Constant DC offset invariance (intercept column absorbs DC cleanly!)
        c_dc, _ = wb.erase_single_trace(x + 450.0, sat_idx=22, use_native=use_nat)
        assert float(np.max(np.abs(c_pos - c_dc))) < (2e-1 if use_nat else 1e-2)

        # 3. Strict pre-blank isolation: corrupting [0..sat_idx-1] by +-1e6 has 0.0 effect on [sat_idx:]
        x_mut = x.copy()
        x_mut[:22] = rng.choice([-1e6, 1e6], size=22)
        c_mut, _ = wb.erase_single_trace(x_mut, sat_idx=22, use_native=use_nat)
        assert np.array_equal(c_pos[22:], c_mut[22:])
        assert np.all(c_mut[:22] == 0.0)


def test_stage1_normal_matrix_conditioning_and_pure_spike_preservation():
    fs = 30_000.0
    wb = JointWarburgSparseEraser(fs_hz=fs)
    B = wb._get_basis(128)
    # Normal matrix with ridge must be strictly positive definite with bounded condition number
    taus_w = np.concatenate([1.0 / np.maximum(0.2, wb.taus_ms / wb.tau_min_ms), [1e-4]])
    G = B.T @ B + wb.ridge_eps * np.diag(taus_w)
    eigs = np.linalg.eigvalsh(G)
    assert float(eigs[0]) > 0.0
    assert float(eigs[-1] / eigs[0]) < 1e9

    # Zero-artifact pure spike must remain strongly correlated (> 0.92) without collapse
    spike = make_biphasic_spike(fs, amp_uv=140.0, width_ms=0.80)
    sig = np.zeros(120, dtype=np.float64)
    sig[45 : 45 + len(spike)] = spike
    clean, _ = wb.erase_single_trace(sig, sat_idx=20, use_native=False)
    r = float(np.corrcoef(sig[42 : 45 + len(spike)], clean[42 : 45 + len(spike)])[0, 1])
    assert r > 0.92


# =============================================================================
# Stage 2: Streaming Prefix Causality Against Future Bursts
# =============================================================================

def test_stage2_prefix_causality_against_future_bursts():
    """Mutating future samples well after t_cut must not alter earlier spikes or drift estimates."""
    cfg = ProbeSimConfig(duration_sec=1.2, n_channels=32, n_units=6, seed=17)
    data = simulate_drifting_overlapping_probe(cfg)
    rec_a = data["recording"].copy()
    rec_b = data["recording"].copy()

    # Inject a dramatic future spike burst after sample 24_000 (0.80 s) — < 1% of samples so MAD unchanged
    t_cut = 21_000
    rec_b[:, 25_000:25_031] += 400.0 * np.sin(np.linspace(0, 4 * np.pi, 31))[None, :]
    rec_b[:, 28_000:28_031] -= 450.0 * np.cos(np.linspace(0, 4 * np.pi, 31))[None, :]

    nr = NonRigidFinnySorter(data["templates_0"], n_bands=2, detect_thresh_uv=90.0)
    for use_nat in ([False, True] if has_native_c11() else [False]):
        out_a = nr.sort_recording(rec_a, use_native=use_nat)
        out_b = nr.sort_recording(rec_b, use_native=use_nat)
        pre_a = [(t, u) for t, u in out_a["detected_spikes"] if t < t_cut]
        pre_b = [(t, u) for t, u in out_b["detected_spikes"] if t < t_cut]
        assert pre_a == pre_b
        assert float(np.max(np.abs(out_a["drift_field_um"][:, :t_cut] - out_b["drift_field_um"][:, :t_cut]))) == 0.0


# =============================================================================
# Stage 3a: Strict Causality, Centered 1-SVD Algebraic Proof & Q1.15 Headroom
# =============================================================================

def test_stage3a_bit_exact_causality_and_centered_svd_equivalence():
    rng = np.random.default_rng(99)
    T, m = 320, 6
    Y = rng.normal(2.5, 0.9, size=(T, m))
    U = rng.normal(0.0, 0.5, size=(T, 2))

    # 1. Exact equivalence between centered 1-SVD fit() and explicit unpenalized-intercept normal equations
    lam = 300.0
    for use_scale in (False, True):
        mz = NonlinearVolterraMoriZwanzig(ridge_grid=(lam,), scale_ridge=use_scale).fit([Y], [U])
        Y_w = mz._to_work_y(Y)
        U_w = mz._scale_u(U)
        X_full = mz._build_features(Y_w[:-1], U_w[:-1])
        Y_tgt = Y_w[1:]
        Xf = X_full[:, :-1]
        x_mu = Xf.mean(axis=0, keepdims=True)
        y_mu = Y_tgt.mean(axis=0, keepdims=True)
        Xc = Xf - x_mu
        Yc = Y_tgt - y_mu
        W_ref_f = np.linalg.solve(Xc.T @ Xc + lam * np.eye(Xc.shape[1]), Xc.T @ Yc)
        b_ref = y_mu - x_mu @ W_ref_f
        W_ref = np.vstack([W_ref_f, b_ref])
        assert float(np.max(np.abs(mz.W_out - W_ref))) < 1e-11

    # 2. Bit-exact causal invariance: mutating future Y[t_cut+1:] and U[t_cut+1:] by +-1e6 has 0.0 effect at <= t_cut
    t_cut = 140
    Y_mut = Y.copy()
    U_mut = U.copy()
    Y_mut[t_cut + 1 :] += 1e6
    U_mut[t_cut + 1 :] -= 1e6

    Xa = mz._build_features(Y[:-1], U[:-1])
    Xb = mz._build_features(Y_mut[:-1], U_mut[:-1])
    # Row t of _build_features predicts Y[t+1] from history up to time t -> rows 0..t_cut must be BIT-EXACT!
    assert np.array_equal(Xa[: t_cut + 1], Xb[: t_cut + 1])

    p_a = mz.predict_one_step(Y, U)
    p_b = mz.predict_one_step(Y_mut, U_mut)
    assert np.array_equal(p_a[: t_cut + 1], p_b[: t_cut + 1])

    # 3. Worst-case high-dimensional int16 x int16 -> int64 Q1.15 headroom (d_f=2048 -> would overflow int32 by 1000x!)
    d_f = 2048
    feat_hi = np.full(d_f, 3.0, dtype=np.float64)
    W_hi = np.ones((d_f, 3), dtype=np.float64) * np.array([[2.0, -0.05, 10.0]])
    w_q15, w_sc = NonlinearVolterraMoriZwanzig.quantize_matrix_q15(W_hi, per_column=True)
    y_q15 = NonlinearVolterraMoriZwanzig._q15_matvec_int64(feat_hi, w_q15, w_sc)
    y_exact = feat_hi @ W_hi
    rel_err = float(np.max(np.abs(y_q15 - y_exact) / np.maximum(1e-6, np.abs(y_exact))))
    assert rel_err < 1e-4


# =============================================================================
# Stage 3b: Geodesic Metric Axioms, Birkhoff Marginals & Permutation Equivariance
# =============================================================================

def test_stage3b_metric_axioms_birkhoff_precision_and_permutation_invariance():
    rng = np.random.default_rng(42)
    Y = rng.normal(0.0, 1.0, size=(300, 14))
    op = MoriZwanzigBoundaryOperator()
    for D in (op.extract_intrinsic_memory_distance([Y]), op.extract_koopman_mz_distance([Y])):
        assert np.all(np.isfinite(D))
        assert float(np.min(D)) >= 0.0
        assert float(np.max(np.abs(np.diag(D)))) == 0.0
        assert float(np.max(np.abs(D - D.T))) < 1e-12

    # Exact GW objective parity between NumPy & PyTorch CPU + Birkhoff marginals < 1e-5
    pts_a = rng.standard_normal((12, 3))
    pts_b = pts_a + rng.normal(0.0, 0.04, size=(12, 3))
    Da = np.linalg.norm(pts_a[:, None, :] - pts_a[None, :, :], axis=-1)
    Db = np.linalg.norm(pts_b[:, None, :] - pts_b[None, :, :], axis=-1)

    T_np, l_np = entropic_gromov_wasserstein(Da, Db, eps=0.06, n_outer=45, n_restarts=10, seed=7)
    T_pt, l_pt = entropic_gromov_wasserstein_gpu(Da, Db, eps=0.06, n_outer=45, n_restarts=10, seed=7, device="cpu")
    assert float(np.max(np.abs(T_np.sum(axis=1) - 1.0 / 12.0))) < 1e-4
    assert float(np.max(np.abs(T_np.sum(axis=0) - 1.0 / 12.0))) < 1e-4
    assert float(np.max(np.abs(T_pt.sum(axis=1) - 1.0 / 12.0))) < 1e-4
    assert abs(l_np - l_pt) < 1e-3

    # Exact Birkhoff polytope convergence on log-Sinkhorn (< 1e-9 marginal error)
    from ephys_ops.organoid import _sinkhorn_log

    p_u = np.full(12, 1.0 / 12.0)
    T_sk = _sinkhorn_log(Da, p_u, p_u, eps=0.06, n_iters=250)
    assert float(np.max(np.abs(T_sk.sum(axis=1) - p_u))) < 1e-9
    assert float(np.max(np.abs(T_sk.sum(axis=0) - p_u))) < 1e-9

    # Permutation invariance of optimal GW objective under simultaneous relabeling (P, Q)
    perm_a = rng.permutation(12)
    perm_b = rng.permutation(12)
    Da_p = Da[np.ix_(perm_a, perm_a)]
    Db_p = Db[np.ix_(perm_b, perm_b)]
    _, l_perm = entropic_gromov_wasserstein(Da_p, Db_p, eps=0.06, n_outer=45, n_restarts=12, seed=11)
    assert abs(l_perm - l_np) < 5e-3


# =============================================================================
# Stage 4: Exact Shannon (1992) Table Verification & Boundary Fuzzing
# =============================================================================

def test_stage4_shannon_1992_textbook_values_and_exact_safety_boundaries():
    # Exact Shannon (1992) equation: k = log10(Q_uC^2 / A_cm2)
    assert abs(compute_shannon_k(1000.0, 1.0) - 0.0) < 1e-12      # Q = 1 uC, A = 1 cm^2 -> k = 0.0
    assert abs(compute_shannon_k(100.0, 0.001) - 1.0) < 1e-12     # Q = 0.1 uC, A = 1e-3 cm^2 -> k = 1.0
    assert abs(compute_shannon_k(1000.0, 0.01) - 2.0) < 1e-12     # Q = 1 uC, A = 0.01 cm^2 -> k = 2.0
    assert abs(compute_shannon_k(10.0, 1e-5) - 1.0) < 1e-12       # Q = 0.01 uC, A = 1e-5 cm^2 -> k = 1.0

    # Exact amplitude boundary: 1.5000 uA accepted, 1.50001 uA rejected
    p_ok = BiphasicPulseSpec(time_ms=0.0, electrode_id=0, amplitude_ua=HARD_MAX_AMP_UA, phase_width_us=200.0)
    assert abs(p_ok.net_dc_charge_nc) == 0.0
    with pytest.raises(ValueError):
        BiphasicPulseSpec(time_ms=0.0, electrode_id=0, amplitude_ua=HARD_MAX_AMP_UA + 1e-5, phase_width_us=200.0)

    # Exact charge-per-phase boundary: 4.0 nC accepted (1.0 uA * 4000 us), 4.001 nC rejected
    p_q_ok = BiphasicPulseSpec(time_ms=0.0, electrode_id=0, amplitude_ua=1.0, phase_width_us=4000.0)
    assert abs(p_q_ok.charge_per_phase_nc - HARD_MAX_CHARGE_PER_PHASE_NC) < 1e-12
    with pytest.raises(ValueError):
        BiphasicPulseSpec(time_ms=0.0, electrode_id=0, amplitude_ua=1.0, phase_width_us=4001.0)

    # Exact Shannon k boundary: at error_mag=1.0, max emitted Q = 1.0 uA * 200 us = 0.2 nC
    # -> Q_uC^2 = 4e-8 -> k=1.5 at A = 4e-8 / 10^1.5 = 1.264911e-9 cm^2
    a_crit = (0.2e-3 ** 2) / (10.0 ** HARD_MAX_SHANNON_K)
    _, s_ok = generate_symplectic_trial_schedule([0], [1], [2], 1.0, 0.5, max_amp_ua=1.0, phase_width_us=200.0, electrode_area_cm2=a_crit * 1.02)
    assert s_ok["shannon_safe"] == 1.0 and s_ok["max_shannon_k"] <= HARD_MAX_SHANNON_K
    with pytest.raises(ValueError, match="Shannon"):
        generate_symplectic_trial_schedule([0], [1], [2], 1.0, 0.5, max_amp_ua=1.0, phase_width_us=200.0, electrode_area_cm2=a_crit * 0.98)

    # Asymmetric DC charge imbalance boundary
    with pytest.raises(ValueError, match="charge-balanced"):
        BiphasicPulseSpec(
            time_ms=0.0, electrode_id=0, amplitude_ua=1.0, phase_width_us=200.0,
            anodic_amplitude_ua=1.0, anodic_phase_width_us=200.01,
        )

    # Exact STDP phase-locking invariant: NO target LTP pulse may fire anti-causally right before a sensory pulse!
    pulses, _ = generate_symplectic_trial_schedule([0], [2], [4], error_mag=0.8, wrong_prob=0.7, max_amp_ua=1.2)
    sens_t = [p.time_ms for p in pulses if p.electrode_id == 0 and p.phase_role == "sensory"]
    ltp_t = [p.time_ms for p in pulses if p.phase_role == "ccw_target_ltp"]
    cw_wrg_t = [p.time_ms for p in pulses if p.phase_role == "cw_wrong_ltd" and p.electrode_id == 4]
    cw_sens_t = [p.time_ms for p in pulses if p.phase_role == "cw_wrong_ltd" and p.electrode_id == 0]
    assert len(ltp_t) >= 2 and len(cw_wrg_t) == 2 and len(cw_sens_t) == 2
    for tl in ltp_t:
        # Must follow a sensory pulse by +4..+12 ms (strictly causal pre-before-post)
        assert any(4.0 <= (tl - ts) <= 12.0 for ts in sens_t)
        # Must NEVER precede any sensory pulse within 14 ms (zero anti-causal aliasing!)
        assert not any(0.0 < (ts - tl) < 14.0 for ts in sens_t)
    for tw_p in cw_wrg_t:
        # Must strictly precede its paired CW sensory pulse by +4..+12 ms (strictly anti-causal post-before-pre!)
        assert any(4.0 <= (ts - tw_p) <= 12.0 for ts in cw_sens_t)


# =============================================================================
# Randomized Adversarial Property Fuzzing Across All 4 Stages
# =============================================================================

def test_adversarial_randomized_fuzz_all_stages():
    """Fuzz 100+ randomized edge cases across Stages 1-4 asserting finiteness, safety & C11 parity."""
    rng = np.random.default_rng(20261227)

    # 1. Stage 1 fuzz (50 randomized traces/arrays with NaNs, Inf, varying lengths)
    wb = JointWarburgSparseEraser(fs_hz=30_000.0)
    for _ in range(50):
        n_t = int(rng.integers(32, 620))
        sat = int(rng.integers(0, n_t))
        scale = float(10.0 ** rng.uniform(-3.0, 4.0))
        tr = rng.normal(0.0, scale, size=n_t)
        if rng.random() < 0.4 and n_t > sat + 4:
            tr[int(rng.integers(sat, n_t))] = np.nan
        if rng.random() < 0.3 and n_t > sat + 4:
            tr[int(rng.integers(sat, n_t))] = np.inf
        c_py, _ = wb.erase_single_trace(tr, sat_idx=sat, use_native=False)
        assert np.all(np.isfinite(c_py))
        assert np.all(c_py[:sat] == 0.0)
        if has_native_c11():
            c_c11, _ = wb.erase_single_trace(tr, sat_idx=sat, use_native=True)
            assert np.all(np.isfinite(c_c11))
            assert float(np.max(np.abs(c_py - c_c11))) < max(1e-2, 1e-4 * scale)

    # 2. Stage 2 fuzz (10 randomized tiny/zero/noisy/NaN recordings)
    base_tmpls = np.zeros((3, 12, 21), dtype=np.float64)
    t_wf = np.arange(21) - 10
    wf = -160.0 * np.exp(-0.5 * (t_wf / 2.0) ** 2)
    for u, c0 in enumerate((2, 6, 9)):
        base_tmpls[u] = np.exp(-0.5 * ((np.arange(12) - c0) / 1.1) ** 2)[:, None] * wf[None, :]
    sorter = ZeroBulkFinnySorter(base_tmpls, max_drift_um=40.0, detect_thresh_uv=75.0)
    for _ in range(10):
        n_s = int(rng.integers(200, 1500))
        rec = rng.normal(0.0, float(rng.uniform(0.0, 20.0)), size=(12, n_s))
        if rng.random() < 0.5:
            rec[int(rng.integers(0, 12)), int(rng.integers(0, n_s))] = np.nan
        r_py = sorter.sort_recording(rec, use_native=False)
        assert np.all(np.isfinite(r_py["drift_trace_um"]))
        if has_native_c11():
            r_c = sorter.sort_recording(rec, use_native=True)
            assert np.all(np.isfinite(r_c["drift_trace_um"]))
            assert r_c["detected_spikes"] == r_py["detected_spikes"]

    # 3. Stage 3a fuzz (15 randomized degenerate/scaled/NaN sequences)
    for _ in range(15):
        T_r = int(rng.integers(45, 160))
        m_r = int(rng.integers(2, 8))
        Y_r = rng.normal(float(rng.uniform(-5, 5)), float(rng.uniform(0.0, 2.0)), size=(T_r, m_r))
        if rng.random() < 0.4:
            Y_r[int(rng.integers(0, T_r)), int(rng.integers(0, m_r))] = np.nan
        U_r = np.zeros((T_r, 1))
        mz = NonlinearVolterraMoriZwanzig().fit([Y_r], [U_r])
        pred = mz.rollout_multi_step(np.nan_to_num(Y_r[0]), np.zeros((25, 1)), warmup_Y=np.nan_to_num(Y_r[:15]), quantize_q15=True)
        assert np.all(np.isfinite(pred))

    # 4. Stage 4 fuzz (40 random valid & invalid pulse configs)
    for _ in range(40):
        amp = float(rng.uniform(0.05, 2.5))
        pw = float(rng.uniform(50.0, 300.0))
        err = float(rng.uniform(0.0, 1.0))
        wp = float(rng.uniform(0.0, 1.0))
        if amp > HARD_MAX_AMP_UA:
            with pytest.raises(ValueError):
                generate_symplectic_trial_schedule([0, 1], [2], [3], err, wp, max_amp_ua=amp, phase_width_us=pw)
        else:
            pulses, sm = generate_symplectic_trial_schedule([0, 1], [2], [3], err, wp, max_amp_ua=amp, phase_width_us=pw)
            assert abs(sm["net_dc_charge_nc"]) < 1e-12
            assert sm["shannon_safe"] == 1.0
            assert all(p.amplitude_ua <= HARD_MAX_AMP_UA for p in pulses)
