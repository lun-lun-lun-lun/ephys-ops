"""Comprehensive Unit, Physics-Invariant, Safety & End-to-End Closed-Loop Tests for `ephys-ops`."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from ephys_ops import (
    BiphasicWarburgEraser,
    ClosedLoopEphysFrontEnd,
    JointWarburgSparseEraser,
    MoriZwanzigBoundaryOperator,
    NonRigidFinnySorter,
    NonlinearVolterraMoriZwanzig,
    WarburgBernsteinEraser,
    baseline_eraasr_full_3stage,
    baseline_smarta_online,
    entropic_gromov_wasserstein,
    generate_symplectic_trial_schedule,
)
from ephys_ops.artifact import make_biphasic_spike


def test_stage1_warburg_cone_and_joint_sparse_eraser():
    fs = 30_000.0
    t_ms = np.arange(120) * (1000.0 / fs)
    art = np.zeros(120, dtype=np.float64)
    art[20:] = 680.0 * np.exp(-(t_ms[20:] - t_ms[20]) / 0.28) - 240.0 * np.exp(-(t_ms[20:] - t_ms[20]) / 1.9)
    spike = make_biphasic_spike(fs, amp_uv=135.0, width_ms=0.80)
    sig = art.copy()
    sig[42 : 42 + len(spike)] += spike

    wb = JointWarburgSparseEraser(fs_hz=fs)
    biph = BiphasicWarburgEraser(fs_hz=fs)
    assert wb.memory_bytes() < 1024 and biph.memory_bytes() < 1024

    clean_j, _ = wb.erase_single_trace(sig, sat_idx=20)
    clean_b, _ = biph.erase_single_trace(sig, sat_idx=20)
    gt = np.zeros_like(sig)
    gt[42 : 42 + len(spike)] = spike
    assert float(np.corrcoef(gt[36 : 42 + len(spike)], clean_j[36 : 42 + len(spike)])[0, 1]) > 0.90
    assert float(np.corrcoef(gt[36 : 42 + len(spike)], clean_b[36 : 42 + len(spike)])[0, 1]) > 0.90

    # Verify baselines & array-pulse interface
    rng = np.random.default_rng(3)
    arr = np.tile(art[None, None, :], (6, 8, 1)) + rng.normal(0.0, 5.0, size=(6, 8, 120))
    arr[0, 2, 42 : 42 + len(spike)] += spike
    sat = np.full((6, 8), 20, dtype=np.int32)
    assert np.all(np.isfinite(wb.erase_array_pulse(arr[0], sat_idx=20, spatial_common_mode=True)))
    assert baseline_smarta_online(arr, sat).shape == arr.shape
    assert baseline_eraasr_full_3stage(arr, sat, n_ch_pcs=2, n_pulse_pcs=2).shape == arr.shape


def test_stage1_monotonicity_invariant():
    fs = 30_000.0
    t_ms = np.arange(300) * (1000.0 / fs)
    art = 2000.0 * np.tanh(((0.20 / (t_ms + 0.20)) ** 0.55) * 1.1)
    eraser = WarburgBernsteinEraser(fs_hz=fs, use_huber=True)
    _, est_art = eraser.erase_single_trace(art, rail_uv=3000.0, sat_idx=6)
    assert float(np.max(np.diff(est_art[6:]))) <= 1e-6


def test_stage2_nonrigid_finny_opposite_band_drift_and_power():
    rng = np.random.default_rng(5)
    n_ch, tw, n_u, n_samp = 32, 31, 4, 24_000
    hw, pitch = tw // 2, 20.0
    ch_z = np.arange(n_ch, dtype=np.float64) * pitch
    t_wf = np.arange(tw) - hw
    base_wf = -180.0 * np.exp(-0.5 * (t_wf / 2.2) ** 2) + 65.0 * np.exp(-0.5 * ((t_wf - 5.0) / 3.5) ** 2)
    tmpls = np.zeros((n_u, n_ch, tw), dtype=np.float64)
    for u, c0 in enumerate((6, 10, 21, 25)):
        tmpls[u] = np.exp(-0.5 * ((np.arange(n_ch) - c0) / 1.3) ** 2)[:, None] * base_wf[None, :]
    splines = [CubicSpline(ch_z, tmpls[u], axis=0, bc_type="natural", extrapolate=False) for u in range(n_u)]

    rec = rng.normal(0.0, 12.0, size=(n_ch, n_samp))
    t_sec = np.arange(n_samp) / 30_000.0
    drift_top = np.where(t_sec >= 0.25, -35.0, 0.0)
    drift_bot = np.where(t_sec >= 0.25, +35.0, 0.0)
    for u in range(n_u):
        dz = drift_top if u < 2 else drift_bot
        for ti in range(400 + u * 110, n_samp - 400, 480):
            q = ch_z - dz[ti]
            valid = (q >= 0.0) & (q <= ch_z[-1])
            wf = np.zeros((n_ch, tw))
            wf[valid] = splines[u](q[valid])
            rec[:, ti - hw : ti + hw + 1] += wf

    nr = NonRigidFinnySorter(tmpls, n_bands=2, pitch_um=pitch, detect_thresh_uv=75.0, max_drift_um=80.0)
    out = nr.sort_recording(rec)
    assert out["est_power_mw_1024ch_28nm"] < 15.0
    assert float(np.mean(out["drift_field_um"][6, -4000:])) < -15.0
    assert float(np.mean(out["drift_field_um"][25, -4000:])) > 15.0


def test_stage3_volterra_mz_and_gw_transfer_invariants():
    rng = np.random.default_rng(19)
    T, m = 650, 8
    Y = np.zeros((T, m), dtype=np.float64)
    ref = np.zeros(m, dtype=np.float64)
    A = rng.normal(0.0, 0.25, size=(m, m))
    A = A / max(1.0, float(np.max(np.abs(np.linalg.eigvals(A))))) * 0.88
    for t in range(1, T):
        drive = A @ Y[t - 1] - 0.30 * ref + rng.normal(0.0, 0.10, size=m)
        Y[t] = 0.72 * Y[t - 1] + 0.28 * np.tanh(drive)
        ref = 0.85 * ref + 0.15 * Y[t]

    n_tr = 420
    Yz = (Y - Y[:n_tr].mean(0)) / (Y[:n_tr].std(0) + 1e-6)
    U = np.zeros((T, 1), dtype=np.float64)
    Y_tr, Y_te = Yz[:n_tr], Yz[n_tr:]
    mz_ar = NonlinearVolterraMoriZwanzig().fit([Y_tr], [U[:n_tr]])
    mz_dir = NonlinearVolterraMoriZwanzig().fit_direct_horizon([Y_tr], [U[:n_tr]], horizon=6, warmup_discard=12)

    mse_ar = mse_dir = mse_base = 0.0
    mu_tr = Y_tr.mean(0)
    for s in np.linspace(25, len(Y_te) - 10, 20).astype(int):
        w, gt = Y_te[s - 20 : s + 1], Y_te[s + 1 : s + 7]
        mse_ar += float(np.mean((gt - mz_ar.rollout_multi_step(w[0], np.zeros((27, 1)), warmup_Y=w)[21:]) ** 2))
        mse_dir += float(np.mean((gt - mz_dir.predict_direct_horizon(w, horizon=6)) ** 2))
        mse_base += float(np.mean((gt - mu_tr) ** 2))
    assert mse_ar < 0.85 * mse_base and mse_dir < 0.85 * mse_base

    # Permutation invariance + GW transport marginals
    perm = rng.permutation(m)
    op = MoriZwanzigBoundaryOperator()
    D1 = op.extract_intrinsic_memory_distance([Y_tr])
    D2 = op.extract_intrinsic_memory_distance([Y_tr[:, perm]])
    assert float(np.max(np.abs(D2 - D1[np.ix_(perm, perm)]))) < 1e-10
    T_gw, loss = entropic_gromov_wasserstein(D1[:6, :6], D2, eps=0.08, n_outer=25, n_restarts=4)
    assert T_gw.shape == (6, 8) and np.isfinite(loss)
    assert float(np.max(np.abs(T_gw.sum(axis=1) - 1.0 / 6.0))) < 1e-3


def test_stage4_charge_balance_and_end_to_end_closed_loop_pipeline():
    pulses, summary = generate_symplectic_trial_schedule(
        sensory_electrodes=[0, 1], target_pole_electrodes=[2, 3], wrong_pole_electrodes=[4, 5],
        error_mag=0.8, wrong_prob=0.6, max_amp_ua=1.2,
    )
    assert len(pulses) > 0
    assert summary["net_dc_charge_nc"] == 0.0
    assert all(0.0 < p.amplitude_ua <= 1.2 for p in pulses)

    # Full Stage 1 -> 2 -> 3 -> 4 ClosedLoopEphysFrontEnd pass
    rng = np.random.default_rng(11)
    n_ch, tw, n_u, n_t = 16, 31, 4, 42_000  # 1.4 s @ 30 kHz -> 28 bins (50 ms)
    hw = tw // 2
    t_wf = np.arange(tw) - hw
    base_wf = -175.0 * np.exp(-0.5 * (t_wf / 2.2) ** 2) + 60.0 * np.exp(-0.5 * ((t_wf - 5.0) / 3.5) ** 2)
    tmpls = np.zeros((n_u, n_ch, tw), dtype=np.float64)
    for u, c0 in enumerate((3, 6, 10, 13)):
        tmpls[u] = np.exp(-0.5 * ((np.arange(n_ch) - c0) / 1.2) ** 2)[:, None] * base_wf[None, :]

    rec = rng.normal(0.0, 10.0, size=(n_ch, n_t))
    for u in range(n_u):
        for ti in range(300 + u * 120, n_t - 300, 750):
            rec[:, ti - hw : ti + hw + 1] += tmpls[u]
    stim_starts = [4_000, 18_000, 32_000]
    t_art = np.arange(56) * (1000.0 / 30_000.0)
    art = 600.0 * np.exp(-t_art / 0.28) - 210.0 * np.exp(-t_art / 1.8)
    for p0 in stim_starts:
        rec[:, p0 + 22 : p0 + 78] += art[None, :]

    fe = ClosedLoopEphysFrontEnd(tmpls, n_depth_bands=2, detect_thresh_uv=75.0)
    out = fe.run_closed_loop_epoch(rec, stim_pulse_starts=stim_starts)
    b = out["budget"]
    assert len(out["detected_spikes"]) > 100
    assert out["forecast_z"] is not None and out["forecast_z"].shape == (10, n_u)
    assert b.artifact_sram_bytes < 1024
    assert b.meets_15mw_implant_budget is True
    assert b.strictly_charge_balanced is True


def test_stage1_batched_exact_parity_with_scalar():
    """Vectorized batched Stage 1 eraser must match single-channel reference to machine tolerance."""
    fs = 30_000.0
    rng = np.random.default_rng(77)
    t_ms = np.arange(150) * (1000.0 / fs)
    art = 900.0 * np.exp(-np.maximum(0.0, t_ms - t_ms[22]) / 0.35) - 260.0 * np.exp(-np.maximum(0.0, t_ms - t_ms[22]) / 2.2)
    spike = make_biphasic_spike(fs, amp_uv=160.0, width_ms=0.80)
    arr = np.tile(art[None, :], (16, 1)) + rng.normal(0.0, 9.0, size=(16, 150))
    for ch in (1, 5, 11):
        arr[ch, 48 : 48 + len(spike)] += spike

    wb = JointWarburgSparseEraser(fs_hz=fs)
    clean_batch = wb.erase_array_pulse(arr, sat_idx=22, spatial_common_mode=False, use_native=False)
    clean_scalar = np.stack([wb.erase_single_trace(arr[ch], sat_idx=22)[0] for ch in range(16)], axis=0)
    max_diff = float(np.max(np.abs(clean_batch - clean_scalar)))
    assert max_diff < 1e-6, f"Stage 1 batched vs scalar mismatch: {max_diff:.3e} uV"


def test_stage3b_gpu_gw_parity_and_marginals():
    """Stage 3b batched GPU/CUDA Gromov-Wasserstein must match CPU loss & exact doubly-stochastic marginals."""
    from ephys_ops import detect_gw_device, entropic_gromov_wasserstein_gpu, sinkhorn_ot_gpu

    assert detect_gw_device("auto") in ("cuda", "mps", "cpu")
    assert detect_gw_device("cpu") == "cpu"

    rng = np.random.default_rng(123)
    pts_a = rng.standard_normal((18, 3))
    pts_b = pts_a[rng.permutation(18)] + rng.normal(0.0, 0.05, size=(18, 3))
    D_a = np.linalg.norm(pts_a[:, None, :] - pts_a[None, :, :], axis=-1)
    D_b = np.linalg.norm(pts_b[:, None, :] - pts_b[None, :, :], axis=-1)

    T_cpu, loss_cpu = entropic_gromov_wasserstein(D_a, D_b, eps=0.08, n_outer=35, n_restarts=8, seed=5)
    T_gpu, loss_gpu = entropic_gromov_wasserstein_gpu(D_a, D_b, eps=0.08, n_outer=35, n_restarts=8, seed=5, device="auto")

    assert T_gpu.shape == (18, 18) and np.isfinite(loss_gpu)
    assert float(np.max(np.abs(T_gpu.sum(axis=1) - 1.0 / 18.0))) < 1e-3
    assert float(np.max(np.abs(T_gpu.sum(axis=0) - 1.0 / 18.0))) < 1e-3
    assert abs(loss_gpu - loss_cpu) < 0.05, f"Stage 3b GPU vs CPU GW loss mismatch: {loss_gpu:.4f} vs {loss_cpu:.4f}"

    cost = np.sum((pts_a[:, None, :] - pts_b[None, :, :]) ** 2, axis=-1)
    T_ot, ot_loss = sinkhorn_ot_gpu(cost, eps=0.05, n_iters=80, device="auto")
    assert T_ot.shape == (18, 18) and np.isfinite(ot_loss)
    assert float(np.max(np.abs(T_ot.sum(axis=1) - 1.0 / 18.0))) < 1e-3


def test_stage3_auto_complex_pole_spectroscopy_and_q15_parity():
    """Companion-matrix spectroscopy must recover oscillatory poles, skip real decay, and match Q1.15 int16."""
    rng = np.random.default_rng(2026)
    T, m = 900, 6

    # 1. Genuine damped oscillatory burst process (r=0.86, omega=0.25 rad/step)
    Y_osc = np.zeros((T, m), dtype=np.float64)
    x1, x2 = 0.0, 0.0
    a1 = 2.0 * 0.86 * np.cos(0.25)
    a2 = -(0.86 ** 2)
    for t in range(T):
        xn = a1 * x1 + a2 * x2 + rng.normal(0.0, 0.35)
        x2, x1 = x1, xn
        Y_osc[t] = xn + rng.normal(0.0, 0.15, size=m)
    pole_osc = NonlinearVolterraMoriZwanzig.discover_dominant_oscillatory_pole([Y_osc])
    assert pole_osc is not None
    r_est, om_est = pole_osc
    assert 0.70 < r_est < 0.94 and abs(om_est - 0.25) < 0.08

    # 2. Pure real AR(1) decay (non-oscillatory) -> must skip complex pole cleanly (None)!
    Y_real = np.zeros((T, m), dtype=np.float64)
    xr = 0.0
    for t in range(T):
        xr = 0.90 * xr + rng.normal(0.0, 0.30)
        Y_real[t] = xr + rng.normal(0.0, 0.12, size=m)
    pole_real = NonlinearVolterraMoriZwanzig.discover_dominant_oscillatory_pole([Y_real])
    assert pole_real is None

    # 3. Streaming rollout step parity vs _build_features + lossless Q1.15 fixed-point parity!
    U = np.zeros((T, 1), dtype=np.float64)
    mz = NonlinearVolterraMoriZwanzig(auto_complex_pole=True, pole_mode="pop").fit([Y_osc[:600]], [U[:600]])
    assert mz.discovered_pole is not None
    # Verify 1-step streaming rollout matches predict_one_step exactly
    w = Y_osc[620:641]
    p_stream = mz.rollout_multi_step(w[0], np.zeros((22, 1)), warmup_Y=w)[21]
    p_batch = mz.predict_one_step(Y_osc[620:642], np.zeros((22, 1)))[-1]
    assert float(np.max(np.abs(p_stream - p_batch))) < 1e-10

    # Verify Q1.15 int16 quantization matches float64 rollout within < 5e-3
    p_f64 = mz.rollout_multi_step(w[0], np.zeros((31, 1)), warmup_Y=w, quantize_q15=False)[21:]
    p_q15 = mz.rollout_multi_step(w[0], np.zeros((31, 1)), warmup_Y=w, quantize_q15=True)[21:]
    q_info = mz.quantize_weights_q15()
    assert q_info["W_out_q15"].dtype == np.int16 and q_info["n_bytes_w_out"] > 0
    assert float(np.max(np.abs(p_f64 - p_q15))) < 5e-3
