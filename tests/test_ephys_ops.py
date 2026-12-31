"""Comprehensive Unit, Physics-Invariant, C11 Parity, Safety & Adversarial Tests for `ephys-ops`."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from ephys_ops import (
    BiphasicPulseSpec,
    BiphasicWarburgEraser,
    ClosedLoopEphysFrontEnd,
    GromovWassersteinOrganoidTransfer,
    HARD_MAX_AMP_UA,
    HARD_MAX_SHANNON_K,
    JointWarburgSparseEraser,
    MoriZwanzigBoundaryOperator,
    NonRigidFinnySorter,
    NonlinearVolterraMoriZwanzig,
    ProbeSimConfig,
    WarburgBernsteinEraser,
    ZeroBulkFinnySorter,
    baseline_eraasr_full_3stage,
    baseline_smarta_online,
    compute_shannon_k,
    detect_gw_device,
    entropic_gromov_wasserstein,
    entropic_gromov_wasserstein_gpu,
    evaluate_spike_sorting,
    generate_symplectic_trial_schedule,
    has_native_c11,
    sinkhorn_ot_gpu,
)
from ephys_ops.artifact import (
    StimArtifactConfig,
    evaluate_artifact_removal,
    make_biphasic_spike,
    simulate_closed_loop_stim_dataset,
)
from ephys_ops.sorting import simulate_drifting_overlapping_probe


# =============================================================================
# Stage 1: Artifact Erasure — Physics, Parity, NaN Resilience & Fixed-Threshold
# =============================================================================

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
    assert wb.memory_bytes() == 492 and biph.memory_bytes() < 1024
    mem_bd = wb.memory_breakdown_bytes(window_samples=78, sat_idx=22)
    assert mem_bd["persistent_state_bytes"] == 492
    assert mem_bd["working_scratch_bytes_f32_mcu"] > 0
    assert mem_bd["total_sram_bytes_f32_mcu"] == mem_bd["persistent_state_bytes"] + mem_bd["working_scratch_bytes_f32_mcu"]

    clean_j, _ = wb.erase_single_trace(sig, sat_idx=20)
    clean_b, _ = biph.erase_single_trace(sig, sat_idx=20)
    gt = np.zeros_like(sig)
    gt[42 : 42 + len(spike)] = spike
    assert float(np.corrcoef(gt[36 : 42 + len(spike)], clean_j[36 : 42 + len(spike)])[0, 1]) > 0.90
    assert float(np.corrcoef(gt[36 : 42 + len(spike)], clean_b[36 : 42 + len(spike)])[0, 1]) > 0.90

    # Verify baselines & default spatial_common_mode=False array interface
    rng = np.random.default_rng(3)
    arr = np.tile(art[None, None, :], (6, 8, 1)) + rng.normal(0.0, 5.0, size=(6, 8, 120))
    arr[0, 2, 42 : 42 + len(spike)] += spike
    sat = np.full((6, 8), 20, dtype=np.int32)
    out_def = wb.erase_array_pulse(arr[0], sat_idx=20)
    out_cm_false = wb.erase_array_pulse(arr[0], sat_idx=20, spatial_common_mode=False)
    assert np.allclose(out_def, out_cm_false)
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
    clean_scalar = np.stack([wb.erase_single_trace(arr[ch], sat_idx=22, use_native=False)[0] for ch in range(16)], axis=0)
    max_diff = float(np.max(np.abs(clean_batch - clean_scalar)))
    assert max_diff < 1e-6, f"Stage 1 batched vs scalar mismatch: {max_diff:.3e} uV"


def test_stage1_c11_vs_python_parity_and_nan_resilience():
    """Stage 1 must stay 100% finite under NaN/Inf/dead channels and match C11 on both stack & heap paths."""
    fs = 30_000.0
    rng = np.random.default_rng(101)
    wb = JointWarburgSparseEraser(fs_hz=fs)
    biph = BiphasicWarburgEraser(fs_hz=fs)
    cone = WarburgBernsteinEraser(fs_hz=fs)
    spike = make_biphasic_spike(fs, amp_uv=155.0, width_ms=0.80)

    for n_t in (150, 620):  # 150 <= EPHYS_STACK_MAX_L (512), 620 > 512 (heap path)
        t_ms = np.arange(n_t) * (1000.0 / fs)
        art = 850.0 * np.exp(-np.maximum(0.0, t_ms - t_ms[22]) / 0.35) - 210.0 * np.exp(-np.maximum(0.0, t_ms - t_ms[22]) / 2.1)
        tr = art + rng.normal(0.0, 8.0, size=n_t)
        tr[55 : 55 + len(spike)] += spike
        tr_bad = tr.copy()
        tr_bad[30] = np.nan
        tr_bad[95] = np.inf

        c_j_py, _ = wb.erase_single_trace(tr_bad, sat_idx=22, use_native=False)
        c_b_py, _ = biph.erase_single_trace(tr_bad, sat_idx=22)
        c_w_py, _ = cone.erase_single_trace(tr_bad, sat_idx=22)
        assert np.all(np.isfinite(c_j_py)) and np.all(np.isfinite(c_b_py)) and np.all(np.isfinite(c_w_py))
        assert c_j_py[30] == 0.0 and c_j_py[95] == 0.0
        # Spike away from NaN indices must remain intact!
        gt = np.zeros(n_t)
        gt[55 : 55 + len(spike)] = spike
        assert float(np.corrcoef(gt[52 : 55 + len(spike)], c_j_py[52 : 55 + len(spike)])[0, 1]) > 0.90

        if has_native_c11():
            c_j_c11, a_j_c11 = wb.erase_single_trace(tr_bad, sat_idx=22, use_native=True)
            assert np.all(np.isfinite(c_j_c11)) and np.all(np.isfinite(a_j_c11))
            assert float(np.max(np.abs(c_j_py - c_j_c11))) < 1e-3

    # Multi-channel array with single NaN sample + 100% dead all-NaN channel
    arr = rng.normal(0.0, 10.0, size=(32, 150)) + 900.0 * np.exp(-np.arange(150) / 15.0)[None, :]
    arr[0, 40] = np.nan
    arr[1, :] = np.nan
    arr[2, 55 : 55 + len(spike)] += spike
    for cm in (False, True):
        o_py = wb.erase_array_pulse(arr, sat_idx=22, spatial_common_mode=cm, use_native=False)
        assert np.all(np.isfinite(o_py))
        assert np.all(o_py[1] == 0.0)
        if has_native_c11():
            o_c11 = wb.erase_array_pulse(arr, sat_idx=22, spatial_common_mode=cm, use_native=True)
            assert np.all(np.isfinite(o_c11))
            assert float(np.max(np.abs(o_py - o_c11))) < 1e-3


def test_stage1_fixed_threshold_evaluator():
    cfg = StimArtifactConfig(n_channels=4, n_pulses=8, seed=11)
    data = simulate_closed_loop_stim_dataset(cfg)
    wb = WarburgBernsteinEraser(fs_hz=cfg.fs_hz, use_huber=True)
    cleaned = np.zeros_like(data["raw"])
    for p in range(cfg.n_pulses):
        for c in range(cfg.n_channels):
            cleaned[p, c], _ = wb.erase_single_trace(data["raw"][p, c], cfg.rail_uv, int(data["sat_end"][p, c]))
    m_fixed = evaluate_artifact_removal(cleaned, data, cfg, fixed_thresh_sigma=4.5)
    assert m_fixed["best_sigma_mult"] == 4.5
    assert m_fixed["fixed_4p5sigma_f1"] == m_fixed["full_f1"]
    assert m_fixed["full_f1"] > 0.70


# =============================================================================
# Stage 2: Spike Sorting — Non-Rigid Drift, Bit-Exact C11 Parity, Dedup & NaN
# =============================================================================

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
    assert out["est_total_implant_power_mw_1024ch"] < 15.0
    assert out["est_afe_adc_power_mw_1024ch"] > 3.0
    assert out["finny_lut_sram_mb_1024ch_local_int16"] > 10.0
    assert float(np.mean(out["drift_field_um"][6, -4000:])) < -15.0
    assert float(np.mean(out["drift_field_um"][25, -4000:])) > 15.0


def test_stage2_c11_vs_python_bit_exact_and_power_parity():
    """C11 and Python Stage 2 paths must produce bit-exact spikes, drift, and identical MAC power."""
    cfg = ProbeSimConfig(duration_sec=1.5, n_channels=64, n_units=14, seed=42)
    data = simulate_drifting_overlapping_probe(cfg)
    nr = NonRigidFinnySorter(data["templates_0"], n_bands=2)
    out_py = nr.sort_recording(data["recording"], use_native=False)

    # NaN resilience in Python path
    rec_nan = data["recording"].copy()
    rec_nan[0, 500] = np.nan
    rec_nan[12, 12_000] = np.inf
    out_nan_py = nr.sort_recording(rec_nan, use_native=False)
    assert np.all(np.isfinite(out_nan_py["drift_field_um"])) and len(out_nan_py["detected_spikes"]) > 150

    if has_native_c11():
        out_c11 = nr.sort_recording(data["recording"], use_native=True)
        assert out_c11["detected_spikes"] == out_py["detected_spikes"]
        assert out_c11["finny_refreshes"] == out_py["finny_refreshes"]
        assert float(np.max(np.abs(out_c11["drift_field_um"] - out_py["drift_field_um"]))) < 1e-4
        assert abs(float(out_c11["est_power_mw_1024ch_28nm"]) - float(out_py["est_power_mw_1024ch_28nm"])) < 1e-3

        # NaN resilience in C11 path
        out_nan_c11 = nr.sort_recording(rec_nan, use_native=True)
        assert np.all(np.isfinite(out_nan_c11["drift_field_um"]))
        assert out_nan_c11["detected_spikes"] == out_nan_py["detected_spikes"]

        # Verify C11 overflow-reporting contract directly (tiny max_spikes=5 must return full count > 5)
        from ephys_ops._native import CSortParams, get_c11_library

        lib = get_c11_library()
        assert lib is not None
        s0 = ZeroBulkFinnySorter(data["templates_0"])
        rec_f32 = np.ascontiguousarray(data["recording"], dtype=np.float32)
        c_p = CSortParams(
            n_units=s0.n_units, n_channels=s0.n_channels, tw=s0.tw, n_grid=len(s0._lut_grid),
            dz_min_um=float(s0._lut_dz_min), dz_step_um=float(s0._lut_step), pitch_um=float(s0.pitch_um),
            fs_hz=float(s0.fs_hz), patch_half_ch=s0.patch_half_ch, detect_thresh_uv=float(s0.detect_thresh_uv),
            max_peels=s0.max_peels, enable_drift=1, enable_peeling=1, owned_ch_lo=-1, owned_ch_hi=-1,
            max_drift_um=float(s0.max_drift_um),
        )
        t_buf = np.empty(5, dtype=np.int32)
        u_buf = np.empty(5, dtype=np.int32)
        d_buf = np.empty(rec_f32.shape[1], dtype=np.float32)
        ref_c = ctypes.c_int32(0)
        mac_c = ctypes.c_int64(0)
        n_tot = lib.ephys_sort_band_f32(
            ctypes.byref(c_p),
            s0._lut_W.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            s0._lut_dW.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            s0._lut_peak_ch.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            s0.unit_peak_t.astype(np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            rec_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            rec_f32.shape[1],
            t_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            u_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            5,
            d_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(ref_c),
            ctypes.byref(mac_c),
        )
        assert n_tot > 100


def test_stage2_cross_band_dedup_and_genuine_overlap_preservation():
    """Cross-band dedup must eliminate drifted boundary duplicates while keeping true simultaneous overlaps."""
    rng = np.random.default_rng(77)
    n_ch, tw, n_samp = 32, 31, 30_000
    hw, pitch = tw // 2, 20.0
    ch_z = np.arange(n_ch, dtype=np.float64) * pitch
    t_wf = np.arange(tw) - hw
    wf0 = -190.0 * np.exp(-0.5 * (t_wf / 2.0) ** 2) + 60.0 * np.exp(-0.5 * ((t_wf - 5.0) / 3.0) ** 2)
    wf1 = -180.0 * np.exp(-0.5 * ((t_wf + 1.0) / 2.6) ** 2) + 75.0 * np.exp(-0.5 * ((t_wf - 4.0) / 2.8) ** 2)
    tmpls = np.zeros((2, n_ch, tw), dtype=np.float64)
    tmpls[0] = np.exp(-0.5 * ((np.arange(n_ch) - 14.0) / 1.2) ** 2)[:, None] * wf0[None, :]
    tmpls[1] = np.exp(-0.5 * ((np.arange(n_ch) - 18.0) / 1.2) ** 2)[:, None] * wf1[None, :]
    sp0 = CubicSpline(ch_z, tmpls[0], axis=0, bc_type="natural", extrapolate=False)

    # Part A: Single boundary unit ramping +40 um across Band 0 -> Band 1 (24 spikes -> no overcounting!)
    rec_drift = rng.normal(0.0, 10.0, size=(n_ch, n_samp))
    for k_i, ti in enumerate(np.linspace(1000, 28_000, 24).astype(int)):
        q = ch_z - (40.0 * k_i / 23.0)
        valid = (q >= 0.0) & (q <= ch_z[-1])
        w = np.zeros((n_ch, tw))
        w[valid] = sp0(q[valid])
        rec_drift[:, ti - hw : ti + hw + 1] += w

    nr = NonRigidFinnySorter(tmpls, n_bands=2, detect_thresh_uv=75.0, max_drift_um=80.0)
    res_d = nr.sort_recording(rec_drift)
    u0_cnt = sum(1 for _, u in res_d["detected_spikes"] if u == 0)
    assert len(res_d["detected_spikes"]) <= 24
    assert u0_cnt >= 18

    # Part B: Genuine simultaneous cross-band overlap at the seam (u0 @ t and u1 @ t+2 -> BOTH preserved!)
    rec_ov = rng.normal(0.0, 9.0, size=(n_ch, 15_000))
    ov_times = [2000, 5000, 8000, 11000]
    for ti in ov_times:
        rec_ov[:, ti - hw : ti + hw + 1] += tmpls[0]
        rec_ov[:, (ti + 2) - hw : (ti + 2) + hw + 1] += tmpls[1]
    res_ov = nr.sort_recording(rec_ov)
    n_u0 = sum(1 for _, u in res_ov["detected_spikes"] if u == 0)
    n_u1 = sum(1 for _, u in res_ov["detected_spikes"] if u == 1)
    assert n_u0 == len(ov_times) and n_u1 == len(ov_times)


def test_stage2_asic_zero_lut_parity_and_cold_start_bootstrap():
    """Zero-LUT ASIC on-the-fly mode must use 0 MB LUT, <600 KB SRAM, match C11/Python, and work with cold-start templates."""
    from ephys_ops import extract_templates_cold_start

    cfg = ProbeSimConfig(duration_sec=1.5, n_channels=64, n_units=14, seed=42)
    data = simulate_drifting_overlapping_probe(cfg)
    nr_asic = NonRigidFinnySorter(data["templates_0"], n_bands=2, lut_mode="asic_on_the_fly")

    out_py = nr_asic.sort_recording(data["recording"], use_native=False)
    assert out_py["lut_mode"] == "asic_on_the_fly"
    assert out_py["host_lut_ram_mb"] == 0.0
    assert out_py["finny_lut_sram_mb_1024ch_local_int16"] == 0.0
    assert out_py["sram_kb_1024ch"] < 600.0
    assert out_py["est_total_implant_power_mw_1024ch"] < 15.0

    ev_py = evaluate_spike_sorting(out_py, data, cfg)
    assert ev_py["overall_f1"] > 0.78

    if has_native_c11():
        out_c11 = nr_asic.sort_recording(data["recording"], use_native=True)
        assert out_c11["detected_spikes"] == out_py["detected_spikes"]
        assert out_c11["finny_refreshes"] == out_py["finny_refreshes"]
        assert float(np.max(np.abs(out_c11["drift_field_um"] - out_py["drift_field_um"]))) < 1e-4
        assert abs(float(out_c11["est_power_mw_1024ch_28nm"]) - float(out_py["est_power_mw_1024ch_28nm"])) < 1e-3

    # Verify cold-start template bootstrapper recovers distinct units from early stationary prefix
    cfg_cs = ProbeSimConfig(duration_sec=1.5, n_channels=32, n_units=5, max_drift_um=0.0, seed=7)
    data_cs = simulate_drifting_overlapping_probe(cfg_cs)
    tmpls_cs, meta_cs = extract_templates_cold_start(data_cs["recording"][:, :20_000], min_spikes_per_unit=4)
    assert tmpls_cs.shape[0] >= 4 and tmpls_cs.shape[1:] == (32, 31)
    assert len(meta_cs["peak_channels"]) == tmpls_cs.shape[0]
    res_cs = NonRigidFinnySorter(tmpls_cs, n_bands=2, lut_mode="asic_on_the_fly").sort_recording(data_cs["recording"][:, 20_000:])
    assert len(res_cs["detected_spikes"]) > 20


# =============================================================================
# Stage 3: Organoid Forecasting, Centered Ridge, True int64-acc Q1.15 & GW Transfer
# =============================================================================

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


def test_stage3_centered_unpenalized_intercept_and_nan_safety():
    """Heavy ridge must NEVER shrink the mean intercept, and NaN inputs must stay finite."""
    rng = np.random.default_rng(314)
    Y = 6.0 + rng.normal(0.0, 0.4, size=(420, 4))
    U = np.zeros((420, 1))
    Y_nan = Y.copy()
    Y_nan[50, 0] = np.nan

    mz_ar = NonlinearVolterraMoriZwanzig(ridge_grid=(10_000.0, 30_000.0)).fit([Y_nan[:320]], [U[:320]])
    mz_dir = NonlinearVolterraMoriZwanzig(ridge_grid=(10_000.0, 30_000.0)).fit_direct_horizon([Y_nan[:320]], [U[:320]], horizon=4)

    pred_ar = mz_ar.rollout_multi_step(Y[320], np.zeros((25, 1)), warmup_Y=Y[320:340])[20:]
    pred_dir = mz_dir.predict_direct_horizon(Y[320:340], horizon=4)
    assert np.all(np.isfinite(pred_ar)) and np.all(np.isfinite(pred_dir))
    assert abs(float(np.mean(pred_ar)) - 6.0) < 0.25
    assert abs(float(np.mean(pred_dir)) - 6.0) < 0.25

    D_nan = MoriZwanzigBoundaryOperator().extract_intrinsic_memory_distance([Y_nan[:200]])
    assert np.all(np.isfinite(D_nan))


def test_stage3_auto_complex_pole_spectroscopy_and_q15_parity():
    """Companion-matrix spectroscopy must recover oscillatory poles, skip real decay, and match int64-acc Q1.15."""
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

    # 3. Streaming rollout step parity vs _build_features + true int64-acc per-column Q1.15 parity!
    U = np.zeros((T, 1), dtype=np.float64)
    mz = NonlinearVolterraMoriZwanzig(auto_complex_pole=True, pole_mode="pop").fit([Y_osc[:600]], [U[:600]])
    assert mz.discovered_pole is not None
    w = Y_osc[620:641]
    p_stream = mz.rollout_multi_step(w[0], np.zeros((22, 1)), warmup_Y=w)[21]
    p_batch = mz.predict_one_step(Y_osc[620:642], np.zeros((22, 1)))[-1]
    assert float(np.max(np.abs(p_stream - p_batch))) < 1e-10

    p_f64 = mz.rollout_multi_step(w[0], np.zeros((31, 1)), warmup_Y=w, quantize_q15=False)[21:]
    p_q15 = mz.rollout_multi_step(w[0], np.zeros((31, 1)), warmup_Y=w, quantize_q15=True)[21:]
    q_info = mz.quantize_weights_q15(per_column=True)
    assert q_info["W_out_q15"].dtype == np.int16 and q_info["n_bytes_w_out"] > 0
    assert q_info["W_out_col_scales"].shape == (m,)
    assert float(np.max(np.abs(p_f64 - p_q15))) < 5e-3

    # Regression test against 32-bit integer accumulator overflow on high-dimensional (d_f=256) Q1.15 MAC!
    feat_hi = np.full(256, 2.5, dtype=np.float64)
    W_hi = np.full((256, 4), 1.5, dtype=np.float64)
    W_hi[:, 1] *= 0.01  # 100x smaller column tests per-column dynamic range preservation!
    w_q15, w_sc = NonlinearVolterraMoriZwanzig.quantize_matrix_q15(W_hi, per_column=True)
    y_q15 = NonlinearVolterraMoriZwanzig._q15_matvec_int64(feat_hi, w_q15, w_sc)
    y_exact = feat_hi @ W_hi
    assert float(np.max(np.abs(y_q15 - y_exact) / np.maximum(1e-6, np.abs(y_exact)))) < 1e-4


def test_stage3b_gpu_gw_parity_fgw_and_spectral_procrustes():
    """Stage 3b batched GPU/CPU GW must match exact marginals, and transfer must support both FGW & MDS-4D."""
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
    assert abs(loss_gpu - loss_cpu) < 0.05

    cost = np.sum((pts_a[:, None, :] - pts_b[None, :, :]) ** 2, axis=-1)
    T_ot, ot_loss = sinkhorn_ot_gpu(cost, eps=0.05, n_iters=80, device="auto")
    assert T_ot.shape == (18, 18) and np.isfinite(ot_loss)
    assert float(np.max(np.abs(T_ot.sum(axis=1) - 1.0 / 18.0))) < 1e-3

    # Test GromovWassersteinOrganoidTransfer in both spectral_procrustes (4D) and true FGW modes
    sp_a = [rng.normal(0.0, 1.0, size=(80, 12))]
    sp_b = [rng.normal(0.0, 1.0, size=(80, 14))]
    tr_a = [rng.normal(0.0, 1.0, size=(14, 12)) for _ in range(16)]
    tr_b = [rng.normal(0.0, 1.0, size=(14, 14)) for _ in range(16)]
    lbls = np.array([i % 4 for i in range(16)], dtype=np.int64)
    for meth, dim in (("spectral_procrustes", 4), ("fgw", 3)):
        xf = GromovWassersteinOrganoidTransfer(eps=0.08, mds_dim=dim)
        xf.fit_source_decoder(tr_a, lbls, n_classes=4)
        T_m, l_m = xf.fit_transport(
            sp_a, sp_b, anchor_trials_a=tr_a, anchor_labels_a=lbls,
            anchor_trials_b=tr_b, anchor_labels_b=lbls, anchor_classes=[0, 1, 2, 3],
            anchor_method=meth,
        )
        assert T_m.shape == (12, 14) and np.isfinite(l_m)
        assert float(np.max(np.abs(T_m.sum(axis=1) - 1.0 / 12.0))) < 1e-3


# =============================================================================
# Stage 4 & End-to-End Pipeline — Enforced Electrochemistry Safety & No Leakage
# =============================================================================

def test_stage4_electrochemistry_safety_enforcement():
    """All clinical/in-vitro electrochemistry safety bounds must be hard-enforced in code."""
    # 1. Amplitude > 1.5 uA rejected
    with pytest.raises(ValueError, match="HARD_MAX_AMP_UA"):
        generate_symplectic_trial_schedule([0, 1], [2], [3], 0.8, 0.5, max_amp_ua=25.0)
    with pytest.raises(ValueError, match="HARD_MAX_AMP_UA"):
        BiphasicPulseSpec(time_ms=0.0, electrode_id=0, amplitude_ua=HARD_MAX_AMP_UA + 0.1)

    # 2. Shannon k > 1.5 rejected (tiny electrode area)
    with pytest.raises(ValueError, match="Shannon"):
        generate_symplectic_trial_schedule([0, 1], [2], [3], 0.8, 0.5, max_amp_ua=1.2, electrode_area_cm2=1e-11)

    # 3. McCreery microelectrode charge cap (> 4.0 nC/phase) rejected
    with pytest.raises(ValueError, match="microelectrode cap"):
        generate_symplectic_trial_schedule([0, 1], [2], [3], 0.8, 0.5, max_amp_ua=1.2, phase_width_us=5000.0)

    # 4. Asymmetric biphasic pulse (non-zero net DC charge) rejected
    with pytest.raises(ValueError, match="charge-balanced"):
        BiphasicPulseSpec(
            time_ms=0.0, electrode_id=0, amplitude_ua=1.0, phase_width_us=200.0,
            anodic_amplitude_ua=0.6, anodic_phase_width_us=200.0,
        )

    # 5. Explicit allow_unsafe_override computes TRUE non-zero net DC charge (never hardcoded 0.0!)
    p_asym = BiphasicPulseSpec(
        time_ms=0.0, electrode_id=0, amplitude_ua=1.0, phase_width_us=200.0,
        anodic_amplitude_ua=0.6, anodic_phase_width_us=200.0, allow_unsafe_override=True,
    )
    assert abs(p_asym.net_dc_charge_nc - (-0.08)) < 1e-9
    assert compute_shannon_k(0.2, 7.0686e-6) < HARD_MAX_SHANNON_K

    # 6. Invalid probabilities/error bounds rejected
    with pytest.raises(ValueError):
        generate_symplectic_trial_schedule([0], [1], [2], error_mag=1.5, wrong_prob=0.5)
    with pytest.raises(ValueError):
        generate_symplectic_trial_schedule([0], [1], [2], error_mag=0.5, wrong_prob=-0.1)


def test_stage4_charge_balance_and_end_to_end_closed_loop_pipeline():
    pulses, summary = generate_symplectic_trial_schedule(
        sensory_electrodes=[0, 1], target_pole_electrodes=[2, 3], wrong_pole_electrodes=[4, 5],
        error_mag=0.8, wrong_prob=0.6, max_amp_ua=1.2,
    )
    assert len(pulses) > 0
    assert abs(summary["net_dc_charge_nc"]) < 1e-12
    assert summary["max_shannon_k"] <= HARD_MAX_SHANNON_K
    assert summary["shannon_safe"] == 1.0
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
    assert b.artifact_sram_bytes == 492
    assert b.artifact_working_scratch_bytes > 0
    assert b.sorter_total_implant_power_mw_1024ch >= b.sorter_power_mw_1024ch + 3.0
    assert b.meets_15mw_implant_budget is True
    assert b.strictly_charge_balanced is True
    assert b.shannon_safe is True
    assert b.forecaster_in_sample_warmup is False


def test_cli_info_and_quickcheck_end_to_end(capsys):
    """CLI `info` and `quickcheck` commands must execute cleanly and report safety/hardware telemetry."""
    from ephys_ops.cli import _cmd_info, _cmd_quickcheck

    _cmd_info()
    info_out = capsys.readouterr().out
    assert "ephys-ops v" in info_out
    assert "JointWarburgSparseEraser" in info_out
    assert "Shannon k<=1.5" in info_out

    _cmd_quickcheck()
    qc_out = capsys.readouterr().out
    assert "[ephys-ops quickcheck PASS]" in qc_out
    assert "net_DC=0.0 nC" in qc_out
    assert "safe=True" in qc_out


def test_pure_python_fallback_when_native_dll_disabled(monkeypatch):
    """All 4 stages and ClosedLoopEphysFrontEnd must run cleanly with zero native C11 DLL present."""
    import ephys_ops._native as native_mod

    monkeypatch.setattr(native_mod, "_find_library", lambda stem, env_var: None)
    native_mod.reset_native_cache()
    try:
        assert has_native_c11() is False
        rng = np.random.default_rng(29)
        n_ch, tw, n_u, n_t = 16, 31, 4, 36_000
        hw = tw // 2
        t_wf = np.arange(tw) - hw
        base_wf = -175.0 * np.exp(-0.5 * (t_wf / 2.2) ** 2) + 60.0 * np.exp(-0.5 * ((t_wf - 5.0) / 3.5) ** 2)
        tmpls = np.zeros((n_u, n_ch, tw), dtype=np.float64)
        for u, c0 in enumerate((3, 6, 10, 13)):
            tmpls[u] = np.exp(-0.5 * ((np.arange(n_ch) - c0) / 1.2) ** 2)[:, None] * base_wf[None, :]
        rec = rng.normal(0.0, 10.0, size=(n_ch, n_t))
        for u in range(n_u):
            for ti in range(400 + u * 110, n_t - 400, 850):
                rec[:, ti - hw : ti + hw + 1] += tmpls[u]
        t_art = np.arange(56) * (1000.0 / 30_000.0)
        rec[:, 3022:3078] += (600.0 * np.exp(-t_art / 0.28) - 200.0 * np.exp(-t_art / 1.8))[None, :]

        fe = ClosedLoopEphysFrontEnd(tmpls, n_depth_bands=2, detect_thresh_uv=75.0)
        out = fe.run_closed_loop_epoch(rec, stim_pulse_starts=[3000])
        b = out["budget"]
        assert b.native_c11_active is False
        assert len(out["detected_spikes"]) > 80
        assert b.meets_15mw_implant_budget is True
        assert b.strictly_charge_balanced is True
        assert b.shannon_safe is True
    finally:
        monkeypatch.undo()
        native_mod.reset_native_cache()
