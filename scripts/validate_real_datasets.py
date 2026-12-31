"""Reproducible Real-Data Validation Suite for `ephys-ops` Across All 4 Public Datasets.

Validates every operator on genuine public experimental datasets with zero hidden workarounds:
  1. Stage 1 [ERAASR]: Macaque motor cortex microstimulation (30 kHz, O'Shea & Shenoy 2018),
     4 regimes (1A Standard, 1B Time-Locked Evoked, 1C Single-Pulse Varying Gain, 1D OOD
     Flipped Polarity + Impedance Drift), reporting BOTH fixed 4.5-sigma F1 and sweep F1,
     plus C11 vs Python parity.
  2. Stage 2 [IBL Neuropixels 1.0]: 384-ch mouse cortex background & real extracted spikes
     under 95 um opposite non-rigid stretch + abrupt jump @ 1.40s + 35% overlaps, tested under
     BOTH CubicSpline drift AND non-inverse-crime Lanczos-3 sinc drift, against rigid, static,
     and an actual 2s-windowed batch template-matching comparator (not a ground-truth boxcar).
  3. Stage 3a [DANDI 001603]: All 5 living human brain organoids (HO1, HO2, HO3, HO4, HO6,
     Sharf et al. 2022) — chronological 50/50 split, 500 ms rolling open-loop unit R^2 vs
     Markov, true int16xint16->int64 Q1.15 quantized Volterra-MZ, optional complex-pole
     spectroscopy, Direct-Horizon projection, and PyTorch GRU.
  4. Stage 3b [DANDI 000626]: Monkey G motor cortex zero-shot reach transfer executed DIRECTLY
     through `ephys_ops.organoid.GromovWassersteinOrganoidTransfer` (`spectral_procrustes` and
     `fgw`), explicitly noting Pop A / Pop B are disjoint simultaneously recorded neuron subsets.

Usage:
  python scripts/validate_real_datasets.py --data-dir /path/to/frontier_real
  (or set EPHYS_OPS_DATA_DIR environment variable)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import scipy.io
import scipy.signal
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ephys_ops import (
    GromovWassersteinOrganoidTransfer,
    JointWarburgSparseEraser,
    MoriZwanzigBoundaryOperator,
    NonRigidFinnySorter,
    NonlinearVolterraMoriZwanzig,
    ZeroBulkFinnySorter,
    baseline_ema_template_online,
    baseline_eraasr_full_3stage,
    baseline_salpa,
    has_native_c11,
)
from ephys_ops.artifact import StimArtifactConfig, evaluate_artifact_removal


def resolve_data_dir(cli_arg: Optional[str]) -> Path:
    candidates: List[Path] = []
    if cli_arg:
        candidates.append(Path(cli_arg))
    env_p = os.environ.get("EPHYS_OPS_DATA_DIR")
    if env_p:
        candidates.append(Path(env_p))
    candidates.extend([ROOT / "data" / "frontier_real", ROOT.parent / "architesting" / "data" / "frontier_real"])
    for p in candidates:
        if p.is_dir():
            return p
    raise FileNotFoundError(
        "Real electrophysiology datasets not found. Pass `--data-dir <path>` or set `EPHYS_OPS_DATA_DIR` "
        "pointing to a folder containing eraasr_exampleDataTensor.mat, ibl_neuropixels_384ch_raw4sec.bin, "
        "NeuroPix1_default.mat, dandi_001603_sub-HO*.nwb, and dandi_000626_sub-monk-g.nwb."
    )


def _lanczos3_shift(templates_0: np.ndarray, ch_z: np.ndarray, pitch_um: float, dz_um: float) -> np.ndarray:
    """Non-inverse-crime spatial shift using bandlimited Lanczos-3 windowed-sinc interpolation."""
    n_ch, tw = templates_0.shape
    q = (ch_z - dz_um) / pitch_um  # continuous channel index
    out = np.zeros((n_ch, tw), dtype=np.float64)
    in_b = (q >= 0.0) & (q <= float(n_ch - 1))
    idx_grid = np.arange(n_ch, dtype=np.float64)
    for c_i in np.flatnonzero(in_b):
        dx = q[c_i] - idx_grid
        mask = np.abs(dx) < 3.0
        d = dx[mask]
        # Lanczos-3 kernel: sinc(d) * sinc(d / 3)
        w = np.sinc(d) * np.sinc(d / 3.0)
        ws = float(np.sum(w))
        if abs(ws) > 1e-9:
            out[c_i] = (w / ws) @ templates_0[mask]
    return out


# =============================================================================
# Stage 1: Real ERAASR Macaque Motor Cortex (4 Regimes)
# =============================================================================

def validate_stage1_eraasr(data_dir: Path) -> Dict[str, object]:
    mat = scipy.io.loadmat(data_dir / "eraasr_exampleDataTensor.mat")
    X_er = mat["data_trials_by_time_by_channels"]  # (n_trials, n_t, n_ch)
    fs = 30_000.0
    sos_hp = scipy.signal.butter(4, 250.0, btype="highpass", fs=fs, output="sos")
    pre_hp = scipy.signal.sosfiltfilt(sos_hp, X_er[:, :1200, :], axis=1)
    noise_rms = np.std(pre_hp, axis=(0, 1))
    post_hp = scipy.signal.sosfiltfilt(sos_hp, X_er[:, 4200:7350, :], axis=1)

    real_spikes = []
    for ch in range(24):
        thr = -4.8 * noise_rms[ch]
        for tr in range(min(30, X_er.shape[0])):
            v = post_hp[tr, :, ch]
            for idx in range(15, len(v) - 30):
                if v[idx] < thr and v[idx] <= v[idx - 1] and v[idx] < v[idx + 1]:
                    wf = v[idx - 10 : idx + 24].copy() * (np.hanning(34) ** 0.20)
                    if float(np.min(wf)) < -115.0:
                        real_spikes.append(wf)
    real_spikes.sort(key=lambda w: float(np.min(w)))
    hero_spikes = [real_spikes[int(len(real_spikes) * q)] for q in (0.15, 0.25, 0.35, 0.45)]

    L_win, blank_s, n_ch = 78, 22, 16
    pulses_raw = []
    for tr in range(min(15, X_er.shape[0])):
        peaks, _ = scipy.signal.find_peaks(np.abs(X_er[tr, 1480:3450, 15]), height=1500, distance=75)
        for p in (peaks + 1480)[1:5]:
            if p + L_win < X_er.shape[1]:
                pulses_raw.append(X_er[tr, p : p + L_win, :n_ch].T)
    base_raw = np.array(pulses_raw, dtype=np.float64)  # (N_p, 16, 78)
    n_p = base_raw.shape[0]
    sat = np.full((n_p, n_ch), blank_s, dtype=np.int32)
    rng = np.random.default_rng(2026)

    def _build_regime(mode: str):
        raw = base_raw.copy()
        true_sp = np.zeros_like(raw)
        events = []
        for p_i in range(n_p):
            if mode == "1C_varying_gain":
                gain = float(rng.uniform(0.55, 1.55))
                raw[p_i] *= gain
            elif mode == "1D_ood_flipped":
                gain = float(rng.uniform(1.05, 1.40))
                raw[p_i] *= -gain
            for ch in range(n_ch):
                if mode == "1B_timelocked_evoked":
                    if ch % 2 == 0:
                        t_pk = blank_s + 20
                        wf = hero_spikes[ch % len(hero_spikes)]
                        raw[p_i, ch, t_pk - 10 : t_pk + 24] += wf
                        true_sp[p_i, ch, t_pk - 10 : t_pk + 24] += wf
                        events.append((p_i, ch, t_pk, float(np.max(np.abs(wf)))))
                else:
                    if rng.random() < 0.55:
                        t_pk = int(rng.integers(blank_s + 12, L_win - 24))
                        wf = hero_spikes[int(rng.integers(0, len(hero_spikes)))]
                        raw[p_i, ch, t_pk - 10 : t_pk + 24] += wf
                        true_sp[p_i, ch, t_pk - 10 : t_pk + 24] += wf
                        events.append((p_i, ch, t_pk, float(np.max(np.abs(wf)))))
        cfg = StimArtifactConfig(fs_hz=fs, window_ms=L_win * 1000.0 / fs, n_channels=n_ch, n_pulses=n_p)
        return raw, {"sat_end": sat, "true_spikes": true_sp, "spike_events": events}, cfg

    wb = JointWarburgSparseEraser(fs_hz=fs)
    out_regimes = {}
    for regime in ("1A_standard", "1B_timelocked_evoked", "1C_varying_gain", "1D_ood_flipped"):
        raw, d_eval, cfg = _build_regime(regime)
        arms = {}
        # JointWarburg (default cm=False, C11)
        t0 = time.perf_counter()
        c_jw_c11 = np.stack([wb.erase_array_pulse(raw[p], sat_idx=blank_s, spatial_common_mode=False, use_native=True) for p in range(n_p)])
        dt_c11_ms = (time.perf_counter() - t0) * 1000.0 / n_p
        c_jw_py = np.stack([wb.erase_array_pulse(raw[p], sat_idx=blank_s, spatial_common_mode=False, use_native=False) for p in range(n_p)])
        c11_py_max_diff = float(np.max(np.abs(c_jw_c11 - c_jw_py)))

        c_jw_cm = np.stack([wb.erase_array_pulse(raw[p], sat_idx=blank_s, spatial_common_mode=True, use_native=True) for p in range(n_p)])
        c_ema = baseline_ema_template_online(raw, sat, ema_alpha=0.25)
        c_salpa = baseline_salpa(raw, sat, fs_hz=fs, half_win_ms=0.5)
        c_eraasr = baseline_eraasr_full_3stage(raw, sat, n_ch_pcs=3, n_pulse_pcs=2, omit_ch_bw=1)
        c_eraasr_3s_hp = baseline_eraasr_full_3stage(
            raw, sat, n_ch_pcs=8, n_pulse_pcs=3, omit_ch_bw=1,
            n_pulses_per_train=4, n_trial_pcs=2, post_hp_hz=250.0, fs_hz=fs,
        )

        arms["joint_warburg_default_cmFalse_c11"] = {
            **evaluate_artifact_removal(c_jw_c11, d_eval, cfg),
            "ms_per_16ch_pulse": round(dt_c11_ms, 3),
            "c11_vs_py_max_diff_uv": round(c11_py_max_diff, 6),
        }
        arms["joint_warburg_cmTrue"] = evaluate_artifact_removal(c_jw_cm, d_eval, cfg)
        arms["ema_gain_online"] = evaluate_artifact_removal(c_ema, d_eval, cfg)
        arms["salpa_cubic_0p5ms"] = evaluate_artifact_removal(c_salpa, d_eval, cfg)
        arms["eraasr_offline_2stage_pcr"] = evaluate_artifact_removal(c_eraasr, d_eval, cfg)
        arms["eraasr_offline_3stage_pcr_hp250"] = evaluate_artifact_removal(c_eraasr_3s_hp, d_eval, cfg)
        out_regimes[regime] = arms
    return out_regimes


# =============================================================================
# Stage 2: Real IBL Neuropixels 1.0 (CubicSpline & Non-Inverse-Crime Lanczos-3)
# =============================================================================

def _run_2s_batch_comparator(
    templates_0: np.ndarray,
    recording: np.ndarray,
    pitch_um: float,
    fs_hz: float,
    detect_thresh_uv: float,
    max_drift_um: float,
) -> Dict[str, object]:
    """Actual 2-second-batch 2-block registration comparator (NOT a ground-truth boxcar!).

    Estimates one constant drift per 2.0 s window per depth band by maximizing template match
    energy across spikes in that 2 s block, then sorts the block with that fixed drift.
    """
    n_ch, n_t = recording.shape
    block_len = int(round(2.0 * fs_hz))
    sorter = NonRigidFinnySorter(
        templates_0, n_bands=2, pitch_um=pitch_um, fs_hz=fs_hz,
        detect_thresh_uv=detect_thresh_uv, max_drift_um=max_drift_um,
        enable_drift=False, enable_peeling=True,
    )
    # Use a helper drift-enabled sorter per 2s chunk to estimate 1 constant median drift per block!
    est_helper = NonRigidFinnySorter(
        templates_0, n_bands=2, pitch_um=pitch_um, fs_hz=fs_hz,
        detect_thresh_uv=detect_thresh_uv, max_drift_um=max_drift_um,
        enable_drift=True, enable_peeling=True,
    )
    all_dets: List[Tuple[int, int]] = []
    drift_field = np.zeros((n_ch, n_t), dtype=np.float64)
    band_drifts = np.zeros((2, n_t), dtype=np.float64)
    for b_start in range(0, n_t, block_len):
        b_end = min(n_t, b_start + block_len)
        seg = recording[:, b_start:b_end]
        if seg.shape[1] < 100:
            continue
        est_r = est_helper.sort_recording(seg, use_native=True)
        # Freeze each band to a single constant drift for the entire 2s batch (batch registration!)
        dz_b0 = float(np.median(est_r["band_drifts_um"][0]))
        dz_b1 = float(np.median(est_r["band_drifts_um"][1]))
        band_drifts[0, b_start:b_end] = dz_b0
        band_drifts[1, b_start:b_end] = dz_b1
        # Shift templates_0 per band by constant dz_b0 / dz_b1 and sort with static peeling
        ch_z = np.arange(n_ch, dtype=np.float64) * pitch_um
        shifted_t = np.zeros_like(templates_0)
        for u in range(templates_0.shape[0]):
            pk = int(np.argmax(np.max(np.abs(templates_0[u]), axis=1)))
            dz_u = dz_b0 if pk < n_ch // 2 else dz_b1
            sp = CubicSpline(ch_z, templates_0[u], axis=0, bc_type="natural", extrapolate=False)
            q = ch_z - dz_u
            valid = (q >= 0.0) & (q <= ch_z[-1])
            shifted_t[u, valid] = sp(q[valid])
        blk_sorter = NonRigidFinnySorter(
            shifted_t, n_bands=2, pitch_um=pitch_um, fs_hz=fs_hz,
            detect_thresh_uv=detect_thresh_uv, max_drift_um=max_drift_um,
            enable_drift=False, enable_peeling=True,
        )
        res_blk = blk_sorter.sort_recording(seg, use_native=True)
        for ts, uid in res_blk["detected_spikes"]:
            all_dets.append((b_start + int(ts), int(uid)))
        for c_i in range(n_ch):
            w1 = float(np.clip((c_i - 15.5) / 32.0, 0.0, 1.0))
            drift_field[c_i, b_start:b_end] = (1.0 - w1) * dz_b0 + w1 * dz_b1

    all_dets.sort(key=lambda x: x[0])
    return {
        "detected_spikes": all_dets,
        "drift_field_um": drift_field,
        "band_drifts_um": band_drifts,
    }


def _eval_nonrigid_spikes(
    det_spikes: List[Tuple[int, int]],
    gt_events: List[Tuple[int, int, bool]],
    drift_field: np.ndarray,
    true_df: np.ndarray,
    unit_chs: np.ndarray,
    fs_hz: float = 30_000.0,
    jump_sample: int = 42_000,
) -> Dict[str, float]:
    tol = int(round(0.0004 * fs_hz))
    by_u: Dict[int, List[int]] = {}
    for td, ud in det_spikes:
        by_u.setdefault(ud, []).append(td)
    matched = set()
    tp = fn = tp_ov = fn_ov = tp_pj = fn_pj = 0
    for tg, ug, is_ov in gt_events:
        is_pj = jump_sample <= tg < jump_sample + int(round(0.6 * fs_hz))
        cands = by_u.get(ug, [])
        best_k, best_d = None, tol + 1
        for k, td in enumerate(cands):
            if (ug, k) in matched:
                continue
            d = abs(td - tg)
            if d <= tol and d < best_d:
                best_d, best_k = d, k
        if best_k is not None:
            matched.add((ug, best_k))
            tp += 1
            if is_ov: tp_ov += 1
            if is_pj: tp_pj += 1
        else:
            fn += 1
            if is_ov: fn_ov += 1
            if is_pj: fn_pj += 1
    fp = len(det_spikes) - tp
    f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
    rmse = float(np.sqrt(np.mean((drift_field[unit_chs] - true_df[unit_chs]) ** 2)))
    return {
        "overall_f1": round(f1, 4),
        "precision": round(tp / max(1, tp + fp), 4),
        "recall": round(tp / max(1, tp + fn), 4),
        "overlap_recall": round(tp_ov / max(1, tp_ov + fn_ov), 4),
        "post_jump_recall_1p4_2p0s": round(tp_pj / max(1, tp_pj + fn_pj), 4),
        "drift_rmse_um": round(rmse, 2),
        "n_detected": len(det_spikes),
    }


def validate_stage2_ibl(data_dir: Path) -> Dict[str, object]:
    npx = np.fromfile(data_dir / "ibl_neuropixels_384ch_raw4sec.bin", dtype="<i2").reshape(-1, 384).astype(np.float64) * 2.34375
    pm = scipy.io.loadmat(data_dir / "NeuroPix1_default.mat")
    yc = pm["ycoords"].ravel()
    sos = scipy.signal.butter(3, [300.0, 6000.0], btype="bandpass", fs=30_000.0, output="sos")
    filt = scipy.signal.sosfiltfilt(sos, npx, axis=0)
    filt -= np.median(filt, axis=1, keepdims=True)
    mad_all = np.median(np.abs(filt), axis=0) / 0.6745

    col_ch = np.array([int(np.where(yc == yv)[0][0]) for yv in np.sort(np.unique(yc))])
    col_filt, col_mad = filt[:, col_ch].T, mad_all[col_ch]

    half_w = 15
    real_snippets = []
    for c0 in range(10, 182, 4):
        tr, thr, idx, k = col_filt[c0], -6.2 * col_mad[c0], [], half_w + 5
        while k < col_filt.shape[1] - half_w - 5:
            if tr[k] < thr:
                tp = k - 8 + int(np.argmin(tr[k - 8 : k + 12]))
                if int(np.argmin(col_filt[c0 - 3 : c0 + 4, tp])) == 3:
                    idx.append(tp)
                k = tp + 25
            else:
                k += 1
        if len(idx) >= 3:
            med = np.median([col_filt[c0 - 5 : c0 + 6, tp - half_w : tp + half_w + 1] for tp in idx], axis=0)
            if float(np.min(med[5])) < -140.0:
                real_snippets.append((c0, len(idx), med))
    real_snippets.sort(key=lambda x: float(np.min(x[2][5])))
    picked = real_snippets[:8]

    n_ch_bank = 64
    sp_cnt = np.sum(col_filt < -5.0 * col_mad[:, None], axis=1)
    q0 = int(np.argmin([np.sum(sp_cnt[i : i + n_ch_bank]) for i in range(len(col_ch) - n_ch_bank)]))
    bg_real = col_filt[q0 : q0 + n_ch_bank, :90000].copy()
    bg_sigma = float(np.median(np.median(np.abs(bg_real), axis=1) / 0.6745))

    unit_chs = np.array([10, 15, 20, 25, 39, 44, 49, 54], dtype=int)
    templates_real = np.zeros((8, n_ch_bank, 2 * half_w + 1), dtype=np.float64)
    for u, (_, _, snip) in enumerate(picked):
        templates_real[u, unit_chs[u] - 5 : unit_chs[u] + 6, :] = snip

    n_samp = bg_real.shape[1]
    t_sec = np.arange(n_samp) / 30_000.0
    ch_z = np.arange(n_ch_bank, dtype=np.float64) * 20.0
    splines = [CubicSpline(ch_z, templates_real[u], axis=0, bc_type="natural", extrapolate=False) for u in range(8)]

    drift_top = 30.0 * np.sin(2.0 * np.pi * 0.45 * t_sec) - np.where(t_sec >= 1.40, 55.0, 0.0)
    drift_bot = -25.0 * np.sin(2.0 * np.pi * 0.45 * t_sec) + np.where(t_sec >= 1.40, 40.0, 0.0)
    w_depth = np.clip((np.arange(n_ch_bank) - 16.0) / 32.0, 0.0, 1.0)
    true_df = (1.0 - w_depth[:, None]) * drift_top[None, :] + w_depth[:, None] * drift_bot[None, :]

    rng = np.random.default_rng(42)
    raw_ev = []
    for u in range(8):
        t_c = int(rng.integers(200, 800))
        while t_c < n_samp - 200:
            raw_ev.append((t_c, u))
            t_c += int(rng.exponential(30_000.0 / 24.0)) + 80
    for _ in range(int(0.35 * len(raw_ev))):
        bt, bu = raw_ev[int(rng.integers(0, len(raw_ev)))]
        raw_ev.append((int(np.clip(bt + int(rng.integers(-8, 9)), 200, n_samp - 200)), (bu + int(rng.choice([-1, 1]))) % 8))
    raw_ev.sort()

    gt_events: List[Tuple[int, int, bool]] = []
    for i, (ti, ui) in enumerate(raw_ev):
        is_ov = any(
            i != j and abs(ti - raw_ev[j][0]) <= 15 and abs(int(unit_chs[ui]) - int(unit_chs[raw_ev[j][1]])) <= 6
            for j in range(max(0, i - 10), min(len(raw_ev), i + 11))
        )
        gt_events.append((ti, ui, is_ov))

    # Build BOTH CubicSpline-injected AND non-inverse-crime Lanczos-3-injected recordings!
    amps = [float(rng.uniform(0.93, 1.07)) for _ in raw_ev]
    rec_spline = bg_real.copy()
    rec_lanczos = bg_real.copy()
    for (ti, ui), amp_i in zip(raw_ev, amps):
        dz_i = float(true_df[unit_chs[ui], ti])
        q = ch_z - dz_i
        valid = (q >= 0.0) & (q <= ch_z[-1])
        wf_sp = np.zeros_like(templates_real[ui])
        wf_sp[valid] = splines[ui](q[valid])
        rec_spline[:, ti - half_w : ti + half_w + 1] += amp_i * wf_sp

        wf_lz = _lanczos3_shift(templates_real[ui], ch_z, 20.0, dz_i)
        rec_lanczos[:, ti - half_w : ti + half_w + 1] += amp_i * wf_lz

    thresh = max(85.0, 3.8 * bg_sigma)
    nr = NonRigidFinnySorter(templates_real, n_bands=2, detect_thresh_uv=thresh, max_drift_um=110.0, lut_mode="finny_lut")
    nr_asic = NonRigidFinnySorter(templates_real, n_bands=2, detect_thresh_uv=thresh, max_drift_um=110.0, lut_mode="asic_on_the_fly")
    rigid = ZeroBulkFinnySorter(templates_real, detect_thresh_uv=thresh, max_drift_um=110.0)
    static_p = ZeroBulkFinnySorter(templates_real, detect_thresh_uv=thresh, enable_drift=False, enable_peeling=True)

    r_nr_c11 = nr.sort_recording(rec_spline, use_native=True)
    r_nr_py = nr.sort_recording(rec_spline, use_native=False)
    r_nr_lanczos = nr.sort_recording(rec_lanczos, use_native=True)
    r_asic_spline = nr_asic.sort_recording(rec_spline, use_native=True)
    r_asic_lanczos = nr_asic.sort_recording(rec_lanczos, use_native=True)
    r_rigid = rigid.sort_recording(rec_spline, use_native=True)
    r_static = static_p.sort_recording(rec_spline, use_native=True)
    r_2s = _run_2s_batch_comparator(templates_real, rec_spline, 20.0, 30_000.0, thresh, 110.0)

    return {
        "n_gt_spikes": len(gt_events),
        "bg_sigma_uv": round(bg_sigma, 2),
        "nonrigid_finny_c11_spline": {
            **_eval_nonrigid_spikes(r_nr_c11["detected_spikes"], gt_events, r_nr_c11["drift_field_um"], true_df, unit_chs),
            "realtime_factor_cpu": r_nr_c11["realtime_factor"],
            "compute_mw_1024ch_28nm": r_nr_c11["est_power_mw_1024ch_28nm"],
            "total_implant_mw_1024ch": r_nr_c11["est_total_implant_power_mw_1024ch"],
            "active_sram_kb_1024ch": r_nr_c11["sram_kb_1024ch"],
            "finny_lut_sram_mb_1024ch": r_nr_c11["finny_lut_sram_mb_1024ch_local_int16"],
            "cross_band_dedup_dropped": r_nr_c11["cross_band_dedup_dropped"],
            "c11_vs_py_drift_max_diff_um": round(float(np.max(np.abs(r_nr_c11["drift_field_um"] - r_nr_py["drift_field_um"]))), 6),
            "c11_vs_py_power_diff_mw": round(abs(float(r_nr_c11["est_power_mw_1024ch_28nm"]) - float(r_nr_py["est_power_mw_1024ch_28nm"])), 6),
        },
        "nonrigid_finny_c11_lanczos_non_inverse_crime": {
            **_eval_nonrigid_spikes(r_nr_lanczos["detected_spikes"], gt_events, r_nr_lanczos["drift_field_um"], true_df, unit_chs),
            "realtime_factor_cpu": r_nr_lanczos["realtime_factor"],
            "compute_mw_1024ch_28nm": r_nr_lanczos["est_power_mw_1024ch_28nm"],
        },
        "nonrigid_asic_zero_lut_c11_spline": {
            **_eval_nonrigid_spikes(r_asic_spline["detected_spikes"], gt_events, r_asic_spline["drift_field_um"], true_df, unit_chs),
            "realtime_factor_cpu": r_asic_spline["realtime_factor"],
            "compute_mw_1024ch_28nm": r_asic_spline["est_power_mw_1024ch_28nm"],
            "total_implant_mw_1024ch": r_asic_spline["est_total_implant_power_mw_1024ch"],
            "total_on_die_sram_kb_1024ch": r_asic_spline["sram_kb_1024ch"],
            "finny_lut_sram_mb_1024ch": r_asic_spline["finny_lut_sram_mb_1024ch_local_int16"],
            "host_lut_ram_mb": r_asic_spline["host_lut_ram_mb"],
        },
        "nonrigid_asic_zero_lut_c11_lanczos": {
            **_eval_nonrigid_spikes(r_asic_lanczos["detected_spikes"], gt_events, r_asic_lanczos["drift_field_um"], true_df, unit_chs),
            "realtime_factor_cpu": r_asic_lanczos["realtime_factor"],
            "compute_mw_1024ch_28nm": r_asic_lanczos["est_power_mw_1024ch_28nm"],
            "total_implant_mw_1024ch": r_asic_lanczos["est_total_implant_power_mw_1024ch"],
        },
        "rigid_finny_c11": _eval_nonrigid_spikes(
            r_rigid["detected_spikes"], gt_events, np.tile(r_rigid["drift_trace_um"][None, :], (n_ch_bank, 1)), true_df, unit_chs
        ),
        "static_peeling_no_drift": _eval_nonrigid_spikes(
            r_static["detected_spikes"], gt_events, np.zeros_like(true_df), true_df, unit_chs
        ),
        "batch_2s_2block_comparator": _eval_nonrigid_spikes(
            r_2s["detected_spikes"], gt_events, r_2s["drift_field_um"], true_df, unit_chs
        ),
    }


# =============================================================================
# Stage 3a: All 5 Living Human Brain Organoids (DANDI 001603) vs PyTorch GRU
# =============================================================================

def _fit_eval_gru(Y_tr: np.ndarray, Y_te: np.ndarray, eval_starts: np.ndarray, horizon: int = 10) -> Tuple[Optional[float], Optional[float]]:
    """Strong multi-step rollout-trained PyTorch GRU with chronological 80/20 early stopping (skips if torch absent)."""
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        return None, None

    torch.set_num_threads(4)
    torch.manual_seed(42)
    m = Y_tr.shape[1]

    class _GRU(nn.Module):
        def __init__(self, d: int, h: int = 48):
            super().__init__()
            self.gru = nn.GRU(d, h, batch_first=True)
            self.head = nn.Linear(h, d)

        def forward(self, x, h0=None):
            out, hn = self.gru(x, h0)
            return self.head(out), hn

    st_w = np.arange(20, len(Y_tr) - horizon - 1, 3)
    Wa = torch.tensor(np.array([Y_tr[s - 20 : s + 1] for s in st_w], dtype=np.float32))
    Ga = torch.tensor(np.array([Y_tr[s + 1 : s + 1 + horizon] for s in st_w], dtype=np.float32))
    n_g = int(0.80 * len(Wa))

    t0 = time.perf_counter()
    model = _GRU(m, h=48)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-2)
    best_va, best_st = 1e9, None
    for _ in range(25):
        model.train()
        perm = torch.randperm(n_g)
        for i in range(0, n_g, 64):
            ix = perm[i : i + 64]
            pw, h = model(Wa[ix])
            yc = pw[:, -1:, :]
            ps = [yc]
            for _ in range(horizon - 1):
                yc, h = model(yc, h)
                ps.append(yc)
            loss = nn.functional.mse_loss(torch.cat(ps, dim=1), Ga[ix])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            pw, h = model(Wa[n_g:])
            yc = pw[:, -1:, :]
            ps = [yc]
            for _ in range(horizon - 1):
                yc, h = model(yc, h)
                ps.append(yc)
            vl = float(nn.functional.mse_loss(torch.cat(ps, dim=1), Ga[n_g:]))
            if vl < best_va:
                best_va = vl
                best_st = {k: v.clone() for k, v in model.state_dict().items()}
    if best_st is not None:
        model.load_state_dict(best_st)
    fit_ms = (time.perf_counter() - t0) * 1000.0

    model.eval()
    gts, preds = [], []
    with torch.no_grad():
        for s in eval_starts:
            w = torch.tensor(Y_te[s - 20 : s + 1][None], dtype=torch.float32)
            pw, h = model(w)
            yc = pw[:, -1:, :]
            ps = [yc]
            for _ in range(horizon - 1):
                yc, h = model(yc, h)
                ps.append(yc)
            gts.append(Y_te[s + 1 : s + 1 + horizon])
            preds.append(np.clip(torch.cat(ps, dim=1)[0].numpy().astype(np.float64), -8.0, 12.0))
    gt_a = np.concatenate(gts, axis=0)
    pr_a = np.concatenate(preds, axis=0)
    ss_res = float(np.sum((gt_a - pr_a) ** 2))
    ss_tot = float(np.sum((gt_a - np.mean(Y_te, axis=0, keepdims=True)) ** 2))
    return round(1.0 - ss_res / max(1e-12, ss_tot), 4), round(fit_ms, 1)


def validate_stage3a_organoids(data_dir: Path) -> Dict[str, object]:
    files = sorted(data_dir.glob("dandi_001603_sub-HO*.nwb"))
    per_org = {}
    horizon = 10  # 500 ms @ 50 ms bins

    for fn in files:
        tag = fn.name.split("sub-")[1].split("_")[0]
        with h5py.File(fn, "r") as f:
            st, idx = f["units/spike_times"][:], f["units/spike_times_index"][:]
            starts = np.r_[0, idx[:-1]]
            t0_s = float(st.min())
            nb = int(np.ceil((float(st.max()) - t0_s) / 0.05))
            R = np.zeros((nb, len(idx)), dtype=np.float64)
            for u in range(len(idx)):
                np.add.at(R[:, u], np.clip(((st[starts[u] : idx[u]] - t0_s) / 0.05).astype(int), 0, nb - 1), 1.0)

        top_k = min(20, R.shape[1])
        Y = R[:, np.argsort(R.sum(axis=0))[-top_k:]]
        n_tr = len(Y) // 2
        mu_tr = Y[:n_tr].mean(0)
        sd_tr = Y[:n_tr].std(0) + 0.1
        Yz = (Y - mu_tr) / sd_tr
        Y_tr, Y_te = Yz[:n_tr], Yz[n_tr:]
        U_tr = np.zeros((len(Y_tr), 1))

        eval_starts = np.linspace(25, len(Y_te) - horizon - 5, 60).astype(int)
        gt_all = np.concatenate([Y_te[s + 1 : s + 1 + horizon] for s in eval_starts], axis=0)
        ss_tot = float(np.sum((gt_all - np.mean(Y_te, axis=0, keepdims=True)) ** 2))

        def _r2(preds_list):
            pr = np.concatenate(preds_list, axis=0)
            return round(1.0 - float(np.sum((gt_all - pr) ** 2)) / max(1e-12, ss_tot), 4)

        mk = MoriZwanzigBoundaryOperator(alphas=(), ridge=100.0).fit([Y_tr], [U_tr])
        pr_mk = [mk.rollout_multi_step(Y_te[s - 20], np.zeros((21 + horizon, 1)), warmup_Y=Y_te[s - 20 : s + 1])[21:] for s in eval_starts]

        t0 = time.perf_counter()
        mz = NonlinearVolterraMoriZwanzig().fit([Y_tr], [U_tr])
        mz_ms = (time.perf_counter() - t0) * 1000.0
        pr_mz = [mz.rollout_multi_step(Y_te[s - 20], np.zeros((21 + horizon, 1)), warmup_Y=Y_te[s - 20 : s + 1])[21:] for s in eval_starts]
        pr_mz_q15 = [mz.rollout_multi_step(Y_te[s - 20], np.zeros((21 + horizon, 1)), warmup_Y=Y_te[s - 20 : s + 1], quantize_q15=True)[21:] for s in eval_starts]
        q_info = mz.quantize_weights_q15(per_column=True)

        t0 = time.perf_counter()
        mz_pole = NonlinearVolterraMoriZwanzig(auto_complex_pole=True, pole_mode="unit").fit([Y_tr], [U_tr])
        pole_ms = (time.perf_counter() - t0) * 1000.0
        pr_pole = [mz_pole.rollout_multi_step(Y_te[s - 20], np.zeros((21 + horizon, 1)), warmup_Y=Y_te[s - 20 : s + 1])[21:] for s in eval_starts]

        t0 = time.perf_counter()
        mz_dir = NonlinearVolterraMoriZwanzig().fit_direct_horizon([Y_tr], [U_tr], horizon=horizon)
        dir_ms = (time.perf_counter() - t0) * 1000.0
        pr_dir = [mz_dir.predict_direct_horizon(Y_te[s - 20 : s + 1], horizon=horizon) for s in eval_starts]

        gru_r2, gru_ms = _fit_eval_gru(Y_tr, Y_te, eval_starts, horizon=horizon)

        per_org[tag] = {
            "n_bins": int(len(Y)),
            "n_units": int(top_k),
            "markov_r2": _r2(pr_mk),
            "volterra_mz_f64_r2": _r2(pr_mz),
            "volterra_mz_q15_int64_r2": _r2(pr_mz_q15),
            "volterra_mz_q15_kb": round(int(q_info["n_bytes_w_out"]) / 1024.0, 2),
            "volterra_mz_fit_ms": round(mz_ms, 1),
            "volterra_mz_pole_r2": _r2(pr_pole),
            "volterra_mz_pole_fit_ms": round(pole_ms, 1),
            "discovered_pole": mz_pole.discovered_pole,
            "direct_horizon_r2": _r2(pr_dir),
            "direct_horizon_fit_ms": round(dir_ms, 1),
            "pytorch_gru_r2": gru_r2,
            "pytorch_gru_fit_ms": gru_ms,
        }

    mean_summary = {}
    for k in (
        "markov_r2",
        "volterra_mz_f64_r2",
        "volterra_mz_q15_int64_r2",
        "volterra_mz_q15_kb",
        "volterra_mz_fit_ms",
        "volterra_mz_pole_r2",
        "direct_horizon_r2",
        "pytorch_gru_r2",
        "pytorch_gru_fit_ms",
    ):
        vals = [v[k] for v in per_org.values() if v[k] is not None]
        mean_summary[k] = round(float(np.mean(vals)), 4) if vals else None
    return {"per_organoid": per_org, "five_organoid_mean": mean_summary}


# =============================================================================
# Stage 3b: Real Monkey G Motor Cortex via Actual GromovWassersteinOrganoidTransfer
# =============================================================================

def validate_stage3b_monkey_g(data_dir: Path) -> Dict[str, object]:
    """Real Monkey G Primate Motor Cortex BMI Zero-Shot Transfer via `GromovWassersteinOrganoidTransfer`."""
    fn = data_dir / "dandi_000626_sub-monk-g.nwb"
    with h5py.File(fn, "r") as f:
        spk = f["processing/behavior/spike_counts/data"][:].astype(np.float64)
        cur = f["processing/behavior/cursor/data"][:].astype(np.float64)

    vel = np.gradient(cur, axis=0)
    spk = spk[:, np.where(spk.sum(axis=0) >= 200)[0]]
    Fr = np.zeros_like(spk)
    st_f = np.zeros(spk.shape[1], dtype=np.float64)
    for t in range(len(spk)):
        st_f = 0.7 * st_f + 0.3 * spk[t]
        Fr[t] = st_f

    n_tr = int(0.60 * len(Fr))
    rng = np.random.default_rng(7)
    perm_u = rng.permutation(Fr.shape[1])
    nA = len(perm_u) // 2
    idxA, idxB = perm_u[:nA], perm_u[nA : nA + nA - 2]

    YA_tr, YA_te = Fr[:n_tr, idxA], Fr[n_tr:, idxA]
    YB_tr, YB_te = Fr[:n_tr, idxB], Fr[n_tr:, idxB]
    V_tr, V_te = vel[:n_tr], vel[n_tr:]
    YAz_tr = (YA_tr - YA_tr.mean(0)) / (YA_tr.std(0) + 1e-4)
    YAz_te = (YA_te - YA_tr.mean(0)) / (YA_tr.std(0) + 1e-4)
    YBz_tr = (YB_tr - YB_tr.mean(0)) / (YB_tr.std(0) + 1e-4)
    YBz_te = (YB_te - YB_tr.mean(0)) / (YB_tr.std(0) + 1e-4)

    W_dec_A = np.linalg.solve(YAz_tr.T @ YAz_tr + 200.0 * np.eye(len(idxA)), YAz_tr.T @ V_tr)
    spd_tr, ang_tr = np.linalg.norm(V_tr, axis=1), np.arctan2(V_tr[:, 1], V_tr[:, 0])
    spd_te, ang_te = np.linalg.norm(V_te, axis=1), np.arctan2(V_te[:, 1], V_te[:, 0])
    anchor_bins = [(0.0, 0.78), (0.78, 1.57), (1.57, 2.35), (2.35, 3.14)]
    unseen_mask = (spd_te > np.percentile(spd_te, 60)) & (ang_te < 0.0)

    def _dir_cos(v_pred: np.ndarray, v_true: np.ndarray) -> float:
        num = np.sum(v_true * v_pred, axis=1)
        den = np.linalg.norm(v_true, axis=1) * np.linalg.norm(v_pred, axis=1) + 1e-9
        return float(np.mean(num / den))

    cos_a_ceiling = _dir_cos((YAz_te @ W_dec_A)[unseen_mask], V_te[unseen_mask])
    m_min = min(len(idxA), len(idxB))
    cos_naive = _dir_cos((YBz_te[:, :m_min] @ W_dec_A[:m_min])[unseen_mask], V_te[unseen_mask])

    # Build 1D anchor trial vectors from the 4 upper-half-plane reach bins
    anc_tr_a, anc_tr_b, anc_lbl = [], [], []
    spd_thr = float(np.percentile(spd_tr, 70))
    for k, (a0, a1) in enumerate(anchor_bins):
        mk = (spd_tr > spd_thr) & (ang_tr >= a0) & (ang_tr < a1)
        idx_k = np.flatnonzero(mk)
        for ti in idx_k[:: max(1, len(idx_k) // 60)]:
            anc_tr_a.append(YA_tr[ti])
            anc_tr_b.append(YB_tr[ti])
            anc_lbl.append(k)
    anc_lbl_arr = np.array(anc_lbl, dtype=np.int64)

    out_modes = {}
    for label, mds_d, meth, eps_v in (
        ("spectral_procrustes_3d", 3, "spectral_procrustes", 0.05),
        ("spectral_procrustes_4d", 4, "spectral_procrustes", 0.05),
        ("true_fgw_anchored", 3, "fgw", 0.05),
    ):
        xf = GromovWassersteinOrganoidTransfer(eps=eps_v, mds_dim=mds_d)
        t0 = time.perf_counter()
        T_ab, loss_ab = xf.fit_transport(
            [YA_tr[:8000]],
            [YB_tr[:8000]],
            anchor_trials_a=anc_tr_a,
            anchor_labels_a=anc_lbl_arr,
            anchor_trials_b=anc_tr_b,
            anchor_labels_b=anc_lbl_arr,
            anchor_classes=[0, 1, 2, 3],
            anchor_method=meth,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        # Map Pop B activity into Pop A coordinates via barycentric transport P = (T * m_a)^T
        P_b_to_a = (T_ab * len(idxA)).T  # (m_B, m_A)
        V_pred_b = (YBz_te @ P_b_to_a) @ W_dec_A
        cos_b = _dir_cos(V_pred_b[unseen_mask], V_te[unseen_mask])
        out_modes[label] = {
            "unseen_lower_half_dir_cos": round(cos_b, 4),
            "pct_of_pop_a_ceiling": round(100.0 * cos_b / max(1e-6, cos_a_ceiling), 1),
            "ratio_vs_naive": round(cos_b / max(1e-4, abs(cos_naive)), 2),
            "transport_loss": round(float(loss_ab), 4),
            "transport_ms": round(ms, 1),
        }

    return {
        "caveat": (
            "Pop A and Pop B are disjoint simultaneously recorded neuron subsets from the same Monkey G session "
            "(shared task timing and kinematics), with 4 upper-half-plane reach anchors linearly spanning R^2."
        ),
        "n_pop_a": int(len(idxA)),
        "n_pop_b": int(len(idxB)),
        "n_unseen_samples": int(np.sum(unseen_mask)),
        "pop_a_unseen_ceiling_dir_cos": round(cos_a_ceiling, 4),
        "naive_unaligned_unseen_dir_cos": round(cos_naive, 4),
        "ephys_ops_gw_transfer": out_modes,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproducible real-data validation for ephys-ops.")
    ap.add_argument("--data-dir", type=str, default=None, help="Directory containing public real datasets.")
    ap.add_argument("--out", type=str, default=None, help="Optional JSON path to save results.")
    args = ap.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    print(f"=== ephys-ops Real-Data Validation (C11={has_native_c11()}, data_dir={data_dir}) ===", flush=True)
    t_all = time.perf_counter()

    print("[1/4] Stage 1 — ERAASR Macaque Motor Cortex (4 Regimes)...", flush=True)
    res_s1 = validate_stage1_eraasr(data_dir)
    print("[2/4] Stage 2 — IBL Neuropixels 1.0 (CubicSpline & Non-Inverse-Crime Lanczos-3)...", flush=True)
    res_s2 = validate_stage2_ibl(data_dir)
    print("[3/4] Stage 3a — DANDI 001603 All 5 Living Human Brain Organoids vs PyTorch GRU...", flush=True)
    res_s3a = validate_stage3a_organoids(data_dir)
    print("[4/4] Stage 3b — DANDI 000626 Monkey G via GromovWassersteinOrganoidTransfer...", flush=True)
    res_s3b = validate_stage3b_monkey_g(data_dir)

    report = {
        "native_c11_active": has_native_c11(),
        "wall_sec": round(time.perf_counter() - t_all, 2),
        "stage1_eraasr_macaque": res_s1,
        "stage2_ibl_neuropixels": res_s2,
        "stage3a_dandi_001603_organoids": res_s3a,
        "stage3b_dandi_000626_monkey_g": res_s3b,
    }
    print(json.dumps(report, indent=2), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
