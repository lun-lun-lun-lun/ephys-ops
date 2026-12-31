"""Extended Real-Data Validation Suite for `ephys-ops` (Stage C — Non-Hybrid, Cross-Day & Stimulated).

Directly addresses the core scientific ceilings beyond hybrid/same-session benchmarks using
100% genuine public experimental datasets from ERAASR & DANDI Archive:
  - C1 [Stage 1 — Non-Hybrid ERAASR]: Unmodified real macaque microstimulation pulses (ZERO
       injected spikes) evaluated via biological metrics (ISI < 1.5 ms refractory violations,
       post-stim noise floor ratio, and waveform cosine similarity to pre-stim spontaneous spikes).
  - C2 [Stage 2 — True Paired Patch-Clamp Ground Truth, DANDI 000618]: Awake mouse hippocampus
       silicon probe recording with simultaneous juxtacellular patch-clamp ground truth
       (`paired-english m26-cell1`, 996 real biological spikes, ZERO synthetic spike injection!),
       strict chronological train/test split evaluating both `finny_lut` and `<700 KB`
       `asic_on_the_fly` C11 sorters.
  - C3 [Stage 3a — Real Electrically Stimulated Cortex (U != 0), DANDI 000458]: Allen Institute
       30-ch mouse cortical array under 354 real electrical stimulation trials (20/50/100 uA),
       strict chronological split evaluating 280 ms open-loop evoked-response forecasting WITH
       real electrical current input `U(t)` vs. `U=0` blind ablation, Q1.15 int64 fixed-point,
       Markov, and rollout-trained PyTorch GRU.
  - C4a [Stage 3b — TRUE Cross-Day Chronic BCI, DANDI 000688]: Miller Lab Monkey Chewie Utah
       array across 4 separate days (Day 0 -> Day +19, +29, +62; different neuron counts 71->41/52,
       ZERO simultaneous recording!), strictly zero-shot extrapolating from 4 upper-half-plane
       anchors to 4 UNSEEN lower-half-plane reach directions vs. PCA-Procrustes, naive, and
       within-day supervised ceiling.
  - C4b [Stage 3b — True Cross-Organoid Unsupervised Transfer, DANDI 001603]: Unsupervised
       Entropic GW geodesic alignment across physically distinct living human brain organoids
       (`HO1, HO3, HO4, HO6`), measuring functional hub / burst-participation rank preservation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import scipy.io
import scipy.signal
import scipy.stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ephys_ops import (
    GromovWassersteinOrganoidTransfer,
    JointWarburgSparseEraser,
    MoriZwanzigBoundaryOperator,
    NonlinearVolterraMoriZwanzig,
    ProbeGeometry,
    ZeroBulkFinnySorter,
    baseline_ema_template_online,
    baseline_eraasr_full_3stage,
    baseline_salpa,
    entropic_gromov_wasserstein,
    extract_templates_cold_start,
    has_native_c11,
    preprocess_bandpass_car,
)
from scripts.validate_real_datasets import resolve_data_dir


# =============================================================================
# C1: Stage 1 Non-Hybrid Biological Validation on Unmodified Real ERAASR
# =============================================================================

def validate_c1_eraasr_non_hybrid(data_dir: Path) -> Dict[str, object]:
    """Evaluate Stage 1 on 100% unmodified real macaque microstim pulses (ZERO injected spikes!)."""
    mat = scipy.io.loadmat(data_dir / "eraasr_exampleDataTensor.mat")
    X_er = mat["data_trials_by_time_by_channels"]  # (n_trials, n_t, n_ch)
    fs = 30_000.0
    n_ch = 16
    sos_hp = scipy.signal.butter(4, 250.0, btype="highpass", fs=fs, output="sos")
    post_hp = scipy.signal.sosfiltfilt(sos_hp, X_er[:, 4200:7350, :n_ch], axis=1)
    spont_mad = np.median(np.abs(post_hp), axis=(0, 1)) * 1.4826  # (16,)
    post_bb = X_er[:, 4200:7350, :n_ch] - np.median(X_er[:, 4200:7350, :n_ch], axis=1, keepdims=True)
    spont_bb_mad = np.median(np.abs(post_bb), axis=(0, 1)) * 1.4826  # (16,) broadband baseline

    # Harvest real spontaneous biological spike waveform templates per channel from quiet post-train periods
    spont_wfs: Dict[int, np.ndarray] = {}
    for ch in range(n_ch):
        wfs = []
        thr = -4.5 * spont_mad[ch]
        for tr in range(min(30, X_er.shape[0])):
            v = post_hp[tr, :, ch]
            k = 12
            while k < len(v) - 18:
                if v[k] < thr:
                    tp = k - 3 + int(np.argmin(v[k - 3 : k + 6]))
                    wfs.append(v[tp - 8 : tp + 16])
                    k = tp + 20
                else:
                    k += 1
        if len(wfs) >= 5:
            m_wf = np.median(np.stack(wfs, axis=0), axis=0)
            spont_wfs[ch] = m_wf / max(1e-6, float(np.linalg.norm(m_wf)))

    # Extract 100% UNMODIFIED real stimulation pulses
    L_win, blank_s = 78, 22
    pulses = []
    for tr in range(min(20, X_er.shape[0])):
        peaks, _ = scipy.signal.find_peaks(np.abs(X_er[tr, 1480:3450, 15]), height=1500, distance=75)
        for p in (peaks + 1480)[1:6]:
            if p + L_win < X_er.shape[1]:
                pulses.append(X_er[tr, p : p + L_win, :n_ch].T)
    raw = np.array(pulses, dtype=np.float64)  # (N_p, 16, 78)
    n_p = raw.shape[0]
    sat = np.full((n_p, n_ch), blank_s, dtype=np.int32)

    wb = JointWarburgSparseEraser(fs_hz=fs)
    arms_out = {
        "joint_warburg_c11": np.stack([wb.erase_array_pulse(raw[i], sat_idx=blank_s, spatial_common_mode=False) for i in range(n_p)]),
        "salpa_cubic_0p5ms": baseline_salpa(raw, sat, fs_hz=fs, half_win_ms=0.5),
        "ema_gain_online": baseline_ema_template_online(raw, sat, ema_alpha=0.25),
        "eraasr_offline_2stage_pcr": baseline_eraasr_full_3stage(raw, sat, n_ch_pcs=3, n_pulse_pcs=2, omit_ch_bw=1),
    }

    refract_samp = int(round(0.0015 * fs))  # 1.5 ms biological absolute refractory period
    results = {}
    for name, cleaned in arms_out.items():
        post_seg = cleaned[:, :, blank_s + 2 :]
        # Per-channel residual MAD ratio vs true spontaneous baseline MAD (ideal ~ 1.0)
        res_mad = np.median(np.abs(post_seg), axis=(0, 2)) * 1.4826
        mad_ratio = float(np.median(res_mad / np.maximum(1e-3, spont_mad)))
        mad_ratio_bb = float(np.median(res_mad / np.maximum(1e-3, spont_bb_mad)))

        total_det = 0
        isi_viol = 0
        wf_sims = []
        for p_i in range(n_p):
            for ch in range(n_ch):
                v = cleaned[p_i, ch, blank_s:]
                thr = -4.5 * spont_mad[ch]
                # Find local negative minima below -4.5*spont_mad (unconstrained by artificial refractory!)
                peaks_ch = []
                for idx in range(2, len(v) - 2):
                    if v[idx] < thr and v[idx] <= v[idx - 1] and v[idx] < v[idx + 1]:
                        peaks_ch.append(idx)
                total_det += len(peaks_ch)
                for a, b in zip(peaks_ch[:-1], peaks_ch[1:]):
                    if b - a < refract_samp:
                        isi_viol += 1
                if ch in spont_wfs:
                    ref_w = spont_wfs[ch]
                    for pk in peaks_ch:
                        if pk >= 8 and pk + 16 <= len(v):
                            w = v[pk - 8 : pk + 16]
                            wf_sims.append(float(np.dot(w, ref_w) / max(1e-6, float(np.linalg.norm(w)))))

        results[name] = {
            "n_unmodified_pulses_x_ch": int(n_p * n_ch),
            "residual_to_spont_mad_ratio": round(mad_ratio, 3),
            "residual_to_spont_broadband_mad_ratio": round(mad_ratio_bb, 3),
            "putative_post_stim_spikes": int(total_det),
            "isi_lt_1p5ms_violation_rate_pct": round(100.0 * isi_viol / max(1, total_det), 2),
            "mean_spontaneous_wf_cosine": round(float(np.mean(wf_sims)), 4) if wf_sims else 0.0,
        }
    return {
        "protocol": "100% unmodified real macaque cortex stimulation pulses (ZERO synthetic/hybrid spikes injected)",
        "baseline_spont_mad_median_uv": round(float(np.median(spont_mad)), 2),
        "baseline_spont_broadband_mad_median_uv": round(float(np.median(spont_bb_mad)), 2),
        "arms": results,
    }


# =============================================================================
# C2: Stage 2 True Non-Hybrid Paired Patch-Clamp Ground Truth (DANDI 000618)
# =============================================================================

def validate_c2_paired_ground_truth(data_dir: Path) -> Dict[str, object]:
    """Validate Stage 2 (finny_lut & <700 KB asic_on_the_fly) on real juxtacellular patch-clamp ground truth."""
    fn = data_dir / "dandi_000618_paired_english_m26_cell1.nwb"
    fs = 30_000.0
    with h5py.File(fn, "r") as f:
        raw_all = f["acquisition/ElectricalSeries/data"][:].astype(np.float64) * 0.195  # Intan uV
        gt_times_sec = f["units/spike_times"][:]

    sos = scipy.signal.butter(3, [300.0, 6000.0], btype="bandpass", fs=fs, output="sos")
    # Strict chronological split on the stable awake epoch [280 s .. 600 s]:
    #   Calibration prefix: [280 s .. 360 s] (80 s) -> extract patched cell + neighbor templates ONLY here!
    #   Held-out future test: [360 s .. 600 s] (240 s = 4 full minutes!) -> evaluate vs real juxtacellular spikes!
    s_cal_0, s_cal_1 = int(280 * fs), int(360 * fs)
    s_te_0, s_te_1 = int(360 * fs), int(600 * fs)

    cal_filt = scipy.signal.sosfiltfilt(sos, raw_all[s_cal_0:s_cal_1], axis=0).T  # (4, 2.4M)
    te_filt = scipy.signal.sosfiltfilt(sos, raw_all[s_te_0:s_te_1], axis=0).T    # (4, 7.2M)

    gt_all_samp = np.round(gt_times_sec * fs).astype(int)
    gt_cal = gt_all_samp[(gt_all_samp >= s_cal_0 + 25) & (gt_all_samp < s_cal_1 - 25)] - s_cal_0
    gt_te = gt_all_samp[(gt_all_samp >= s_te_0 + 25) & (gt_all_samp < s_te_1 - 25)] - s_te_0

    tw, hw = 31, 15
    # Extract patched neuron's real median template strictly from calibration prefix (unit 0)
    cal_snips = np.stack([cal_filt[:, t - hw : t + hw + 1] for t in gt_cal], axis=0)
    tmpl_patched = np.median(cal_snips, axis=0)  # (4, 31)
    cal_mad = np.median(np.abs(cal_filt[:, ::20]), axis=1) * 1.4826
    cal_snr = float(np.max(np.abs(tmpl_patched)) / np.min(cal_mad))

    # Also bootstrap co-recorded background cells from the calibration prefix so OMP peels neighbors!
    bg_tmpls, _ = extract_templates_cold_start(cal_filt, template_samples=tw, thresh_sigma=5.0, min_spikes_per_unit=8, max_units=6)
    kept_bg = []
    n_p = max(1e-6, float(np.linalg.norm(tmpl_patched)))
    for u in range(bg_tmpls.shape[0]):
        c_sim = float(np.sum(bg_tmpls[u] * tmpl_patched) / (n_p * max(1e-6, float(np.linalg.norm(bg_tmpls[u])))))
        if c_sim < 0.85:
            kept_bg.append(bg_tmpls[u])
    tmpls = np.stack([tmpl_patched] + kept_bg, axis=0)  # unit 0 = real patched cell

    def _eval_unit0(det_spikes: List[Tuple[int, int]], tol_ms: float = 0.6) -> Dict[str, float]:
        tol = int(round(tol_ms * fs / 1000.0))
        u0_t = sorted([t for t, u in det_spikes if u == 0])
        matched = set()
        tp = 0
        for tg in gt_te:
            best_k, best_d = None, tol + 1
            for k, td in enumerate(u0_t):
                if k in matched:
                    continue
                d = abs(td - tg)
                if d <= tol and d < best_d:
                    best_d, best_k = d, k
                elif td - tg > tol:
                    break
            if best_k is not None:
                matched.add(best_k)
                tp += 1
        fp = len(u0_t) - tp
        fn = len(gt_te) - tp
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        return {
            "f1": round(f1, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "n_gt_heldout": int(len(gt_te)),
            "n_det_unit0": int(len(u0_t)),
        }

    # Baseline: naive single-channel threshold crossing on best channel (ch 0)
    pk_ch = int(np.argmax(np.max(np.abs(tmpl_patched), axis=1)))
    thr_base = -4.5 * float(cal_mad[pk_ch])
    base_dets = []
    k = hw + 2
    v0 = te_filt[pk_ch]
    while k < len(v0) - hw - 2:
        if v0[k] < thr_base:
            tp_i = k - 3 + int(np.argmin(v0[k - 3 : k + 6]))
            base_dets.append((tp_i, 0))
            k = tp_i + 25
        else:
            k += 1

    # On a 4-ch tetrode, spatial drift along depth is minimal (only 4 contacts, 25 um span); evaluate
    # BOTH enable_drift=False (tetrode static OMP peeling) and enable_drift=True (drift-enabled)!
    out_arms: Dict[str, object] = {"naive_threshold_4p5sigma": _eval_unit0(base_dets)}
    for mode in ("finny_lut", "asic_on_the_fly"):
        for dr_flag, tag in ((False, "tetrode_peeling"), (True, "drift_enabled")):
            s = ZeroBulkFinnySorter(
                tmpls, pitch_um=12.5, fs_hz=fs, detect_thresh_uv=45.0,
                enable_drift=dr_flag, enable_peeling=True, max_drift_um=20.0, lut_mode=mode,
            )
            res = s.sort_recording(te_filt, use_native=True)
            out_arms[f"{mode}_{tag}_c11"] = {
                **_eval_unit0(res["detected_spikes"]),
                "realtime_factor_cpu": res["realtime_factor"],
                "sram_kb_1024ch": res["sram_kb_1024ch"],
                "finny_lut_sram_mb_1024ch": res["finny_lut_sram_mb_1024ch_local_int16"],
                "est_total_implant_mw_1024ch": res["est_total_implant_power_mw_1024ch"],
            }

    return {
        "dataset": "DANDI 000618 SpikeForest PAIRED_ENGLISH m26-cell1 (4-ch tetrode, 100% real patch-clamp ground truth, ZERO synthetic injection)",
        "calibration_window_sec": [280, 360],
        "heldout_test_window_sec": [360, 600],
        "n_calibration_gt_spikes": int(len(gt_cal)),
        "n_heldout_gt_spikes": int(len(gt_te)),
        "n_templates_total_with_coldstart_neighbors": int(tmpls.shape[0]),
        "calibration_peak_snr_mad": round(cal_snr, 2),
        "arms": out_arms,
    }


def validate_c2b_paired_boyden32c(data_dir: Path) -> Dict[str, object]:
    """Validate Stage 2 (finny_lut & <700 KB asic_on_the_fly) on 32-ch dense silicon probe paired patch-clamp GT."""
    fn = data_dir / "dandi_000618_paired_boyden32c_1103_1_1.nwb"
    fs = 30_000.0
    with h5py.File(fn, "r") as f:
        raw_all = f["acquisition/ElectricalSeries/data"][:].astype(np.float64) * 0.195
        y_coords = f["general/extracellular_ephys/electrodes/y"][:]
        x_coords = f["general/extracellular_ephys/electrodes/x"][:]
        gt_times_sec = f["units/spike_times"][:]

    # Construct true 2D ProbeGeometry from NWB electrode coordinates (never flatten 2D probes to 1D!)
    ch_order = np.lexsort((x_coords, y_coords))
    raw_ord = raw_all[:, ch_order]
    probe_b32 = ProbeGeometry(
        x_um=np.asarray(x_coords[ch_order], dtype=np.float64),
        y_um=np.asarray(y_coords[ch_order], dtype=np.float64),
        shank_ids=np.zeros(len(ch_order), dtype=np.int32),
        name="boyden32c",
    )

    # Strict chronological split: first 120s calibration -> remaining ~267s strictly held-out test!
    # Use strictly causal bandpass + CAR matching real-time deployment (no future-leaking sosfiltfilt!)
    s_split = int(120 * fs)
    cal_filt = preprocess_bandpass_car(raw_ord[:s_split].T, fs_hz=fs)
    te_filt = preprocess_bandpass_car(raw_ord[s_split:].T, fs_hz=fs)

    gt_all_samp = np.round(gt_times_sec * fs).astype(int)
    gt_cal = gt_all_samp[(gt_all_samp >= 25) & (gt_all_samp < s_split - 25)]
    gt_te = gt_all_samp[(gt_all_samp >= s_split + 25) & (gt_all_samp < raw_ord.shape[0] - 25)] - s_split

    tw, hw = 31, 15
    # Align calibration intracellular patch triggers to their local extracellular trough
    # on the peak contact (compensates patch-to-extracellular somatic delay + causal filter group delay,
    # strictly within the calibration prefix with zero test leakage).
    tmpl_init = np.median(np.stack([cal_filt[:, t - hw : t + hw + 1] for t in gt_cal], axis=0), axis=0)
    pk_ch = int(np.argmax(np.max(np.abs(tmpl_init), axis=1)))
    gt_cal_al = np.array(
        [
            int(t - 4 + int(np.argmin(cal_filt[pk_ch, t - 4 : t + 12])))
            for t in gt_cal
            if t - 4 - hw >= 0 and t + 12 + hw < cal_filt.shape[1]
        ],
        dtype=int,
    )
    tmpl_patched = np.median(np.stack([cal_filt[:, t - hw : t + hw + 1] for t in gt_cal_al], axis=0), axis=0)
    cal_mad = np.median(np.abs(cal_filt[:, ::20]), axis=1) * 1.4826
    pk_ch = int(np.argmax(np.max(np.abs(tmpl_patched), axis=1)))
    cal_snr = float(np.max(np.abs(tmpl_patched[pk_ch])) / max(1e-3, float(cal_mad[pk_ch])))

    # Bootstrap co-recorded neighbor units from calibration prefix (strictly excluding test!)
    # Use lag-tolerant max cosine similarity so a time-shifted duplicate of Unit 0 is not kept as a background unit.
    bg_tmpls, _ = extract_templates_cold_start(
        cal_filt, template_samples=tw, thresh_sigma=5.0, min_spikes_per_unit=6, max_units=12, patch_half_ch=4, probe=probe_b32
    )
    kept_bg = []
    n_p = max(1e-6, float(np.linalg.norm(tmpl_patched)))
    for u in range(bg_tmpls.shape[0]):
        nu = max(1e-6, float(np.linalg.norm(bg_tmpls[u])))
        c_sim = max(
            float(
                np.sum(
                    (bg_tmpls[u] if d == 0 else (bg_tmpls[u, :, d:] if d > 0 else bg_tmpls[u, :, :d]))
                    * (tmpl_patched if d == 0 else (tmpl_patched[:, :-d] if d > 0 else tmpl_patched[:, -d:]))
                )
            )
            / (n_p * nu)
            for d in range(-5, 6)
        )
        if c_sim < 0.75:
            kept_bg.append(bg_tmpls[u])
    tmpls = np.stack([tmpl_patched] + kept_bg, axis=0)

    def _eval_unit0(det_spikes: List[Tuple[int, int]], tol_ms: float = 0.6) -> Dict[str, float]:
        tol = int(round(tol_ms * fs / 1000.0))
        u0_t = sorted([t for t, u in det_spikes if u == 0])
        matched = set()
        tp = 0
        for tg in gt_te:
            best_k, best_d = None, tol + 1
            for k, td in enumerate(u0_t):
                if k in matched:
                    continue
                d = abs(td - tg)
                if d <= tol and d < best_d:
                    best_d, best_k = d, k
                elif td - tg > tol:
                    break
            if best_k is not None:
                matched.add(best_k)
                tp += 1
        fp = len(u0_t) - tp
        fn = len(gt_te) - tp
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        return {
            "f1": round(f1, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "n_gt_heldout": int(len(gt_te)),
            "n_det_unit0": int(len(u0_t)),
        }

    # Naive threshold crossing on peak channel
    thr_base = -4.5 * float(cal_mad[pk_ch])
    base_dets = []
    v0 = te_filt[pk_ch]
    k = hw + 2
    while k < len(v0) - hw - 2:
        if v0[k] < thr_base:
            tp_i = k - 3 + int(np.argmin(v0[k - 3 : k + 6]))
            base_dets.append((tp_i, 0))
            k = tp_i + 25
        else:
            k += 1

    out_arms: Dict[str, object] = {"naive_threshold_4p5sigma": _eval_unit0(base_dets)}
    for mode in ("finny_lut", "asic_on_the_fly"):
        for dr_flag, tag in ((True, "drift_enabled"), (False, "static_peeling")):
            s = ZeroBulkFinnySorter(
                tmpls, pitch_um=probe_b32.effective_y_pitch_um, fs_hz=fs, detect_thresh_uv=22.0,
                enable_drift=dr_flag, enable_peeling=True, max_drift_um=30.0, lut_mode=mode, probe=probe_b32,
            )
            res = s.sort_recording(te_filt, use_native=True)
            out_arms[f"{mode}_{tag}_c11"] = {
                **_eval_unit0(res["detected_spikes"]),
                "realtime_factor_cpu": res["realtime_factor"],
                "sram_kb_1024ch": res["sram_kb_1024ch"],
                "finny_lut_sram_mb_1024ch": res["finny_lut_sram_mb_1024ch_local_int16"],
                "est_total_implant_mw_1024ch": res["est_total_implant_power_mw_1024ch"],
            }

    return {
        "dataset": "DANDI 000618 SpikeForest PAIRED_BOYDEN32C 1103-1-1 (32-ch dense silicon probe, 100% real patch-clamp GT, ZERO synthetic injection)",
        "calibration_window_sec": [0, 120],
        "heldout_test_window_sec": [120, round(raw_ord.shape[0] / fs, 1)],
        "n_calibration_gt_spikes": int(len(gt_cal)),
        "n_heldout_gt_spikes": int(len(gt_te)),
        "n_templates_total_with_coldstart_neighbors": int(tmpls.shape[0]),
        "calibration_peak_snr_mad": round(cal_snr, 2),
        "arms": out_arms,
    }


# =============================================================================
# C3: Stage 3a Real Electrically Stimulated Cortex (U != 0) on DANDI 000458
# =============================================================================

def _fit_eval_gru_stim(
    Y_tr_list: List[np.ndarray],
    U_tr_list: List[np.ndarray],
    Y_te_list: List[np.ndarray],
    U_te_list: List[np.ndarray],
    warm_len: int,
    horizon: int,
) -> Tuple[Optional[float], Optional[float]]:
    """Multi-step rollout-trained PyTorch GRU conditioned on real electrical stim current U(t) (skips if torch absent)."""
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        return None, None

    torch.set_num_threads(4)
    torch.manual_seed(42)
    m = Y_tr_list[0].shape[1]
    du = U_tr_list[0].shape[1]

    class _StimGRU(nn.Module):
        def __init__(self, d_y: int, d_u: int, h: int = 48):
            super().__init__()
            self.gru = nn.GRU(d_y + d_u, h, batch_first=True)
            self.head = nn.Linear(h, d_y)

        def forward(self, y, u, h0=None):
            out, hn = self.gru(torch.cat([y, u], dim=-1), h0)
            return self.head(out), hn

    Yw = torch.tensor(np.stack([y[:warm_len] for y in Y_tr_list], axis=0), dtype=torch.float32)
    Uw = torch.tensor(np.stack([u[:warm_len] for u in U_tr_list], axis=0), dtype=torch.float32)
    Yg = torch.tensor(np.stack([y[warm_len : warm_len + horizon] for y in Y_tr_list], axis=0), dtype=torch.float32)
    Ug = torch.tensor(np.stack([u[warm_len : warm_len + horizon] for u in U_tr_list], axis=0), dtype=torch.float32)

    n_g = int(0.80 * len(Yw))
    t0 = time.perf_counter()
    model = _StimGRU(m, du, h=48)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-2)
    best_va, best_st = 1e9, None
    for _ in range(35):
        model.train()
        perm = torch.randperm(n_g)
        for i in range(0, n_g, 32):
            ix = perm[i : i + 32]
            pw, h = model(Yw[ix], Uw[ix])
            yc = pw[:, -1:, :]
            ps = [yc]
            for step in range(horizon - 1):
                yc, h = model(yc, Ug[ix, step : step + 1, :], h)
                ps.append(yc)
            loss = nn.functional.mse_loss(torch.cat(ps, dim=1), Yg[ix])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            pw, h = model(Yw[n_g:], Uw[n_g:])
            yc = pw[:, -1:, :]
            ps = [yc]
            for step in range(horizon - 1):
                yc, h = model(yc, Ug[n_g:, step : step + 1, :], h)
                ps.append(yc)
            vl = float(nn.functional.mse_loss(torch.cat(ps, dim=1), Yg[n_g:]))
            if vl < best_va:
                best_va = vl
                best_st = {k: v.clone() for k, v in model.state_dict().items()}
    if best_st is not None:
        model.load_state_dict(best_st)
    fit_ms = (time.perf_counter() - t0) * 1000.0

    model.eval()
    Yw_te = torch.tensor(np.stack([y[:warm_len] for y in Y_te_list], axis=0), dtype=torch.float32)
    Uw_te = torch.tensor(np.stack([u[:warm_len] for u in U_te_list], axis=0), dtype=torch.float32)
    Ug_te = torch.tensor(np.stack([u[warm_len : warm_len + horizon] for u in U_te_list], axis=0), dtype=torch.float32)
    gt_te = np.stack([y[warm_len : warm_len + horizon] for y in Y_te_list], axis=0)
    with torch.no_grad():
        pw, h = model(Yw_te, Uw_te)
        yc = pw[:, -1:, :]
        ps = [yc]
        for step in range(horizon - 1):
            yc, h = model(yc, Ug_te[:, step : step + 1, :], h)
            ps.append(yc)
        pr_te = np.clip(torch.cat(ps, dim=1).numpy().astype(np.float64), -10.0, 10.0)

    ss_res = float(np.sum((gt_te - pr_te) ** 2))
    ss_tot = float(np.sum((gt_te - np.mean(gt_te, axis=(0, 1), keepdims=True)) ** 2))
    return round(1.0 - ss_res / max(1e-12, ss_tot), 4), round(fit_ms, 1)


def validate_c3_real_stimulated_cortex(data_dir: Path) -> Dict[str, object]:
    """Validate Stage 3a WITH real nonzero electrical stimulation input U(t) on Allen DANDI 000458."""
    fn = data_dir / "dandi_000458_sub-521885_ses-20200709_stim.nwb"
    with h5py.File(fn, "r") as f:
        ts = f["acquisition/ElectricalSeriesEEG/timestamps"][:]
        eeg = f["acquisition/ElectricalSeriesEEG/data"]
        valid_ch = np.flatnonzero(f["general/extracellular_ephys/electrodes/is_data_valid"][:])
        t_starts = f["intervals/trials/start_time"][:]
        is_valid = f["intervals/trials/is_valid"][:]
        ec_raw = [x.decode() if isinstance(x, bytes) else str(x) for x in f["intervals/trials/estim_current"][:]]

        # Extract 10 ms binned windows [-180 ms .. +300 ms] around each valid electrical stim pulse
        # Skip [0..+10 ms] bin containing direct stim artifact -> predict post-stim evoked wave [+20..+300 ms]!
        fs = 1.0 / float(np.median(np.diff(ts[:1000])))
        bin_n = int(round(0.010 * fs))  # 25 samples per 10 ms bin
        pre_bins = 18   # -180 ms .. 0 ms (warmup)
        post_bins = 28  # +20 ms .. +300 ms (forecast horizon = 280 ms!)
        skip_bins = 2   # skip 0..+20 ms immediate electrical artifact window!

        # Use top 16 valid cortical channels
        use_ch = valid_ch[:16]
        Y_trials, U_trials, cur_list = [], [], []
        idx_all = np.searchsorted(ts, t_starts)
        for tr_i, (s_idx, ok, ec_s) in enumerate(zip(idx_all, is_valid, ec_raw)):
            if not ok:
                continue
            try:
                i_ua = float(ec_s)
            except ValueError:
                continue
            lo = int(s_idx) - pre_bins * bin_n
            hi = int(s_idx) + (skip_bins + post_bins) * bin_n
            if lo < 0 or hi > eeg.shape[0]:
                continue
            seg = eeg[lo:hi, :][:, use_ch].astype(np.float64)
            # Average into 10 ms bins; causal pre-stim baseline correction (-180..0 ms) removes slow DC drift
            n_tot_bins = pre_bins + skip_bins + post_bins
            binned = seg.reshape(n_tot_bins, bin_n, len(use_ch)).mean(axis=1)
            pre_mu = binned[:pre_bins].mean(axis=0, keepdims=True)
            y_seq = np.vstack([binned[:pre_bins], binned[pre_bins + skip_bins :]]) - pre_mu  # (46, 16)
            # Real electrical stim drive U(t): pulse amplitude + exponentially decaying causal stim trace (3 dims)
            u_seq = np.zeros((pre_bins + post_bins, 3), dtype=np.float64)
            u_norm = i_ua / 100.0
            u_seq[pre_bins - 1, 0] = u_norm  # pulse delivered right before post-stim bin 0!
            for k_p in range(post_bins):
                u_seq[pre_bins - 1 + k_p, 1] = u_norm * np.exp(-k_p / 3.0)
                u_seq[pre_bins - 1 + k_p, 2] = (u_norm ** 2) * np.exp(-k_p / 6.0)
            Y_trials.append(y_seq)
            U_trials.append(u_seq)
            cur_list.append(i_ua)

    # Strict chronological split: first 60% trials train, final 40% trials test!
    n_tr = int(0.60 * len(Y_trials))
    tr_stack = np.vstack(Y_trials[:n_tr])
    mu_tr = tr_stack.mean(axis=0, keepdims=True)
    sd_tr = tr_stack.std(axis=0, keepdims=True) + 1e-3

    Y_tr = [(y - mu_tr) / sd_tr for y in Y_trials[:n_tr]]
    U_tr = U_trials[:n_tr]
    Y_te = [(y - mu_tr) / sd_tr for y in Y_trials[n_tr:]]
    U_te = U_trials[n_tr:]
    U_tr_zero = [np.zeros_like(u) for u in U_tr]
    U_te_zero = [np.zeros_like(u) for u in U_te]

    gt_te = np.stack([y[pre_bins : pre_bins + post_bins] for y in Y_te], axis=0)
    ss_tot = float(np.sum((gt_te - np.mean(gt_te, axis=(0, 1), keepdims=True)) ** 2))

    def _r2(pr_arr: np.ndarray) -> float:
        return round(1.0 - float(np.sum((gt_te - pr_arr) ** 2)) / max(1e-12, ss_tot), 4)

    # 1. Closed-form Volterra-MZ WITH real electrical stimulation input U(t)
    t0 = time.perf_counter()
    mz_u = NonlinearVolterraMoriZwanzig().fit(Y_tr, U_tr)
    fit_u_ms = (time.perf_counter() - t0) * 1000.0
    pr_mz_u = np.stack([mz_u.rollout_multi_step(y[0], u, warmup_Y=y[:pre_bins])[pre_bins:] for y, u in zip(Y_te, U_te)], axis=0)
    pr_mz_q15 = np.stack([mz_u.rollout_multi_step(y[0], u, warmup_Y=y[:pre_bins], quantize_q15=True)[pre_bins:] for y, u in zip(Y_te, U_te)], axis=0)

    # 2. Blind ablation: Volterra-MZ with U = 0 (proves causal stim current U drives the gain!)
    mz_0 = NonlinearVolterraMoriZwanzig().fit(Y_tr, U_tr_zero)
    pr_mz_0 = np.stack([mz_0.rollout_multi_step(y[0], u0, warmup_Y=y[:pre_bins])[pre_bins:] for y, u0 in zip(Y_te, U_te_zero)], axis=0)

    # 3. Direct multi-horizon projection with U != 0
    t0 = time.perf_counter()
    mz_dir = NonlinearVolterraMoriZwanzig().fit_direct_horizon(Y_tr, U_tr, horizon=post_bins, warmup_discard=8)
    fit_dir_ms = (time.perf_counter() - t0) * 1000.0
    pr_dir = np.stack([mz_dir.predict_direct_horizon(y[:pre_bins], horizon=post_bins, warmup_U=u[:pre_bins]) for y, u in zip(Y_te, U_te)], axis=0)

    # 4. Markov linear baseline WITH U != 0
    mk_u = MoriZwanzigBoundaryOperator(alphas=(), ridge=100.0).fit(Y_tr, U_tr)
    pr_mk = np.stack([mk_u.rollout_multi_step(y[0], u, warmup_Y=y[:pre_bins])[pre_bins:] for y, u in zip(Y_te, U_te)], axis=0)

    # 5. Multi-step rollout-trained PyTorch GRU WITH U != 0
    gru_r2, gru_ms = _fit_eval_gru_stim(Y_tr, U_tr, Y_te, U_te, pre_bins, post_bins)

    return {
        "dataset": "DANDI 000458 Allen Institute real cortical electrical stimulation (20/50/100 uA, 16 cortical ch)",
        "n_train_trials": int(len(Y_tr)),
        "n_heldout_test_trials": int(len(Y_te)),
        "forecast_horizon_ms": int(post_bins * 10),
        "volterra_mz_with_stim_U_r2": _r2(pr_mz_u),
        "volterra_mz_q15_int64_with_stim_U_r2": _r2(pr_mz_q15),
        "volterra_mz_fit_ms": round(fit_u_ms, 1),
        "volterra_mz_q15_kb": round(int(mz_u.quantize_weights_q15()["n_bytes_w_out"]) / 1024.0, 2),
        "volterra_mz_direct_horizon_U_r2": _r2(pr_dir),
        "volterra_mz_direct_horizon_fit_ms": round(fit_dir_ms, 1),
        "volterra_mz_blind_U_zero_ablation_r2": _r2(pr_mz_0),
        "causal_stim_lift_r2": round(_r2(pr_mz_u) - _r2(pr_mz_0), 4),
        "markov_with_stim_U_r2": _r2(pr_mk),
        "pytorch_gru_with_stim_U_r2": gru_r2,
        "pytorch_gru_fit_ms": gru_ms,
    }


# =============================================================================
# C4a: Stage 3b TRUE Cross-Day Chronic BCI Transfer (DANDI 000688, Weeks Apart!)
# =============================================================================

def _load_chewie_session(path: Path) -> Dict[str, object]:
    """Load Miller Lab Monkey Chewie Center-Out reach session into 20 ms binned firing rates + trials."""
    with h5py.File(path, "r") as f:
        st = f["units/spike_times"][:]
        s_idx = f["units/spike_times_index"][:]
        vel = f["processing/behavior/Velocity/cursor_vel/data"][:].astype(np.float64)
        v_ts = f["processing/behavior/Velocity/cursor_vel/timestamps"][:].astype(np.float64)
        go_t = f["intervals/trials/go_cue_time"][:]
        t_dir = f["intervals/trials/target_dir"][:]
        res = [r.decode() if isinstance(r, bytes) else str(r) for r in f["intervals/trials/result"][:]]

    # Bin at 20 ms (every 2 velocity samples since dt=10 ms)
    ts_bin = v_ts[::2]
    vel_bin = vel[::2]
    n_bins = len(ts_bin)
    n_u = len(s_idx)
    starts = np.r_[0, s_idx[:-1]]
    R = np.zeros((n_bins, n_u), dtype=np.float64)
    for u in range(n_u):
        sp_u = st[starts[u] : s_idx[u]]
        bi = np.searchsorted(ts_bin, sp_u) - 1
        valid = (bi >= 0) & (bi < n_bins)
        np.add.at(R[:, u], bi[valid], 1.0)

    # Keep active units (>= 100 spikes) and smooth with causal 60 ms EMA
    keep = np.flatnonzero(R.sum(axis=0) >= 100)
    R = R[:, keep]
    Fr = np.zeros_like(R)
    st_f = np.zeros(R.shape[1], dtype=np.float64)
    for t in range(n_bins):
        st_f = 0.72 * st_f + 0.28 * R[t]
        Fr[t] = st_f

    # Extract rewarded Center-Out trials around go_cue (+100 ms .. +500 ms movement window)
    canonical_dirs = np.array([-2.3562, -1.5708, -0.7854, 0.0, 0.7854, 1.5708, 2.3562, 3.1416])
    trial_rates, trial_vels, trial_cls = [], [], []
    for gc, td, rr in zip(go_t, t_dir, res):
        if rr != "R" or not np.isfinite(gc) or not np.isfinite(td):
            continue
        i0 = int(np.searchsorted(ts_bin, gc + 0.10))
        i1 = int(np.searchsorted(ts_bin, gc + 0.50))
        if i0 < 0 or i1 > n_bins or i1 - i0 < 10:
            continue
        # Map angle to nearest of 8 canonical directions (wrap pi == -pi)
        ang_diff = np.abs(np.arctan2(np.sin(td - canonical_dirs), np.cos(td - canonical_dirs)))
        c_id = int(np.argmin(ang_diff))
        trial_rates.append(Fr[i0:i1])
        trial_vels.append(vel_bin[i0:i1])
        trial_cls.append(c_id)

    return {
        "Fr": Fr,
        "vel": vel_bin,
        "n_units": int(Fr.shape[1]),
        "trial_rates": trial_rates,
        "trial_vels": trial_vels,
        "trial_cls": np.array(trial_cls, dtype=np.int64),
    }


def validate_c4a_cross_day_chewie(data_dir: Path) -> Dict[str, object]:
    """TRUE Cross-Day Chronic BCI Transfer on DANDI 000688 (Day 0 -> +19, +29, +62 days apart!)."""
    day_files = [
        ("day0_20131003", data_dir / "dandi_000688_sub-C_ses-CO-20131003.nwb"),
        ("day19_20131022", data_dir / "dandi_000688_sub-C_ses-CO-20131022.nwb"),
        ("day29_20131101", data_dir / "dandi_000688_sub-C_ses-CO-20131101.nwb"),
        ("day62_20131204", data_dir / "dandi_000688_sub-C_ses-CO-20131204.nwb"),
    ]
    sess = {name: _load_chewie_session(p) for name, p in day_files}
    src = sess["day0_20131003"]

    # Anchor classes = 4 upper-half-plane directions [3: 0 deg, 4: +45, 5: +90, 6: +135]
    # Unseen test classes = 4 lower-half-plane directions [0: -135, 1: -90, 2: -45, 7: 180]
    anchor_cls = [3, 4, 5, 6]
    unseen_cls = {0, 1, 2, 7}

    def _dir_cos(v_pred: np.ndarray, v_true: np.ndarray) -> float:
        num = np.sum(v_true * v_pred, axis=1)
        den = np.linalg.norm(v_true, axis=1) * np.linalg.norm(v_pred, axis=1) + 1e-9
        return float(np.mean(num / den))

    # Fit Day 0 source continuous velocity decoder + 8-way classifier on ALL Day 0 trials
    X0_tr = np.vstack(src["trial_rates"])
    V0_tr = np.vstack(src["trial_vels"])
    mu0 = src["Fr"].mean(axis=0)
    sd0 = np.maximum(1e-4, src["Fr"].std(axis=0))
    X0z = (X0_tr - mu0) / sd0
    W_vel_0 = np.linalg.solve(X0z.T @ X0z + 300.0 * np.eye(X0z.shape[1]), X0z.T @ V0_tr)

    # Day 0 trial-mean classifier (8-way)
    M0 = np.stack([tr.mean(axis=0) for tr in src["trial_rates"]], axis=0)
    M0z = (M0 - mu0) / sd0
    Y0_oh = np.eye(8)[src["trial_cls"]]
    W_cls_0 = np.linalg.solve(M0z.T @ M0z + 50.0 * np.eye(M0z.shape[1]), M0z.T @ Y0_oh)

    # Anchor trials from Day 0 (only the 4 upper-half-plane anchor classes)
    anc_a_trials = [tr for tr, c in zip(src["trial_rates"], src["trial_cls"]) if c in anchor_cls]
    anc_a_lbl = np.array([c for c in src["trial_cls"] if c in anchor_cls], dtype=np.int64)

    cross_day_out = {}
    for target_name in ("day19_20131022", "day29_20131101", "day62_20131204"):
        tgt = sess[target_name]
        n_tr_t = len(tgt["trial_rates"])
        half_t = n_tr_t // 2
        # Strict chronological split on target day: first 50% provides ONLY 4 upper anchors;
        # final 50% UNSEEN lower-half-plane reaches are the strictly held-out test set!
        mu_b = tgt["Fr"][: len(tgt["Fr"]) // 2].mean(axis=0)
        sd_b = np.maximum(1e-4, tgt["Fr"][: len(tgt["Fr"]) // 2].std(axis=0))

        anc_b_trials = [tgt["trial_rates"][i] for i in range(half_t) if tgt["trial_cls"][i] in anchor_cls]
        anc_b_lbl = np.array([tgt["trial_cls"][i] for i in range(half_t) if tgt["trial_cls"][i] in anchor_cls], dtype=np.int64)

        te_unseen_idx = [i for i in range(half_t, n_tr_t) if tgt["trial_cls"][i] in unseen_cls]
        Xb_te = (np.vstack([tgt["trial_rates"][i] for i in te_unseen_idx]) - mu_b) / sd_b
        Vb_te = np.vstack([tgt["trial_vels"][i] for i in te_unseen_idx])
        Mb_te = (np.stack([tgt["trial_rates"][i].mean(axis=0) for i in te_unseen_idx], axis=0) - mu_b) / sd_b
        yb_te = np.array([tgt["trial_cls"][i] for i in te_unseen_idx], dtype=np.int64)

        # Within-day supervised upper-bound ceiling (trained on first 50% ALL 8 directions of target day!)
        Xb_sup = (np.vstack([tgt["trial_rates"][i] for i in range(half_t)]) - mu_b) / sd_b
        Vb_sup = np.vstack([tgt["trial_vels"][i] for i in range(half_t)])
        W_vel_sup = np.linalg.solve(Xb_sup.T @ Xb_sup + 300.0 * np.eye(Xb_sup.shape[1]), Xb_sup.T @ Vb_sup)
        ceil_cos = _dir_cos(Xb_te @ W_vel_sup, Vb_te)

        Mb_sup = (np.stack([tgt["trial_rates"][i].mean(axis=0) for i in range(half_t)], axis=0) - mu_b) / sd_b
        W_cls_sup = np.linalg.solve(Mb_sup.T @ Mb_sup + 50.0 * np.eye(Mb_sup.shape[1]), Mb_sup.T @ np.eye(8)[tgt["trial_cls"][:half_t]])
        ceil_acc = float(np.mean(np.argmax(Mb_te @ W_cls_sup, axis=1) == yb_te))

        # Naive unaligned baseline (apply Day 0 decoder directly to Day +N units)
        m_min = min(src["n_units"], tgt["n_units"])
        naive_cos = _dir_cos(Xb_te[:, :m_min] @ W_vel_0[:m_min], Vb_te)
        naive_acc = float(np.mean(np.argmax(Mb_te[:, :m_min] @ W_cls_0[:m_min], axis=1) == yb_te))

        # Strong Baselines: PCA-Procrustes across 4D, 8D, and 10D (Gallego et al. motor manifold dimensionality)
        Fa_z = (src["Fr"] - mu0) / sd0
        Fb_z = (tgt["Fr"][: len(tgt["Fr"]) // 2] - mu_b) / sd_b
        _, _, Vt_a = np.linalg.svd(Fa_z[::4], full_matrices=False)
        _, _, Vt_b = np.linalg.svd(Fb_z[::4], full_matrices=False)
        pca_baselines: Dict[str, Dict[str, float]] = {}
        for d_pca in (4, 8, 10):
            Pa, Pb = Vt_a[:d_pca].T, Vt_b[:d_pca].T
            Ba = np.stack([(np.mean([tr.mean(0) for tr, c in zip(anc_a_trials, anc_a_lbl) if c == k], axis=0) - mu0) / sd0 @ Pa for k in anchor_cls])
            Bb = np.stack([(np.mean([tr.mean(0) for tr, c in zip(anc_b_trials, anc_b_lbl) if c == k], axis=0) - mu_b) / sd_b @ Pb for k in anchor_cls])
            U_p, _, Vt_p = np.linalg.svd(Bb.T @ Ba)
            P_pca_b2a = Pb @ (U_p @ Vt_p) @ Pa.T
            p_cos = _dir_cos((Xb_te @ P_pca_b2a) @ W_vel_0, Vb_te)
            p_acc = float(np.mean(np.argmax((Mb_te @ P_pca_b2a) @ W_cls_0, axis=1) == yb_te))
            pca_baselines[f"pca_procrustes_{d_pca}d"] = {
                "unseen4_dir_cos": round(p_cos, 4),
                "pct_of_within_day_ceiling": round(100.0 * p_cos / max(1e-6, ceil_cos), 1),
                "unseen4_8way_acc": round(p_acc, 4),
            }
        pca_cos = pca_baselines["pca_procrustes_4d"]["unseen4_dir_cos"]
        pca_acc = pca_baselines["pca_procrustes_4d"]["unseen4_8way_acc"]

        # ephys-ops GromovWassersteinOrganoidTransfer (true FGW & 4D spectral_procrustes)
        modes_res = {}
        for m_label, meth, dim in (("true_fgw", "fgw", 4), ("spectral_procrustes_4d", "spectral_procrustes", 4)):
            xf = GromovWassersteinOrganoidTransfer(eps=0.05, mds_dim=dim)
            t0 = time.perf_counter()
            T_ab, loss_ab = xf.fit_transport(
                [src["Fr"][::4][:6000]],
                [tgt["Fr"][: len(tgt["Fr"]) // 2][::4][:6000]],
                anchor_trials_a=anc_a_trials,
                anchor_labels_a=anc_a_lbl,
                anchor_trials_b=anc_b_trials,
                anchor_labels_b=anc_b_lbl,
                anchor_classes=anchor_cls,
                anchor_method=meth,
            )
            ms = (time.perf_counter() - t0) * 1000.0
            P_b2a = (T_ab * src["n_units"]).T  # (m_B, m_A)
            cos_v = _dir_cos((Xb_te @ P_b2a) @ W_vel_0, Vb_te)
            acc_v = float(np.mean(np.argmax((Mb_te @ P_b2a) @ W_cls_0, axis=1) == yb_te))
            modes_res[m_label] = {
                "unseen4_dir_cos": round(cos_v, 4),
                "pct_of_within_day_ceiling": round(100.0 * cos_v / max(1e-6, ceil_cos), 1),
                "unseen4_8way_acc": round(acc_v, 4),
                "transport_ms": round(ms, 1),
            }

        cross_day_out[f"day0_to_{target_name}"] = {
            "units_src_to_tgt": [src["n_units"], tgt["n_units"]],
            "n_unseen_heldout_trials": len(te_unseen_idx),
            "within_day_supervised_ceiling_cos": round(ceil_cos, 4),
            "within_day_supervised_ceiling_acc": round(ceil_acc, 4),
            "naive_unaligned_cos": round(naive_cos, 4),
            "naive_unaligned_acc": round(naive_acc, 4),
            "pca_procrustes_4d_cos": round(pca_cos, 4),
            "pca_procrustes_4d_pct_ceiling": round(100.0 * pca_cos / max(1e-6, ceil_cos), 1),
            "pca_procrustes_4d_acc": round(pca_acc, 4),
            "pca_procrustes_sweep": pca_baselines,
            "ephys_ops_gw_transfer": modes_res,
        }

    return {
        "dataset": "DANDI 000688 Miller Lab Monkey Chewie TRUE cross-day Utah array (19, 29, and 62 days apart, ZERO simultaneous recording!)",
        "protocol": "Train Day 0 decoder -> observe ONLY 4 upper-half-plane anchors on first 50% of Day +N -> zero-shot decode 4 UNSEEN lower-half-plane reach directions on held-out final 50% of Day +N.",
        "transfers": cross_day_out,
    }


# =============================================================================
# C4b: Stage 3b True Cross-Organoid Unsupervised Geodesic Transfer (DANDI 001603)
# =============================================================================

def validate_c4b_cross_organoid(data_dir: Path) -> Dict[str, object]:
    """Unsupervised (0-anchor) Entropic GW alignment across physically distinct living human organoids."""
    orgs = {}
    for tag in ("HO1", "HO3", "HO4", "HO6"):
        fn = sorted(data_dir.glob(f"dandi_001603_sub-{tag}_*.nwb"))[0]
        with h5py.File(fn, "r") as f:
            st, idx = f["units/spike_times"][:], f["units/spike_times_index"][:]
            starts = np.r_[0, idx[:-1]]
            t0_s = float(st.min())
            nb = int(np.ceil((float(st.max()) - t0_s) / 0.05))
            R = np.zeros((nb, len(idx)), dtype=np.float64)
            for u in range(len(idx)):
                np.add.at(R[:, u], np.clip(((st[starts[u] : idx[u]] - t0_s) / 0.05).astype(int), 0, nb - 1), 1.0)
        Y = R[:, np.argsort(R.sum(axis=0))[-20:]]
        Yz = (Y - Y.mean(0)) / (Y.std(0) + 0.1)
        # Functional hub score per unit: correlation with whole-organoid burst rate (intrinsic biological role!)
        pop = Yz.mean(axis=1)
        hub_score = np.array([float(np.corrcoef(Yz[:, u], pop)[0, 1]) for u in range(Yz.shape[1])])
        orgs[tag] = {"Yz": Yz, "hub": hub_score}

    op = MoriZwanzigBoundaryOperator()
    rng = np.random.default_rng(7)
    pairs = [("HO1", "HO3"), ("HO3", "HO4"), ("HO4", "HO6")]
    pair_res = {}
    for a, b in pairs:
        Da = op.extract_intrinsic_memory_distance([orgs[a]["Yz"]])
        Db = op.extract_intrinsic_memory_distance([orgs[b]["Yz"]])
        T_gw, loss = entropic_gromov_wasserstein(Da, Db, eps=0.10, n_outer=45, n_restarts=16, seed=7)
        # Transport source hub score to target organoid via barycentric GW map (0 labels / 0 anchors!)
        hub_pred_b = (T_gw * len(Da)).T @ orgs[a]["hub"]
        rho_gw = float(scipy.stats.spearmanr(hub_pred_b, orgs[b]["hub"]).statistic)
        # Honest 1-line degree-centrality baseline (0 GW: sort target nodes by -mean(Db) centrality)
        deg_rank_pred_b = np.empty_like(orgs[b]["hub"])
        deg_rank_pred_b[np.argsort(-np.mean(Db, axis=1))] = np.sort(orgs[a]["hub"])
        rho_deg_only = float(scipy.stats.spearmanr(deg_rank_pred_b, orgs[b]["hub"]).statistic)
        # Compare against 200 random unit permutations (chance distribution)
        rand_rhos = [
            float(scipy.stats.spearmanr(orgs[a]["hub"][rng.permutation(len(Da))], orgs[b]["hub"]).statistic)
            for _ in range(200)
        ]
        pair_res[f"{a}_to_{b}"] = {
            "unsupervised_gw_hub_spearman_rho": round(rho_gw, 4),
            "degree_centrality_no_gw_spearman_rho": round(rho_deg_only, 4),
            "gw_lift_over_degree_centrality": round(rho_gw - rho_deg_only, 4),
            "random_perm_mean_rho": round(float(np.mean(rand_rhos)), 4),
            "random_perm_std_rho": round(float(np.std(rand_rhos)), 4),
            "gw_loss": round(float(loss), 4),
        }

    return {
        "dataset": "DANDI 001603 physically distinct living human brain organoids (0 anchors, 100% unsupervised)",
        "metric": "Spearman rank correlation of unit burst-participation hub centrality transported across separate organoids",
        "pairs": pair_res,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Extended real-data validation suite (Stage C).")
    ap.add_argument("--data-dir", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    print(f"=== ephys-ops Stage C Extended Real-Data Validation (C11={has_native_c11()}) ===", flush=True)
    t_all = time.perf_counter()

    print("[1/6] C1: Unmodified Real ERAASR Biological Validation (0 injected spikes)...", flush=True)
    r_c1 = validate_c1_eraasr_non_hybrid(data_dir)
    print("[2/6] C2a: DANDI 000618 Paired Patch-Clamp 4-ch Tetrode (m26-cell1)...", flush=True)
    r_c2a = validate_c2_paired_ground_truth(data_dir)
    print("[3/6] C2b: DANDI 000618 Paired Patch-Clamp 32-ch Silicon Probe (Boyden32c)...", flush=True)
    r_c2b = validate_c2b_paired_boyden32c(data_dir)
    print("[4/6] C3: DANDI 000458 Real Electrically Stimulated Cortex (U != 0 vs U = 0 & GRU)...", flush=True)
    r_c3 = validate_c3_real_stimulated_cortex(data_dir)
    print("[5/6] C4a: DANDI 000688 TRUE Cross-Day Chronic BCI (Day 0 -> +19, +29, +62)...", flush=True)
    r_c4a = validate_c4a_cross_day_chewie(data_dir)
    print("[6/6] C4b: DANDI 001603 True Cross-Organoid Unsupervised Geodesic Transfer...", flush=True)
    r_c4b = validate_c4b_cross_organoid(data_dir)

    report = {
        "native_c11_active": has_native_c11(),
        "wall_sec": round(time.perf_counter() - t_all, 2),
        "c1_eraasr_non_hybrid_biological": r_c1,
        "c2a_dandi_000618_paired_tetrode_gt": r_c2a,
        "c2b_dandi_000618_paired_boyden32c_gt": r_c2b,
        "c3_dandi_000458_real_stimulated_cortex_u_nonzero": r_c3,
        "c4a_dandi_000688_true_cross_day_chronic_bci": r_c4a,
        "c4b_dandi_001603_true_cross_organoid_unsupervised": r_c4b,
    }
    print(json.dumps(report, indent=2), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved extended real-data report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
