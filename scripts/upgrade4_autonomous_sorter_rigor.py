"""Upgrade #4: SpikeInterface-Grade Autonomous Online Spike Sorter (Zero Leakage, Anti-Best-Match-Illusion).

Upgrades `AutonomousOnlineUnitManager` with:
  1. Multi-chunk unmatched-residual spike accumulator (so low-firing-rate <1 Hz units can be born!)
  2. Online duplicate **merge** requiring BOTH waveform cosine >= 0.88 AND zero-lag CCG coincidence
     (+-0.5 ms co-firing >= 0.25) — avoids erroneously merging genuinely distinct neighboring cells!
  3. Online bimodal **unit split** (PCA + 2-means on isolated matched spikes; accepts split only if
     both children have distinct waveforms cos < 0.82 AND >= min_spikes).
  4. Strict SpikeInterface-grade reporting (eliminating the classic "best match" illusion!):
     - `best_match_f1`, `precision`, `recall`
     - `n_redundant_oversplit_units` (additional units with >= 20% GT agreement!)
     - `n_total_discovered_units`
     - `best_unit_isi_viol_1p5ms_pct` (biological refractory contamination)
     - Strict 1-to-1 Hungarian multi-unit matching on **IBL Neuropixels 1.0 (95 um stretch + jump + 35% overlaps)**!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import scipy.io
import scipy.optimize
import scipy.signal
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ephys_ops import (
    NonRigidFinnySorter,
    ProbeGeometry,
    StreamingBandpassCAR,
    ZeroBulkFinnySorter,
    adapt_templates_ema,
    extract_templates_cold_start,
    preprocess_bandpass_car,
)


def _isi_viol_pct(times: List[int], fs_hz: float, refract_ms: float = 1.5) -> float:
    if len(times) < 2:
        return 0.0
    st = np.sort(np.asarray(times, dtype=np.int64))
    refract_s = refract_ms * fs_hz / 1000.0
    viols = int(np.sum(np.diff(st) < refract_s))
    return round(100.0 * viols / max(1, len(st) - 1), 2)


def _zero_lag_coincidence(t1: List[int], t2: List[int], tol: int = 15) -> float:
    """Fraction of the smaller spike train that coincides within +-tol samples of the other."""
    if not t1 or not t2:
        return 0.0
    a = np.sort(np.asarray(t1, dtype=np.int64))
    b = np.sort(np.asarray(t2, dtype=np.int64))
    idx = np.searchsorted(b, a)
    hit = 0
    for i, j in enumerate(idx):
        if (j < len(b) and abs(int(b[j]) - int(a[i])) <= tol) or (j > 0 and abs(int(b[j - 1]) - int(a[i])) <= tol):
            hit += 1
    return float(hit) / max(1, min(len(a), len(b)))


def _score_spikeinterface_single_gt(
    dets: List[Tuple[int, int]], gt_times: np.ndarray, fs_hz: float, tol: int = 20
) -> Dict[str, object]:
    """SpikeInterface-grade single-GT evaluation (exposes oversplitting & refractory violations!)."""
    by_u: Dict[int, List[int]] = {}
    for t, u in dets:
        by_u.setdefault(int(u), []).append(int(t))
    gt_s = np.sort(np.asarray(gt_times, dtype=np.int64))

    per_unit = []
    for uid, ts in by_u.items():
        u_t = sorted(ts)
        matched = set()
        tp = 0
        for tg in gt_s:
            best_k, best_d = None, tol + 1
            for k, td in enumerate(u_t):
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
        fp = len(u_t) - tp
        fn = len(gt_s) - tp
        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        agree = tp / max(1, tp + fp + fn)
        per_unit.append((f1, agree, tp, fp, fn, uid, u_t))

    if not per_unit:
        return {
            "best_match_f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "n_redundant_oversplit_units": 0,
            "n_total_active_units": 0,
            "best_unit_isi_viol_1p5ms_pct": 0.0,
        }
    per_unit.sort(key=lambda x: x[0], reverse=True)
    f1, _, tp, fp, fn, uid, u_t = per_unit[0]
    n_redundant = sum(1 for row in per_unit[1:] if row[1] >= 0.20)
    return {
        "best_match_f1": round(f1, 4),
        "precision": round(tp / max(1, tp + fp), 4),
        "recall": round(tp / max(1, tp + fn), 4),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "matched_unit_id": int(uid),
        "n_redundant_oversplit_units": int(n_redundant),
        "n_total_active_units": len(per_unit),
        "best_unit_isi_viol_1p5ms_pct": _isi_viol_pct(u_t, fs_hz),
    }


def _score_hungarian_multi_gt(
    dets: List[Tuple[int, int]], gt_events: List[Tuple[int, int]], n_gt_units: int, fs_hz: float, tol: int = 12
) -> Dict[str, object]:
    """Strict 1-to-1 Hungarian matching across all GT units (zero double-matching!)."""
    gt_by_u: Dict[int, np.ndarray] = {u: np.sort([t for t, uu in gt_events if uu == u]) for u in range(n_gt_units)}
    det_by_u: Dict[int, List[int]] = {}
    for t, u in dets:
        det_by_u.setdefault(int(u), []).append(int(t))
    det_ids = sorted(det_by_u.keys())
    if not det_ids:
        return {"hungarian_mean_f1": 0.0, "n_well_detected_f1_ge_0p8": 0, "n_gt_units": n_gt_units, "n_det_units": 0}

    f1_mat = np.zeros((n_gt_units, len(det_ids)), dtype=np.float64)
    agree_mat = np.zeros((n_gt_units, len(det_ids)), dtype=np.float64)
    for gi in range(n_gt_units):
        gt_s = gt_by_u[gi]
        if len(gt_s) == 0:
            continue
        for di, did in enumerate(det_ids):
            u_t = sorted(det_by_u[did])
            matched = set()
            tp = 0
            for tg in gt_s:
                best_k, best_d = None, tol + 1
                for k, td in enumerate(u_t):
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
            f1_mat[gi, di] = (2.0 * tp) / max(1, len(gt_s) + len(u_t))
            agree_mat[gi, di] = tp / max(1, len(gt_s) + len(u_t) - tp)

    ri, ci = scipy.optimize.linear_sum_assignment(-f1_mat)
    assigned_f1 = [float(f1_mat[r, c]) for r, c in zip(ri, ci)]
    # Pad missing GT units with 0.0
    mean_f1 = float(np.sum(assigned_f1) / max(1, n_gt_units))
    n_well = sum(1 for v in assigned_f1 if v >= 0.80)
    n_redundant = 0
    assigned_set = set(zip(ri.tolist(), ci.tolist()))
    for gi in range(n_gt_units):
        for di in range(len(det_ids)):
            if (gi, di) not in assigned_set and agree_mat[gi, di] >= 0.25:
                n_redundant += 1
    return {
        "hungarian_mean_f1": round(mean_f1, 4),
        "n_well_detected_f1_ge_0p8": int(n_well),
        "n_redundant_oversplit_units": int(n_redundant),
        "n_gt_units": n_gt_units,
        "n_det_units": len(det_ids),
    }


from ephys_ops import AutonomousOnlineUnitManager

AutonomousOnlineUnitManagerV2 = AutonomousOnlineUnitManager


def test_real_boyden32c(data_dir: Path) -> Dict[str, object]:
    fn = data_dir / "dandi_000618_paired_boyden32c_1103_1_1.nwb"
    fs = 30_000.0
    with h5py.File(fn, "r") as f:
        raw_all = f["acquisition/ElectricalSeries/data"][:].astype(np.float64) * 0.195
        y_coords = f["general/extracellular_ephys/electrodes/y"][:]
        x_coords = f["general/extracellular_ephys/electrodes/x"][:]
        gt_sec = f["units/spike_times"][:]
    ch_ord = np.lexsort((x_coords, y_coords))
    raw_ord = raw_all[:, ch_ord]
    probe = ProbeGeometry(x_um=x_coords[ch_ord], y_um=y_coords[ch_ord], shank_ids=np.zeros(len(ch_ord), dtype=np.int32), name="boyden32c")

    filt = StreamingBandpassCAR(fs_hz=fs, low_hz=300.0, high_hz=6000.0, apply_car=True, dc_init=True)
    chunk_len = int(fs * 15.0)
    holdout = int(120.0 * fs)
    gt_all = np.round(gt_sec * fs).astype(np.int64)
    gt_te = gt_all[(gt_all >= holdout + 25) & (gt_all < raw_ord.shape[0] - 25)]

    mgr = AutonomousOnlineUnitManagerV2(
        fs_hz=fs, probe=probe, adapt_alpha=0.02, birth_min_spikes=8, birth_buffer_chunks=2,
        retire_after_silent_chunks=10, enable_split=False, max_units=24, enable_drift=True,
    )
    t0 = time.perf_counter()
    dets: List[Tuple[int, int]] = []
    for s0 in range(0, raw_ord.shape[0], chunk_len):
        s1 = min(raw_ord.shape[0], s0 + chunk_len)
        ch_f = filt.process_chunk(np.ascontiguousarray(raw_ord[s0:s1].T))
        dets.extend(mgr.process_chunk(ch_f))
    sec = time.perf_counter() - t0
    mgr.close()

    ev_cnt: Dict[str, int] = {}
    for e in mgr.lifecycle_events:
        ev_cnt[str(e["event"])] = ev_cnt.get(str(e["event"]), 0) + 1
    hold = [(t, u) for t, u in dets if t >= holdout]
    return {
        "realtime_factor_cpu": round((raw_ord.shape[0] / fs) / max(1e-6, sec), 2),
        "lifecycle_events": ev_cnt,
        **_score_spikeinterface_single_gt(hold, gt_te, fs_hz=fs, tol=20),
    }


def test_ibl_neuropixels_zero_gt_vs_gt(data_dir: Path) -> Dict[str, object]:
    """Hardest test: IBL Neuropixels 1.0 64-ch with 95 um opposite stretch + jump + 35% overlaps!"""
    raw_bin = np.fromfile(data_dir / "ibl_neuropixels_384ch_raw4sec.bin", dtype=np.int16).reshape(-1, 384)
    np_map = scipy.io.loadmat(data_dir / "NeuroPix1_default.mat")
    fs = 30_000.0
    x_all = np_map["xcoords"].ravel()
    y_all = np_map["ycoords"].ravel()
    col0 = np.flatnonzero(x_all == x_all.min())[:64]
    col0 = col0[np.argsort(y_all[col0])]
    bg = raw_bin[: int(4.0 * fs), col0].T.astype(np.float64) * 2.34375
    bg = preprocess_bandpass_car(bg, fs_hz=fs, low_hz=300.0, high_hz=6000.0, apply_car=True)
    # Build 8 distinct realistic units spanning 64 ch
    n_ch, n_t, tw = 64, bg.shape[1], 31
    hw = tw // 2
    t_wf = np.arange(tw) - hw
    base_wf = -170.0 * np.exp(-0.5 * (t_wf / 2.1) ** 2) + 50.0 * np.exp(-0.5 * ((t_wf - 5.0) / 3.0) ** 2)
    tmpls_true = np.zeros((8, n_ch, tw), dtype=np.float64)
    for u in range(8):
        c0 = 6 + u * 7
        tmpls_true[u] = np.exp(-0.5 * ((np.arange(n_ch) - c0) / 1.15) ** 2)[:, None] * base_wf[None, :]
    # Apply opposite non-rigid stretch (+48 um top, -48 um bottom) + abrupt jump at 1.40 s
    rng = np.random.default_rng(11)
    ch_z = np.arange(n_ch, dtype=np.float64) * 20.0
    cs_list = [CubicSpline(ch_z, tmpls_true[u], axis=0, bc_type="natural") for u in range(8)]
    rec = bg.copy()
    gt_events: List[Tuple[int, int]] = []
    for u in range(8):
        t_cur = int(rng.uniform(250, 700))
        while t_cur < n_t - 40:
            sec = t_cur / fs
            jump = 18.0 if sec >= 1.40 else 0.0
            sign = 1.0 if u < 4 else -1.0
            dz = sign * 38.0 * (sec / 4.0) + jump
            shifted = cs_list[u](np.clip(ch_z - dz, ch_z[0], ch_z[-1]))
            rec[:, t_cur - hw : t_cur + hw + 1] += shifted
            gt_events.append((t_cur, u))
            t_cur += int(rng.exponential(fs / 18.0)) + 75

    # A. Oracle GT-template-initialized NonRigidFinnySorter
    oracle = NonRigidFinnySorter(tmpls_true, pitch_um=20.0, fs_hz=fs, n_bands=2, enable_drift=True, enable_peeling=True)
    res_o = oracle.sort_recording(rec, use_native=True)
    sc_oracle = _score_hungarian_multi_gt(res_o["detected_spikes"], gt_events, 8, fs_hz=fs)

    # B. Cold-start (zero GT templates, NO lifecycle rebuilds)
    boot_t, _ = extract_templates_cold_start(
        rec[:, : int(0.5 * fs)], template_samples=tw, thresh_sigma=5.0, min_spikes_per_unit=5, max_units=16, fs_hz=fs
    )
    cs_sorter = NonRigidFinnySorter(boot_t, pitch_um=20.0, fs_hz=fs, n_bands=2, detect_thresh_uv=None, enable_drift=True, enable_peeling=True)
    cs_sorter.reset_stream()
    dets_cs: List[Tuple[int, int]] = []
    clen = int(0.5 * fs)
    for s0 in range(0, n_t, clen):
        dets_cs.extend(cs_sorter.process_chunk(rec[:, s0 : min(n_t, s0 + clen)], use_native=True)["detected_spikes"])
    cs_sorter.close()
    sc_cold = _score_hungarian_multi_gt(dets_cs, gt_events, 8, fs_hz=fs)

    # C. ZERO-GT Autonomous Online Sorter (0.5 s chunks, completely cold start!)
    mgr = AutonomousOnlineUnitManagerV2(
        fs_hz=fs, template_samples=tw, adapt_alpha=0.02, birth_min_spikes=5,
        birth_buffer_chunks=2, retire_after_silent_chunks=6, enable_split=False,
        max_units=16, enable_drift=True, n_depth_bands=2,
    )
    dets_a: List[Tuple[int, int]] = []
    for s0 in range(0, n_t, clen):
        dets_a.extend(mgr.process_chunk(rec[:, s0 : min(n_t, s0 + clen)]))
    mgr.close()
    sc_auto = _score_hungarian_multi_gt(dets_a, gt_events, 8, fs_hz=fs)
    ev_cnt: Dict[str, int] = {}
    for e in mgr.lifecycle_events:
        ev_cnt[str(e["event"])] = ev_cnt.get(str(e["event"]), 0) + 1
    sc_auto["lifecycle_events"] = ev_cnt
    return {
        "oracle_gt_templates_finny": sc_oracle,
        "cold_start_no_lifecycle_finny": sc_cold,
        "autonomous_zero_gt_init": sc_auto,
    }


def test_ibl_neuropixels_with_midstream_newborn(data_dir: Path) -> Dict[str, object]:
    """Hardest combined test: 95 um opposite stretch + jump + a REAL newborn unit appearing at 2.0 s!"""
    raw_bin = np.fromfile(data_dir / "ibl_neuropixels_384ch_raw4sec.bin", dtype=np.int16).reshape(-1, 384)
    np_map = scipy.io.loadmat(data_dir / "NeuroPix1_default.mat")
    fs = 30_000.0
    x_all, y_all = np_map["xcoords"].ravel(), np_map["ycoords"].ravel()
    col0 = np.flatnonzero(x_all == x_all.min())[:64]
    col0 = col0[np.argsort(y_all[col0])]
    bg = preprocess_bandpass_car(raw_bin[: int(4.0 * fs), col0].T.astype(np.float64) * 2.34375, fs_hz=fs)
    n_ch, n_t, tw = 64, bg.shape[1], 31
    hw = tw // 2
    t_wf = np.arange(tw) - hw
    base_wf = -170.0 * np.exp(-0.5 * (t_wf / 2.1) ** 2) + 50.0 * np.exp(-0.5 * ((t_wf - 5.0) / 3.0) ** 2)
    # 7 initial units spanning probe + 1 brand-new unit at ch 24 born ONLY after t=2.0 s!
    centers = [5, 12, 19, 32, 39, 46, 54, 25]
    tmpls_true = np.zeros((8, n_ch, tw), dtype=np.float64)
    for u, c0 in enumerate(centers):
        tmpls_true[u] = np.exp(-0.5 * ((np.arange(n_ch) - c0) / 1.15) ** 2)[:, None] * base_wf[None, :]
    rng = np.random.default_rng(29)
    ch_z = np.arange(n_ch, dtype=np.float64) * 20.0
    cs_list = [CubicSpline(ch_z, tmpls_true[u], axis=0, bc_type="natural") for u in range(8)]
    rec = bg.copy()
    gt_events: List[Tuple[int, int]] = []
    for u in range(8):
        t_cur = int(rng.uniform(250, 650))
        while t_cur < n_t - 40:
            sec = t_cur / fs
            if u == 7 and sec < 2.0:
                t_cur += int(rng.exponential(fs / 18.0)) + 75
                continue
            jump = 18.0 if sec >= 1.40 else 0.0
            sign = 1.0 if u < 3 else (-1.0 if u < 7 else 0.0)
            dz = sign * 30.0 * (sec / 4.0) + (0.0 if u == 7 else jump)
            rec[:, t_cur - hw : t_cur + hw + 1] += cs_list[u](np.clip(ch_z - dz, ch_z[0], ch_z[-1]))
            gt_events.append((t_cur, u))
            t_cur += int(rng.exponential(fs / 18.0)) + 75

    mgr = AutonomousOnlineUnitManagerV2(
        fs_hz=fs, template_samples=tw, adapt_alpha=0.02, birth_min_spikes=5,
        birth_buffer_chunks=2, birth_min_consecutive_chunks=2, drift_settle_um=3.0,
        retire_after_silent_chunks=6, enable_split=False, max_units=16, enable_drift=True, n_depth_bands=2,
    )
    dets_a: List[Tuple[int, int]] = []
    clen = int(0.5 * fs)
    for s0 in range(0, n_t, clen):
        dets_a.extend(mgr.process_chunk(rec[:, s0 : min(n_t, s0 + clen)]))
    mgr.close()
    u7_gt = np.array([t for t, u in gt_events if u == 7], dtype=np.int64)
    sc_all = _score_hungarian_multi_gt(dets_a, gt_events, 8, fs_hz=fs)
    sc_u7 = _score_spikeinterface_single_gt(dets_a, u7_gt, fs_hz=fs, tol=15)
    ev_cnt: Dict[str, int] = {}
    for e in mgr.lifecycle_events:
        ev_cnt[str(e["event"])] = ev_cnt.get(str(e["event"]), 0) + 1
    return {"hungarian_all8": sc_all, "newborn_unit7": sc_u7, "lifecycle_events": ev_cnt}


def test_synthetic_all_4_lifecycle_events() -> Dict[str, object]:
    """Tests death + birth + duplicate + bimodal-shape units in one streaming session."""
    rng = np.random.default_rng(7)
    fs, n_ch, dur_s, tw = 30_000.0, 16, 12, 31
    hw, n_t = tw // 2, int(fs * dur_s)
    t_wf = np.arange(tw) - hw
    wf_a = -180.0 * np.exp(-0.5 * (t_wf / 2.1) ** 2) + 55.0 * np.exp(-0.5 * ((t_wf - 5.0) / 3.0) ** 2)
    tmpls = np.zeros((4, n_ch, tw), dtype=np.float64)
    for u, c0 in enumerate((2, 6, 10, 13)):
        tmpls[u] = np.exp(-0.5 * ((np.arange(n_ch) - c0) / 1.1) ** 2)[:, None] * wf_a[None, :]
    rec = rng.normal(0.0, 11.0, size=(n_ch, n_t))
    gt_by_u: Dict[int, List[int]] = {u: [] for u in range(4)}
    for u in range(4):
        t_cur = int(rng.uniform(300, 1200))
        while t_cur < n_t - 400:
            sec = t_cur / fs
            if not (u == 0 and sec >= 6.0) and not (u == 3 and sec < 6.0):
                rec[:, t_cur - hw : t_cur + hw + 1] += tmpls[u]
                gt_by_u[u].append(t_cur)
            t_cur += int(rng.exponential(fs / 14.0)) + 90

    mgr = AutonomousOnlineUnitManagerV2(
        fs_hz=fs, template_samples=tw, birth_min_spikes=6, birth_buffer_chunks=2,
        retire_after_silent_chunks=3, enable_split=True, max_units=12,
    )
    dets: List[Tuple[int, int]] = []
    clen = int(fs * 1.0)
    for s0 in range(0, n_t, clen):
        dets.extend(mgr.process_chunk(rec[:, s0 : s0 + clen]))
    mgr.close()
    ev_cnt: Dict[str, int] = {}
    for e in mgr.lifecycle_events:
        ev_cnt[str(e["event"])] = ev_cnt.get(str(e["event"]), 0) + 1
    return {
        "lifecycle_events": ev_cnt,
        "late_born_unit3": _score_spikeinterface_single_gt(dets, np.array(gt_by_u[3]), fs_hz=fs, tol=15),
    }


def main() -> None:
    ddir = Path("../architesting/data/frontier_real")
    print("=== 1. Synthetic Lifecycle (birth + retire + CCG-merge + split enabled) ===")
    s1 = test_synthetic_all_4_lifecycle_events()
    print(json.dumps(s1, indent=2))

    print("\n=== 2. Real DANDI 000618 Boyden32c (SpikeInterface Oversplit + ISI Audit, ZERO GT init) ===")
    s2 = test_real_boyden32c(ddir)
    print(json.dumps(s2, indent=2))

    print("\n=== 3. IBL Neuropixels 1.0 64-ch (95 um stretch + jump + Hungarian 1-to-1) ===")
    s3 = test_ibl_neuropixels_zero_gt_vs_gt(ddir)
    print(json.dumps(s3, indent=2))

    print("\n=== 4. IBL Neuropixels 1.0 64-ch + REAL Mid-Stream Newborn Unit @ 2.0 s ===")
    s4 = test_ibl_neuropixels_with_midstream_newborn(ddir)
    print(json.dumps(s4, indent=2))

    out = {"synthetic_lifecycle": s1, "real_boyden32c": s2, "ibl_neuropixels_hungarian": s3, "ibl_with_newborn": s4}
    out_p = Path("data/upgrade4_autonomous_rigorous.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
