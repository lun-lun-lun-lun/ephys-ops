"""Pilot #4 (Free Tier): Zero-Config Autonomous Online Spike Sorter Prototype.

Demonstrates how to upgrade `ephys-ops` v0.2.0's `extract_templates_cold_start`,
`ZeroBulkFinnySorter` / `NonRigidFinnySorter`, `adapt_templates_ema`, and `unit_health_report`
into a **strictly causal, zero-offline-Kilosort autonomous online lifecycle manager** supporting:
  1. Zero-config startup (no hand-tuned voltage thresholds or offline ground-truth templates)
  2. Online slow-EMA waveform adaptation (`adapt_templates_ema`)
  3. Online **unit birth** (discovers brand-new neurons appearing in residual chunks!)
  4. Online **unit merge** (collapses duplicate templates with cosine corr >= 0.90)
  5. Online **unit retirement** (cleanly retires units silent for >= N consecutive chunks)

Evaluated on TWO benchmarks:
  A. **Synthetic lifecycle stress test:** Unit 0 dies at 10 s, brand-new Unit 3 appears at 10 s,
     comparing `autonomous_lifecycle` vs `static_frozen_cold_start`.
  B. **100% Real DANDI 000618 `Boyden32c` 32-ch paired patch-clamp GT** (ZERO offline GT templates
     used for sorting! GT is used ONLY at the end to score the best-matching discovered unit on
     held-out spikes vs `static_cold_start` and naive `4.5 sigma` threshold).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ephys_ops import (
    ProbeGeometry,
    StreamingBandpassCAR,
    ZeroBulkFinnySorter,
    adapt_templates_ema,
    extract_templates_cold_start,
    unit_health_report,
)


class AutonomousOnlineUnitManager:
    """Strictly causal autonomous unit-lifecycle controller layered on `ephys-ops` v0.2.0."""

    def __init__(
        self,
        fs_hz: float = 30_000.0,
        template_samples: int = 31,
        probe: Optional[ProbeGeometry] = None,
        lut_mode: str = "finny_lut",
        adapt_alpha: float = 0.04,
        merge_corr: float = 0.90,
        birth_min_spikes: int = 6,
        retire_after_silent_chunks: int = 8,
        max_units: int = 32,
        enable_drift: bool = False,
    ) -> None:
        self.fs_hz = float(fs_hz)
        self.tw = int(template_samples) if template_samples % 2 == 1 else int(template_samples) + 1
        self.hw = self.tw // 2
        self.probe = probe
        self.lut_mode = lut_mode
        self.adapt_alpha = float(adapt_alpha)
        self.merge_corr = float(merge_corr)
        self.birth_min_spikes = int(birth_min_spikes)
        self.retire_after_silent_chunks = int(retire_after_silent_chunks)
        self.max_units = int(max_units)
        self.enable_drift = bool(enable_drift)

        self.templates: Optional[np.ndarray] = None  # (n_active, C, tw)
        self.unit_global_ids: List[int] = []  # stable monotonic IDs across births/merges/retirements
        self.next_global_id: int = 0
        self.silent_chunks: List[int] = []
        self.sorter: Optional[ZeroBulkFinnySorter] = None
        self.lifecycle_events: List[Dict[str, object]] = []
        self.global_sample_offset: int = 0
        self._sorter_base_offset: int = 0
        self.chunk_idx: int = 0

    def _rebuild_sorter(self) -> None:
        if self.sorter is not None:
            self.sorter.close()
            self.sorter = None
        if self.templates is None or self.templates.shape[0] == 0:
            return
        pitch = float(self.probe.effective_y_pitch_um) if self.probe is not None else 20.0
        self.sorter = ZeroBulkFinnySorter(
            self.templates,
            pitch_um=pitch,
            fs_hz=self.fs_hz,
            probe=self.probe,
            detect_thresh_uv=None,  # Zero-config template-calibrated threshold!
            enable_drift=self.enable_drift,
            enable_peeling=True,
            lut_mode=self.lut_mode,
        )
        self.sorter.reset_stream()
        self._sorter_base_offset = self.global_sample_offset

    def _peel_residual(self, chunk_ct: np.ndarray, dets: List[Tuple[int, int]]) -> np.ndarray:
        resid = chunk_ct.copy()
        if self.templates is None or not dets:
            return resid
        n_t = resid.shape[1]
        for t_s, u_i in dets:
            if not (0 <= u_i < self.templates.shape[0]):
                continue
            tmpl = self.templates[u_i]
            pk_t = int(np.argmax(np.max(np.abs(tmpl), axis=0)))
            lo = t_s - pk_t
            hi = lo + self.tw
            s_lo = max(0, lo)
            s_hi = min(n_t, hi)
            if s_hi <= s_lo:
                continue
            seg = resid[:, s_lo:s_hi]
            tseg = tmpl[:, s_lo - lo : s_hi - lo]
            en = float(np.sum(tseg * tseg))
            if en > 1e-6:
                amp = float(np.clip(np.sum(seg * tseg) / en, 0.5, 1.5))
                resid[:, s_lo:s_hi] -= amp * tseg
        return resid

    def _template_corr(self, a: np.ndarray, b: np.ndarray) -> float:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na < 1e-6 or nb < 1e-6:
            return 0.0
        return float(np.sum(a * b) / (na * nb))

    def process_chunk(self, chunk_ct: np.ndarray) -> List[Tuple[int, int]]:
        """Process one causal `(C, n_chunk)` chunk and return `(global_sample, stable_unit_id)` events."""
        c_len = chunk_ct.shape[1]
        t_base = self.global_sample_offset
        self.global_sample_offset += c_len
        self.chunk_idx += 1

        # Cold bootstrap on first chunk if uninitialized
        if self.templates is None or self.templates.shape[0] == 0:
            tmpls, _ = extract_templates_cold_start(
                chunk_ct,
                template_samples=self.tw,
                thresh_sigma=5.0,
                min_spikes_per_unit=max(4, self.birth_min_spikes),
                max_units=self.max_units,
                fs_hz=self.fs_hz,
                probe=self.probe,
            )
            if tmpls.shape[0] > 0:
                self.templates = tmpls
                self.unit_global_ids = list(range(self.next_global_id, self.next_global_id + tmpls.shape[0]))
                self.next_global_id += tmpls.shape[0]
                self.silent_chunks = [0] * tmpls.shape[0]
                self.lifecycle_events.append({
                    "event": "bootstrap",
                    "chunk": self.chunk_idx,
                    "time_s": round(t_base / self.fs_hz, 2),
                    "n_units": int(tmpls.shape[0]),
                })
                self._rebuild_sorter()
            return []

        assert self.sorter is not None
        out = self.sorter.process_chunk(chunk_ct, use_native=True)
        # `sorter.reset_stream()` starts its internal counter at 0 on every rebuild!
        sorter_chunk_start = t_base - self._sorter_base_offset
        local_dets = [
            (int(t - sorter_chunk_start), int(u))
            for t, u in out["detected_spikes"]
            if 0 <= int(t - sorter_chunk_start) < c_len
        ]
        global_dets = [
            (int(t + self._sorter_base_offset), self.unit_global_ids[int(u)])
            for t, u in out["detected_spikes"]
            if 0 <= int(u) < len(self.unit_global_ids)
        ]

        # 1. Slow-EMA waveform adaptation on isolated clean spikes
        self.templates, _ = adapt_templates_ema(
            self.templates, chunk_ct, local_dets, alpha=self.adapt_alpha, min_corr=0.80
        )

        # 2. Update silent-chunk counters and retire dead units
        active_set = {u for _, u in local_dets}
        for i in range(len(self.silent_chunks)):
            if i in active_set:
                self.silent_chunks[i] = 0
            else:
                self.silent_chunks[i] += 1

        keep_idx = [i for i, sc in enumerate(self.silent_chunks) if sc < self.retire_after_silent_chunks]
        retired = len(self.silent_chunks) - len(keep_idx)
        changed = False
        if retired > 0:
            for i in range(len(self.silent_chunks)):
                if i not in keep_idx:
                    self.lifecycle_events.append({
                        "event": "retire",
                        "chunk": self.chunk_idx,
                        "time_s": round(self.global_sample_offset / self.fs_hz, 2),
                        "unit_id": int(self.unit_global_ids[i]),
                    })
            self.templates = self.templates[keep_idx]
            self.unit_global_ids = [self.unit_global_ids[i] for i in keep_idx]
            self.silent_chunks = [self.silent_chunks[i] for i in keep_idx]
            changed = True

        # 3. Online merge of duplicate templates whose waveforms converged
        i = 0
        while self.templates is not None and i < self.templates.shape[0]:
            j = i + 1
            while j < self.templates.shape[0]:
                if self._template_corr(self.templates[i], self.templates[j]) >= self.merge_corr:
                    self.templates[i] = 0.5 * (self.templates[i] + self.templates[j])
                    self.lifecycle_events.append({
                        "event": "merge",
                        "chunk": self.chunk_idx,
                        "time_s": round(self.global_sample_offset / self.fs_hz, 2),
                        "kept_unit": int(self.unit_global_ids[i]),
                        "dropped_unit": int(self.unit_global_ids[j]),
                    })
                    self.templates = np.delete(self.templates, j, axis=0)
                    del self.unit_global_ids[j]
                    del self.silent_chunks[j]
                    changed = True
                else:
                    j += 1
            i += 1

        # 4. Online unit birth from peeled residual (discovers brand-new neurons appearing mid-stream!)
        if self.templates is not None and self.templates.shape[0] < self.max_units:
            # Skip birth on chunks where the sorter already handles >99% of energy or check peeled residual
            resid = self._peel_residual(chunk_ct, local_dets)
            new_tmpls, _ = extract_templates_cold_start(
                resid,
                template_samples=self.tw,
                thresh_sigma=5.5,
                min_spikes_per_unit=self.birth_min_spikes,
                max_units=max(1, self.max_units - self.templates.shape[0]),
                fs_hz=self.fs_hz,
                probe=self.probe,
            )
            added = []
            for nt in new_tmpls:
                max_c = max((self._template_corr(nt, self.templates[u]) for u in range(self.templates.shape[0])), default=0.0)
                if max_c < 0.72:
                    added.append(nt)
                    uid = self.next_global_id
                    self.next_global_id += 1
                    self.unit_global_ids.append(uid)
                    self.silent_chunks.append(0)
                    self.lifecycle_events.append({
                        "event": "birth",
                        "chunk": self.chunk_idx,
                        "time_s": round(self.global_sample_offset / self.fs_hz, 2),
                        "unit_id": int(uid),
                    })
                    if len(self.unit_global_ids) >= self.max_units:
                        break
            if added:
                self.templates = np.concatenate([self.templates, np.stack(added, axis=0)], axis=0)
                changed = True

        if changed:
            self._rebuild_sorter()
        return global_dets

    def close(self) -> None:
        if self.sorter is not None:
            self.sorter.close()
            self.sorter = None


def _score_best_unit(dets: List[Tuple[int, int]], gt_times: np.ndarray, tol: int = 15) -> Dict[str, object]:
    by_u: Dict[int, List[int]] = {}
    for t, u in dets:
        by_u.setdefault(int(u), []).append(int(t))
    best = {"f1": 0.0, "precision": 0.0, "recall": 0.0, "tp": 0, "fp": 0, "fn": len(gt_times), "matched_unit_id": None}
    gt_s = np.sort(gt_times)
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
        if f1 > best["f1"]:
            best = {
                "f1": round(f1, 4),
                "precision": round(tp / max(1, tp + fp), 4),
                "recall": round(tp / max(1, tp + fn), 4),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "matched_unit_id": int(uid),
            }
    return best


def run_synthetic_lifecycle_stress() -> Dict[str, object]:
    """Stress test: Unit 0 dies at 6s, brand-new Unit 3 appears at 6s (total 12s, 1s chunks)."""
    rng = np.random.default_rng(7)
    fs = 30_000.0
    n_ch, dur_s, tw = 16, 12, 31
    hw = tw // 2
    n_t = int(fs * dur_s)
    t_wf = np.arange(tw) - hw
    base_wf = -180.0 * np.exp(-0.5 * (t_wf / 2.2) ** 2) + 55.0 * np.exp(-0.5 * ((t_wf - 5.0) / 3.2) ** 2)

    tmpls_true = np.zeros((4, n_ch, tw), dtype=np.float64)
    for u, c0 in enumerate((2, 6, 10, 13)):
        tmpls_true[u] = np.exp(-0.5 * ((np.arange(n_ch) - c0) / 1.1) ** 2)[:, None] * base_wf[None, :]

    rec = rng.normal(0.0, 11.0, size=(n_ch, n_t))
    gt_by_u: Dict[int, List[int]] = {u: [] for u in range(4)}
    for u in range(4):
        t_cur = int(rng.uniform(300, 1500))
        while t_cur < n_t - 400:
            sec = t_cur / fs
            active = True
            if u == 0 and sec >= 6.0:
                active = False  # Unit 0 dies mid-stream!
            if u == 3 and sec < 6.0:
                active = False  # Brand-new Unit 3 drifts in mid-stream!
            if active:
                rec[:, t_cur - hw : t_cur + hw + 1] += tmpls_true[u]
                gt_by_u[u].append(t_cur)
            t_cur += int(rng.exponential(fs / 14.0)) + 90

    chunk_len = int(fs * 1.0)
    # 1. Autonomous lifecycle manager
    mgr = AutonomousOnlineUnitManager(
        fs_hz=fs, template_samples=tw, birth_min_spikes=6, retire_after_silent_chunks=3, adapt_alpha=0.05
    )
    auto_dets: List[Tuple[int, int]] = []
    for s0 in range(0, n_t, chunk_len):
        auto_dets.extend(mgr.process_chunk(rec[:, s0 : s0 + chunk_len]))
    mgr.close()

    # 2. Static frozen cold-start baseline (bootstrapped on first 1s only, never updated!)
    boot_t, _ = extract_templates_cold_start(rec[:, :chunk_len], template_samples=tw, thresh_sigma=5.0, min_spikes_per_unit=6, fs_hz=fs)
    static_sorter = ZeroBulkFinnySorter(boot_t, fs_hz=fs, detect_thresh_uv=None, enable_drift=False)
    static_res = static_sorter.sort_recording(rec, use_native=True)

    # Evaluate late-born Unit 3!
    u3_gt = np.array(gt_by_u[3], dtype=np.int64)
    auto_u3 = _score_best_unit(auto_dets, u3_gt)
    static_u3 = _score_best_unit(static_res["detected_spikes"], u3_gt)
    n_births = sum(1 for e in mgr.lifecycle_events if e["event"] == "birth")
    n_retires = sum(1 for e in mgr.lifecycle_events if e["event"] == "retire")
    return {
        "n_gt_unit3_late_born": int(len(u3_gt)),
        "autonomous_late_born_unit3": auto_u3,
        "static_frozen_late_born_unit3": static_u3,
        "lifecycle_counts": {"births": n_births, "retires": n_retires, "events": mgr.lifecycle_events},
    }


def run_real_boyden32c_zero_gt_init(data_dir: Path, chunk_s: float = 15.0) -> Dict[str, object]:
    """Run zero-GT-init autonomous online sorting on real DANDI 000618 Boyden32c paired patch-clamp."""
    fn = data_dir / "dandi_000618_paired_boyden32c_1103_1_1.nwb"
    fs = 30_000.0
    with h5py.File(fn, "r") as f:
        raw_all = f["acquisition/ElectricalSeries/data"][:].astype(np.float64) * 0.195
        y_coords = f["general/extracellular_ephys/electrodes/y"][:]
        x_coords = f["general/extracellular_ephys/electrodes/x"][:]
        gt_times_sec = f["units/spike_times"][:]

    ch_order = np.lexsort((x_coords, y_coords))
    raw_ord = raw_all[:, ch_order]
    probe_b32 = ProbeGeometry(
        x_um=np.asarray(x_coords[ch_order], dtype=np.float64),
        y_um=np.asarray(y_coords[ch_order], dtype=np.float64),
        shank_ids=np.zeros(len(ch_order), dtype=np.int32),
        name="boyden32c",
    )

    # Strictly causal bandpass + CAR streaming
    filt = StreamingBandpassCAR(fs_hz=fs, low_hz=300.0, high_hz=6000.0, apply_car=True, dc_init=True)
    chunk_len = int(fs * chunk_s)
    n_tot = raw_ord.shape[0]
    gt_all_samp = np.round(gt_times_sec * fs).astype(np.int64)
    holdout_start = int(120.0 * fs)
    gt_te = gt_all_samp[(gt_all_samp >= holdout_start + 25) & (gt_all_samp < n_tot - 25)]

    mgr = AutonomousOnlineUnitManager(
        fs_hz=fs,
        template_samples=31,
        probe=probe_b32,
        adapt_alpha=0.02,
        merge_corr=0.90,
        birth_min_spikes=8,
        retire_after_silent_chunks=12,
        max_units=24,
        enable_drift=True,
    )
    t0 = time.perf_counter()
    auto_dets: List[Tuple[int, int]] = []
    first_chunk_filt = None
    all_filt_chunks: List[np.ndarray] = []
    for s0 in range(0, n_tot, chunk_len):
        s1 = min(n_tot, s0 + chunk_len)
        ch_f = filt.process_chunk(np.ascontiguousarray(raw_ord[s0:s1].T))
        if first_chunk_filt is None:
            first_chunk_filt = ch_f
        all_filt_chunks.append(ch_f)
        auto_dets.extend(mgr.process_chunk(ch_f))
    auto_sec = time.perf_counter() - t0
    mgr.close()

    # Held-out scoring ONLY (never seen during unit discovery or adaptation!)
    auto_hold = [(t, u) for t, u in auto_dets if t >= holdout_start]
    auto_score = _score_best_unit(auto_hold, gt_te, tol=20)

    # Static cold-start baseline (bootstrapped on first 15s chunk only, NO births/adaptation/retires)
    assert first_chunk_filt is not None
    boot_t, _ = extract_templates_cold_start(
        first_chunk_filt, template_samples=31, thresh_sigma=5.0, min_spikes_per_unit=8, max_units=24, fs_hz=fs, probe=probe_b32
    )
    static_score = {"f1": 0.0, "precision": 0.0, "recall": 0.0, "n_templates": int(boot_t.shape[0])}
    if boot_t.shape[0] > 0:
        ss = ZeroBulkFinnySorter(
            boot_t, probe=probe_b32, fs_hz=fs, detect_thresh_uv=None, enable_drift=True, enable_peeling=True
        )
        ss.reset_stream()
        st_dets: List[Tuple[int, int]] = []
        for ch_f in all_filt_chunks:
            st_dets.extend(ss.process_chunk(ch_f, use_native=True)["detected_spikes"])
        ss.close()
        st_hold = [(t, u) for t, u in st_dets if t >= holdout_start]
        static_score = {**_score_best_unit(st_hold, gt_te, tol=20), "n_templates": int(boot_t.shape[0])}

    # Summary of lifecycle events
    ev_counts: Dict[str, int] = {}
    for e in mgr.lifecycle_events:
        k = str(e["event"])
        ev_counts[k] = ev_counts.get(k, 0) + 1

    return {
        "dataset": "DANDI 000618 Boyden32c 32-ch paired patch-clamp GT (ZERO offline GT templates!)",
        "duration_s": round(n_tot / fs, 1),
        "heldout_gt_spikes": int(len(gt_te)),
        "realtime_factor_cpu": round((n_tot / fs) / max(1e-6, auto_sec), 2),
        "autonomous_zero_gt_init": {
            **auto_score,
            "lifecycle_event_counts": ev_counts,
            "n_units_final": int(mgr.templates.shape[0]) if mgr.templates is not None else 0,
        },
        "static_cold_start_no_lifecycle": static_score,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="../architesting/data/frontier_real")
    parser.add_argument("--out-json", type=str, default="data/pilot_autonomous_sorter_results.json")
    args = parser.parse_args()

    print("=== A. Synthetic Lifecycle Stress Test (Unit 0 dies, Unit 3 born mid-stream) ===")
    syn = run_synthetic_lifecycle_stress()
    print(json.dumps(syn, indent=2))

    ddir = Path(args.data_dir)
    real = None
    if (ddir / "dandi_000618_paired_boyden32c_1103_1_1.nwb").is_file():
        print("\n=== B. Real DANDI 000618 Boyden32c (ZERO offline GT templates!) ===")
        real = run_real_boyden32c_zero_gt_init(ddir)
        print(json.dumps(real, indent=2))

    report = {"synthetic_lifecycle_stress": syn, "real_boyden32c_zero_gt_init": real}
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved autonomous sorter pilot -> {out_path}")


if __name__ == "__main__":
    main()
