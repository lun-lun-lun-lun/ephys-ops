"""Stage 2 synthetic drifting overlapping-probe simulator and spike-sorting evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class ProbeSimConfig:
    fs_hz: float = 30_000.0
    duration_sec: float = 2.5
    n_channels: int = 64
    pitch_um: float = 20.0
    n_units: int = 14
    template_samples: int = 31
    max_drift_um: float = 44.0
    overlap_fraction: float = 0.32
    noise_uv: float = 14.0
    seed: int = 42


def _make_unit_base_temporal(rng: np.random.Generator, n_t: int) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n_t)
    t_neg = float(rng.uniform(0.32, 0.42))
    s_neg = float(rng.uniform(0.055, 0.085))
    t_pos = t_neg + float(rng.uniform(0.18, 0.28))
    s_pos = float(rng.uniform(0.10, 0.16))
    pre_pos = float(rng.uniform(0.0, 0.22))
    t_pre = max(0.08, t_neg - 0.14)
    w = (
        pre_pos * np.exp(-0.5 * ((t - t_pre) / 0.05) ** 2)
        - np.exp(-0.5 * ((t - t_neg) / s_neg) ** 2)
        + float(rng.uniform(0.35, 0.65)) * np.exp(-0.5 * ((t - t_pos) / s_pos) ** 2)
    )
    w -= np.mean(w)
    w /= max(1e-8, float(np.max(np.abs(w))))
    return w


def simulate_drifting_overlapping_probe(cfg: ProbeSimConfig) -> Dict[str, object]:
    """Simulate a dense linear probe with continuous + abrupt step drift and overlapping spikes."""
    rng = np.random.default_rng(cfg.seed)
    n_samples = int(round(cfg.duration_sec * cfg.fs_hz))
    ch_z = np.arange(cfg.n_channels, dtype=np.float64) * cfg.pitch_um
    t_sec = np.arange(n_samples, dtype=np.float64) / cfg.fs_hz

    t_frac = t_sec / max(1e-6, cfg.duration_sec)
    step_up = 0.5 * (1.0 + np.tanh((t_frac - 0.12) / 0.08))
    step_dn = 0.5 * (1.0 + np.tanh((t_frac - 0.55) / 0.015))
    drift_um = cfg.max_drift_um * (0.95 * step_up - 1.75 * step_dn + 0.10 * np.sin(4.0 * np.pi * t_frac))
    drift_um -= drift_um[0]

    unit_z0 = np.linspace(4.5 * cfg.pitch_um, (cfg.n_channels - 5.5) * cfg.pitch_um, cfg.n_units)
    unit_z0 += rng.uniform(-6.0, 6.0, size=cfg.n_units)
    unit_r = rng.uniform(16.0, 28.0, size=cfg.n_units)
    unit_amp = rng.uniform(115.0, 210.0, size=cfg.n_units)
    unit_temp = np.stack([_make_unit_base_temporal(rng, cfg.template_samples) for _ in range(cfg.n_units)], axis=0)

    templates_0 = np.zeros((cfg.n_units, cfg.n_channels, cfg.template_samples), dtype=np.float64)
    for u in range(cfg.n_units):
        dist = np.sqrt((ch_z - unit_z0[u]) ** 2 + unit_r[u] ** 2)
        spatial = (unit_r[u] / dist) ** 1.65
        spatial[np.abs(ch_z - unit_z0[u]) > 5.5 * cfg.pitch_um] = 0.0
        templates_0[u] = (unit_amp[u] * spatial)[:, None] * unit_temp[u][None, :]

    half_w = cfg.template_samples // 2
    refract = int(round(0.0025 * cfg.fs_hz))
    raw_spikes: List[Tuple[int, int, bool]] = []
    last_t = [-refract * 2] * cfg.n_units

    n_base = int(round(cfg.n_units * 15.0 * cfg.duration_sec))
    base_times = np.sort(rng.integers(half_w + 5, n_samples - half_w - 5, size=n_base))
    for st in base_times:
        u = int(rng.integers(0, cfg.n_units))
        if int(st) - last_t[u] < refract:
            continue
        last_t[u] = int(st)
        raw_spikes.append((int(st), u, False))
        if rng.random() < cfg.overlap_fraction:
            neighbors = [v for v in range(cfg.n_units) if v != u and abs(unit_z0[v] - unit_z0[u]) <= 3.2 * cfg.pitch_um]
            if neighbors:
                v = int(rng.choice(neighbors))
                dt_ov = int(rng.integers(-10, 11))
                st2 = int(np.clip(st + dt_ov, half_w + 5, n_samples - half_w - 5))
                if abs(st2 - last_t[v]) >= refract:
                    last_t[v] = st2
                    raw_spikes.append((st2, v, True))

    raw_spikes.sort(key=lambda x: x[0])
    gt_spikes: List[Tuple[int, int, bool]] = []
    for i, (ti, ui, _) in enumerate(raw_spikes):
        is_ov = False
        for j in range(max(0, i - 10), min(len(raw_spikes), i + 11)):
            if i == j:
                continue
            tj, uj, _ = raw_spikes[j]
            if abs(ti - tj) <= 15 and abs(unit_z0[ui] - unit_z0[uj]) <= 4.0 * cfg.pitch_um:
                is_ov = True
                break
        gt_spikes.append((ti, ui, is_ov))

    recording = rng.normal(0.0, cfg.noise_uv, size=(cfg.n_channels, n_samples)).astype(np.float64)
    spatial_bg = rng.normal(0.0, 0.35 * cfg.noise_uv, size=(cfg.n_channels, n_samples))
    recording += 0.5 * (np.roll(spatial_bg, 1, axis=0) + np.roll(spatial_bg, -1, axis=0))

    for st, u, _ in gt_spikes:
        dz = float(drift_um[st])
        z_now = unit_z0[u] + dz
        dist = np.sqrt((ch_z - z_now) ** 2 + unit_r[u] ** 2)
        spatial = (unit_r[u] / dist) ** 1.65
        spatial[np.abs(ch_z - z_now) > 5.5 * cfg.pitch_um] = 0.0
        amp_jitter = float(rng.uniform(0.92, 1.08))
        wf = (unit_amp[u] * amp_jitter * spatial)[:, None] * unit_temp[u][None, :]
        recording[:, st - half_w : st + half_w + 1] += wf

    return {
        "recording": recording,
        "templates_0": templates_0,
        "unit_z0": unit_z0,
        "drift_um": drift_um,
        "gt_spikes": gt_spikes,
        "ch_z": ch_z,
    }


def evaluate_spike_sorting(
    out: Dict[str, object],
    data: Dict[str, object],
    cfg: ProbeSimConfig,
) -> Dict[str, object]:
    """Strict unit-identity + timing (<=0.4 ms) evaluation on All, Overlapping, and High-Drift spikes."""
    gt_spikes: List[Tuple[int, int, bool]] = data["gt_spikes"]
    det_spikes: List[Tuple[int, int]] = out["detected_spikes"]
    true_drift = data["drift_um"]
    est_drift = out["drift_trace_um"]
    tol = int(round(0.0004 * cfg.fs_hz))

    by_u_det: Dict[int, List[int]] = {}
    for t_d, u_d in det_spikes:
        by_u_det.setdefault(u_d, []).append(t_d)

    matched = set()
    tp = fn = tp_ov = fn_ov = tp_hi_drift = fn_hi_drift = 0

    for t_gt, u_gt, is_ov in gt_spikes:
        hi_drift = abs(float(true_drift[t_gt])) >= 15.0
        cands = by_u_det.get(u_gt, [])
        best_idx = None
        best_dist = tol + 1
        for k_idx, t_d in enumerate(cands):
            if (u_gt, k_idx) in matched:
                continue
            d = abs(t_d - t_gt)
            if d <= tol and d < best_dist:
                best_dist = d
                best_idx = k_idx
        if best_idx is not None:
            matched.add((u_gt, best_idx))
            tp += 1
            if is_ov:
                tp_ov += 1
            if hi_drift:
                tp_hi_drift += 1
        else:
            fn += 1
            if is_ov:
                fn_ov += 1
            if hi_drift:
                fn_hi_drift += 1

    fp = len(det_spikes) - tp
    f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
    drift_rmse = float(np.sqrt(np.mean((est_drift - true_drift) ** 2)))

    return {
        "overall_f1": round(f1, 4),
        "precision": round(tp / max(1, tp + fp), 4),
        "recall": round(tp / max(1, tp + fn), 4),
        "overlap_recall": round(tp_ov / max(1, tp_ov + fn_ov), 4),
        "high_drift_recall": round(tp_hi_drift / max(1, tp_hi_drift + fn_hi_drift), 4),
        "drift_rmse_um": round(drift_rmse, 2),
        "realtime_factor_cpu": out.get("realtime_factor", 0.0),
        "finny_refreshes": out.get("finny_refreshes", 0),
        "compute_reduction_vs_dense_x": out.get("compute_reduction_vs_dense_x", 0.0),
        "est_power_mw_1024ch_28nm": out.get("est_power_mw_1024ch_28nm", 0.0),
        "dense_power_mw_1024ch_28nm": out.get("dense_power_mw_1024ch_28nm", 0.0),
        "sram_kb_1024ch": out.get("sram_kb_1024ch", 0.0),
    }


def run_finny_sort_benchmark(cfg: Optional[ProbeSimConfig] = None) -> Dict[str, object]:
    """Run controlled ablation comparing Static Match, Static Peeling, Drift-Only, and Full ZeroBulk-FinnySort."""
    from ..sorting import ZeroBulkFinnySorter

    cfg = cfg or ProbeSimConfig()
    data = simulate_drifting_overlapping_probe(cfg)
    rec, tmpl = data["recording"], data["templates_0"]

    arms = {}
    for name, dr, peel in (
        ("static_template_match", False, False),
        ("static_peeling_no_drift", False, True),
        ("drift_tracking_no_peeling", True, False),
        ("zerobulk_finnysort_full", True, True),
    ):
        sorter = ZeroBulkFinnySorter(tmpl, pitch_um=cfg.pitch_um, fs_hz=cfg.fs_hz, enable_drift=dr, enable_peeling=peel)
        arms[name] = evaluate_spike_sorting(sorter.sort_recording(rec), data, cfg)

    n_ov = sum(1 for _, _, is_ov in data["gt_spikes"] if is_ov)
    return {
        "problem": "<15 mW Real-Time Drift-Proof Overlapping-Spike Sorting",
        "config": cfg.__dict__,
        "n_gt_spikes": len(data["gt_spikes"]),
        "n_overlapping_spikes": n_ov,
        "arms": arms,
    }
