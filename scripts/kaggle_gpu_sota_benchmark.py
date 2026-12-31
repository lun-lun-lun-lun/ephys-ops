"""Kaggle T4/P100 GPU Head-to-Head Benchmark for #4: `ephys-ops` (CPU) vs. `Kilosort 4` & `RT-Sort` (GPU).

Paste or upload to a Kaggle notebook with **Accelerator: GPU T4 x2** (or P100) and **Internet: ON**.

Cell 1 (setup — run once in Kaggle):
    !pip install -q "git+https://github.com/lun-lun-lun-lun/ephys-ops.git@v0.2.1" h5py kilosort psutil
    # Optional RT-Sort (UCSC Braingeneers):
    # !pip install -q "braindance[rt-sort] @ git+https://github.com/braingeneers/braindance.git"
    # Build C11 native kernel for fair CPU speed (Linux GCC):
    # !git clone --depth 1 --branch v0.2.1 https://github.com/lun-lun-lun-lun/ephys-ops.git /tmp/ephys-ops
    # !cmake -S /tmp/ephys-ops/csrc -B /tmp/ephys-ops/csrc/build -DCMAKE_BUILD_TYPE=Release && cmake --build /tmp/ephys-ops/csrc/build
    # %env EPHYS_OPS_NATIVE_LIB=/tmp/ephys-ops/csrc/build/libephys_ops.so

Cell 2: Run this script (`!python kaggle_gpu_sota_benchmark.py`).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import psutil


def _score_single_gt(
    dets: List[Tuple[int, int]], gt_times: np.ndarray, fs_hz: float, tol: int = 20
) -> Dict[str, object]:
    by_u: Dict[int, List[int]] = {}
    for t, u in dets:
        by_u.setdefault(int(u), []).append(int(t))
    gt_s = np.sort(np.asarray(gt_times, dtype=np.int64))
    best = (0.0, 0.0, 0.0, 0, 0, 0, -1, 0.0)
    per_agree: List[Tuple[float, float]] = []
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
        per_agree.append((f1, agree))
        if f1 > best[0]:
            st = np.asarray(u_t, dtype=np.int64)
            isi_pct = (
                100.0 * float(np.sum(np.diff(st) < (0.0015 * fs_hz))) / max(1, len(st) - 1)
                if len(st) >= 2
                else 0.0
            )
            best = (f1, tp / max(1, tp + fp), tp / max(1, tp + fn), tp, fp, fn, uid, isi_pct)
    per_agree.sort(key=lambda x: x[0], reverse=True)
    return {
        "best_match_f1": round(best[0], 4),
        "precision": round(best[1], 4),
        "recall": round(best[2], 4),
        "tp": int(best[3]),
        "fp": int(best[4]),
        "fn": int(best[5]),
        "matched_unit_id": int(best[6]),
        "n_redundant_oversplit_units": sum(1 for _, ag in per_agree[1:] if ag >= 0.20),
        "n_total_active_units": len(by_u),
        "isi_viol_1p5ms_pct": round(best[7], 2),
    }


def _find_or_download_boyden32c(work_dir: Path) -> Path:
    candidates = [
        work_dir / "dandi_000618_paired_boyden32c_1103_1_1.nwb",
        Path("/kaggle/input/dandi-000618/dandi_000618_paired_boyden32c_1103_1_1.nwb"),
    ]
    for p in candidates:
        if p.exists():
            return p
    # Fetch directly from DANDI archive (public asset, zero auth needed)
    import urllib.request

    out = work_dir / "dandi_000618_paired_boyden32c_1103_1_1.nwb"
    meta_url = "https://api.dandiarchive.org/api/dandisets/000618/versions/draft/assets/?page_size=100"
    with urllib.request.urlopen(meta_url, timeout=30) as resp:
        assets = json.loads(resp.read().decode("utf-8"))["results"]
    hit = next(a for a in assets if "boyden32c" in a["path"] and "1103_1_1" in a["path"])
    dl_url = f"https://api.dandiarchive.org/api/assets/{hit['asset_id']}/download/"
    print(f"Downloading {hit['path']} (~743 MB) -> {out} ...")
    urllib.request.urlretrieve(dl_url, str(out))
    return out


def run_ephys_ops_autonomous(
    raw_ord: np.ndarray, x_ord: np.ndarray, y_ord: np.ndarray, holdout: int, gt_te: np.ndarray, fs: float
) -> Dict[str, object]:
    from ephys_ops import (
        AutonomousOnlineUnitManager,
        ProbeGeometry,
        StreamingBandpassCAR,
        has_native_c11,
    )

    probe = ProbeGeometry(x_um=x_ord, y_um=y_ord, shank_ids=np.zeros(len(x_ord), dtype=np.int32), name="boyden32c")
    filt = StreamingBandpassCAR(fs_hz=fs, low_hz=300.0, high_hz=6000.0, apply_car=True, dc_init=True)
    chunk_len = int(fs * 15.0)
    proc = psutil.Process()
    t0 = time.perf_counter()
    dets: List[Tuple[int, int]] = []
    with AutonomousOnlineUnitManager(
        fs_hz=fs,
        probe=probe,
        adapt_alpha=0.02,
        min_anchor_corr=0.65,
        birth_min_spikes=8,
        birth_buffer_chunks=2,
        retire_after_silent_chunks=10,
        enable_split=False,
        max_units=24,
        enable_drift=True,
    ) as mgr:
        for s0 in range(0, raw_ord.shape[0], chunk_len):
            s1 = min(raw_ord.shape[0], s0 + chunk_len)
            ch_f = filt.process_chunk(np.ascontiguousarray(raw_ord[s0:s1].T))
            dets.extend(mgr.process_chunk(ch_f))
    wall = time.perf_counter() - t0
    hold = [(t, u) for t, u in dets if t >= holdout]
    res = _score_single_gt(hold, gt_te, fs_hz=fs, tol=20)
    res.update(
        {
            "mode": "online_causal_zero_gpu",
            "native_c11": bool(has_native_c11()),
            "wall_s": round(wall, 2),
            "realtime_factor": round((raw_ord.shape[0] / fs) / max(1e-6, wall), 2),
            "peak_vram_mb": 0.0,
            "rss_mb": round(proc.memory_info().rss / (1024.0 * 1024.0), 1),
        }
    )
    return res


def run_kilosort4_gpu(
    raw_i16_ord: np.ndarray,
    x_ord: np.ndarray,
    y_ord: np.ndarray,
    holdout: int,
    gt_te: np.ndarray,
    fs: float,
    work_dir: Path,
) -> Dict[str, object]:
    import torch
    from kilosort import DEFAULT_SETTINGS, run_kilosort

    if not torch.cuda.is_available():
        return {"skipped": "No CUDA GPU detected."}
    ks_dir = work_dir / "ks4_boyden32c"
    ks_dir.mkdir(parents=True, exist_ok=True)
    bin_path = ks_dir / "recording.bin"
    raw_i16_ord.tofile(str(bin_path))  # (n_samples, n_channels) int16 interleaved

    probe_dict = {
        "chanMap": np.arange(len(x_ord), dtype=np.int32),
        "xc": x_ord.astype(np.float32),
        "yc": y_ord.astype(np.float32),
        "kcoords": np.zeros(len(x_ord), dtype=np.float32),
        "n_chan": int(len(x_ord)),
    }
    settings = DEFAULT_SETTINGS.copy()
    settings["data_dir"] = str(ks_dir)
    settings["n_chan_bin"] = int(len(x_ord))
    settings["fs"] = float(fs)
    settings["batch_size"] = 60_000
    settings["nblocks"] = 1

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    _, st, clu, *_ = run_kilosort(
        settings=settings,
        filename=bin_path,
        probe=probe_dict,
        data_dtype="int16",
        device=torch.device("cuda"),
        results_dir=ks_dir / "kilosort4",
    )
    wall = time.perf_counter() - t0
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    st_1d = np.asarray(st[:, 0] if np.ndim(st) == 2 else st, dtype=np.int64).ravel()
    clu_1d = np.asarray(clu, dtype=np.int64).ravel()
    hold = [(int(t), int(c)) for t, c in zip(st_1d, clu_1d) if int(t) >= holdout]
    res = _score_single_gt(hold, gt_te, fs_hz=fs, tol=20)
    res.update(
        {
            "mode": "offline_batch_gpu_reference",
            "gpu_name": torch.cuda.get_device_name(0),
            "wall_s": round(wall, 2),
            "realtime_factor": round((raw_i16_ord.shape[0] / fs) / max(1e-6, wall), 2),
            "peak_vram_mb": round(float(peak_vram_mb), 1),
        }
    )
    return res


def main() -> None:
    work_dir = Path(os.environ.get("BENCH_WORK_DIR", "/kaggle/working"))
    work_dir.mkdir(parents=True, exist_ok=True)
    nwb_path = _find_or_download_boyden32c(work_dir)
    fs = 30_000.0
    with h5py.File(nwb_path, "r") as f:
        raw_i16 = f["acquisition/ElectricalSeries/data"][:]
        x_coords = f["general/extracellular_ephys/electrodes/x"][:]
        y_coords = f["general/extracellular_ephys/electrodes/y"][:]
        gt_sec = f["units/spike_times"][:]

    ch_ord = np.lexsort((x_coords, y_coords))
    raw_i16_ord = np.ascontiguousarray(raw_i16[:, ch_ord])
    raw_uv_ord = raw_i16_ord.astype(np.float64) * 0.195
    x_ord, y_ord = x_coords[ch_ord], y_coords[ch_ord]
    holdout = int(120.0 * fs)
    gt_all = np.round(gt_sec * fs).astype(np.int64)
    gt_te = gt_all[(gt_all >= holdout + 25) & (gt_all < raw_uv_ord.shape[0] - 25)]

    report: Dict[str, object] = {
        "dataset": "dandi_000618_paired_boyden32c_1103_1_1.nwb",
        "duration_min": round(raw_uv_ord.shape[0] / fs / 60.0, 2),
        "n_held_out_gt_spikes": int(len(gt_te)),
    }
    print("Running ephys-ops AutonomousOnlineUnitManager (CPU-only, zero GPU)...")
    report["ephys_ops_autonomous_cpu"] = run_ephys_ops_autonomous(raw_uv_ord, x_ord, y_ord, holdout, gt_te, fs)
    print(json.dumps(report["ephys_ops_autonomous_cpu"], indent=2))

    try:
        print("\nRunning Kilosort 4 (NVIDIA GPU offline batch gold standard)...")
        report["kilosort4_gpu_offline"] = run_kilosort4_gpu(raw_i16_ord, x_ord, y_ord, holdout, gt_te, fs, work_dir)
    except Exception as exc:
        report["kilosort4_gpu_offline"] = {"error": str(exc)}
    print(json.dumps(report["kilosort4_gpu_offline"], indent=2))

    try:
        import braindance  # noqa: F401

        report["rt_sort_gpu_note"] = (
            "braindance is installed! Call `braindance.install_check` and pass the NWB/bin recording "
            "through its RT-Sort runner (see https://github.com/braingeneers/braindance)."
        )
    except ImportError:
        report["rt_sort_gpu_note"] = (
            "RT-Sort optional package not installed; install via "
            "`pip install git+https://github.com/braingeneers/braindance#egg=braindance[rt-sort]`."
        )

    out_path = work_dir / "kaggle_gpu_sota_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
