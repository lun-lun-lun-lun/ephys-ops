"""Benchmark `ephys-ops` Hybrid Architecture (C11 Stage 1 & 2, Python Stage 3a & 4, CUDA Stage 3b).

Run on any laptop CPU (tests vectorized NumPy/PyTorch fallback) OR on an NVIDIA/MSVC/GCC PC
after building `csrc/` (benchmarks compiled C11 AVX2/OpenMP + CUDA GPU acceleration!).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ephys_ops import (
    JointWarburgSparseEraser,
    NonRigidFinnySorter,
    NonlinearVolterraMoriZwanzig,
    ProbeGeometry,
    ProbeSimConfig,
    detect_gw_device,
    entropic_gromov_wasserstein,
    entropic_gromov_wasserstein_gpu,
    evaluate_spike_sorting,
    generate_symplectic_trial_schedule,
    has_native_c11,
    has_native_c11_2d,
    has_native_cuda,
)
from ephys_ops.sorting import simulate_drifting_overlapping_probe


def main() -> None:
    c11_on = has_native_c11()
    cuda_on = has_native_cuda()
    gw_dev = detect_gw_device("auto")
    print(f"=== EPHYS-OPS REWRITE BENCHMARK (C11 native={c11_on}, CUDA native={cuda_on}, Stage 3b GW device={gw_dev}) ===")
    rng = np.random.default_rng(0)

    # 1. Stage 1: JointWarburgSparseEraser (C11 OpenMP if compiled, else vectorized NumPy)
    eraser = JointWarburgSparseEraser(fs_hz=30_000.0)
    mem_bd = eraser.memory_breakdown_bytes(window_samples=150, sat_idx=22)
    print(
        f"  [Stage 1 Memory   ] persistent={mem_bd['persistent_state_bytes']} B | "
        f"MCU scratch (L=128)={mem_bd['working_scratch_bytes_f32_mcu']} B"
    )
    for n_ch in (64, 384, 1024):
        seg = rng.normal(0.0, 15.0, size=(n_ch, 150)) + 1200.0 * np.exp(-np.arange(150) / 15.0)[None, :]
        eraser.erase_array_pulse(seg, sat_idx=22, spatial_common_mode=False)
        t0 = time.perf_counter()
        n_rep = 5 if n_ch <= 384 else 3
        for _ in range(n_rep):
            eraser.erase_array_pulse(seg, sat_idx=22, spatial_common_mode=False)
        dt_ms = (time.perf_counter() - t0) * 1000.0 / n_rep
        print(f"  [Stage 1 Artifact ] {n_ch:4d} ch x 1 pulse (5 ms win): {dt_ms:7.2f} ms ({dt_ms * 1000.0 / n_ch:6.1f} us/ch)")

    # 2. Stage 2: NonRigidFinnySorter (C11 if compiled, else Finny-LUT vectorized NumPy)
    cfg = ProbeSimConfig(duration_sec=2.5, n_channels=64, n_units=14, seed=42)
    data = simulate_drifting_overlapping_probe(cfg)
    sorter = NonRigidFinnySorter(data["templates_0"], n_bands=2)
    t0 = time.perf_counter()
    out = sorter.sort_recording(data["recording"])
    dt_ms = (time.perf_counter() - t0) * 1000.0
    ev = evaluate_spike_sorting(out, data, cfg)
    print(
        f"  [Stage 2 Sorting  ] 64 ch x 2.5s rec: {dt_ms:6.1f} ms ({out['realtime_factor']:.1f}x RT)"
        f" | F1={ev['overall_f1']:.4f} | ov_rec={ev['overlap_recall']:.4f} | drift_RMSE={ev['drift_rmse_um']:.2f} um"
        f" | pwr={out['est_power_mw_1024ch_28nm']:.2f}+{out['est_afe_adc_power_mw_1024ch']:.2f}={out['est_total_implant_power_mw_1024ch']:.2f} mW"
    )
    print(
        f"  [Stage 2 Memory   ] Finny-LUT: active ASIC SRAM={out['sram_kb_1024ch']:.1f} KB | "
        f"local-11ch int16 LUT={out['finny_lut_sram_mb_1024ch_local_int16']:.1f} MB | "
        f"host LUT RAM={out['host_lut_ram_mb']:.1f} MB"
    )

    sorter_asic = NonRigidFinnySorter(data["templates_0"], n_bands=2, lut_mode="asic_on_the_fly")
    t0 = time.perf_counter()
    out_a = sorter_asic.sort_recording(data["recording"])
    dt_a_ms = (time.perf_counter() - t0) * 1000.0
    ev_a = evaluate_spike_sorting(out_a, data, cfg)
    print(
        f"  [Stage 2 ASIC 0LUT] 64 ch x 2.5s rec: {dt_a_ms:6.1f} ms ({out_a['realtime_factor']:.1f}x RT)"
        f" | F1={ev_a['overall_f1']:.4f} | drift_RMSE={ev_a['drift_rmse_um']:.2f} um"
        f" | total SRAM={out_a['sram_kb_1024ch']:.1f} KB (0 MB LUT!)"
        f" | pwr={out_a['est_power_mw_1024ch_28nm']:.2f}+{out_a['est_afe_adc_power_mw_1024ch']:.2f}={out_a['est_total_implant_power_mw_1024ch']:.2f} mW"
    )

    # 3a. Stage 3a: Python NonlinearVolterraMoriZwanzig (centered 1-SVD + int64 Q1.15)
    Y = rng.normal(0.0, 1.0, size=(1200, 32))
    U = np.zeros((1200, 1))
    mz = NonlinearVolterraMoriZwanzig()
    t0 = time.perf_counter(); mz.fit([Y], [U]); fit_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter(); mz.rollout_multi_step(Y[0], np.zeros((30, 1)), warmup_Y=Y[:20]); fc_ms = (time.perf_counter() - t0) * 1000.0
    q_info = mz.quantize_weights_q15(per_column=True)
    print(
        f"  [Stage 3a Python  ] 32 ch Organoid MZ: fit={fit_ms:.1f} ms | 500 ms forecast={fc_ms:.2f} ms"
        f" | Q1.15={q_info['n_bytes_w_out'] / 1024.0:.1f} KB"
    )

    # 3b. Stage 3b: CUDA / Batched PyTorch Gromov-Wasserstein vs CPU reference
    for m_a, m_b, n_r in ((32, 36, 16), (128, 128, 8)):
        pa = rng.standard_normal((m_a, 3))
        pb = rng.standard_normal((m_b, 3))
        Da = np.linalg.norm(pa[:, None, :] - pa[None, :, :], axis=-1)
        Db = np.linalg.norm(pb[:, None, :] - pb[None, :, :], axis=-1)
        t0 = time.perf_counter()
        _, l_cpu = entropic_gromov_wasserstein(Da, Db, eps=0.05, n_outer=30, n_restarts=n_r, seed=3)
        ms_cpu = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        _, l_gpu = entropic_gromov_wasserstein_gpu(Da, Db, eps=0.05, n_outer=30, n_restarts=n_r, seed=3, device=gw_dev)
        ms_gpu = (time.perf_counter() - t0) * 1000.0
        print(
            f"  [Stage 3b GW ({gw_dev:4s})] {m_a:3d}->{m_b:3d} ch ({n_r:2d} restarts):"
            f" CPU={ms_cpu:7.1f} ms vs Batched/{gw_dev.upper()}={ms_gpu:6.1f} ms ({ms_cpu / max(1e-3, ms_gpu):.1f}x) | loss={l_cpu:.3f}/{l_gpu:.3f}"
        )

    # 4. Stage 4: Safety-Enforced Symplectic Pulse Scheduler
    t0 = time.perf_counter()
    last_sum = {}
    for _ in range(100):
        _, last_sum = generate_symplectic_trial_schedule([0, 1, 2, 3], [4, 5], [6, 7], 0.6, 0.3)
    print(
        f"  [Stage 4 Python   ] 1 trial schedule: {(time.perf_counter() - t0) * 1e4:.1f} us"
        f" | net_DC={last_sum['net_dc_charge_nc']:.1f} nC | Shannon k={last_sum['max_shannon_k']:.2f}"
    )


if __name__ == "__main__":
    main()
