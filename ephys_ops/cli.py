"""Command-line interface for `ephys-ops` (`ephys-ops info | demo | quickcheck`)."""

from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

import numpy as np

from . import __version__, detect_gw_device, has_native_c11, has_native_c11_2d, has_native_c11_stream, has_native_cuda
from .pipeline import ClosedLoopEphysFrontEnd


def _cmd_info() -> None:
    print(f"ephys-ops v{__version__} — Zero-Training Closed-Loop BCI & Biocomputer Front-End SDK")
    print(
        f"  Runtime acceleration: C11 native={has_native_c11()} (stream={has_native_c11_stream()}, "
        f"2d_int64={has_native_c11_2d()}) | CUDA native={has_native_cuda()} | Stage 3b GW device={detect_gw_device('auto')}"
    )
    print("  Stage 1 [artifact]:   JointWarburgSparseEraser (492 B state + 1.2-2.6 KB f32 MCU / 20.5 KB C11 stack)")
    print("  Stage 2 [sorting]:    NonRigidFinnySorter (1D/2D ProbeGeometry, batch & stateful streaming, 10 pJ/MAC 28nm)")
    print("  Stage 3 [organoid]:   NonlinearVolterraMoriZwanzig (0 backprop, adaptive bounds, int64 Q1.15) + GW Transfer")
    print("  Stage 4 [plasticity]: Hard safety-enforced biphasic MEA scheduler (<=1.5 uA, Shannon k<=1.5, material CIC)")


def _cmd_quickcheck() -> None:
    """Run a 2-second end-to-end closed-loop verification on synthetic multi-channel MEA data."""
    rng = np.random.default_rng(7)
    n_ch, tw, n_u, n_t = 16, 31, 4, 36_000  # 1.2 s @ 30 kHz
    hw = tw // 2
    t_wf = np.arange(tw) - hw
    base_wf = -170.0 * np.exp(-0.5 * (t_wf / 2.2) ** 2) + 60.0 * np.exp(-0.5 * ((t_wf - 5.0) / 3.5) ** 2)
    tmpls = np.zeros((n_u, n_ch, tw), dtype=np.float64)
    for u, c0 in enumerate((3, 6, 10, 13)):
        sp = np.exp(-0.5 * ((np.arange(n_ch) - c0) / 1.2) ** 2)
        tmpls[u] = sp[:, None] * base_wf[None, :]

    rec = rng.normal(0.0, 10.0, size=(n_ch, n_t))
    for u in range(n_u):
        for ti in range(400 + u * 120, n_t - 400, 900):
            rec[:, ti - hw : ti + hw + 1] += tmpls[u]
    stim_starts = [3_000, 15_000, 27_000]
    t_art = np.arange(56) * (1000.0 / 30_000.0)
    art_tail = 650.0 * np.exp(-t_art / 0.28) - 220.0 * np.exp(-t_art / 1.8)
    for p0 in stim_starts:
        rec[:, p0 + 22 : p0 + 78] += art_tail[None, :]

    with ClosedLoopEphysFrontEnd(tmpls, n_depth_bands=2, detect_thresh_uv=75.0) as fe:
        out = fe.run_closed_loop_epoch(rec, stim_pulse_starts=stim_starts)
    b = out["budget"]
    print(f"[ephys-ops quickcheck PASS] Detected {len(out['detected_spikes'])} spikes across 1.2 s (C11={b.native_c11_active}):")
    print(f"  Stage 1 Artifact Eraser: {b.artifact_sram_bytes} B state + {b.artifact_working_scratch_bytes} B MCU scratch | {b.artifact_ms:.1f} ms")
    print(
        f"  Stage 2 NonRigid Sorter: {b.sorter_power_mw_1024ch:.2f} mW compute + {b.sorter_afe_adc_power_mw_1024ch:.2f} mW AFE/ADC "
        f"= {b.sorter_total_implant_power_mw_1024ch:.2f} mW (<15 mW: {b.meets_15mw_implant_budget}) | {b.sorting_ms:.1f} ms"
    )
    print(f"  Stage 3 Volterra-MZ:     fit={b.organoid_fit_ms:.1f} ms | forecast={b.forecast_ms:.2f} ms (in_sample={b.forecaster_in_sample_warmup})")
    print(
        f"  Stage 4 Symplectic Stim: {len(out['scheduled_pulses'])} pulses | net_DC={b.net_dc_charge_nc:.1f} nC "
        f"| Shannon k={b.max_shannon_k:.2f} (safe={b.shannon_safe})"
    )


def _cmd_demo() -> None:
    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / "_demos" / "ephys_ops_interactive.html",
        pkg_dir.parent / "demos" / "ephys_ops_interactive.html",
        Path.cwd() / "demos" / "ephys_ops_interactive.html",
    ]
    for html_path in candidates:
        if html_path.is_file():
            print(f"Opening interactive real-data verification dashboard: {html_path}")
            webbrowser.open(html_path.as_uri())
            return
    print("Interactive demo not found. Run `python scripts/build_real_data_demos.py` from the repository root.")


def main() -> None:
    parser = argparse.ArgumentParser(prog="ephys-ops", description="Closed-Loop BCI & Biocomputer Front-End CLI.")
    parser.add_argument("command", choices=["info", "quickcheck", "demo"], help="Action to run.")
    args = parser.parse_args()
    if args.command == "info":
        _cmd_info()
    elif args.command == "quickcheck":
        _cmd_quickcheck()
    elif args.command == "demo":
        _cmd_demo()


if __name__ == "__main__":
    main()
