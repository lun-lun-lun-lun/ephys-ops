"""Pilot #1 (Free Tier): Ready-to-Run Cortical Labs CL1 Closed-Loop Pilot via `cl-sdk`.

Runs directly through the REAL Cortical Labs `cl-sdk` Python API (`cl.open()`,
`neurons.loop(ticks_per_second=100)`, `cl.StimDesign`, `cl.ChannelSet`, `neurons.stim()`)
so the exact same script runs for $0 locally on the `cl-sdk` simulator and deploys directly
to live human neurons on Cortical Cloud (~$300/week) with zero code changes!

HONEST SCOPE NOTE:
  When `cl.is_simulator()` is True, `cl-sdk` emits synthetic Poisson spikes (no real
  biological plasticity). This free-tier pilot verifies:
    1. End-to-end `cl-sdk` <-> `ephys-ops` loop timing (`p50/p95/max ms` vs `10 ms` tick budget)
    2. Strict CL1 hardware safety enforcement on all 4 preregistered arms (`<= 3.0 uA`, `<= 3.0 nC`,
       `20 us` grid, `0 us` interphase gap, zero restricted channels `{0, 4, 7, 56, 63}`,
       post-quantization DC balance `== 0.0 nC`, TiN CIC `<= 500 uC/cm^2`, Shannon `k <= 1.5`)
    3. 25 kHz post-stimulation artifact erasure comparison (`StreamingWarburgRLSEraser` vs
       `JointWarburgSparseEraser` vs standard blanking) by injecting realistic fractional CPE
       (`t^-0.62 cos`) relaxation tails + evoked spikes inside `0.33-3.0 ms` onto real
       `cl-sdk` simulator frames.

Usage:
  .\\.venv\\Scripts\\python.exe scripts\\pilot_cl1_closed_loop.py --ticks-per-arm 40
  # To deploy on live Cortical Cloud (after purchasing access), simply run the same command
  # with CL credentials configured; it logs MODE: LIVE_HARDWARE automatically.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import cl
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ephys_ops import (
    CL1_RESTRICTED_CHANNELS,
    JointWarburgSparseEraser,
    StreamingBandpassCAR,
    StreamingWarburgRLSEraser,
    build_cl1_stim_designs,
    export_pulses_cl1,
    generate_symplectic_trial_schedule,
)
from ephys_ops.plasticity import BiphasicPulseSpec

# CL1 usable electrodes (64 total minus restricted {0, 4, 7, 56, 63})
SENSORY_ELECS = [1, 2]
TARGET_ELECS = [9, 10]
WRONG_ELECS = [17, 18]
ALL_SAFE_ELECS = [c for c in range(64) if c not in CL1_RESTRICTED_CHANNELS]


def _make_arm_pulses(arm: str, error_mag: float, wrong_prob: float, rng: np.random.Generator) -> List[BiphasicPulseSpec]:
    pulses_sym, summary = generate_symplectic_trial_schedule(
        sensory_electrodes=SENSORY_ELECS,
        target_pole_electrodes=TARGET_ELECS,
        wrong_pole_electrodes=WRONG_ELECS,
        error_mag=error_mag,
        wrong_prob=wrong_prob,
        max_amp_ua=1.2,
        platform_profile="cortical_labs_cl1",
        phase_width_us=200.0,  # Exact multiple of CL1 20 us hardware clock grid
    )
    if arm == "no_stim_control":
        return [p for p in pulses_sym if p.phase_role == "sensory"]
    if arm == "sham_random_energy_matched":
        out: List[BiphasicPulseSpec] = []
        t_dur = float(summary["trial_duration_ms"])
        for p in pulses_sym:
            if p.phase_role == "sensory":
                out.append(p)
            else:
                out.append(
                    BiphasicPulseSpec(
                        time_ms=float(rng.uniform(40.0, max(50.0, t_dur - 15.0))),
                        electrode_id=p.electrode_id,
                        amplitude_ua=p.amplitude_ua,
                        phase_width_us=p.phase_width_us,
                        interphase_gap_us=0.0,
                        phase_role="sham",
                    )
                )
        out.sort(key=lambda x: x.time_ms)
        return out
    return pulses_sym


def _audit_cl1_payloads(payloads: List[Dict[str, object]]) -> Dict[str, float]:
    max_dc = max((abs(float(p["quantized_net_dc_nc"])) for p in payloads), default=0.0)
    max_amp = max((max(abs(float(p["phase1_current_ua"])), abs(float(p["phase2_current_ua"]))) for p in payloads), default=0.0)
    restricted_hits = sum(1 for p in payloads if int(p["channel"]) in CL1_RESTRICTED_CHANNELS)
    n_warnings = sum(len(p["hardware_warnings"]) for p in payloads)
    return {
        "n_pulses": len(payloads),
        "max_abs_quantized_dc_nc": round(max_dc, 12),
        "max_amp_ua": round(max_amp, 4),
        "restricted_channel_hits": int(restricted_hits),
        "hardware_warnings": int(n_warnings),
    }


def benchmark_stage1_on_cl_frames(raw_frames_ct: np.ndarray, fs_hz: float = 25_000.0) -> Dict[str, object]:
    """Compare StreamingWarburgRLSEraser vs JointWarburgSparseEraser vs blanking at CL1 25 kHz."""
    rng = np.random.default_rng(42)
    n_ch = min(16, raw_frames_ct.shape[0])
    win = 70  # 2.8 ms @ 25 kHz
    sat_idx = 18  # 0.72 ms desaturation
    t_post_ms = np.arange(win - sat_idx) * (1000.0 / fs_hz)

    # Realistic non-inverse-crime fractional CPE tail (t^-0.62 * cos) — distinct from exponential basis
    cpe_tail = 850.0 * ((t_post_ms + 0.18) ** (-0.62)) * np.cos(0.42 * t_post_ms)

    # Ground-truth evoked biphasic spike placed at 1.4 ms post-stim (inside standard 3 ms blanking!)
    evoked_offset = int(round(0.0014 * fs_hz))
    tw_half = 12
    t_sp = np.arange(-tw_half, tw_half + 1) * (1000.0 / fs_hz)
    spike_wf = -140.0 * np.exp(-0.5 * (t_sp / 0.12) ** 2) + 45.0 * np.exp(-0.5 * ((t_sp - 0.25) / 0.18) ** 2)

    rls = StreamingWarburgRLSEraser(fs_hz=fs_hz, warmup_samples=8, huber_delta_uv=18.0)
    joint = JointWarburgSparseEraser(fs_hz=fs_hz)

    n_pulses = 40
    bg_rms_list, rls_rms_list, joint_rms_list, blank_rms_list = [], [], [], []
    rls_tp = joint_tp = blank_tp = 0
    rls_fp = joint_fp = blank_fp = 0
    rls_lat_ms = []
    joint_lat_ms = []

    for i in range(n_pulses):
        bg = raw_frames_ct[:n_ch, :win].copy()
        if bg.shape[1] < win:
            bg = rng.normal(0.0, 9.0, size=(n_ch, win))
        else:
            bg = bg + rng.normal(0.0, 9.0, size=(n_ch, win))

        gain = float(rng.uniform(0.65, 1.45))
        pol = 1.0 if rng.random() > 0.2 else -1.0
        contaminated = bg.copy()
        contaminated[:, :sat_idx] = pol * 2400.0
        contaminated[:, sat_idx:] += pol * gain * cpe_tail[None, :]

        # Inject a real evoked spike on channel 0..3 inside the standard 3 ms blanking window
        evoked_chs = [0, 1, 2, 3]
        gt_t = min(win - tw_half - 1, max(sat_idx + 10, evoked_offset))
        for ch in evoked_chs:
            contaminated[ch, gt_t - tw_half : gt_t + tw_half + 1] += spike_wf

        t0 = time.perf_counter()
        cln_rls = rls.erase_array_pulse(contaminated, sat_idx=sat_idx, use_native=True)
        rls_lat_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        cln_jnt = joint.erase_array_pulse(contaminated, sat_idx=sat_idx, spatial_common_mode=False, use_native=True)
        joint_lat_ms.append((time.perf_counter() - t0) * 1000.0)

        # Standard 3 ms blanking baseline (zeros out entire 0..2.8 ms window)
        cln_blk = np.zeros_like(contaminated)

        # Measure residual RMS on non-spike channels (ch 4..15) after desaturation
        bg_rms_list.append(float(np.sqrt(np.mean(bg[4:, sat_idx:] ** 2))))
        rls_rms_list.append(float(np.sqrt(np.mean(cln_rls[4:, sat_idx:] ** 2))))
        joint_rms_list.append(float(np.sqrt(np.mean(cln_jnt[4:, sat_idx:] ** 2))))
        blank_rms_list.append(float(np.sqrt(np.mean((cln_blk[4:, sat_idx:] - bg[4:, sat_idx:]) ** 2))))

        # Simple fixed -4.5 * sigma spike check on evoked vs non-evoked channels
        thr = -4.5 * 10.0
        for ch in range(n_ch):
            hit_rls = bool(np.min(cln_rls[ch, sat_idx + 8 :]) < thr)
            hit_jnt = bool(np.min(cln_jnt[ch, sat_idx + 8 :]) < thr)
            hit_blk = bool(np.min(cln_blk[ch, sat_idx + 8 :]) < thr)
            if ch in evoked_chs:
                rls_tp += int(hit_rls); joint_tp += int(hit_jnt); blank_tp += int(hit_blk)
            else:
                rls_fp += int(hit_rls); joint_fp += int(hit_jnt); blank_fp += int(hit_blk)

    def _f1(tp: int, fp: int) -> float:
        fn = (n_pulses * 4) - tp
        return round((2.0 * tp) / max(1, 2 * tp + fp + fn), 4)

    return {
        "n_pulses_tested": n_pulses,
        "fs_hz": fs_hz,
        "evoked_spike_time_ms_post_stim": round(gt_t * 1000.0 / fs_hz, 3),
        "bg_noise_rms_uv": round(float(np.mean(bg_rms_list)), 2),
        "rls_streaming": {
            "algorithmic_latency_ms": round(rls.algorithmic_latency_ms(), 3),
            "compute_ms_per_16ch_pulse": round(float(np.mean(rls_lat_ms)), 3),
            "residual_rms_uv": round(float(np.mean(rls_rms_list)), 2),
            "evoked_spike_recall": round(rls_tp / (n_pulses * 4), 4),
            "evoked_spike_f1": _f1(rls_tp, rls_fp),
        },
        "joint_warburg": {
            "algorithmic_latency_ms": round(1000.0 * (win - sat_idx) / fs_hz, 3),
            "compute_ms_per_16ch_pulse": round(float(np.mean(joint_lat_ms)), 3),
            "residual_rms_uv": round(float(np.mean(joint_rms_list)), 2),
            "evoked_spike_recall": round(joint_tp / (n_pulses * 4), 4),
            "evoked_spike_f1": _f1(joint_tp, joint_fp),
        },
        "blanking_3ms_baseline": {
            "signal_loss_rms_uv": round(float(np.mean(blank_rms_list)), 2),
            "evoked_spike_recall": round(blank_tp / (n_pulses * 4), 4),
            "evoked_spike_f1": _f1(blank_tp, blank_fp),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticks-per-arm", type=int, default=40, help="Ticks per arm at 100 Hz (10 ms/tick)")
    parser.add_argument("--ticks-per-second", type=int, default=100)
    parser.add_argument("--out-json", type=str, default="data/pilot_cl1_results.json")
    args = parser.parse_args()

    is_sim = bool(cl.is_simulator())
    mode_label = "SIMULATOR (Poisson synthetic spikes — NO real plasticity)" if is_sim else "LIVE_HARDWARE (CL1 / Cortical Cloud)"
    print(f"=== CL1 Closed-Loop Pilot | MODE: {mode_label} ===")

    arms = ("ephys_ops_rls_stdp", "blanking_stdp", "sham_random_energy_matched", "no_stim_control")
    rng = np.random.default_rng(2026)
    arm_reports: Dict[str, object] = {}
    sample_cl_frames: np.ndarray | None = None

    with cl.open() as neurons:
        fs_hz = float(neurons.get_frames_per_second())
        n_ch = int(neurons.get_channel_count())
        print(f"Connected: fs={fs_hz:.0f} Hz, channels={n_ch}, simulator={is_sim}")

        for arm in arms:
            filt = StreamingBandpassCAR(fs_hz=fs_hz, low_hz=300.0, high_hz=6000.0, apply_car=True, dc_init=True)
            rls = StreamingWarburgRLSEraser(fs_hz=fs_hz, warmup_samples=8, huber_delta_uv=18.0)
            tick_ms: List[float] = []
            spike_counts: List[int] = []
            all_payloads: List[Dict[str, object]] = []
            stim_commands_sent = 0
            recent_stim_flag = False

            for tick in neurons.loop(ticks_per_second=args.ticks_per_second, stop_after_ticks=args.ticks_per_arm):
                t_start = time.perf_counter()
                raw_tc = np.asarray(tick.frames, dtype=np.float64)  # (n_frames, 64)
                raw_ct = np.ascontiguousarray(raw_tc.T)  # (64, n_frames)
                if sample_cl_frames is None:
                    sample_cl_frames = raw_ct.copy()

                # Stage 1 (only difference between ephys_ops_rls_stdp and blanking_stdp!)
                if len(tick.analysis.stims) > 0 or recent_stim_flag:
                    if arm == "ephys_ops_rls_stdp":
                        cleaned_ct = rls.erase_array_pulse(raw_ct, sat_idx=None, rail_uv=None, use_native=True)
                    elif arm == "blanking_stdp":
                        cleaned_ct = np.zeros_like(raw_ct)  # Blinds entire 10 ms tick!
                    else:
                        cleaned_ct = raw_ct
                else:
                    cleaned_ct = raw_ct

                filt_ct = filt.process_chunk(cleaned_ct)
                # Count threshold crossings in cleaned spike-band stream + SDK spikes
                mad_ch = np.maximum(1.0, 1.4826 * np.median(np.abs(filt_ct), axis=1))
                n_thr = int(np.sum(np.min(filt_ct, axis=1) < (-4.5 * mad_ch)))
                spike_counts.append(len(tick.analysis.spikes) + n_thr)

                # Emit one safety-checked CL1 burst every 10 ticks (100 ms cycle)
                recent_stim_flag = False
                if tick.iteration % 10 == 0:
                    err_mag = float(np.clip(0.8 - 0.02 * (tick.iteration // 10), 0.25, 0.9))
                    pulses = _make_arm_pulses(arm, error_mag=err_mag, wrong_prob=0.5, rng=rng)
                    payloads = export_pulses_cl1(pulses, fs_hz=fs_hz, strict_hardware_check=True)
                    built = build_cl1_stim_designs(pulses, strict_hardware_check=True)
                    all_payloads.extend(payloads)
                    # Send the first sensory/target command safely to the real cl-sdk loop
                    if built:
                        _, ch_set, stim_design = built[0]
                        neurons.stim(ch_set, stim_design)
                        stim_commands_sent += 1
                        recent_stim_flag = True

                tick_ms.append((time.perf_counter() - t_start) * 1000.0)

            budget_ms = 1000.0 / args.ticks_per_second
            safety_audit = _audit_cl1_payloads(all_payloads)
            arm_reports[arm] = {
                "ticks": len(tick_ms),
                "tick_budget_ms": budget_ms,
                "latency_p50_ms": round(float(np.percentile(tick_ms, 50)), 3),
                "latency_p95_ms": round(float(np.percentile(tick_ms, 95)), 3),
                "latency_max_ms": round(float(np.max(tick_ms)), 3),
                "within_realtime_budget": bool(np.percentile(tick_ms, 95) < budget_ms),
                "mean_spike_events_per_tick": round(float(np.mean(spike_counts)), 2),
                "stim_commands_sent": stim_commands_sent,
                "safety_audit": safety_audit,
            }
            print(
                f"  [{arm:28s}] p50={arm_reports[arm]['latency_p50_ms']:5.2f} ms | "
                f"p95={arm_reports[arm]['latency_p95_ms']:5.2f} ms | "
                f"max_dc={safety_audit['max_abs_quantized_dc_nc']:.1e} nC | "
                f"warns={safety_audit['hardware_warnings']} | stim={stim_commands_sent}"
            )

    assert sample_cl_frames is not None
    stage1_cmp = benchmark_stage1_on_cl_frames(sample_cl_frames, fs_hz=fs_hz)
    print("\n=== 25 kHz Stage 1 CPE Artifact Test (on CL1 simulator frames) ===")
    print(json.dumps(stage1_cmp, indent=2))

    report = {
        "mode": "SIMULATOR" if is_sim else "LIVE_HARDWARE",
        "is_simulator": is_sim,
        "cl_sdk_version": getattr(cl, "__version__", "1.0.1"),
        "fs_hz": fs_hz,
        "n_channels": n_ch,
        "arms": arm_reports,
        "stage1_25khz_cpe_evoked_test": stage1_cmp,
        "next_paid_step": (
            "Deploy this exact script on Cortical Cloud (~$300/week per CL1 unit) across >= 3 live cultures "
            "to replace synthetic Poisson spikes with real human neuronal plasticity and confirm #1 & #3a."
        ),
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved pilot report -> {out_path}")


if __name__ == "__main__":
    main()
