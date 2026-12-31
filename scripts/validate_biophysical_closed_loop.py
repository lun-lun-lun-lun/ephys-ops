"""Stage D: Independent Multi-Physics Biophysical Pre-Wetware Closed-Loop Validation (Stages 1->2->3->4).

IMPORTANT SCIENTIFIC SCOPE DISCLOSURE:
  This script does NOT claim physical living wetware validation. It is an **independent
  biophysical pre-wetware testbed** sharing ZERO forward-model equations with `ephys-ops`:
    - 3D spherical cortical organoid (`N = 120` Izhikevich E/I spiking neurons, 80% RS / 20% FS)
    - Distance-dependent axonal conduction delays (1.0 - 3.5 ms, per-synapse ring lookup) & AMPA/GABA synaptic conductances
    - Biologically grounded Bi & Poo (1998) pair-based STDP (`tau_+ = 18 ms`, `tau_- = 22 ms`)
      with homeostatic bounds
    - 3D extracellular volume conduction (`1 / sqrt(r^2 + r0^2)`) onto an 8-electrode MEA
    - Non-inverse-crime fractional Constant-Phase-Element (CPE) / Randles-Warburg stimulation
      artifact (`t^{-0.62}` damped oscillation — distinct from Stage 1's pure exponential basis!)

Runs the full `ephys-ops` closed-loop stack (Stage 1 C11 erasure -> Stage 2 C11 sorting ->
Stage 3a Volterra-MZ online forecasting -> Stage 4 safety-enforced symplectic pulses) across
5 independent random seeds comparing:
  1. `symplectic_closed_loop`: CCW target-LTP + CW wrong-LTD pulses (<= 1.5 uA, k <= 1.5, 0.0 nC DC)
  2. `sham_random_energy_matched`: exact same pulse count & charge budget at randomized timings
  3. `no_stim_control`: sensory input only (zero feedback pulses)
  4. `adversarial_anti_stdp_failure_mode`: inverted anti-Hebbian STDP polarity (explicit failure map)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ephys_ops import (
    HARD_MAX_AMP_UA,
    HARD_MAX_CHARGE_PER_PHASE_NC,
    HARD_MAX_SHANNON_K,
    JointWarburgSparseEraser,
    NonlinearVolterraMoriZwanzig,
    ZeroBulkFinnySorter,
    generate_symplectic_trial_schedule,
    has_native_c11,
)
from ephys_ops.plasticity import BiphasicPulseSpec


class BiophysicalCorticalSpheroid:
    """Independent 3D Izhikevich + STDP + Volume-Conduction + CPE-Artifact Organoid Simulator."""

    def __init__(
        self,
        seed: int = 0,
        n_neurons: int = 120,
        anti_hebbian: bool = False,
        extra_noise_scale: float = 1.0,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.N = int(n_neurons)
        self.n_e = int(round(0.80 * self.N))
        self.n_i = self.N - self.n_e
        self.anti_hebbian = bool(anti_hebbian)
        self.extra_noise_scale = float(extra_noise_scale)

        # 3D positions inside 300 um diameter spheroid (radius 150 um)
        u_r = self.rng.uniform(0.0, 1.0, size=self.N) ** (1.0 / 3.0)
        vec = self.rng.normal(0.0, 1.0, size=(self.N, 3))
        vec /= np.maximum(1e-6, np.linalg.norm(vec, axis=1, keepdims=True))
        self.pos_um = vec * (150.0 * u_r[:, None])

        # 8 MEA electrodes: [0,1] sensory, [2,3] target pole, [4,5] wrong pole, [6,7] monitor
        # Place sensory at z=-60, target at +X, wrong at -X so target and wrong poles are cleanly symmetric!
        self.elec_pos_um = np.array([
            [  0.0,  -95.0, -40.0],   # 0: sensory A
            [  0.0,  +95.0, -40.0],   # 1: sensory B
            [+105.0, -35.0, -20.0],   # 2: target pole A
            [+105.0, +35.0, -20.0],   # 3: target pole B
            [-105.0, -35.0, -20.0],   # 4: wrong pole A
            [-105.0, +35.0, -20.0],   # 5: wrong pole B
            [  0.0,  -35.0, +70.0],   # 6: interior monitor A
            [  0.0,  +35.0, +70.0],   # 7: interior monitor B
        ], dtype=np.float64)

        # Extracellular electric field coupling from each electrode to each neuron: 1 / (1 + (r/65)^2)
        d_en = np.linalg.norm(self.elec_pos_um[:, None, :] - self.pos_um[None, :, :], axis=-1)  # (8, N)
        self.stim_coupling = 1.0 / (1.0 + (d_en / 65.0) ** 2)  # (8, N) in (0, 1]
        self.rec_leadfield = 1.0 / np.sqrt(d_en ** 2 + 35.0 ** 2)  # (8, N)

        # Identify symmetric local excitatory pools near sensory, target, and wrong electrodes
        self.sensory_neurons = np.argsort(np.max(self.stim_coupling[[0, 1], : self.n_e], axis=0))[-16:]
        self.target_neurons = np.argsort(np.max(self.stim_coupling[[2, 3], : self.n_e], axis=0))[-16:]
        self.wrong_neurons = np.argsort(np.max(self.stim_coupling[[4, 5], : self.n_e], axis=0))[-16:]

        # Izhikevich parameters (80% RS excitatory, 20% FS inhibitory)
        self.a = np.concatenate([np.full(self.n_e, 0.02), np.full(self.n_i, 0.10)])
        self.b = np.full(self.N, 0.20)
        self.c = np.concatenate([np.full(self.n_e, -65.0), np.full(self.n_i, -65.0)])
        self.d = np.concatenate([np.full(self.n_e, 8.0), np.full(self.n_i, 2.0)])
        self.v = np.full(self.N, -65.0)
        self.u = self.b * self.v

        # Sparse recurrent synaptic matrix W (N_post, N_pre) — weak balanced baseline so STDP shapes sensory->pole gain!
        d_nn = np.linalg.norm(self.pos_um[:, None, :] - self.pos_um[None, :, :], axis=-1)
        conn_prob = 0.32 * np.exp(-d_nn / 220.0)
        mask = (self.rng.random((self.N, self.N)) < conn_prob) & (~np.eye(self.N, dtype=bool))
        self.W = np.zeros((self.N, self.N), dtype=np.float64)
        self.W[:, : self.n_e] = mask[:, : self.n_e].astype(np.float64) * self.rng.uniform(0.9, 1.8, size=(self.N, self.n_e))
        self.W[:, self.n_e :] = -mask[:, self.n_e :].astype(np.float64) * self.rng.uniform(2.5, 4.5, size=(self.N, self.n_i))
        self.e_mask = mask[: self.n_e, : self.n_e].copy()
        self.w_max = 5.5
        self.delay_steps = np.clip(np.round((1.0 + d_nn / 120.0) / 0.5).astype(np.int32), 2, 10)
        self._e_delay_masks = [
            (int(d), (self.delay_steps[:, : self.n_e] == d).astype(np.float64))
            for d in sorted(set(int(v) for v in self.delay_steps[:, : self.n_e].ravel()))
        ]
        self._W_i_by_delay = [
            (int(d), np.where(self.delay_steps[:, self.n_e :] == d, -self.W[:, self.n_e :], 0.0))
            for d in sorted(set(int(v) for v in self.delay_steps[:, self.n_e :].ravel()))
        ]

        # STDP eligibility traces (tau_+ = 18 ms, tau_- = 22 ms)
        self.x_pre = np.zeros(self.n_e, dtype=np.float64)
        self.y_post = np.zeros(self.n_e, dtype=np.float64)
        self.g_e = np.zeros(self.N, dtype=np.float64)
        self.g_i = np.zeros(self.N, dtype=np.float64)
        self.spike_ring = np.zeros((12, self.N), dtype=np.float64)
        self.ring_idx = 0

    def reset_fast_state(self) -> None:
        self.v[:] = -65.0 + self.rng.normal(0.0, 2.0, size=self.N)
        self.u[:] = self.b * self.v
        self.g_e[:] = 0.0
        self.g_i[:] = 0.0
        self.x_pre[:] = 0.0
        self.y_post[:] = 0.0
        self.spike_ring[:] = 0.0

    def run_trial(
        self,
        pulses: List[BiphasicPulseSpec],
        duration_ms: float = 210.0,
        enable_stdp: bool = True,
    ) -> Dict[str, object]:
        """Simulate 1 trial at dt = 0.5 ms with delivered biphasic pulses and return biological spike counts."""
        dt = 0.5  # ms
        n_steps = int(round(duration_ms / dt))
        # Build per-step extracellular stimulation drive per electrode (uA)
        stim_grid = np.zeros((n_steps, 8), dtype=np.float64)
        for p in pulses:
            s0 = int(round(p.time_ms / dt))
            if 0 <= s0 < n_steps and 0 <= p.electrode_id < 8:
                # 200 us cathodic pulse activates nearby axon initial segments over ~2.0 ms depolarization envelope
                stim_grid[s0 : min(n_steps, s0 + 4), p.electrode_id] += p.amplitude_ua

        dec_e = np.exp(-dt / 5.0)
        dec_i = np.exp(-dt / 10.0)
        dec_pre = np.exp(-dt / 18.0)
        dec_post = np.exp(-dt / 22.0)
        a_plus = -0.14 if self.anti_hebbian else 0.14
        a_minus = 0.15 if self.anti_hebbian else -0.15

        # Track spikes during the free sensory probe window [0..75 ms] BEFORE feedback pulses arrive!
        free_end_step = int(round(75.0 / dt))
        tgt_free_spikes = 0
        wrg_free_spikes = 0
        evoked_near_pulse = 0
        all_spikes_ms: List[Tuple[float, int]] = []
        elec_rates_50ms = np.zeros((max(1, int(np.ceil(duration_ms / 50.0))), 8), dtype=np.float64)

        for step in range(n_steps):
            # Deliver per-synapse distance-dependent delayed synaptic currents (1.0 - 3.5 ms axonal delays)
            self.g_e *= dec_e
            self.g_i *= dec_i
            for d_st, m_e in self._e_delay_masks:
                sp_e = self.spike_ring[(self.ring_idx - d_st) % 12, : self.n_e]
                if np.any(sp_e):
                    self.g_e += (self.W[:, : self.n_e] * m_e) @ sp_e
            for d_st, w_i_d in self._W_i_by_delay:
                sp_i = self.spike_ring[(self.ring_idx - d_st) % 12, self.n_e :]
                if np.any(sp_i):
                    self.g_i += w_i_d @ sp_i

            # Calibrated extracellular microstimulation drive: 1.0 uA at r <= 65 um evokes ~1 spike reliably
            i_ext = 78.0 * (stim_grid[step] @ self.stim_coupling)
            i_bg = self.rng.normal(0.5, 4.2 * self.extra_noise_scale, size=self.N)
            i_tot = i_bg + i_ext + self.g_e - self.g_i

            # Two 0.25 ms Euler substeps for Izhikevich voltage stability
            for _ in range(2):
                dv = 0.04 * self.v * self.v + 5.0 * self.v + 140.0 - self.u + i_tot
                self.v += 0.25 * dv
                self.u += 0.25 * self.a * (self.b * self.v - self.u)
                self.v = np.minimum(self.v, 35.0)

            fired = self.v >= 30.0
            sp_vec = fired.astype(np.float64)
            self.v[fired] = self.c[fired]
            self.u[fired] += self.d[fired]

            self.spike_ring[self.ring_idx] = sp_vec
            self.ring_idx = (self.ring_idx + 1) % 12

            if np.any(fired):
                t_ms = step * dt
                bin_i = min(elec_rates_50ms.shape[0] - 1, int(t_ms // 50.0))
                elec_rates_50ms[bin_i] += self.rec_leadfield @ sp_vec
                if step < free_end_step:
                    tgt_free_spikes += int(np.sum(fired[self.target_neurons]))
                    wrg_free_spikes += int(np.sum(fired[self.wrong_neurons]))
                for nid in np.flatnonzero(fired):
                    all_spikes_ms.append((t_ms, int(nid)))

            # Bi & Poo (1998) Pair-Based STDP on E->E synapses
            if enable_stdp:
                self.x_pre *= dec_pre
                self.y_post *= dec_post
                fe = sp_vec[: self.n_e]
                if np.any(fe > 0.5):
                    # Post-synaptic spike -> LTP proportional to pre-synaptic trace x_pre
                    dw_ltp = a_plus * np.outer(fe, self.x_pre)
                    # Pre-synaptic spike -> LTD proportional to post-synaptic trace y_post
                    dw_ltd = a_minus * np.outer(self.y_post, fe)
                    self.W[: self.n_e, : self.n_e] = np.clip(
                        self.W[: self.n_e, : self.n_e] + (dw_ltp + dw_ltd) * self.e_mask,
                        0.0,
                        self.w_max,
                    )
                    self.x_pre += fe
                    self.y_post += fe

        tot_free = max(1, tgt_free_spikes + wrg_free_spikes)
        target_pref = float(tgt_free_spikes / tot_free)
        return {
            "target_free_spikes": int(tgt_free_spikes),
            "wrong_free_spikes": int(wrg_free_spikes),
            "target_preference": target_pref,
            "elec_rates_50ms": elec_rates_50ms,
            "n_total_spikes": len(all_spikes_ms),
            "all_spikes_ms": all_spikes_ms,
        }


def verify_stage1_stage2_on_cpe_artifact(seed: int = 0) -> Dict[str, float]:
    """Verify Stage 1 C11 erasure & Stage 2 C11 sorting on non-inverse-crime fractional CPE artifact!"""
    rng = np.random.default_rng(seed + 100)
    fs = 30_000.0
    n_ch, n_t = 8, 30_000  # 1.0 s @ 30 kHz
    tw, hw = 31, 15
    t_wf = np.arange(tw) - hw
    base_wf = -165.0 * np.exp(-0.5 * (t_wf / 2.2) ** 2) + 55.0 * np.exp(-0.5 * ((t_wf - 5.0) / 3.2) ** 2)
    tmpls = np.zeros((4, n_ch, tw), dtype=np.float64)
    for u, c0 in enumerate((1, 3, 5, 7)):
        tmpls[u] = np.exp(-0.5 * ((np.arange(n_ch) - c0) / 1.1) ** 2)[:, None] * base_wf[None, :]

    rec = rng.normal(0.0, 11.0, size=(n_ch, n_t))
    gt = []
    for u in range(4):
        for ti in range(400 + u * 120, n_t - 400, 650):
            rec[:, ti - hw : ti + hw + 1] += tmpls[u]
            gt.append((ti, u))

    # Inject NON-INVERSE-CRIME fractional Constant-Phase-Element (CPE) / Randles-Warburg artifacts!
    # V_cpe(t) = A * (t_ms + 0.18)^{-0.62} * cos(0.55 * t_ms) — NOT a sum of pure exponentials!
    stim_starts = [3000, 9000, 15000, 21000, 27000]
    t_ms = np.arange(56) * (1000.0 / fs)
    cpe_tail = 950.0 * ((t_ms + 0.18) ** (-0.62)) * np.cos(0.42 * t_ms)
    for p0 in stim_starts:
        rec[:, p0 + 22 : p0 + 78] += cpe_tail[None, :]

    eraser = JointWarburgSparseEraser(fs_hz=fs)
    cleaned = rec.copy()
    for p0 in stim_starts:
        cleaned[:, p0 : p0 + 78] = eraser.erase_array_pulse(cleaned[:, p0 : p0 + 78], sat_idx=22, spatial_common_mode=False)

    # Compare spike sorting F1 before vs after Stage 1 erasure on fractional CPE artifact
    sorter = ZeroBulkFinnySorter(tmpls, detect_thresh_uv=70.0, enable_drift=False, lut_mode="asic_on_the_fly")
    res_raw = sorter.sort_recording(rec, use_native=True)
    res_cln = sorter.sort_recording(cleaned, use_native=True)

    def _f1(dets):
        tp = 0
        used = set()
        for tg, ug in gt:
            for k, (td, ud) in enumerate(dets):
                if k not in used and ud == ug and abs(td - tg) <= 12:
                    used.add(k); tp += 1; break
        fp = len(dets) - tp; fn = len(gt) - tp
        return round((2.0 * tp) / max(1, 2 * tp + fp + fn), 4)

    return {
        "cpe_artifact_raw_sorter_f1": _f1(res_raw["detected_spikes"]),
        "cpe_artifact_after_stage1_stage2_asic_f1": _f1(res_cln["detected_spikes"]),
        "residual_cpe_tail_rms_uv": round(float(np.sqrt(np.mean(cleaned[:, 3022:3078] ** 2))), 2),
    }


def run_arm(mode: str, seed: int, n_trials: int = 30) -> Dict[str, object]:
    """Run one multi-trial closed-loop learning arm on an independent biophysical spheroid."""
    sph = BiophysicalCorticalSpheroid(
        seed=seed,
        anti_hebbian=(mode == "adversarial_anti_stdp"),
        extra_noise_scale=1.0,
    )
    rng_arm = np.random.default_rng(seed + 999)
    mz = NonlinearVolterraMoriZwanzig()
    rate_hist: List[np.ndarray] = []

    prefs: List[float] = []
    max_amp_seen = 0.0
    max_q_seen = 0.0
    max_k_seen = -99.0
    max_dc_seen = 0.0
    total_pulses = 0

    for tr in range(n_trials):
        sph.reset_fast_state()
        # Predict expected wrong-pole error using Stage 3a online Volterra-MZ once >= 6 trials recorded
        if tr == 0:
            err_mag, wrong_prob = 0.80, 0.65
        else:
            last_pref = prefs[-1]
            if len(rate_hist) >= 6 and tr % 5 == 0:
                mz.fit(rate_hist, [np.zeros((len(r), 1)) for r in rate_hist])
            if mz.W_out is not None and len(rate_hist) >= 6:
                warm_r = rate_hist[-1]
                fc = mz.rollout_multi_step(warm_r[0], np.zeros((len(warm_r) + 2, 1)), warmup_Y=warm_r)[len(warm_r) :]
                pred_tgt = float(np.mean(np.maximum(0.0, fc[:, [2, 3]])))
                pred_wrg = float(np.mean(np.maximum(0.0, fc[:, [4, 5]])))
                pred_pref = pred_tgt / max(1e-6, pred_tgt + pred_wrg)
                blended_pref = 0.7 * last_pref + 0.3 * pred_pref
            else:
                blended_pref = last_pref
            err_mag = float(np.clip(1.0 - blended_pref, 0.0, 1.0))
            wrong_prob = float(np.clip(1.0 - blended_pref, 0.0, 1.0))

        # Stage 4: Safety-enforced pulse schedule generation
        pulses_sym, sm = generate_symplectic_trial_schedule(
            sensory_electrodes=[0, 1],
            target_pole_electrodes=[2, 3],
            wrong_pole_electrodes=[4, 5],
            error_mag=err_mag,
            wrong_prob=wrong_prob,
            max_amp_ua=1.2,
        )

        if mode == "no_stim_control":
            pulses = [p for p in pulses_sym if p.phase_role == "sensory"]
        elif mode == "sham_random_energy_matched":
            # Exact same pulse count, electrode counts, and amplitudes — randomized non-symplectic timings!
            pulses = []
            for p in pulses_sym:
                if p.phase_role == "sensory":
                    pulses.append(p)
                else:
                    pulses.append(
                        BiphasicPulseSpec(
                            time_ms=float(rng_arm.uniform(80.0, float(sm["trial_duration_ms"]) - 15.0)),
                            electrode_id=p.electrode_id,
                            amplitude_ua=p.amplitude_ua,
                            phase_width_us=p.phase_width_us,
                            interphase_gap_us=p.interphase_gap_us,
                            phase_role="sham",
                        )
                    )
            pulses.sort(key=lambda x: x.time_ms)
        else:
            pulses = pulses_sym

        # Hard runtime audit of EVERY emitted pulse against electrochemistry safety bounds
        for p in pulses:
            max_amp_seen = max(max_amp_seen, p.amplitude_ua, p.anodic_amplitude_ua or 0.0)
            max_q_seen = max(max_q_seen, p.charge_per_phase_nc)
            max_k_seen = max(max_k_seen, p.shannon_k())
            max_dc_seen = max(max_dc_seen, abs(p.net_dc_charge_nc))
        total_pulses += len(pulses)

        tr_out = sph.run_trial(pulses, duration_ms=float(sm["trial_duration_ms"]), enable_stdp=True)
        prefs.append(float(tr_out["target_preference"]))
        rate_hist.append(tr_out["elec_rates_50ms"])

    early_pref = float(np.mean(prefs[:5]))
    late_pref = float(np.mean(prefs[-5:]))
    return {
        "early5_target_pref": round(early_pref, 4),
        "late5_target_pref": round(late_pref, 4),
        "delta_target_pref": round(late_pref - early_pref, 4),
        "total_pulses_delivered": int(total_pulses),
        "safety_audit": {
            "max_amp_ua": round(max_amp_seen, 4),
            "max_charge_per_phase_nc": round(max_q_seen, 4),
            "max_shannon_k": round(max_k_seen, 4),
            "max_abs_net_dc_nc": round(max_dc_seen, 12),
            "all_bounds_strictly_satisfied": bool(
                max_amp_seen <= HARD_MAX_AMP_UA
                and max_q_seen <= HARD_MAX_CHARGE_PER_PHASE_NC
                and max_k_seen <= HARD_MAX_SHANNON_K
                and max_dc_seen < 1e-9
            ),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage D independent biophysical pre-wetware closed-loop verification.")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"=== ephys-ops Stage D Independent Biophysical Pre-Wetware Closed-Loop (C11={has_native_c11()}, seeds={args.seeds}) ===", flush=True)
    cpe_check = verify_stage1_stage2_on_cpe_artifact(seed=0)

    modes = ("symplectic_closed_loop", "sham_random_energy_matched", "no_stim_control", "adversarial_anti_stdp")
    by_mode: Dict[str, object] = {}
    for m in modes:
        runs = [run_arm(m, seed=s, n_trials=args.trials) for s in range(args.seeds)]
        deltas = [r["delta_target_pref"] for r in runs]
        lates = [r["late5_target_pref"] for r in runs]
        all_safe = all(r["safety_audit"]["all_bounds_strictly_satisfied"] for r in runs)
        by_mode[m] = {
            "mean_early5_pref": round(float(np.mean([r["early5_target_pref"] for r in runs])), 4),
            "mean_late5_pref": round(float(np.mean(lates)), 4),
            "mean_delta_pref": round(float(np.mean(deltas)), 4),
            "std_delta_pref": round(float(np.std(deltas)), 4),
            "all_pulses_safety_verified": all_safe,
            "max_shannon_k_across_seeds": round(max(r["safety_audit"]["max_shannon_k"] for r in runs), 4),
            "max_abs_net_dc_nc": max(r["safety_audit"]["max_abs_net_dc_nc"] for r in runs),
        }

    report = {
        "scope_disclosure": "Independent multi-physics biophysical simulation (Izhikevich E/I + Bi-Poo STDP + 3D volume conduction + fractional CPE artifact) — pre-wetware verification, NOT physical living wetware.",
        "native_c11_active": has_native_c11(),
        "wall_sec": round(time.perf_counter() - t0, 2),
        "non_inverse_crime_cpe_stage1_stage2": cpe_check,
        "multi_seed_closed_loop_arms": by_mode,
    }
    print(json.dumps(report, indent=2), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved Stage D report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
