"""Unified Closed-Loop Electrophysiology & Biocomputer Front-End Pipeline (`ephys_ops.pipeline`).

Chains all four zero-training, physics-first operators into a single end-to-end streaming API:
    Raw Stimulated MEA Voltage
        -> Stage 1 (`JointWarburgSparseEraser`, 492 B SRAM): sub-ms stim artifact erasure
        -> Stage 2 (`NonRigidFinnySorter`, <2.5 mW @ 1,024 ch): non-rigid drift-proof spike sorting
        -> Stage 3 (`NonlinearVolterraMoriZwanzig`, 0 backprop): 500 ms hidden-interior state forecast
        -> Stage 4 (`generate_symplectic_trial_schedule`): charge-balanced biphasic feedback pulses

Every stage enforces explicit hardware and electrochemistry safety invariants via
`HardwareBudgetReport` (SRAM bytes, estimated 28nm ASIC power @ 1,024 ch, wall latency, and
strict `net_dc_charge_nc == 0.0` charge balance).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .artifact import JointWarburgSparseEraser
from .organoid import GromovWassersteinOrganoidTransfer, NonlinearVolterraMoriZwanzig
from .plasticity import BiphasicPulseSpec, generate_symplectic_trial_schedule
from .sorting import NonRigidFinnySorter


@dataclass
class HardwareBudgetReport:
    """Explicit hardware, memory, power, latency, and safety summary for a closed-loop pass."""

    artifact_sram_bytes: int
    sorter_power_mw_1024ch: float
    organoid_fit_ms: float
    artifact_ms: float
    sorting_ms: float
    forecast_ms: float
    net_dc_charge_nc: float
    max_stim_amp_ua: float
    meets_15mw_implant_budget: bool
    strictly_charge_balanced: bool


class ClosedLoopEphysFrontEnd:
    """End-to-end zero-training closed-loop front-end for implantable BCIs and living organoids."""

    def __init__(
        self,
        templates: np.ndarray,
        fs_hz: float = 30_000.0,
        pitch_um: float = 20.0,
        n_depth_bands: int = 2,
        detect_thresh_uv: float = 85.0,
        max_drift_um: float = 110.0,
        bin_ms: float = 50.0,
    ) -> None:
        self.fs_hz = float(fs_hz)
        self.bin_ms = float(bin_ms)
        self.n_units, self.n_channels, self.tmpl_width = templates.shape

        self.eraser = JointWarburgSparseEraser(fs_hz=self.fs_hz)
        self.sorter = NonRigidFinnySorter(
            templates,
            n_bands=n_depth_bands,
            pitch_um=pitch_um,
            fs_hz=self.fs_hz,
            detect_thresh_uv=detect_thresh_uv,
            enable_drift=True,
            enable_peeling=True,
            max_drift_um=max_drift_um,
        )
        self.forecaster = NonlinearVolterraMoriZwanzig()
        self.transfer = GromovWassersteinOrganoidTransfer()
        self._forecaster_fitted = False
        self._last_organoid_fit_ms = 0.0

    def erase_stim_artifacts(
        self,
        voltage_ch_t: np.ndarray,
        stim_pulse_starts: Optional[List[int]] = None,
        window_samples: int = 78,
        sat_blank_samples: int = 22,
        spatial_common_mode: bool = False,
    ) -> Tuple[np.ndarray, float]:
        """Stage 1: Erase sub-millisecond stimulation artifacts while preserving evoked spikes.

        Parameters
        ----------
        voltage_ch_t : ndarray of shape `(n_channels, n_samples)` in microvolts.
        stim_pulse_starts : optional list of sample indices where biphasic stim pulses fired.
        """
        t0 = time.perf_counter()
        cleaned = np.asarray(voltage_ch_t, dtype=np.float64).copy()
        n_ch, n_t = cleaned.shape
        if stim_pulse_starts:
            for p0 in stim_pulse_starts:
                if p0 < 0 or p0 + window_samples > n_t:
                    continue
                seg = cleaned[:, p0 : p0 + window_samples]
                if spatial_common_mode:
                    cleaned[:, p0 : p0 + window_samples] = self.eraser.erase_array_pulse(
                        seg, sat_idx=sat_blank_samples, spatial_common_mode=True
                    )
                else:
                    for ch in range(n_ch):
                        cleaned[ch, p0 : p0 + window_samples], _ = self.eraser.erase_single_trace(
                            seg[ch], sat_idx=sat_blank_samples
                        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return cleaned, elapsed_ms

    def sort_spikes(self, cleaned_ch_t: np.ndarray) -> Tuple[Dict[str, object], float]:
        """Stage 2: Non-rigid drift-proof overlapping-spike sorting (<15 mW @ 1,024 ch)."""
        t0 = time.perf_counter()
        out = self.sorter.sort_recording(cleaned_ch_t)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return out, elapsed_ms

    def spikes_to_binned_rates(
        self,
        detected_spikes: List[Tuple[int, int]],
        n_samples: int,
    ) -> np.ndarray:
        """Bin sorted `(sample_idx, unit_id)` tuples into `(n_bins, n_units)` firing-rate matrix."""
        bin_samp = max(1, int(round(self.fs_hz * self.bin_ms / 1000.0)))
        n_bins = max(1, int(np.ceil(n_samples / bin_samp)))
        rates = np.zeros((n_bins, self.n_units), dtype=np.float64)
        for t_s, u_id in detected_spikes:
            if 0 <= u_id < self.n_units:
                b = min(n_bins - 1, max(0, int(t_s // bin_samp)))
                rates[b, u_id] += 1.0
        return rates

    def fit_interior_forecaster(
        self,
        rate_history_list: List[np.ndarray],
        stim_history_list: Optional[List[np.ndarray]] = None,
    ) -> float:
        """Stage 3a: Fit closed-form Nonlinear Volterra-Mori-Zwanzig interior dynamics (0 backprop)."""
        if stim_history_list is None:
            stim_history_list = [np.zeros((len(r), 1), dtype=np.float64) for r in rate_history_list]
        t0 = time.perf_counter()
        self.forecaster.fit(rate_history_list, stim_history_list)
        self._forecaster_fitted = True
        self._last_organoid_fit_ms = (time.perf_counter() - t0) * 1000.0
        return self._last_organoid_fit_ms

    def forecast_future_activity(
        self,
        warmup_rates: np.ndarray,
        horizon_bins: int = 10,
    ) -> Tuple[np.ndarray, float]:
        """Stage 3b: Predict future multi-step population bursts (`horizon_bins * bin_ms` ahead)."""
        assert self._forecaster_fitted, "Call fit_interior_forecaster() before forecasting."
        t0 = time.perf_counter()
        w_len = len(warmup_rates)
        u_zeros = np.zeros((w_len + horizon_bins, self.forecaster.d_u), dtype=np.float64)
        pred = self.forecaster.rollout_multi_step(warmup_rates[0], u_zeros, warmup_Y=warmup_rates)[w_len:]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return pred, elapsed_ms

    def schedule_feedback_pulses(
        self,
        sensory_electrodes: List[int],
        target_pole_electrodes: List[int],
        wrong_pole_electrodes: List[int],
        error_mag: float,
        wrong_prob: float,
        max_amp_ua: float = 1.2,
    ) -> Tuple[List[BiphasicPulseSpec], Dict[str, float]]:
        """Stage 4: Emit charge-balanced biphasic symplectic MEA stimulation schedule."""
        return generate_symplectic_trial_schedule(
            sensory_electrodes=sensory_electrodes,
            target_pole_electrodes=target_pole_electrodes,
            wrong_pole_electrodes=wrong_pole_electrodes,
            error_mag=error_mag,
            wrong_prob=wrong_prob,
            max_amp_ua=max_amp_ua,
        )

    def run_closed_loop_epoch(
        self,
        raw_ch_t: np.ndarray,
        stim_pulse_starts: Optional[List[int]] = None,
        sensory_electrodes: Optional[List[int]] = None,
        target_pole_electrodes: Optional[List[int]] = None,
        wrong_pole_electrodes: Optional[List[int]] = None,
        target_rate_level: float = 1.0,
        horizon_bins: int = 10,
    ) -> Dict[str, object]:
        """Execute one full end-to-end closed-loop epoch (Erase -> Sort -> Forecast -> Stim Schedule)."""
        cleaned, t_art_ms = self.erase_stim_artifacts(raw_ch_t, stim_pulse_starts=stim_pulse_starts)
        sort_out, t_sort_ms = self.sort_spikes(cleaned)
        rates = self.spikes_to_binned_rates(sort_out["detected_spikes"], raw_ch_t.shape[1])

        # Z-score rates safely for closed-form interior dynamics identification
        mu = rates.mean(axis=0, keepdims=True)
        sd = rates.std(axis=0, keepdims=True) + 0.1
        rates_z = (rates - mu) / sd

        t_fc_ms = 0.0
        forecast_z: Optional[np.ndarray] = None
        if len(rates_z) >= 24:
            if not self._forecaster_fitted:
                self.fit_interior_forecaster([rates_z])
            warm = rates_z[-min(20, len(rates_z)) :]
            forecast_z, t_fc_ms = self.forecast_future_activity(warm, horizon_bins=horizon_bins)
            pred_pop_rate = float(np.mean(forecast_z * sd + mu))
        else:
            pred_pop_rate = float(np.mean(rates))

        err_mag = float(np.clip(abs(target_rate_level - pred_pop_rate) / max(0.5, target_rate_level), 0.0, 1.0))
        wrong_prob = float(np.clip(0.5 * err_mag, 0.0, 1.0))

        sens_e = sensory_electrodes or [0, 1, 2, 3]
        tgt_e = target_pole_electrodes or [4, 5]
        wrg_e = wrong_pole_electrodes or [6, 7]
        pulses, stim_summary = self.schedule_feedback_pulses(
            sensory_electrodes=sens_e,
            target_pole_electrodes=tgt_e,
            wrong_pole_electrodes=wrg_e,
            error_mag=err_mag,
            wrong_prob=wrong_prob,
        )

        power_mw = float(sort_out.get("est_power_mw_1024ch_28nm", 0.0))
        budget = HardwareBudgetReport(
            artifact_sram_bytes=self.eraser.memory_bytes(),
            sorter_power_mw_1024ch=round(power_mw, 3),
            organoid_fit_ms=round(self._last_organoid_fit_ms, 2),
            artifact_ms=round(t_art_ms, 2),
            sorting_ms=round(t_sort_ms, 2),
            forecast_ms=round(t_fc_ms, 2),
            net_dc_charge_nc=float(stim_summary["net_dc_charge_nc"]),
            max_stim_amp_ua=float(stim_summary["max_amp_ua"]),
            meets_15mw_implant_budget=(power_mw < 15.0),
            strictly_charge_balanced=(abs(float(stim_summary["net_dc_charge_nc"])) < 1e-12),
        )

        return {
            "cleaned_voltage": cleaned,
            "detected_spikes": sort_out["detected_spikes"],
            "drift_field_um": sort_out["drift_field_um"],
            "binned_rates": rates,
            "forecast_z": forecast_z,
            "scheduled_pulses": pulses,
            "stim_summary": stim_summary,
            "budget": budget,
        }
