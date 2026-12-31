"""Unified Closed-Loop Electrophysiology & Biocomputer Front-End Pipeline (`ephys_ops.pipeline`).

Chains all four zero-training, physics-first operators in both epoch-batch mode
(`run_closed_loop_epoch`) and true stateful chunk-streaming mode (`reset_stream` /
`process_chunk`) with baseline-preserving Stage 1 stitching, 1D/2D `ProbeGeometry`,
and hard electrochemistry safety verification (Shannon k, McCreery charge, material CIC,
and optional voltage compliance).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ._native import has_native_c11
from .artifact import JointWarburgSparseEraser
from .organoid import NonlinearVolterraMoriZwanzig
from .plasticity import (
    DEFAULT_ELECTRODE_AREA_CM2,
    HARD_MAX_SHANNON_K,
    BiphasicPulseSpec,
    generate_symplectic_trial_schedule,
)
from .probe import ProbeGeometry
from .sorting import NonRigidFinnySorter, StreamingBandpassCAR, match_templates_to_causal_filter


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
    artifact_working_scratch_bytes: int = 0
    sorter_afe_adc_power_mw_1024ch: float = 3.072
    sorter_total_implant_power_mw_1024ch: float = 0.0
    sorter_active_sram_kb_1024ch: float = 0.0
    sorter_finny_lut_sram_mb_1024ch: float = 0.0
    sorter_host_lut_ram_mb: float = 0.0
    max_shannon_k: float = -99.0
    shannon_safe: bool = True
    cic_safe: bool = True
    compliance_safe: bool = True
    forecaster_in_sample_warmup: bool = False
    native_c11_active: bool = False


class ClosedLoopEphysFrontEnd:
    """End-to-end zero-training closed-loop front-end (epoch-batch & stateful chunk-streaming)."""

    def __init__(
        self,
        templates: np.ndarray,
        fs_hz: float = 30_000.0,
        pitch_um: float = 20.0,
        n_depth_bands: int = 2,
        detect_thresh_uv: Optional[float] = None,
        max_drift_um: float = 110.0,
        bin_ms: float = 50.0,
        probe: Optional[ProbeGeometry] = None,
        lut_mode: str = "finny_lut",
        amp_bounds: Tuple[float, float] = (0.58, 1.55),
        preserve_baseline: bool = True,
        electrode_material: Optional[str] = "Pt",
        apply_bandpass_car: bool = True,
        bandpass_low_hz: float = 300.0,
        bandpass_high_hz: float = 6000.0,
        apply_car: bool = True,
        filter_templates_to_match: bool = False,
        source_filtered_templates: bool = False,
    ) -> None:
        self.fs_hz = float(fs_hz)
        self.bin_ms = float(bin_ms)
        self.preserve_baseline = bool(preserve_baseline)
        self.electrode_material = electrode_material
        self.apply_bandpass_car = bool(apply_bandpass_car)
        self._bandpass_low_hz = float(bandpass_low_hz)
        self._bandpass_high_hz = float(bandpass_high_hz)
        self.filter_templates_to_match = bool(filter_templates_to_match)
        if self.apply_bandpass_car and self.filter_templates_to_match:
            templates = match_templates_to_causal_filter(
                templates,
                fs_hz=self.fs_hz,
                low_hz=bandpass_low_hz,
                high_hz=bandpass_high_hz,
                source_filtered=source_filtered_templates,
            )
        self.n_units, self.n_channels, self.tmpl_width = templates.shape

        self.eraser = JointWarburgSparseEraser(fs_hz=self.fs_hz)
        self._bp_car = StreamingBandpassCAR(
            n_channels=self.n_channels,
            fs_hz=self.fs_hz,
            low_hz=bandpass_low_hz,
            high_hz=bandpass_high_hz,
            apply_car=apply_car,
            dc_init=True,
        )
        self.sorter = NonRigidFinnySorter(
            templates,
            n_bands=n_depth_bands,
            pitch_um=pitch_um,
            fs_hz=self.fs_hz,
            detect_thresh_uv=detect_thresh_uv,
            enable_drift=True,
            enable_peeling=True,
            max_drift_um=max_drift_um,
            lut_mode=lut_mode,
            probe=probe,
            amp_bounds=amp_bounds,
        )
        self.forecaster = NonlinearVolterraMoriZwanzig()
        self._forecaster_fitted = False
        self._last_organoid_fit_ms = 0.0
        self._rate_mu: Optional[np.ndarray] = None
        self._rate_sd: Optional[np.ndarray] = None
        self._stream_rate_ring: List[np.ndarray] = []
        self._stream_sample_cursor: int = 0
        self._stream_bin_counts: np.ndarray = np.zeros(self.n_units, dtype=np.float64)
        self._stream_bin_samples: int = 0
        self._stream_art_tail: Optional[np.ndarray] = None
        self._stream_prev_clean_edge: Optional[np.ndarray] = None
        # Each pending pulse: (rel_start_neg, window_samples, sat_blank_samples, rail_uv)
        self._stream_pending_pulses: List[Tuple[int, int, Optional[int], Optional[float]]] = []

    def close(self) -> None:
        """Release underlying sorter native stream handles and thread pools."""
        self.sorter.close()

    def __enter__(self) -> "ClosedLoopEphysFrontEnd":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def reset_stream(self) -> None:
        """Reset stateful streaming bandpass/CAR, Stage 1 seam buffer, sorter & exact rate accumulator."""
        self.sorter.reset_stream()
        self._bp_car.reset()
        self._stream_rate_ring = []
        self._stream_sample_cursor = 0
        self._stream_bin_counts = np.zeros(self.n_units, dtype=np.float64)
        self._stream_bin_samples = 0
        self._stream_art_tail = None
        self._stream_prev_clean_edge = None
        self._stream_pending_pulses = []

    def erase_stim_artifacts(
        self,
        voltage_ch_t: np.ndarray,
        stim_pulse_starts: Optional[List[int]] = None,
        window_samples: int = 78,
        sat_blank_samples: Optional[int] = 22,
        spatial_common_mode: bool = False,
        preserve_baseline: Optional[bool] = None,
        rail_uv: Optional[float] = 3000.0,
    ) -> Tuple[np.ndarray, float]:
        """Stage 1: Erase stimulation artifacts cleanly with optional baseline preservation."""
        t0 = time.perf_counter()
        use_pb = self.preserve_baseline if preserve_baseline is None else bool(preserve_baseline)
        if stim_pulse_starts:
            cleaned = self.eraser.erase_continuous_pulses(
                voltage_ch_t,
                stim_pulse_starts=stim_pulse_starts,
                window_samples=window_samples,
                sat_blank_samples=sat_blank_samples,
                spatial_common_mode=spatial_common_mode,
                preserve_baseline=use_pb,
                rail_uv=rail_uv,
            )
        else:
            cleaned = np.asarray(voltage_ch_t, dtype=np.float64).copy()
        return cleaned, (time.perf_counter() - t0) * 1000.0

    def sort_spikes(self, cleaned_ch_t: np.ndarray) -> Tuple[Dict[str, object], float]:
        t0 = time.perf_counter()
        out = self.sorter.sort_recording(cleaned_ch_t)
        return out, (time.perf_counter() - t0) * 1000.0

    def spikes_to_binned_rates(
        self,
        detected_spikes: List[Tuple[int, int]],
        n_samples: int,
        sample_origin: int = 0,
    ) -> np.ndarray:
        bin_samp = max(1, int(round(self.fs_hz * self.bin_ms / 1000.0)))
        n_bins = max(1, int(np.ceil(n_samples / bin_samp)))
        rates = np.zeros((n_bins, self.n_units), dtype=np.float64)
        for t_s, u_id in detected_spikes:
            if 0 <= u_id < self.n_units:
                rel = int(t_s) - int(sample_origin)
                if 0 <= rel < n_samples:
                    b = min(n_bins - 1, max(0, rel // bin_samp))
                    rates[b, u_id] += 1.0
        return rates

    def fit_interior_forecaster(
        self,
        rate_history_list: List[np.ndarray],
        stim_history_list: Optional[List[np.ndarray]] = None,
        normalize: bool = True,
    ) -> float:
        """Fit Stage 3a `NonlinearVolterraMoriZwanzig` consistently with streaming/epoch scaling.

        When `normalize=True` (default), computes and stores `_rate_mu` / `_rate_sd` from
        `rate_history_list` so subsequent `process_chunk()` and `run_closed_loop_epoch()` calls
        standardize incoming spike rates identically (preventing scale mismatch or double-scaling).
        Pass `normalize=False` if `rate_history_list` is already standardized externally or if you
        wish to rely solely on `NonlinearVolterraMoriZwanzig`'s internal affine scaling.
        """
        if stim_history_list is None:
            stim_history_list = [np.zeros((len(r), 1), dtype=np.float64) for r in rate_history_list]
        t0 = time.perf_counter()
        if normalize:
            stacked = np.vstack([np.asarray(r, dtype=np.float64) for r in rate_history_list])
            mu = stacked.mean(axis=0, keepdims=True)
            sd = stacked.std(axis=0, keepdims=True) + 0.1
            self._rate_mu, self._rate_sd = mu, sd
            fit_rates = [(np.asarray(r, dtype=np.float64) - mu) / sd for r in rate_history_list]
        else:
            self._rate_mu, self._rate_sd = None, None
            fit_rates = [np.asarray(r, dtype=np.float64) for r in rate_history_list]
        self.forecaster.fit(fit_rates, stim_history_list)
        self._forecaster_fitted = True
        self._last_organoid_fit_ms = (time.perf_counter() - t0) * 1000.0
        return self._last_organoid_fit_ms

    def _default_stim_electrodes(self) -> Tuple[List[int], List[int], List[int]]:
        """Select valid in-range fallback stimulation electrodes avoiding CL1 restricted channels `{0,4,7,56,63}`."""
        restricted = {0, 4, 7, 56, 63}
        safe_pool = [c for c in range(self.n_channels) if c not in restricted]
        if len(safe_pool) < 3:
            safe_pool = list(range(self.n_channels))
        n_p = len(safe_pool)
        if n_p >= 8:
            return safe_pool[:4], safe_pool[4:6], safe_pool[6:8]
        if n_p >= 4:
            return safe_pool[:2], [safe_pool[2]], [safe_pool[3]]
        if n_p == 3:
            return [safe_pool[0]], [safe_pool[1]], [safe_pool[2]]
        return [safe_pool[0]], [safe_pool[-1]], [safe_pool[-1]]

    def forecast_future_activity(
        self,
        warmup_rates: np.ndarray,
        horizon_bins: int = 10,
    ) -> Tuple[np.ndarray, float]:
        assert self._forecaster_fitted, "Call fit_interior_forecaster() before forecasting."
        t0 = time.perf_counter()
        w_len = len(warmup_rates)
        u_zeros = np.zeros((w_len + horizon_bins, self.forecaster.d_u), dtype=np.float64)
        pred = self.forecaster.rollout_multi_step(warmup_rates[0], u_zeros, warmup_Y=warmup_rates)[w_len:]
        return pred, (time.perf_counter() - t0) * 1000.0

    def schedule_feedback_pulses(
        self,
        sensory_electrodes: List[int],
        target_pole_electrodes: List[int],
        wrong_pole_electrodes: List[int],
        error_mag: float,
        wrong_prob: float,
        max_amp_ua: float = 1.2,
        electrode_area_cm2: float = DEFAULT_ELECTRODE_AREA_CM2,
        electrode_material: Optional[str] = None,
        electrode_impedance_kohm: Optional[float] = None,
    ) -> Tuple[List[BiphasicPulseSpec], Dict[str, float]]:
        mat = self.electrode_material if electrode_material is None else electrode_material
        return generate_symplectic_trial_schedule(
            sensory_electrodes=sensory_electrodes,
            target_pole_electrodes=target_pole_electrodes,
            wrong_pole_electrodes=wrong_pole_electrodes,
            error_mag=error_mag,
            wrong_prob=wrong_prob,
            max_amp_ua=max_amp_ua,
            electrode_area_cm2=electrode_area_cm2,
            electrode_material=mat,
            electrode_impedance_kohm=electrode_impedance_kohm,
        )

    def _build_budget(
        self,
        sort_out: Dict[str, object],
        stim_summary: Dict[str, float],
        t_art_ms: float,
        t_sort_ms: float,
        t_fc_ms: float,
        window_samples: int,
        sat_blank_samples: Optional[int],
        in_sample_warmup: bool,
    ) -> HardwareBudgetReport:
        compute_mw = float(sort_out.get("est_power_mw_1024ch_28nm", 0.0))
        afe_mw = float(sort_out.get("est_afe_adc_power_mw_1024ch", 3.072))
        total_mw = float(sort_out.get("est_total_implant_power_mw_1024ch", compute_mw + afe_mw))
        art_mem = self.eraser.memory_breakdown_bytes(
            window_samples=window_samples, sat_idx=int(sat_blank_samples or 0)
        )
        max_k = float(stim_summary["max_shannon_k"])
        return HardwareBudgetReport(
            artifact_sram_bytes=art_mem["persistent_state_bytes"],
            sorter_power_mw_1024ch=round(compute_mw, 3),
            organoid_fit_ms=round(self._last_organoid_fit_ms, 2),
            artifact_ms=round(t_art_ms, 2),
            sorting_ms=round(t_sort_ms, 2),
            forecast_ms=round(t_fc_ms, 2),
            net_dc_charge_nc=float(stim_summary["net_dc_charge_nc"]),
            max_stim_amp_ua=float(stim_summary["max_amp_ua"]),
            meets_15mw_implant_budget=(total_mw < 15.0),
            strictly_charge_balanced=(abs(float(stim_summary["net_dc_charge_nc"])) < 1e-9),
            artifact_working_scratch_bytes=art_mem["working_scratch_bytes_f32_mcu"],
            sorter_afe_adc_power_mw_1024ch=round(afe_mw, 3),
            sorter_total_implant_power_mw_1024ch=round(total_mw, 3),
            sorter_active_sram_kb_1024ch=float(sort_out.get("sram_kb_1024ch", 0.0)),
            sorter_finny_lut_sram_mb_1024ch=float(sort_out.get("finny_lut_sram_mb_1024ch_local_int16", 0.0)),
            sorter_host_lut_ram_mb=float(sort_out.get("host_lut_ram_mb", 0.0)),
            max_shannon_k=max_k,
            shannon_safe=(max_k <= HARD_MAX_SHANNON_K and bool(stim_summary["shannon_safe"] >= 1.0)),
            cic_safe=bool(stim_summary.get("cic_safe", 1.0) >= 1.0),
            compliance_safe=bool(stim_summary.get("compliance_safe", 1.0) >= 1.0),
            forecaster_in_sample_warmup=in_sample_warmup,
            native_c11_active=has_native_c11(),
        )

    def _accumulate_stream_bins(
        self,
        detected_spikes: List[Tuple[int, int]],
        n_chunk: int,
        chunk_origin: int,
    ) -> np.ndarray:
        """Sample-accurate streaming spike-bin accumulator preserving exact `bin_ms` across arbitrary chunk sizes."""
        bin_samp = max(1, int(round(self.fs_hz * self.bin_ms / 1000.0)))
        completed: List[np.ndarray] = []
        # Group spikes by their local offset within [0, n_chunk)
        sp_by_rel: List[Tuple[int, int]] = []
        for t_s, u_id in detected_spikes:
            if 0 <= u_id < self.n_units:
                rel = int(t_s) - int(chunk_origin)
                if 0 <= rel < n_chunk:
                    sp_by_rel.append((rel, int(u_id)))
                elif rel < 0:
                    # Boundary-tail spike detected just before chunk_origin belongs to current open bin
                    self._stream_bin_counts[int(u_id)] += 1.0
        sp_by_rel.sort(key=lambda x: x[0])

        sp_i = 0
        n_sp = len(sp_by_rel)
        pos = 0
        while pos < n_chunk:
            rem_in_bin = bin_samp - self._stream_bin_samples
            step = min(rem_in_bin, n_chunk - pos)
            end_pos = pos + step
            while sp_i < n_sp and sp_by_rel[sp_i][0] < end_pos:
                self._stream_bin_counts[sp_by_rel[sp_i][1]] += 1.0
                sp_i += 1
            self._stream_bin_samples += step
            pos = end_pos
            if self._stream_bin_samples >= bin_samp:
                completed.append(self._stream_bin_counts.copy())
                self._stream_bin_counts[:] = 0.0
                self._stream_bin_samples = 0

        if completed:
            return np.stack(completed, axis=0)
        return np.zeros((0, self.n_units), dtype=np.float64)

    def process_chunk(
        self,
        raw_chunk_ch_t: np.ndarray,
        stim_pulse_starts: Optional[List[int]] = None,
        sensory_electrodes: Optional[List[int]] = None,
        target_pole_electrodes: Optional[List[int]] = None,
        wrong_pole_electrodes: Optional[List[int]] = None,
        target_rate_level: float = 1.0,
        horizon_bins: int = 10,
        wrong_prob: Optional[float] = None,
        max_amp_ua: float = 1.2,
        electrode_area_cm2: float = DEFAULT_ELECTRODE_AREA_CM2,
        window_samples: int = 78,
        sat_blank_samples: Optional[int] = 22,
        rail_uv: Optional[float] = 3000.0,
    ) -> Dict[str, object]:
        """True stateful streaming closed-loop step for arbitrary (e.g. 20-200 ms) real-time chunks.

        Preserves cross-chunk Stage 1 artifact tails (per-pulse `window_samples`, `sat_blank_samples`,
        and `rail_uv`), causal `StreamingBandpassCAR` `zi` filter state, C11 `EphysSortStream`
        drift/refractory/tail state, and exact `bin_ms` rate bins.
        """
        t_art_0 = time.perf_counter()
        raw_arr = np.asarray(raw_chunk_ch_t, dtype=np.float64)
        n_chunk = raw_arr.shape[1]

        # Stage 1 with cross-chunk pending-pulse seam continuity (preserves heterogeneous per-pulse configs!)
        if self._stream_pending_pulses and self._stream_art_tail is not None:
            pad_len = int(self._stream_art_tail.shape[1])
            work_art = np.hstack([self._stream_art_tail, raw_arr])
            # Group pulses with identical (win, blank, rail) or process chronologically without clobbering
            all_specs: List[Tuple[int, int, Optional[int], Optional[float]]] = []
            for p_neg, p_win, p_blank, p_rail in self._stream_pending_pulses:
                p_rel = pad_len + p_neg
                if p_rel >= 0:
                    all_specs.append((p_rel, int(p_win), p_blank, p_rail))
            if stim_pulse_starts:
                for p0 in stim_pulse_starts:
                    all_specs.append((pad_len + int(p0), int(window_samples), sat_blank_samples, rail_uv))
            all_specs.sort(key=lambda x: x[0])
            if len({(s[1], s[2], s[3]) for s in all_specs}) == 1 and all_specs:
                _, w_u, b_u, r_u = all_specs[0]
                cleaned_work = self.eraser.erase_continuous_pulses(
                    work_art,
                    stim_pulse_starts=[s[0] for s in all_specs],
                    window_samples=w_u,
                    sat_blank_samples=b_u,
                    preserve_baseline=self.preserve_baseline,
                    rail_uv=r_u,
                )
            else:
                cleaned_work = work_art.copy()
                for idx_s, (p_rel, p_win, p_blank, p_rail) in enumerate(all_specs):
                    next_p = all_specs[idx_s + 1][0] if idx_s + 1 < len(all_specs) else cleaned_work.shape[1]
                    eff_w = min(p_win, max(0, next_p - p_rel))
                    if eff_w > 0:
                        cleaned_work = self.eraser.erase_continuous_pulses(
                            cleaned_work,
                            stim_pulse_starts=[p_rel],
                            window_samples=eff_w,
                            sat_blank_samples=p_blank,
                            preserve_baseline=self.preserve_baseline,
                            rail_uv=p_rail,
                        )
            cleaned = cleaned_work[:, pad_len:].copy()
            # Eliminate chunk-boundary Warburg model-mismatch jump via spike-invariant seam clamping:
            # raw voltage (and any spike at pad_len - 1) cancels identically in
            # delta_seam = prev_emitted_clean(pad_len - 1) - full_fit_clean(pad_len - 1).
            if self._stream_prev_clean_edge is not None and pad_len > 0 and n_chunk > 0:
                max_rem = max((p_neg + int(p_win) for p_neg, p_win, _, _ in self._stream_pending_pulses), default=0)
                blend_len = min(n_chunk, max(0, max_rem), 16)
                if blend_len > 0:
                    delta_seam = self._stream_prev_clean_edge - cleaned_work[:, pad_len - 1]
                    delta_seam = np.where(np.isfinite(delta_seam), delta_seam, 0.0)
                    w_blend = 0.5 * (
                        1.0 + np.cos(np.pi * (np.arange(blend_len, dtype=np.float64) + 0.5) / float(blend_len))
                    )
                    cleaned[:, :blend_len] += delta_seam[:, None] * w_blend[None, :]
        elif stim_pulse_starts:
            cleaned = self.eraser.erase_continuous_pulses(
                raw_arr,
                stim_pulse_starts=stim_pulse_starts,
                window_samples=window_samples,
                sat_blank_samples=sat_blank_samples,
                preserve_baseline=self.preserve_baseline,
                rail_uv=rail_uv,
            )
        else:
            cleaned = raw_arr.copy()

        # Track EVERY pulse (carried-over pending AND newly arrived) whose artifact window extends past n_chunk
        next_pending: List[Tuple[int, int, Optional[int], Optional[float]]] = []
        for p_neg, p_win, p_blank, p_rail in self._stream_pending_pulses:
            if p_neg + int(p_win) > n_chunk:
                next_pending.append((int(p_neg) - n_chunk, int(p_win), p_blank, p_rail))
        if stim_pulse_starts:
            for p0 in stim_pulse_starts:
                pi = int(p0)
                if 0 <= pi < n_chunk and (pi + int(window_samples) > n_chunk):
                    next_pending.append((pi - n_chunk, int(window_samples), sat_blank_samples, rail_uv))
        max_pending_lookback = max((-p_n + 16 for p_n, _, _, _ in next_pending), default=0)
        tail_keep = max(int(window_samples) + 16, max_pending_lookback)
        if self._stream_art_tail is not None:
            cat_tail = np.hstack([self._stream_art_tail, raw_arr])
            self._stream_art_tail = cat_tail[:, max(0, cat_tail.shape[1] - tail_keep) :].copy()
        else:
            self._stream_art_tail = raw_arr[:, max(0, n_chunk - tail_keep) :].copy()
        self._stream_prev_clean_edge = cleaned[:, -1].copy() if (next_pending and n_chunk > 0) else None
        self._stream_pending_pulses = next_pending
        t_art_ms = (time.perf_counter() - t_art_0) * 1000.0

        # Stage 1.5: Stateful causal bandpass + CAR (eliminates DC/LFP before Stage 2 sorting!)
        sort_input = self._bp_car.process_chunk(cleaned) if self.apply_bandpass_car else cleaned

        t0 = time.perf_counter()
        sort_out = self.sorter.process_chunk(sort_input)
        t_sort_ms = (time.perf_counter() - t0) * 1000.0

        chunk_origin = self._stream_sample_cursor
        self._stream_sample_cursor += n_chunk
        completed_bins = self._accumulate_stream_bins(sort_out["detected_spikes"], n_chunk, chunk_origin)
        if len(completed_bins) > 0:
            self._stream_rate_ring.append(completed_bins)
            if len(self._stream_rate_ring) > 64:
                self._stream_rate_ring.pop(0)
        hist_rates = np.vstack(self._stream_rate_ring) if self._stream_rate_ring else np.zeros((0, self.n_units), dtype=np.float64)
        bin_samp = max(1, int(round(self.fs_hz * self.bin_ms / 1000.0)))
        if len(completed_bins) > 0:
            rates = completed_bins
        else:
            # Expose rate-equivalent estimate for partial chunk without polluting `_stream_rate_ring`!
            scale = float(bin_samp) / max(1.0, float(self._stream_bin_samples or n_chunk))
            rates = (self._stream_bin_counts * scale)[None, :]

        t_fc_ms = 0.0
        forecast_z: Optional[np.ndarray] = None
        if self._forecaster_fitted and len(hist_rates) >= 4:
            if self._rate_mu is not None and self._rate_sd is not None:
                warm = ((hist_rates - self._rate_mu) / self._rate_sd)[-min(20, len(hist_rates)) :]
                forecast_z, t_fc_ms = self.forecast_future_activity(warm, horizon_bins=horizon_bins)
                pred_pop_rate = float(np.mean(forecast_z * self._rate_sd + self._rate_mu))
            else:
                warm = hist_rates[-min(20, len(hist_rates)) :]
                forecast_z, t_fc_ms = self.forecast_future_activity(warm, horizon_bins=horizon_bins)
                pred_pop_rate = float(np.mean(forecast_z))
        else:
            pred_pop_rate = float(np.mean(rates))

        err_mag = float(np.clip(abs(target_rate_level - pred_pop_rate) / max(0.5, target_rate_level), 0.0, 1.0))
        eff_wrong_prob = (
            float(np.clip(wrong_prob, 0.0, 1.0))
            if wrong_prob is not None
            else float(np.clip(0.5 * err_mag, 0.0, 1.0))
        )
        def_s, def_t, def_w = self._default_stim_electrodes()
        pulses, stim_summary = self.schedule_feedback_pulses(
            sensory_electrodes=sensory_electrodes if sensory_electrodes is not None else def_s,
            target_pole_electrodes=target_pole_electrodes if target_pole_electrodes is not None else def_t,
            wrong_pole_electrodes=wrong_pole_electrodes if wrong_pole_electrodes is not None else def_w,
            error_mag=err_mag,
            wrong_prob=eff_wrong_prob,
            max_amp_ua=max_amp_ua,
            electrode_area_cm2=electrode_area_cm2,
        )
        budget = self._build_budget(
            sort_out, stim_summary, t_art_ms, t_sort_ms, t_fc_ms, window_samples, sat_blank_samples, False
        )
        return {
            "cleaned_voltage": cleaned,
            "filtered_voltage": sort_input,
            "detected_spikes": sort_out["detected_spikes"],
            "drift_field_um": sort_out["drift_field_um"],
            "binned_rates": rates,
            "completed_bins": completed_bins,
            "forecast_z": forecast_z,
            "scheduled_pulses": pulses,
            "stim_summary": stim_summary,
            "budget": budget,
        }

    def run_closed_loop_epoch(
        self,
        raw_ch_t: np.ndarray,
        stim_pulse_starts: Optional[List[int]] = None,
        sensory_electrodes: Optional[List[int]] = None,
        target_pole_electrodes: Optional[List[int]] = None,
        wrong_pole_electrodes: Optional[List[int]] = None,
        target_rate_level: float = 1.0,
        horizon_bins: int = 10,
        wrong_prob: Optional[float] = None,
        max_amp_ua: float = 1.2,
        electrode_area_cm2: float = DEFAULT_ELECTRODE_AREA_CM2,
        window_samples: int = 78,
        sat_blank_samples: Optional[int] = 22,
        rail_uv: Optional[float] = 3000.0,
    ) -> Dict[str, object]:
        """Execute one full end-to-end closed-loop epoch (Erase -> Causal BP/CAR -> Sort -> Forecast -> Stim)."""
        cleaned, t_art_ms = self.erase_stim_artifacts(
            raw_ch_t,
            stim_pulse_starts=stim_pulse_starts,
            window_samples=window_samples,
            sat_blank_samples=sat_blank_samples,
            rail_uv=rail_uv,
        )
        if self.apply_bandpass_car:
            bp_epoch = StreamingBandpassCAR(
                n_channels=self.n_channels,
                fs_hz=self.fs_hz,
                low_hz=self._bandpass_low_hz,
                high_hz=self._bandpass_high_hz,
                apply_car=self._bp_car.apply_car,
                dc_init=True,
            )
            sort_input = bp_epoch.process_chunk(cleaned)
        else:
            sort_input = cleaned
        sort_out, t_sort_ms = self.sort_spikes(sort_input)
        rates = self.spikes_to_binned_rates(sort_out["detected_spikes"], raw_ch_t.shape[1])

        t_fc_ms = 0.0
        forecast_z: Optional[np.ndarray] = None
        if len(rates) >= 24:
            if not self._forecaster_fitted:
                n_fit = min(max(16, int(round(0.70 * len(rates)))), len(rates) - 6)
                self.fit_interior_forecaster([rates[:n_fit]], normalize=True)
                assert self._rate_mu is not None and self._rate_sd is not None
                warm = (rates[n_fit:] - self._rate_mu) / self._rate_sd
                forecast_z, t_fc_ms = self.forecast_future_activity(warm, horizon_bins=horizon_bins)
                pred_pop_rate = float(np.mean(forecast_z * self._rate_sd + self._rate_mu))
            elif self._rate_mu is not None and self._rate_sd is not None:
                rates_z = (rates - self._rate_mu) / self._rate_sd
                warm = rates_z[-min(20, len(rates_z)) :]
                forecast_z, t_fc_ms = self.forecast_future_activity(warm, horizon_bins=horizon_bins)
                pred_pop_rate = float(np.mean(forecast_z * self._rate_sd + self._rate_mu))
            else:
                warm = rates[-min(20, len(rates)) :]
                forecast_z, t_fc_ms = self.forecast_future_activity(warm, horizon_bins=horizon_bins)
                pred_pop_rate = float(np.mean(forecast_z))
        else:
            pred_pop_rate = float(np.mean(rates))

        err_mag = float(np.clip(abs(target_rate_level - pred_pop_rate) / max(0.5, target_rate_level), 0.0, 1.0))
        eff_wrong_prob = (
            float(np.clip(wrong_prob, 0.0, 1.0))
            if wrong_prob is not None
            else float(np.clip(0.5 * err_mag, 0.0, 1.0))
        )
        def_s, def_t, def_w = self._default_stim_electrodes()
        pulses, stim_summary = self.schedule_feedback_pulses(
            sensory_electrodes=sensory_electrodes if sensory_electrodes is not None else def_s,
            target_pole_electrodes=target_pole_electrodes if target_pole_electrodes is not None else def_t,
            wrong_pole_electrodes=wrong_pole_electrodes if wrong_pole_electrodes is not None else def_w,
            error_mag=err_mag,
            wrong_prob=eff_wrong_prob,
            max_amp_ua=max_amp_ua,
            electrode_area_cm2=electrode_area_cm2,
        )
        budget = self._build_budget(
            sort_out, stim_summary, t_art_ms, t_sort_ms, t_fc_ms, window_samples, sat_blank_samples, False
        )
        return {
            "cleaned_voltage": cleaned,
            "filtered_voltage": sort_input,
            "detected_spikes": sort_out["detected_spikes"],
            "drift_field_um": sort_out["drift_field_um"],
            "binned_rates": rates,
            "forecast_z": forecast_z,
            "scheduled_pulses": pulses,
            "stim_summary": stim_summary,
            "budget": budget,
        }
