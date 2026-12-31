"""Stage 2 Core Operators: Real-Time Drift-Proof Overlapping-Spike Sorting.

Implements:
  - `preprocess_bandpass_car`: Causal 3rd-order Butterworth bandpass + common median reference.
  - `ZeroBulkFinnySorter`: Spatial Lie-group drift tracking (1D linear or 2D/staggered column-wise
    via `ProbeGeometry`) + optical-flow Lucas-Kanade updates + vernier relock + sparse event-driven
    OMP overlapping-spike peeling in either `finny_lut` or `asic_on_the_fly` (zero-LUT) mode.
    Supports BOTH offline-batch `sort_recording()` AND true stateful causal streaming
    `reset_stream()` / `process_chunk()` (`O(C * chunk_len)` memory in C11 & Python).
  - `NonRigidFinnySorter`: Piecewise non-rigid depth-band extension with cross-band collision
    deduplication (batch & stateful streaming).
  - `extract_templates_cold_start`: Cold-start template bootstrapper with optional per-channel
    PCA + k-means multi-unit separation (`cluster_per_channel=True`).

Power Model Constant:
  - `PJ_PER_MAC_28NM = 10.0` (conservative 28 nm MAC + local SRAM access energy; single source
    of truth). `est_total_implant_power_mw_1024ch` adds `3.0 uW/ch` (`3.072 mW`) AFE/ADC.
    Note: Does NOT include SRAM static leakage, bandpass/CAR DSP, continuous wake-up comparators,
    or wireless RF telemetry; full RTL synthesis is required for tape-out signoff.

Synthetic simulators and evaluators live in `ephys_ops.benchmarks.sorting_sim` and are
re-exported here for backward compatibility.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfilt, sosfilt_zi

from .benchmarks.sorting_sim import (
    ProbeSimConfig,
    evaluate_spike_sorting,
    run_finny_sort_benchmark,
    simulate_drifting_overlapping_probe,
)
from .probe import ProbeGeometry

# Conservative 28 nm digital energy constant (pJ/MAC including local SRAM read/write overhead)
PJ_PER_MAC_28NM: float = 10.0
AFE_ADC_UW_PER_CH: float = 3.0


def preprocess_bandpass_car(
    recording_ch_t: np.ndarray,
    fs_hz: float = 30_000.0,
    low_hz: float = 300.0,
    high_hz: float = 6000.0,
    apply_car: bool = True,
) -> np.ndarray:
    """Causal 3rd-order Butterworth spike-band filter + optional common median reference (CAR)."""
    rec = np.asarray(recording_ch_t, dtype=np.float64)
    if not np.all(np.isfinite(rec)):
        rec = np.where(np.isfinite(rec), rec, 0.0)
    nyq = 0.5 * float(fs_hz)
    hi = min(float(high_hz), 0.95 * nyq)
    lo = max(1.0, min(float(low_hz), 0.8 * hi))
    sos = butter(3, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    out = sosfilt(sos, rec, axis=1)
    if apply_car and out.shape[0] >= 4:
        out = out - np.median(out, axis=0, keepdims=True)
    return out


def _resolve_detect_thresh_uv(templates_0: np.ndarray, detect_thresh_uv: Optional[float]) -> float:
    """Resolve explicit microvolt threshold or auto-calibrate from template amplitudes.

    When `detect_thresh_uv is None`, computes `0.38 * p25(template_peak_uv)` clamped to
    `[10.0, 65.0] uV` so quiet cortical/patch-clamp probes (e.g. 35-55 uV spikes on 7 uV noise)
    are never silently blinded by a hardcoded 65-85 uV floor, while high-SNR probes keep
    a 65 uV floor and per-channel `4.3 * MAD` still protects against background noise.
    """
    if detect_thresh_uv is not None:
        return float(detect_thresh_uv)
    tmpls = np.asarray(templates_0, dtype=np.float64)
    if tmpls.ndim != 3 or tmpls.shape[0] == 0:
        return 35.0
    peaks = np.max(np.abs(tmpls), axis=(1, 2))
    pos = peaks[peaks > 1e-6]
    if len(pos) == 0:
        return 35.0
    return float(np.clip(0.38 * float(np.percentile(pos, 25)), 10.0, 65.0))


def match_templates_to_causal_filter(
    templates_u_ch_t: np.ndarray,
    fs_hz: float = 30_000.0,
    low_hz: float = 300.0,
    high_hz: float = 6000.0,
    source_filtered: bool = False,
) -> np.ndarray:
    """Align offline/zero-phase templates to the causal Butterworth filter used in streaming.

    Prevents phase-dispersion mismatch when deploying offline-curated templates into causal
    real-time `ClosedLoopEphysFrontEnd` or `StreamingBandpassCAR` pipelines.

    - `source_filtered=False` (default): for **raw / broadband** templates (not yet bandpassed);
      passes symmetrically zero-padded templates through the exact causal 3rd-order `sosfilt`.
    - `source_filtered=True`: for templates **already extracted from a bandpass-filtered**
      recording (e.g. Kilosort4 / SpikeInterface `bandpass_filter`); applies a pure causal
      all-pass phase-dispersion match (`H(f) / |H(f)|`) without double-attenuating the passband!
    """
    tmpls = np.asarray(templates_u_ch_t, dtype=np.float64)
    if tmpls.ndim != 3:
        raise ValueError(f"Expected 3D templates `(n_units, n_channels, tw)`, got shape {tmpls.shape}")
    n_u, n_ch, tw = tmpls.shape
    if n_u == 0 or tw < 3:
        return tmpls.copy()
    nyq = 0.5 * float(fs_hz)
    hi = min(float(high_hz), 0.95 * nyq)
    lo = max(1.0, min(float(low_hz), 0.8 * hi))
    sos = butter(3, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    pad = max(64, 2 * tw)
    hw = tw // 2
    out = np.zeros_like(tmpls)
    if source_filtered:
        n_fft = 1 << int(np.ceil(np.log2(max(256, tw + 2 * pad))))
        imp = np.zeros(n_fft, dtype=np.float64)
        imp[0] = 1.0
        H = np.fft.rfft(sosfilt(sos, imp))
        mag = np.abs(H)
        allpass = np.where(mag > 1e-12, H / np.maximum(mag, 1e-12), 1.0 + 0.0j)
    else:
        n_fft = 0
        allpass = None
    for u in range(n_u):
        padded = np.pad(tmpls[u], ((0, 0), (pad, pad)), mode="constant", constant_values=0.0)
        if source_filtered and allpass is not None:
            filt = np.fft.irfft(np.fft.rfft(padded, n=n_fft, axis=1) * allpass[None, :], n=n_fft, axis=1)[:, : padded.shape[1]]
        else:
            filt = sosfilt(sos, padded, axis=1)
        # Re-center around the causally filtered peak inside the central region so group delay stays aligned
        search_lo = pad - hw
        search_hi = pad + tw + hw
        pk_ch = int(np.argmax(np.max(np.abs(filt[:, search_lo:search_hi]), axis=1)))
        pk_t = search_lo + int(np.argmax(np.abs(filt[pk_ch, search_lo:search_hi])))
        c_lo = max(0, pk_t - hw)
        c_hi = min(filt.shape[1], c_lo + tw)
        if c_hi - c_lo == tw:
            out[u] = filt[:, c_lo:c_hi]
        else:
            out[u] = filt[:, pad : pad + tw]
    return out


class StreamingBandpassCAR:
    """Stateful causal Butterworth bandpass + CAR processor with zero chunk-boundary ringing.

    Preserves exact second-order-section filter state (`zi`) across arbitrary streaming chunks
    so chunked processing matches single-pass `preprocess_bandpass_car()` to machine precision.
    """

    def __init__(
        self,
        n_channels: Optional[int] = None,
        fs_hz: float = 30_000.0,
        low_hz: float = 300.0,
        high_hz: float = 6000.0,
        apply_car: bool = True,
        dc_init: bool = False,
    ) -> None:
        self.n_channels: Optional[int] = None if n_channels is None else int(n_channels)
        self.fs_hz = float(fs_hz)
        self.apply_car = bool(apply_car)
        self.dc_init = bool(dc_init)
        nyq = 0.5 * self.fs_hz
        hi = min(float(high_hz), 0.95 * nyq)
        lo = max(1.0, min(float(low_hz), 0.8 * hi))
        self._sos = butter(3, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
        self._zi_unit = sosfilt_zi(self._sos)
        self._zi: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._zi = None

    def process_chunk(self, chunk_ch_t: np.ndarray) -> np.ndarray:
        rec = np.asarray(chunk_ch_t, dtype=np.float64)
        if self.n_channels is None:
            self.n_channels = int(rec.shape[0])
        if not np.all(np.isfinite(rec)):
            rec = np.where(np.isfinite(rec), rec, 0.0)
        if rec.shape[1] == 0:
            return rec.copy()
        if self._zi is None:
            if self.dc_init:
                # Steady-state DC initialization eliminates startup step-ringing on raw DC-offset streams
                self._zi = self._zi_unit[:, None, :] * rec[:, 0:1, None].transpose(1, 0, 2)
            else:
                # Zero initial state matches stateless `sosfilt(sos, rec, axis=1)` exactly
                self._zi = np.zeros((self._sos.shape[0], rec.shape[0], 2), dtype=np.float64)
        out, self._zi = sosfilt(self._sos, rec, axis=1, zi=self._zi)
        if self.apply_car and out.shape[0] >= 4:
            out = out - np.median(out, axis=0, keepdims=True)
        return out


class ZeroBulkFinnySorter:
    """Spatial Lie-Shift + Optical-Flow Drift + Finny Sparse OMP Sorter (1D/2D, Batch & Streaming)."""

    def __init__(
        self,
        templates_0: np.ndarray,
        pitch_um: float = 20.0,
        fs_hz: float = 30_000.0,
        patch_half_ch: int = 5,
        finny_bucket_um: float = 0.75,
        detect_thresh_uv: Optional[float] = None,
        enable_drift: bool = True,
        enable_peeling: bool = True,
        max_peels: int = 4,
        max_drift_um: float = 110.0,
        owned_ch_range: Optional[Tuple[int, int]] = None,
        owned_ch_mask: Optional[np.ndarray] = None,
        lut_mode: str = "finny_lut",
        probe: Optional[ProbeGeometry] = None,
        amp_bounds: Tuple[float, float] = (0.58, 1.55),
    ) -> None:
        if lut_mode not in ("finny_lut", "asic_on_the_fly", "auto"):
            raise ValueError(f"lut_mode must be 'finny_lut', 'asic_on_the_fly', or 'auto', got {lut_mode!r}")
        if not (0.0 < amp_bounds[0] < amp_bounds[1]):
            raise ValueError(f"amp_bounds must satisfy 0 < lo < hi, got {amp_bounds!r}")
        self.templates_0 = np.asarray(templates_0, dtype=np.float64)
        self.n_units, self.n_channels, self.tw = self.templates_0.shape
        self.half_w = self.tw // 2
        self.probe = probe if probe is not None else ProbeGeometry.linear(self.n_channels, pitch_um=pitch_um)
        if self.probe.n_channels != self.n_channels:
            raise ValueError(
                f"probe.n_channels ({self.probe.n_channels}) != templates_0 channels ({self.n_channels})"
            )
        self.pitch_um = float(self.probe.effective_y_pitch_um if probe is not None else pitch_um)
        self.fs_hz = float(fs_hz)
        self.patch_half_ch = int(patch_half_ch)
        self.finny_bucket_um = float(finny_bucket_um)
        self.detect_thresh_uv = _resolve_detect_thresh_uv(self.templates_0, detect_thresh_uv)
        self._en_floor = float(min(1000.0, max(10.0, 0.25 * self.detect_thresh_uv * self.detect_thresh_uv)))
        self.enable_drift = bool(enable_drift)
        self.enable_peeling = bool(enable_peeling)
        self.max_peels = int(max_peels)
        self.max_drift_um = float(max_drift_um)
        self.owned_ch_range = owned_ch_range
        self._owned_ch_mask: Optional[np.ndarray] = (
            np.asarray(owned_ch_mask, dtype=bool) if owned_ch_mask is not None else None
        )
        self.lut_mode = str(lut_mode)
        self.amp_min = float(amp_bounds[0])
        self.amp_max = float(amp_bounds[1])
        self._is_1d_linear = self.probe.is_1d_uniform_linear
        self._col_groups = self.probe.column_groups()
        self._patch_radius_um = float(max(self.patch_half_ch * self.pitch_um, 65.0))

        self.ch_z = self.probe.y_um.copy()
        self.unit_peak_ch0 = np.array(
            [int(np.argmax(np.max(np.abs(self.templates_0[u]), axis=1))) for u in range(self.n_units)],
            dtype=np.int32,
        )
        self.unit_peak_t = np.array(
            [int(np.argmax(np.abs(self.templates_0[u, self.unit_peak_ch0[u]]))) for u in range(self.n_units)],
            dtype=np.int32,
        )
        self._templates_0_f32 = np.ascontiguousarray(self.templates_0, dtype=np.float32)
        self._u_nz_mask = np.max(np.abs(self._templates_0_f32), axis=2) > 1e-6
        self._col_y_f32 = [
            (col_idx, np.ascontiguousarray(self.ch_z[col_idx], dtype=np.float32))
            for _, col_idx in self._col_groups
        ]
        self._u_lo = np.empty(self.n_units, dtype=np.int32)
        self._u_hi = np.empty(self.n_units, dtype=np.int32)
        for u in range(self.n_units):
            nz = np.flatnonzero(self._u_nz_mask[u])
            if len(nz) > 0:
                self._u_lo[u], self._u_hi[u] = int(nz[0]), int(nz[-1])
            else:
                self._u_lo[u], self._u_hi[u] = self.n_channels, -1

        y_span = max(self.pitch_um, float(np.ptp(self.ch_z)) + self.pitch_um)
        self._lim_dz = float(min(self.max_drift_um, max(60.0, 0.45 * y_span)))
        self._lut_step = float(max(0.25, self.finny_bucket_um))
        n_half = int(np.ceil(self._lim_dz / self._lut_step))
        self._lut_grid = np.arange(-n_half, n_half + 1, dtype=np.float64) * self._lut_step
        self._lut_dz_min = float(self._lut_grid[0])
        if self.lut_mode == "auto":
            est_dense_mb = (2 * len(self._lut_grid) * self.n_units * self.n_channels * self.tw * 4) / (1024.0 ** 2)
            self.lut_mode = "finny_lut" if est_dense_mb <= 128.0 else "asic_on_the_fly"
        self._lut_W: Optional[np.ndarray] = None
        self._lut_dW: Optional[np.ndarray] = None
        self._lut_peak_ch: Optional[np.ndarray] = None
        self._splines: List[CubicSpline] = []
        if self.lut_mode == "finny_lut":
            self._build_finny_lut()

        self._cached_dz: Optional[float] = None
        self._cached_gi: int = -1
        self._cached_W: np.ndarray = self.templates_0.copy()
        self._cached_dW_dz: np.ndarray = np.zeros_like(self.templates_0)
        self._cached_energy: np.ndarray = np.sum(self.templates_0 ** 2, axis=(1, 2))
        self._cached_peak_ch: np.ndarray = self.unit_peak_ch0.copy()
        self.finny_refreshes: int = 0
        self.total_macs: int = 0

        # Stateful streaming fields
        self._native_stream = None
        self._stream_initialized = False
        self._st_dz_est: float = 0.0
        self._st_sample_offset: int = 0
        self._st_next_scan_global: int = self.half_w
        self._st_last_audit_t: int = 0
        self._st_low_conf: int = 0
        self._st_vernier_fail: int = 0
        self._st_last_unit_t: List[int] = [-100000] * self.n_units
        self._st_mua_suppress_until: np.ndarray = np.full(self.n_channels, -100000, dtype=np.int64)
        self._st_vernier: List[Tuple[np.ndarray, int, int]] = []
        self._st_running_ch_mad: Optional[np.ndarray] = None
        self._st_mad_ring: np.ndarray = np.zeros((self.n_channels, 128), dtype=np.float32)
        self._st_mad_ring_len: int = 0
        self._st_mad_ring_pos: int = 0
        self._st_mad_sub_phase: int = 0
        self._st_tail: Optional[np.ndarray] = None

    def _build_finny_lut(self) -> None:
        """Build drift LUT along probe depth `y` strictly within each `(shank, x)` column."""
        n_g = len(self._lut_grid)
        lut_W = np.zeros((n_g, self.n_units, self.n_channels, self.tw), dtype=np.float32)
        lut_dW = np.zeros_like(lut_W)

        if self._is_1d_linear:
            self._splines = [
                CubicSpline(self.ch_z, self.templates_0[u], axis=0, bc_type="natural", extrapolate=False)
                for u in range(self.n_units)
            ]
            query_mat = self.ch_z[None, :] - self._lut_grid[:, None]
            in_b = (query_mat >= 0.0) & (query_mat <= self.ch_z[-1])
            q_clip = np.clip(query_mat, 0.0, self.ch_z[-1])
            mask = in_b[:, :, None]
            for u in range(self.n_units):
                wu = self._splines[u](q_clip)
                dwu = -self._splines[u](q_clip, 1)
                lut_W[:, u] = np.where(mask, wu, 0.0).astype(np.float32)
                lut_dW[:, u] = np.where(mask, dwu, 0.0).astype(np.float32)
        else:
            # 2D / staggered multi-column probe: interpolate strictly along y within each (shank, x) column!
            for _, col_idx in self._col_groups:
                y_col = self.ch_z[col_idx]
                if len(col_idx) == 1:
                    for u in range(self.n_units):
                        lut_W[:, u, col_idx[0], :] = self.templates_0[u, col_idx[0]].astype(np.float32)
                    continue
                q_col = y_col[None, :] - self._lut_grid[:, None]
                in_b = (q_col >= y_col[0]) & (q_col <= y_col[-1])
                q_clip = np.clip(q_col, y_col[0], y_col[-1])
                mask = in_b[:, :, None]
                for u in range(self.n_units):
                    col_tmpl = self.templates_0[u, col_idx]
                    if float(np.max(np.abs(col_tmpl))) <= 1e-9:
                        continue
                    sp = CubicSpline(y_col, col_tmpl, axis=0, bc_type="natural", extrapolate=False)
                    lut_W[:, u, col_idx, :] = np.where(mask, sp(q_clip), 0.0).astype(np.float32)
                    lut_dW[:, u, col_idx, :] = np.where(mask, -sp(q_clip, 1), 0.0).astype(np.float32)

        lut_pk = np.argmax(np.max(np.abs(lut_W), axis=3), axis=2).astype(np.int32)
        self._lut_W = np.ascontiguousarray(lut_W)
        self._lut_dW = np.ascontiguousarray(lut_dW)
        self._lut_peak_ch = np.ascontiguousarray(lut_pk)

    def _dz_to_gi(self, dz_um: float) -> int:
        gi = int(round((dz_um - self._lut_dz_min) / self._lut_step))
        return max(0, min(len(self._lut_grid) - 1, gi))

    def _eval_catmull_rom_unit(self, u: int, dz_um: float, need_deriv: bool = False) -> Tuple[np.ndarray, Optional[np.ndarray], int, int]:
        """4-tap Catmull-Rom shift (bit-aligned with C11 on 1D probes; column-wise on 2D probes)."""
        C, tw = self.n_channels, self.tw
        W_u = np.zeros((C, tw), dtype=np.float32)
        dW_u = np.zeros((C, tw), dtype=np.float32) if need_deriv else None
        lo_s, hi_s = int(self._u_lo[u]), int(self._u_hi[u])
        if lo_s > hi_s:
            return W_u, dW_u, 0, 0
        w0 = self._templates_0_f32[u]
        macs = 0

        if self._is_1d_linear:
            inv_pitch = np.float32(1.0 / max(1e-6, self.pitch_um))
            shift_ch = np.float32(np.float32(dz_um) * inv_pitch)
            q_all = np.arange(C, dtype=np.float32) - shift_ch
            in_b = (q_all >= np.float32(0.0)) & (q_all <= np.float32(C - 1))
            i_all = np.floor(q_all).astype(np.int32)
            active = in_b & (i_all >= lo_s - 2) & (i_all <= hi_s + 1)
            c_act = np.flatnonzero(active)
            if len(c_act) > 0:
                i = i_all[c_act]
                s = (q_all[c_act] - i.astype(np.float32)).astype(np.float32)
                s2 = (s * s).astype(np.float32)
                s3 = (s2 * s).astype(np.float32)
                a0 = (np.float32(0.5) * (-s + np.float32(2.0) * s2 - s3)).astype(np.float32)[:, None]
                a1 = (np.float32(0.5) * (np.float32(2.0) - np.float32(5.0) * s2 + np.float32(3.0) * s3)).astype(np.float32)[:, None]
                a2 = (np.float32(0.5) * (s + np.float32(4.0) * s2 - np.float32(3.0) * s3)).astype(np.float32)[:, None]
                a3 = (np.float32(0.5) * (-s2 + s3)).astype(np.float32)[:, None]
                i0 = np.clip(i - 1, 0, C - 1)
                i1 = np.clip(i, 0, C - 1)
                i2 = np.clip(i + 1, 0, C - 1)
                i3 = np.clip(i + 2, 0, C - 1)
                W_u[c_act] = a0 * w0[i0] + a1 * w0[i1] + a2 * w0[i2] + a3 * w0[i3]
                if dW_u is not None:
                    b0 = (-inv_pitch * np.float32(0.5) * (np.float32(-1.0) + np.float32(4.0) * s - np.float32(3.0) * s2)).astype(np.float32)[:, None]
                    b1 = (-inv_pitch * np.float32(0.5) * (np.float32(-10.0) * s + np.float32(9.0) * s2)).astype(np.float32)[:, None]
                    b2 = (-inv_pitch * np.float32(0.5) * (np.float32(1.0) + np.float32(8.0) * s - np.float32(9.0) * s2)).astype(np.float32)[:, None]
                    b3 = (-inv_pitch * np.float32(0.5) * (np.float32(-2.0) * s + np.float32(3.0) * s2)).astype(np.float32)[:, None]
                    dW_u[c_act] = b0 * w0[i0] + b1 * w0[i1] + b2 * w0[i2] + b3 * w0[i3]
                    macs += int(len(c_act)) * 8 * tw
                else:
                    macs += int(len(c_act)) * 4 * tw
        else:
            nz_u = self._u_nz_mask[u]
            dz_f32 = np.float32(dz_um)
            for col_idx, y_col in self._col_y_f32:
                nc = len(col_idx)
                if nc == 0 or not bool(np.any(nz_u[col_idx])):
                    continue
                if nc == 1:
                    c0 = int(col_idx[0])
                    if nz_u[c0]:
                        W_u[c0] = w0[c0]
                    continue
                y_lo, y_hi = y_col[0], y_col[-1]
                q_y = (y_col - dz_f32).astype(np.float32)
                in_b = (q_y >= y_lo) & (q_y <= y_hi)
                if not bool(np.any(in_b)):
                    continue
                k_in = np.flatnonzero(in_b)
                q_in = q_y[k_in]
                i = np.clip(np.searchsorted(y_col, q_in, side="right") - 1, 0, nc - 2)
                c0 = col_idx[np.maximum(0, i - 1)]
                c1 = col_idx[i]
                c2 = col_idx[np.minimum(nc - 1, i + 1)]
                c3 = col_idx[np.minimum(nc - 1, i + 2)]
                has_nz = nz_u[c0] | nz_u[c1] | nz_u[c2] | nz_u[c3]
                if not bool(np.any(has_nz)):
                    continue
                k_act = k_in[has_nz]
                q_act = q_in[has_nz]
                i = i[has_nz]
                c0, c1, c2, c3 = c0[has_nz], c1[has_nz], c2[has_nz], c3[has_nz]
                dy = np.maximum(np.float32(1e-6), y_col[i + 1] - y_col[i]).astype(np.float32)
                inv_dy = (np.float32(1.0) / dy).astype(np.float32)
                s = ((q_act - y_col[i]) * inv_dy).astype(np.float32)
                s2 = (s * s).astype(np.float32)
                s3 = (s2 * s).astype(np.float32)
                im1 = np.maximum(0, i - 1)
                ip2 = np.minimum(nc - 1, i + 2)
                wl = np.where(i > 0, dy / np.maximum(np.float32(1e-6), y_col[i + 1] - y_col[im1]), np.float32(0.5)).astype(np.float32)
                wr = np.where(i + 1 < nc - 1, dy / np.maximum(np.float32(1e-6), y_col[ip2] - y_col[i]), np.float32(0.5)).astype(np.float32)
                h00 = (np.float32(2.0) * s3 - np.float32(3.0) * s2 + np.float32(1.0)).astype(np.float32)
                h10 = (s3 - np.float32(2.0) * s2 + s).astype(np.float32)
                h01 = (np.float32(-2.0) * s3 + np.float32(3.0) * s2).astype(np.float32)
                h11 = (s3 - s2).astype(np.float32)
                a0 = (-wl * h10).astype(np.float32)[:, None]
                a1 = (h00 - wr * h11).astype(np.float32)[:, None]
                a2 = (h01 + wl * h10).astype(np.float32)[:, None]
                a3 = (wr * h11).astype(np.float32)[:, None]
                dst_c = col_idx[k_act]
                W_u[dst_c] = a0 * w0[c0] + a1 * w0[c1] + a2 * w0[c2] + a3 * w0[c3]
                if dW_u is not None:
                    dh00 = (np.float32(6.0) * s2 - np.float32(6.0) * s).astype(np.float32)
                    dh10 = (np.float32(3.0) * s2 - np.float32(4.0) * s + np.float32(1.0)).astype(np.float32)
                    dh01 = (np.float32(-6.0) * s2 + np.float32(6.0) * s).astype(np.float32)
                    dh11 = (np.float32(3.0) * s2 - np.float32(2.0) * s).astype(np.float32)
                    b0 = (-inv_dy * (-wl * dh10)).astype(np.float32)[:, None]
                    b1 = (-inv_dy * (dh00 - wr * dh11)).astype(np.float32)[:, None]
                    b2 = (-inv_dy * (dh01 + wl * dh10)).astype(np.float32)[:, None]
                    b3 = (-inv_dy * (wr * dh11)).astype(np.float32)[:, None]
                    dW_u[dst_c] = b0 * w0[c0] + b1 * w0[c1] + b2 * w0[c2] + b3 * w0[c3]
                    macs += int(len(k_act)) * 8 * tw
                else:
                    macs += int(len(k_act)) * 4 * tw
        pk = int(np.argmax(np.max(np.abs(W_u), axis=1)))
        return W_u, dW_u, pk, macs

    def _get_shifted_unit_template(self, u: int, dz_um: float) -> Tuple[np.ndarray, int]:
        gi = self._dz_to_gi(dz_um)
        if self.lut_mode == "finny_lut":
            assert self._lut_W is not None and self._lut_peak_ch is not None
            return self._lut_W[gi, u].astype(np.float64), int(self._lut_peak_ch[gi, u])
        W_u, _, pk, _ = self._eval_catmull_rom_unit(u, float(self._lut_grid[gi]), need_deriv=False)
        return W_u.astype(np.float64), pk

    def _shift_templates_exact(self, dz_um: float) -> Tuple[np.ndarray, np.ndarray]:
        gi = self._dz_to_gi(dz_um)
        if self.lut_mode == "finny_lut":
            assert self._lut_W is not None and self._lut_dW is not None
            return self._lut_W[gi].astype(np.float64), self._lut_dW[gi].astype(np.float64)
        dz_b = float(self._lut_grid[gi])
        W_out = np.zeros((self.n_units, self.n_channels, self.tw), dtype=np.float64)
        dW_out = np.zeros_like(W_out)
        for u in range(self.n_units):
            wu, dwu, _, _ = self._eval_catmull_rom_unit(u, dz_b, need_deriv=True)
            W_out[u] = wu
            assert dwu is not None
            dW_out[u] = dwu
        return W_out, dW_out

    def _ensure_finny_cache(self, dz_um: float) -> None:
        gi = self._dz_to_gi(dz_um)
        if self._cached_dz is None or gi != self._cached_gi:
            self._cached_gi = gi
            dz_b = float(self._lut_grid[gi])
            if self.lut_mode == "finny_lut":
                assert self._lut_W is not None and self._lut_dW is not None and self._lut_peak_ch is not None
                self._cached_W = self._lut_W[gi].astype(np.float64)
                self._cached_dW_dz = self._lut_dW[gi].astype(np.float64)
                self._cached_peak_ch = self._lut_peak_ch[gi]
            else:
                W_cur = np.zeros((self.n_units, self.n_channels, self.tw), dtype=np.float64)
                dW_cur = np.zeros_like(W_cur)
                pk_cur = np.zeros(self.n_units, dtype=np.int32)
                for u in range(self.n_units):
                    wu, dwu, pk, macs = self._eval_catmull_rom_unit(u, dz_b, need_deriv=True)
                    W_cur[u] = wu
                    assert dwu is not None
                    dW_cur[u] = dwu
                    pk_cur[u] = pk
                    self.total_macs += macs
                self._cached_W = W_cur
                self._cached_dW_dz = dW_cur
                self._cached_peak_ch = pk_cur
            self._cached_energy = np.maximum(1e-6, np.sum(self._cached_W ** 2, axis=(1, 2)))
            self._cached_dz = dz_b
            self.finny_refreshes += 1

    def lut_memory_breakdown(self) -> Dict[str, float]:
        """Transparent memory report separating analytical ASIC int16 estimates from actual host RAM.

        Reports both template-only SRAM (`active_template_sram_kb_1024ch`: 341 KB Finny / 511.5 KB
        Zero-LUT ASIC) and complete streaming SRAM (`total_streaming_sram_kb_1024ch`) including the
        128-sample per-channel causal MAD ring (`256 KB` @ 1024 ch in int16) and 8 Vernier patch
        snapshots (`~11 KB` per band).
        """
        n_g = len(self._lut_grid)
        single_buf_kb = (256 * 11 * self.tw * 2) / 1024.0
        mad_ring_kb = (1024 * 128 * 2) / 1024.0  # 256.0 KB for 1024 ch x 128 int16 causal MAD ring
        vernier_buf_kb = (8 * 11 * 64 * 2) / 1024.0  # 11.0 KB for 8 sparse patch Vernier snapshots
        actual_working_mb = (2 * self.n_units * self.n_channels * self.tw * 4) / (1024.0 ** 2)
        if self.lut_mode == "asic_on_the_fly":
            tmpl_kb = 3.0 * single_buf_kb
            return {
                "active_template_sram_kb_1024ch": round(tmpl_kb, 1),
                "mad_ring_sram_kb_1024ch": round(mad_ring_kb, 1),
                "vernier_buf_sram_kb_1024ch": round(vernier_buf_kb, 1),
                "total_streaming_sram_kb_1024ch": round(tmpl_kb + mad_ring_kb + vernier_buf_kb, 1),
                "finny_lut_sram_mb_1024ch_local_int16": 0.0,
                "host_lut_ram_mb": 0.0,
                "actual_c11_working_f32_mb": round(actual_working_mb, 3),
                "n_grid_buckets": int(n_g),
            }
        active_sram_kb = 2.0 * single_buf_kb
        lut_sram_mb_1024_local_i16 = (n_g * 256 * 11 * self.tw * 2 * 2) / (1024.0 ** 2)
        host_bytes = (self._lut_W.nbytes if self._lut_W is not None else 0) + (
            self._lut_dW.nbytes if self._lut_dW is not None else 0
        )
        return {
            "active_template_sram_kb_1024ch": round(active_sram_kb, 1),
            "mad_ring_sram_kb_1024ch": round(mad_ring_kb, 1),
            "vernier_buf_sram_kb_1024ch": round(vernier_buf_kb, 1),
            "total_streaming_sram_kb_1024ch": round(active_sram_kb + mad_ring_kb + vernier_buf_kb, 1),
            "finny_lut_sram_mb_1024ch_local_int16": round(lut_sram_mb_1024_local_i16, 2),
            "host_lut_ram_mb": round(host_bytes / (1024.0 ** 2), 2),
            "actual_c11_working_f32_mb": round(actual_working_mb, 3),
            "n_grid_buckets": int(n_g),
        }

    def _is_owned_channel(self, ch: int) -> bool:
        if self._owned_ch_mask is not None:
            return bool(self._owned_ch_mask[ch])
        if self.owned_ch_range is not None:
            return self.owned_ch_range[0] <= ch < self.owned_ch_range[1]
        return True

    def _patch_channels(self, center_ch: int) -> np.ndarray:
        if self._is_1d_linear:
            return np.arange(max(0, center_ch - self.patch_half_ch), min(self.n_channels, center_ch + self.patch_half_ch + 1), dtype=np.int32)
        nbrs = self.probe.neighbors_within(center_ch, self._patch_radius_um)
        k_max = max(2 * self.patch_half_ch + 1, 12)
        if len(nbrs) > k_max:
            d = np.hypot(
                self.probe.x_um[nbrs] - self.probe.x_um[center_ch],
                self.probe.y_um[nbrs] - self.probe.y_um[center_ch],
            )
            order = np.lexsort((nbrs, d))[:k_max]
            nbrs = np.sort(nbrs[order]).astype(np.int32)
        return nbrs

    def _local_candidates(self, center_ch: int) -> List[int]:
        if self._is_1d_linear:
            cands = [u for u in range(self.n_units) if abs(int(self._cached_peak_ch[u]) - center_ch) <= self.patch_half_ch]
        else:
            ch_set = set(self._patch_channels(center_ch).tolist())
            cands = [u for u in range(self.n_units) if int(self._cached_peak_ch[u]) in ch_set]
        return cands if cands else list(range(self.n_units))

    def _c_layout_2d(self) -> Optional[Dict[str, object]]:
        """Build CSR column & neighbor descriptor for native C11 2D/staggered/non-uniform acceleration."""
        if self._is_1d_linear and self._owned_ch_mask is None:
            return None
        col_offsets = [0]
        col_channels: List[int] = []
        col_y_um: List[float] = []
        for _, col_idx in self._col_groups:
            col_channels.extend(int(c) for c in col_idx.tolist())
            col_y_um.extend(float(self.ch_z[int(c)]) for c in col_idx.tolist())
            col_offsets.append(len(col_channels))
        nbr_offsets = [0]
        nbr_channels: List[int] = []
        for ch in range(self.n_channels):
            nbrs = self._patch_channels(ch)
            nbr_channels.extend(int(c) for c in nbrs.tolist())
            nbr_offsets.append(len(nbr_channels))
        return {
            "n_channels": int(self.n_channels),
            "n_cols": len(self._col_groups),
            "col_offsets": np.asarray(col_offsets, dtype=np.int32),
            "col_channels": np.asarray(col_channels, dtype=np.int32),
            "col_y_um": np.asarray(col_y_um, dtype=np.float32),
            "nbr_offsets": np.asarray(nbr_offsets, dtype=np.int32),
            "nbr_channels": np.asarray(nbr_channels, dtype=np.int32),
            "owned_mask": self._owned_ch_mask.astype(np.uint8) if self._owned_ch_mask is not None else None,
        }

    def _c_sort_params(self):
        from ._native import CSortParams

        own_lo = int(self.owned_ch_range[0]) if self.owned_ch_range is not None else -1
        own_hi = int(self.owned_ch_range[1]) if self.owned_ch_range is not None else -1
        return CSortParams(
            n_units=int(self.n_units),
            n_channels=int(self.n_channels),
            tw=int(self.tw),
            n_grid=int(len(self._lut_grid)),
            dz_min_um=float(self._lut_dz_min),
            dz_step_um=float(self._lut_step),
            pitch_um=float(self.pitch_um),
            fs_hz=float(self.fs_hz),
            patch_half_ch=int(self.patch_half_ch),
            detect_thresh_uv=float(self.detect_thresh_uv),
            max_peels=int(self.max_peels),
            enable_drift=1 if self.enable_drift else 0,
            enable_peeling=1 if self.enable_peeling else 0,
            owned_ch_lo=own_lo,
            owned_ch_hi=own_hi,
            max_drift_um=float(self.max_drift_um),
        )

    def _score_vernier_batch(
        self,
        recent_events: List[Tuple[np.ndarray, int, int]],
        g_indices: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        n_g = len(g_indices)
        tot_scores = np.zeros(n_g, dtype=np.float64)
        corr_sums = np.zeros(n_g, dtype=np.float64)
        hw = self.half_w
        n_ev = len(recent_events)
        if n_ev == 0:
            return tot_scores, corr_sums

        if self.lut_mode == "asic_on_the_fly":
            C, tw = self.n_channels, self.tw
            inv_pitch = np.float32(1.0 / max(1e-6, self.pitch_um))
            for k_g, gi in enumerate(g_indices):
                dz_um = float(self._lut_grid[int(gi)])
                shift_ch = np.float32(np.float32(dz_um) * inv_pitch)
                shift_i = int(round(float(shift_ch)))
                g_tot = g_corr = 0.0
                for r_win, t_rel, ch_pk in recent_events:
                    win_len = r_win.shape[1]
                    ch_idx = self._patch_channels(ch_pk)
                    n_loc = len(ch_idx)
                    ev_best_obj = ev_best_corr = 0.0
                    for u in range(self.n_units):
                        if self._is_1d_linear:
                            est_pk = max(0, min(C - 1, int(self.unit_peak_ch0[u]) + shift_i))
                            if abs(est_pk - ch_pk) > self.patch_half_ch + 1:
                                continue
                            lo_s, hi_s = int(self._u_lo[u]), int(self._u_hi[u])
                            if lo_s > hi_s:
                                continue
                            w0 = self._templates_0_f32[u]
                            w_loc_f32 = np.zeros((n_loc, tw), dtype=np.float32)
                            for k_l, c in enumerate(ch_idx):
                                q = float(np.float32(np.float32(c) - shift_ch))
                                if q < 0.0 or q > float(C - 1):
                                    continue
                                i = int(np.floor(q))
                                if i < lo_s - 2 or i > hi_s + 1:
                                    continue
                                s = np.float32(q - float(i))
                                s2, s3 = np.float32(s * s), np.float32(s * s * s)
                                a0 = np.float32(0.5 * (-s + 2.0 * s2 - s3))
                                a1 = np.float32(0.5 * (2.0 - 5.0 * s2 + 3.0 * s3))
                                a2 = np.float32(0.5 * (s + 4.0 * s2 - 3.0 * s3))
                                a3 = np.float32(0.5 * (-s2 + s3))
                                i0, i1 = max(0, min(C - 1, i - 1)), max(0, min(C - 1, i))
                                i2, i3 = max(0, min(C - 1, i + 1)), max(0, min(C - 1, i + 2))
                                w_loc_f32[k_l] = a0 * w0[i0] + a1 * w0[i1] + a2 * w0[i2] + a3 * w0[i3]
                                self.total_macs += 4 * tw
                            w_loc = w_loc_f32.astype(np.float64)
                        else:
                            W_u, _, _, macs_u = self._eval_catmull_rom_unit(u, dz_um, need_deriv=False)
                            self.total_macs += macs_u
                            w_loc = W_u[ch_idx].astype(np.float64)
                        en = float(np.sum(w_loc * w_loc))
                        if en < self._en_floor:
                            continue
                        tau_c = t_rel + (hw - int(self.unit_peak_t[u]))
                        for dt_j in (-1, 0, 1):
                            tau = tau_c + dt_j
                            if tau - hw < 0 or tau + hw + 1 > win_len:
                                continue
                            r_seg = r_win[ch_idx, tau - hw : tau + hw + 1].astype(np.float64)
                            dot = float(np.sum(r_seg * w_loc))
                            self.total_macs += n_loc * tw
                            amp = dot / en
                            if 0.62 <= amp <= 1.42:
                                obj = 2.0 * dot - en
                                if obj > ev_best_obj:
                                    ch_en_w = np.sum(w_loc * w_loc, axis=1)
                                    act_c = ch_en_w >= (0.02 * float(np.max(ch_en_w)))
                                    p_en = max(1e-6, float(np.sum(r_seg[act_c] * r_seg[act_c])))
                                    ev_best_obj = obj
                                    ev_best_corr = min(1.0, dot / np.sqrt(p_en * en))
                    g_tot += ev_best_obj
                    g_corr += ev_best_corr
                tot_scores[k_g] = g_tot
                corr_sums[k_g] = g_corr / float(n_ev)
            return tot_scores, corr_sums

        assert self._lut_W is not None and self._lut_peak_ch is not None
        W_sub_all = self._lut_W[g_indices]
        pk_all = self._lut_peak_ch[g_indices]

        for r_win, t_rel, ch_pk in recent_events:
            win_len = r_win.shape[1]
            ch_idx = self._patch_channels(ch_pk)
            n_loc = len(ch_idx)
            if self._is_1d_linear:
                near = np.abs(pk_all - ch_pk) <= self.patch_half_ch
            else:
                near = np.isin(pk_all, ch_idx)
            W_loc = W_sub_all[:, :, ch_idx, :]
            en_gu = np.sum(W_loc * W_loc, axis=(2, 3), dtype=np.float64)
            ev_best_obj = np.zeros(n_g, dtype=np.float64)
            ev_best_corr = np.zeros(n_g, dtype=np.float64)

            for u in range(self.n_units):
                g_mask = near[:, u] & (en_gu[:, u] >= self._en_floor)
                if not np.any(g_mask):
                    continue
                tau_c = t_rel + (hw - int(self.unit_peak_t[u]))
                t_lo = max(hw, tau_c - 1)
                t_hi = min(win_len - hw, tau_c + 2)
                if t_lo >= t_hi:
                    continue
                n_l = t_hi - t_lo
                r_lags = np.empty((n_l, n_loc * self.tw), dtype=np.float32)
                for idx_l, tau in enumerate(range(t_lo, t_hi)):
                    r_lags[idx_l] = r_win[ch_idx, tau - hw : tau + hw + 1].ravel()
                r_ch_en = np.sum(r_lags.reshape(n_l, n_loc, self.tw).astype(np.float64) ** 2, axis=2)

                W_u_3d = W_loc[g_mask, u].astype(np.float64)
                W_u = W_loc[g_mask, u].reshape(-1, n_loc * self.tw)
                en_u = en_gu[g_mask, u]
                dots = (W_u @ r_lags.T).astype(np.float64)
                self.total_macs += int(W_u.shape[0] * n_l * n_loc * self.tw)
                amps = dots / en_u[:, None]
                valid = (amps >= 0.62) & (amps <= 1.42)
                objs = np.where(valid, 2.0 * dots - en_u[:, None], -1e18)
                best_l = np.argmax(objs, axis=1)
                row_idx = np.arange(len(en_u))
                best_o = objs[row_idx, best_l]
                best_d = dots[row_idx, best_l]
                ch_en_w = np.sum(W_u_3d * W_u_3d, axis=2)
                act_mask = ch_en_w >= (0.02 * np.max(ch_en_w, axis=1, keepdims=True))
                p_ens_act = np.maximum(1e-6, np.sum(act_mask * r_ch_en[best_l], axis=1))
                best_c = np.minimum(1.0, best_d / np.sqrt(p_ens_act * en_u))

                g_ids = np.flatnonzero(g_mask)
                better = best_o > ev_best_obj[g_ids]
                if np.any(better):
                    upd = g_ids[better]
                    ev_best_obj[upd] = best_o[better]
                    ev_best_corr[upd] = best_c[better]

            tot_scores += ev_best_obj
            corr_sums += ev_best_corr

        return tot_scores, corr_sums / float(n_ev)

    def _relock_coarse_drift_vernier(
        self,
        recent_events: List[Tuple[np.ndarray, int, int]],
        dz_cur: float,
    ) -> Tuple[float, float]:
        coarse_step = max(1, int(round(4.0 / self._lut_step)))
        g_indices = np.arange(0, len(self._lut_grid), coarse_step, dtype=np.int32)
        tot_scores, mean_corrs = self._score_vernier_batch(recent_events, g_indices)
        valid = mean_corrs > 0.66
        if not np.any(valid):
            return dz_cur, 0.0
        best_k = int(np.argmax(np.where(valid, tot_scores, -1e18)))
        return float(self._lut_grid[g_indices[best_k]]), float(mean_corrs[best_k])

    def _score_local_patch(
        self,
        resid: np.ndarray,
        win_lo_global: int,
        win_len: int,
        ch_peak: int,
        t_rel: int,
        ch_idx: np.ndarray,
        cands: List[int],
        last_unit_t: List[int],
        refract: int,
    ) -> Tuple[int, float, int, float, float]:
        hw = self.half_w
        n_loc = len(ch_idx)
        best_obj = 0.0
        best_u = -1
        best_tau = t_rel
        best_amp = 1.0
        best_corr = 0.0
        r_loc = resid[ch_idx]
        for u in cands:
            wu = self._cached_W[u, ch_idx, :]
            en_u = float(np.sum(wu * wu))
            if en_u < self._en_floor:
                continue
            tau_c = t_rel + (hw - int(self.unit_peak_t[u]))
            tau_lo = max(hw, tau_c - 3)
            tau_hi = min(win_len - hw, tau_c + 4)
            if tau_lo >= tau_hi:
                continue
            valid_taus = [tau for tau in range(tau_lo, tau_hi) if abs((win_lo_global + tau) - last_unit_t[u]) >= refract]
            if not valid_taus:
                continue
            n_lags = len(valid_taus)
            wu_flat = wu.ravel()
            r_mat = np.empty((n_lags, n_loc * self.tw), dtype=np.float64)
            for idx_l, tau in enumerate(valid_taus):
                r_mat[idx_l] = r_loc[:, tau - hw : tau + hw + 1].ravel()
            dots = r_mat @ wu_flat
            self.total_macs += int(n_lags * n_loc * self.tw)
            for idx_l, tau in enumerate(valid_taus):
                dot = float(dots[idx_l])
                if dot <= 0.0:
                    continue
                amp = dot / en_u
                if amp < self.amp_min or amp > self.amp_max:
                    continue
                obj = (amp * dot) if (self.amp_min < 0.50) else (2.0 * dot - en_u)
                if obj > best_obj:
                    ch_en_w = np.sum(wu * wu, axis=1)
                    act_c = ch_en_w >= (0.02 * float(np.max(ch_en_w)))
                    r_seg = r_mat[idx_l].reshape(n_loc, self.tw)
                    p_en = max(1e-6, float(np.sum(r_seg[act_c] * r_seg[act_c])))
                    self.total_macs += int(n_loc * self.tw)
                    best_obj = obj
                    best_u = u
                    best_tau = tau
                    best_amp = amp
                    best_corr = min(1.0, dot / np.sqrt(p_en * en_u))
        return best_u, best_obj, best_tau, best_amp, best_corr

    def _segment_bursts(self, active_idx: np.ndarray) -> Tuple[List[int], List[int]]:
        """Segment active sample indices with fs-scaled idle-gap (0.6 ms) and max-span (6 ms) caps."""
        n_act = len(active_idx)
        if n_act == 0:
            return [], []
        idle_gap = max(6, int(np.floor(0.0006 * self.fs_hz + 0.5)))
        max_span = max(4 * self.tw, int(np.floor(0.0060 * self.fs_hz + 0.5)))
        starts: List[int] = []
        ends: List[int] = []
        pos = 0
        while pos < n_act:
            t_start = int(active_idx[pos])
            t_end = t_start
            while (
                pos + 1 < n_act
                and int(active_idx[pos + 1]) - t_end <= idle_gap
                and int(active_idx[pos + 1]) - t_start <= max_span
            ):
                pos += 1
                t_end = int(active_idx[pos])
            pos += 1
            starts.append(t_start)
            ends.append(t_end)
        return starts, ends

    def _eff_max_peels(self, win_len: int) -> int:
        if not self.enable_peeling:
            return 1
        t_mul = max(1, (win_len + self.tw - 1) // self.tw)
        c_mul = max(1, (self.n_channels + 31) // 32)
        return min(128, max(self.max_peels, self.max_peels * t_mul * c_mul))

    def _peak_ch_eligible_indices(self) -> np.ndarray:
        """Channels eligible for OMP peak picking: owned channels (+ nearby drifted unit peaks if enable_drift)."""
        if self._owned_ch_mask is None and self.owned_ch_range is None:
            return np.arange(self.n_channels, dtype=np.int32)
        mask = np.array([self._is_owned_channel(c) for c in range(self.n_channels)], dtype=bool)
        if self.enable_drift and self._cached_peak_ch is not None:
            if self._is_1d_linear:
                for pk in self._cached_peak_ch:
                    p_i = int(pk)
                    lo = max(0, p_i - 2)
                    hi = min(self.n_channels, p_i + 3)
                    mask[lo:hi] = True
            else:
                y_rad = 2.5 * self.pitch_um
                for pk in self._cached_peak_ch:
                    p_i = int(pk)
                    if 0 <= p_i < self.n_channels:
                        mask |= np.abs(self.probe.y_um - float(self.probe.y_um[p_i])) <= y_rad
        return np.flatnonzero(mask).astype(np.int32)

    def _is_pad_tail(self, resid: np.ndarray, ch_peak: int, t_rel: int, ch_idx: np.ndarray, peak_val: float) -> bool:
        """Returns True if (ch_peak, t_rel) is the spatial tail of a stronger spike on an adjacent unowned pad channel."""
        if self._owned_ch_mask is None and self.owned_ch_range is None:
            return False
        if self._is_1d_linear:
            lo = max(0, ch_peak - 2)
            hi = min(self.n_channels, ch_peak + 3)
            for c in range(lo, hi):
                if self._is_owned_channel(c):
                    continue
                if abs(float(resid[c, t_rel])) > peak_val:
                    return True
            return False
        py = float(self.probe.y_um[ch_peak])
        y_rad = 2.5 * self.pitch_um
        for c in ch_idx:
            ci = int(c)
            if self._is_owned_channel(ci):
                continue
            if abs(float(self.probe.y_um[ci]) - py) > y_rad:
                continue
            if abs(float(resid[ci, t_rel])) > peak_val:
                return True
        return False

    @staticmethod
    def _find_opp_sign_peak(r_row: np.ndarray, hw: int, t_rel: int, thr: float) -> int:
        """Opposite-polarity primary-lobe fallback for causal Butterworth overshoot & biphasic spikes."""
        win_len = len(r_row)
        if win_len <= 2 * hw:
            return -1
        opp_sign = -1.0 if float(r_row[t_rel]) >= 0.0 else 1.0
        seg = opp_sign * r_row[hw : win_len - hw]
        idx = int(np.argmax(seg))
        t_opp = hw + idx
        if float(seg[idx]) >= 0.85 * thr and abs(t_opp - t_rel) > 3:
            return t_opp
        return -1

    def _power_report(self, n_ch: int, n_t: int, wall_sec: float, backend: str) -> Dict[str, object]:
        rec_sec = n_t / self.fs_hz
        macs_per_sec_64 = self.total_macs / max(1e-6, rec_sec)
        macs_per_sec_1024 = macs_per_sec_64 * (1024.0 / float(n_ch))
        extrap_units_1024 = float(self.n_units) * (1024.0 / float(n_ch))
        dense_macs_per_sec_1024 = 256.0 * 11.0 * float(self.tw) * self.fs_hz
        mw_28nm_1024 = macs_per_sec_1024 * (PJ_PER_MAC_28NM * 1e-12) * 1e3
        density_ratio = 256.0 / max(1.0, extrap_units_1024)
        mw_28nm_1024_256u = mw_28nm_1024 * density_ratio
        mw_28nm_1024_256u_quad = mw_28nm_1024 * (density_ratio * density_ratio)
        mw_12nm_1024 = macs_per_sec_1024 * 1e-12 * 1e3
        mw_afe_adc = 1024.0 * (AFE_ADC_UW_PER_CH * 1e-3)
        mem_info = self.lut_memory_breakdown()
        return {
            "wall_sec": round(wall_sec, 4),
            "realtime_factor": round(rec_sec / max(1e-6, wall_sec), 2),
            "finny_refreshes": self.finny_refreshes,
            "actual_n_units": int(self.n_units),
            "actual_n_channels": int(n_ch),
            "extrapolated_units_1024ch": round(extrap_units_1024, 1),
            "macs_per_sec_actual": int(macs_per_sec_64),
            "macs_per_sec_64ch": int(macs_per_sec_64),
            "macs_per_sec_1024ch": int(macs_per_sec_1024),
            "compute_reduction_vs_dense_x": round(dense_macs_per_sec_1024 / max(1.0, macs_per_sec_1024), 1),
            "pj_per_mac_28nm_assumed": PJ_PER_MAC_28NM,
            "est_power_mw_1024ch_28nm": round(mw_28nm_1024, 3),
            "est_power_mw_1024ch_256u_norm_28nm": round(mw_28nm_1024_256u, 3),
            "est_power_mw_1024ch_256u_quad_bound_28nm": round(mw_28nm_1024_256u_quad, 3),
            "est_power_mw_1024ch_12nm": round(mw_12nm_1024, 4),
            "est_afe_adc_power_mw_1024ch": round(mw_afe_adc, 3),
            "est_total_implant_power_mw_1024ch": round(mw_28nm_1024 + mw_afe_adc, 3),
            "dense_power_mw_1024ch_28nm": round(dense_macs_per_sec_1024 * (PJ_PER_MAC_28NM * 1e-12) * 1e3, 1),
            "sram_kb_1024ch": mem_info["active_template_sram_kb_1024ch"],
            "total_streaming_sram_kb_1024ch": mem_info["total_streaming_sram_kb_1024ch"],
            "finny_lut_sram_mb_1024ch_local_int16": mem_info["finny_lut_sram_mb_1024ch_local_int16"],
            "host_lut_ram_mb": mem_info["host_lut_ram_mb"],
            "lut_mode": self.lut_mode,
            "backend": backend,
        }

    def close(self) -> None:
        """Release native C11 stream handle if allocated."""
        if self._native_stream is not None:
            self._native_stream.close()
            self._native_stream = None

    def __enter__(self) -> "ZeroBulkFinnySorter":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass

    def reset_stream(self) -> None:
        """Reset all stateful streaming accumulators (drift, refractory, vernier, causal MAD, tail)."""
        if self._native_stream is not None:
            self._native_stream.reset()
        self._st_dz_est = 0.0
        self._st_sample_offset = 0
        self._st_next_scan_global = self.half_w
        self._st_last_audit_t = 0
        self._st_low_conf = 0
        self._st_vernier_fail = 0
        self._st_last_unit_t = [-100000] * self.n_units
        self._st_mua_suppress_until = np.full(self.n_channels, -100000, dtype=np.int64)
        self._st_vernier = []
        self._st_running_ch_mad = None
        self._st_mad_ring = np.zeros((self.n_channels, 128), dtype=np.float32)
        self._st_mad_ring_len = 0
        self._st_mad_ring_pos = 0
        self._st_mad_sub_phase = 0
        self._st_tail = None
        self._cached_dz = None
        self._ensure_finny_cache(0.0)
        self._stream_initialized = True

    def process_chunk(self, chunk_ch_t: np.ndarray, use_native: bool = True) -> Dict[str, object]:
        """Strictly causal, stateful streaming chunk sorter (`O(C * n_chunk)` memory).

        Preserves drift estimate, Finny cache, unit refractory timestamps, vernier history,
        running causal MAD threshold, and boundary overlap tail across consecutive chunks.
        Emitted spike timestamps are global sample indices since stream start/reset.
        """
        t0 = time.perf_counter()
        if not self._stream_initialized:
            self.reset_stream()

        n_ch, n_chunk = chunk_ch_t.shape
        self.finny_refreshes = 0
        self.total_macs = 0
        if n_chunk == 0:
            return {
                "detected_spikes": [],
                "drift_trace_um": np.empty(0, dtype=np.float64),
                **self._power_report(n_ch, 0, time.perf_counter() - t0, "c11_stream" if use_native else "python_stream"),
            }

        if use_native:
            from ._native import NativeSortStream, has_native_c11_2d, has_native_c11_stream

            can_native = has_native_c11_stream() and (self._is_1d_linear or has_native_c11_2d())
            if can_native:
                if self._native_stream is None:
                    self._native_stream = NativeSortStream(
                        self._c_sort_params(),
                        asic_mode=(self.lut_mode == "asic_on_the_fly"),
                        amp_min=self.amp_min,
                        amp_max=self.amp_max,
                        layout_2d=self._c_layout_2d(),
                    )
                if self.lut_mode == "asic_on_the_fly":
                    t_c, u_c, d_c, refs_c, macs_c = self._native_stream.process_chunk_asic(
                        self._templates_0_f32, self.unit_peak_ch0, self.unit_peak_t, chunk_ch_t
                    )
                else:
                    assert self._lut_W is not None and self._lut_dW is not None and self._lut_peak_ch is not None
                    t_c, u_c, d_c, refs_c, macs_c = self._native_stream.process_chunk_finny(
                        self._lut_W, self._lut_dW, self._lut_peak_ch, self.unit_peak_t, chunk_ch_t
                    )
                self.finny_refreshes = refs_c
                self.total_macs = macs_c
                self._st_sample_offset += n_chunk
                self._st_dz_est = float(d_c[-1]) if len(d_c) > 0 else self._st_dz_est
                detected = sorted(zip(t_c.tolist(), u_c.tolist()), key=lambda x: x[0])
                return {
                    "detected_spikes": detected,
                    "drift_trace_um": d_c,
                    **self._power_report(n_ch, n_chunk, time.perf_counter() - t0, "c11_stream"),
                }

        # Pure-Python stateful streaming (also handles 2D staggered/grid probes!)
        chunk_clean = np.asarray(chunk_ch_t, dtype=np.float64)
        if not np.all(np.isfinite(chunk_clean)):
            chunk_clean = np.where(np.isfinite(chunk_clean), chunk_clean, 0.0)

        tail_cap = 2 * self.half_w + 8
        tail_len = 0 if self._st_tail is None else int(self._st_tail.shape[1])
        work = chunk_clean.copy() if self._st_tail is None else np.hstack([self._st_tail, chunk_clean])
        work_len = work.shape[1]
        work_origin = self._st_sample_offset - tail_len

        # Strictly causal ring-buffered per-channel MAD with physical-time EMA decay (matches C11)
        ema_alpha = float(np.clip(1.0 - np.exp(-float(n_chunk) / max(1.0, 0.65 * self.fs_hz)), 0.002, 0.35))
        abs_chunk_f32 = np.abs(chunk_clean.astype(np.float32))
        ring_cap = self._st_mad_ring.shape[1]
        if n_chunk >= 300:
            sub = abs_chunk_f32[:, ::10]
            chunk_ch_med = np.median(sub, axis=1).astype(np.float64)
            tail_sub = sub[:, max(0, sub.shape[1] - ring_cap) :]
            n_push = tail_sub.shape[1]
            for k_p in range(n_push):
                self._st_mad_ring[:, self._st_mad_ring_pos] = tail_sub[:, k_p]
                self._st_mad_ring_pos = (self._st_mad_ring_pos + 1) % ring_cap
                if self._st_mad_ring_len < ring_cap:
                    self._st_mad_ring_len += 1
        else:
            if self._st_mad_ring_len < 16:
                push_arr = abs_chunk_f32
            else:
                t0_sub = 0 if self._st_mad_sub_phase == 0 else (10 - self._st_mad_sub_phase)
                push_arr = abs_chunk_f32[:, t0_sub::10] if t0_sub < n_chunk else abs_chunk_f32[:, :0]
            for k_p in range(push_arr.shape[1]):
                self._st_mad_ring[:, self._st_mad_ring_pos] = push_arr[:, k_p]
                self._st_mad_ring_pos = (self._st_mad_ring_pos + 1) % ring_cap
                if self._st_mad_ring_len < ring_cap:
                    self._st_mad_ring_len += 1
            chunk_ch_med = (
                np.median(self._st_mad_ring[:, : self._st_mad_ring_len], axis=1).astype(np.float64)
                if self._st_mad_ring_len > 0
                else np.zeros(n_ch, dtype=np.float64)
            )
        self._st_mad_sub_phase = (self._st_mad_sub_phase + n_chunk) % 10
        if self._st_running_ch_mad is None:
            self._st_running_ch_mad = chunk_ch_med
        else:
            self._st_running_ch_mad = (1.0 - ema_alpha) * self._st_running_ch_mad + ema_alpha * chunk_ch_med
        ch_thr = np.maximum(self.detect_thresh_uv, 4.3 * self._st_running_ch_mad * 1.4826)

        drift_chunk = np.full(n_chunk, self._st_dz_est, dtype=np.float64)
        hw = self.half_w
        min_scan_t = max(hw, self._st_next_scan_global - work_origin)
        max_scan_t = work_len - hw
        if min_scan_t < max_scan_t:
            act_mask = np.zeros(max_scan_t - min_scan_t, dtype=bool)
            cand_chs = (
                [c for c in range(n_ch) if self._is_owned_channel(c)]
                if ((not self.enable_drift) and (self._owned_ch_mask is not None or self.owned_ch_range is not None))
                else list(range(n_ch))
            )
            for c in cand_chs:
                c_start = max(min_scan_t, int(self._st_mua_suppress_until[c]) - work_origin)
                if c_start < max_scan_t:
                    act_mask[c_start - min_scan_t :] |= np.abs(work[c, c_start:max_scan_t]) >= ch_thr[c]
            active_idx = min_scan_t + np.flatnonzero(act_mask)
        else:
            active_idx = np.empty(0, dtype=np.int64)
        burst_starts, burst_ends = self._segment_bursts(active_idx)

        detected: List[Tuple[int, int]] = []
        refract = int(round(0.0020 * self.fs_hz))
        audit_interval = int(round(0.20 * self.fs_hz))
        last_drift_pos = 0

        for t_start_v, t_end_v in zip(burst_starts, burst_ends):
            win_lo = max(0, int(t_start_v) - hw - 6)
            win_hi = min(work_len, int(t_end_v) + hw + 6)
            win_len = win_hi - win_lo
            if win_len < self.tw:
                continue

            chunk_hi = min(n_chunk, max(0, win_hi - tail_len))
            if chunk_hi > last_drift_pos:
                drift_chunk[last_drift_pos:chunk_hi] = self._st_dz_est
                last_drift_pos = chunk_hi

            resid = work[:, win_lo:win_hi].copy()
            win_lo_global = work_origin + win_lo
            t_pick_lo = max(hw, min_scan_t - win_lo)
            t_pick_hi = win_len - hw
            if t_pick_lo >= t_pick_hi:
                continue
            max_iter = self._eff_max_peels(win_len)
            unmatched_skips = 0
            t_global_axis = win_lo_global + np.arange(t_pick_lo, t_pick_hi, dtype=np.int64)

            for peel in range(max_iter):
                elig_chs = self._peak_ch_eligible_indices()
                inner = np.abs(resid[elig_chs, t_pick_lo:t_pick_hi])
                if inner.size == 0:
                    break
                not_sup = t_global_axis[None, :] >= self._st_mua_suppress_until[elig_chs, None]
                masked_inner = np.where((inner >= (0.90 * ch_thr[elig_chs])[:, None]) & not_sup, inner, -1.0)
                flat_max = int(np.argmax(masked_inner))
                row_idx = flat_max // inner.shape[1]
                ch_peak = int(elig_chs[row_idx])
                t_rel = (flat_max % inner.shape[1]) + t_pick_lo
                peak_val = float(masked_inner[row_idx, t_rel - t_pick_lo])
                if peak_val < 0.0:
                    break

                ch_idx = self._patch_channels(ch_peak)
                if self._is_pad_tail(resid, ch_peak, t_rel, ch_idx, peak_val):
                    resid[ch_peak, max(t_pick_lo, t_rel - 4) : min(t_pick_hi, t_rel + 5)] = 0.0
                    continue
                cands = self._local_candidates(ch_peak)
                best_u, best_obj, best_tau, best_amp, best_corr = self._score_local_patch(
                    resid, win_lo_global, win_len, ch_peak, t_rel, ch_idx, cands, self._st_last_unit_t, refract
                )
                if best_u == -1:
                    t_opp = self._find_opp_sign_peak(resid[ch_peak], hw, t_rel, float(ch_thr[ch_peak]))
                    if t_opp >= 0:
                        best_u, best_obj, best_tau, best_amp, best_corr = self._score_local_patch(
                            resid, win_lo_global, win_len, ch_peak, t_opp, ch_idx, cands, self._st_last_unit_t, refract
                        )
                        if best_u != -1:
                            t_rel = t_opp

                in_owned = self._is_owned_channel(ch_peak)
                if peel == 0 and in_owned:
                    self._st_vernier.append((resid.copy(), t_rel, ch_peak))
                    if len(self._st_vernier) > 8:
                        self._st_vernier.pop(0)

                need_periodic = self.enable_drift and peel == 0 and in_owned and len(self._st_vernier) >= 4 and (win_lo_global - self._st_last_audit_t >= audit_interval)
                need_loss = self.enable_drift and peel == 0 and in_owned and (best_u == -1 or best_corr < 0.78)
                if need_loss:
                    self._st_low_conf += 1
                need_streak = 2 if self._st_vernier_fail == 0 else (1 if self._st_vernier_fail == 1 else (2 if self._st_vernier_fail == 2 else 8))
                trigger_loss = self._st_low_conf >= need_streak and len(self._st_vernier) >= 2
                if self.enable_drift and peel == 0 and (trigger_loss or need_periodic):
                    if need_periodic:
                        self._st_last_audit_t = win_lo_global
                    ver_slice = self._st_vernier[-3:] if (trigger_loss and not need_periodic) else self._st_vernier
                    _, cur_mc_arr = self._score_vernier_batch(ver_slice, np.array([self._cached_gi], dtype=np.int32))
                    new_dz, new_corr = self._relock_coarse_drift_vernier(ver_slice, self._st_dz_est)
                    cur_mc = float(cur_mc_arr[0])
                    accept_strong = new_corr >= max(0.76, cur_mc + 0.06)
                    accept_recovery = (cur_mc < 0.45) and (new_corr >= 0.67) and (new_corr >= cur_mc + 0.25)
                    if (accept_strong or accept_recovery) and abs(new_dz - self._st_dz_est) > 3.0:
                        self._st_low_conf = 0
                        self._st_vernier_fail = 0
                        self._st_dz_est = new_dz
                        self._ensure_finny_cache(self._st_dz_est)
                        cands = self._local_candidates(ch_peak)
                        best_u, best_obj, best_tau, best_amp, best_corr = self._score_local_patch(
                            resid, win_lo_global, win_len, ch_peak, t_rel, ch_idx, cands, self._st_last_unit_t, refract
                        )
                    elif trigger_loss:
                        self._st_low_conf = 0
                        if self._st_vernier_fail < 10:
                            self._st_vernier_fail += 1
                if best_u == -1 or best_obj <= 0.0:
                    unmatched_skips += 1
                    if unmatched_skips > 4:
                        break
                    sup_end = win_lo_global + t_rel + 7
                    self._st_mua_suppress_until[ch_idx] = np.maximum(self._st_mua_suppress_until[ch_idx], sup_end)
                    resid[ch_idx, max(t_pick_lo, t_rel - 6) : min(t_pick_hi, t_rel + 7)] = 0.0
                    continue

                self._st_low_conf = 0
                if best_corr >= 0.80 and self._st_vernier_fail > 0:
                    self._st_vernier_fail -= 1
                global_t = win_lo_global + best_tau
                detected.append((global_t, best_u))
                self._st_last_unit_t[best_u] = global_t

                next_dz = self._st_dz_est
                if self.enable_drift and peel == 0 and best_corr >= 0.72:
                    patch_full = resid[ch_idx, best_tau - hw : best_tau + hw + 1]
                    wu = self._cached_W[best_u, ch_idx, :]
                    dwu = self._cached_dW_dz[best_u, ch_idx, :]
                    err = patch_full - best_amp * wu
                    num = float(np.sum(err * (best_amp * dwu)))
                    den = float(np.sum((best_amp * dwu) ** 2)) + 1e3
                    self.total_macs += int(2 * patch_full.size)
                    step_dz = float(np.clip(num / den, -8.0, 8.0))
                    next_dz = float(np.clip(self._st_dz_est + 0.55 * step_dz, -self._lim_dz, self._lim_dz))

                peel_wf = best_amp * self._cached_W[best_u]
                resid[:, best_tau - hw : best_tau + hw + 1] -= peel_wf
                # Peel back into `work` so `_st_tail` never carries unpeeled spikes into the next chunk!
                wb_t0 = win_lo + best_tau - hw
                if wb_t0 >= 0 and wb_t0 + self.tw <= work_len:
                    work[:, wb_t0 : wb_t0 + self.tw] -= peel_wf
                self.total_macs += int(len(ch_idx) * self.tw)
                if next_dz != self._st_dz_est:
                    self._st_dz_est = next_dz
                    self._ensure_finny_cache(self._st_dz_est)

        drift_chunk[last_drift_pos:] = self._st_dz_est
        if max_scan_t > min_scan_t:
            self._st_next_scan_global = max(self._st_next_scan_global, work_origin + max_scan_t)
        keep = min(work_len, tail_cap)
        self._st_tail = work[:, work_len - keep :].copy()
        self._st_sample_offset += n_chunk
        detected.sort(key=lambda x: x[0])

        return {
            "detected_spikes": detected,
            "drift_trace_um": drift_chunk,
            **self._power_report(n_ch, n_chunk, time.perf_counter() - t0, "python_stream"),
        }

    def sort_recording(self, recording: np.ndarray, use_native: bool = True) -> Dict[str, object]:
        """Batch sorting over a complete recording array (auto-dispatches to C11 on 1D probes)."""
        t0 = time.perf_counter()
        n_ch, n_t = recording.shape
        self.finny_refreshes = 0
        self.total_macs = 0

        if use_native:
            from ._native import (
                has_native_c11,
                has_native_c11_2d,
                native_sort_band_asic_f32,
                native_sort_band_ex_f32,
                native_sort_band_f32,
            )

            c_res = None
            if has_native_c11():
                c_params = self._c_sort_params()
                need_ex = (not self._is_1d_linear) or (self._owned_ch_mask is not None) or (self.amp_min != 0.58) or (self.amp_max != 1.55)
                if need_ex and has_native_c11_2d():
                    c_res = native_sort_band_ex_f32(
                        c_params,
                        asic_mode=(self.lut_mode == "asic_on_the_fly"),
                        amp_min=self.amp_min,
                        amp_max=self.amp_max,
                        unit_peak_t=self.unit_peak_t,
                        recording=recording,
                        layout_2d=self._c_layout_2d(),
                        lut_W=self._lut_W,
                        lut_dW=self._lut_dW,
                        lut_peak_ch=self._lut_peak_ch,
                        templates_0=self._templates_0_f32,
                        unit_peak_ch0=self.unit_peak_ch0,
                    )
                elif not need_ex:
                    if self.lut_mode == "asic_on_the_fly":
                        c_res = native_sort_band_asic_f32(
                            c_params, self._templates_0_f32, self.unit_peak_ch0, self.unit_peak_t, recording
                        )
                    else:
                        assert self._lut_W is not None and self._lut_dW is not None and self._lut_peak_ch is not None
                        c_res = native_sort_band_f32(
                            c_params, self._lut_W, self._lut_dW, self._lut_peak_ch, self.unit_peak_t, recording
                        )
                if c_res is not None:
                    times_c, units_c, drift_trace, refreshes_c, macs_c = c_res
                    self.finny_refreshes = refreshes_c
                    self.total_macs = macs_c
                    detected = sorted(zip(times_c.tolist(), units_c.tolist()), key=lambda x: x[0])
                    return {
                        "detected_spikes": detected,
                        "drift_trace_um": drift_trace,
                        "event_windows": len(detected),
                        **self._power_report(n_ch, n_t, time.perf_counter() - t0, "c11"),
                    }

        rec_clean = np.asarray(recording, dtype=np.float64)
        if not np.all(np.isfinite(rec_clean)):
            rec_clean = np.where(np.isfinite(rec_clean), rec_clean, 0.0)

        ch_mad = np.median(np.abs(rec_clean[:, ::10]), axis=1) * 1.4826
        ch_thr = np.maximum(self.detect_thresh_uv, 4.3 * ch_mad)

        dz_est = 0.0
        self._cached_dz = None
        self._ensure_finny_cache(dz_est)
        drift_trace = np.zeros(n_t, dtype=np.float64)

        if (not self.enable_drift) and (self._owned_ch_mask is not None or self.owned_ch_range is not None):
            wake_chs = np.array([c for c in range(n_ch) if self._is_owned_channel(c)], dtype=np.int32)
            active_idx = (
                np.flatnonzero(np.any(np.abs(rec_clean[wake_chs]) >= ch_thr[wake_chs, None], axis=0))
                if len(wake_chs) > 0
                else np.empty(0, dtype=np.int64)
            )
        else:
            active_idx = np.flatnonzero(np.any(np.abs(rec_clean) >= ch_thr[:, None], axis=0))
        burst_starts, burst_ends = self._segment_bursts(active_idx)

        detected: List[Tuple[int, int]] = []
        last_unit_t = [-10000] * self.n_units
        refract = int(round(0.0020 * self.fs_hz))
        low_conf_streak = 0
        vernier_fail_streak = 0
        recent_vernier: List[Tuple[np.ndarray, int, int]] = []
        last_audit_t = 0
        audit_interval = int(round(0.20 * self.fs_hz))
        n_event_windows = 0
        last_drift_pos = 0
        hw = self.half_w
        prev_resid: Optional[np.ndarray] = None
        prev_win_lo = 0
        prev_win_hi = -1

        for t_start_v, t_end_v in zip(burst_starts, burst_ends):
            win_lo = max(0, int(t_start_v) - hw - 6)
            win_hi = min(n_t, int(t_end_v) + hw + 6)
            win_len = win_hi - win_lo
            if win_len < self.tw:
                continue

            drift_trace[last_drift_pos:win_hi] = dz_est
            last_drift_pos = win_hi
            n_event_windows += 1

            resid = rec_clean[:, win_lo:win_hi].copy()
            if prev_resid is not None and prev_win_hi > win_lo:
                ov_lo = max(win_lo, prev_win_lo)
                ov_hi = min(win_hi, prev_win_hi)
                if ov_hi > ov_lo:
                    resid[:, ov_lo - win_lo : ov_hi - win_lo] = prev_resid[:, ov_lo - prev_win_lo : ov_hi - prev_win_lo]
            max_iter = self._eff_max_peels(win_len)
            unmatched_skips = 0

            for peel in range(max_iter):
                elig_chs = self._peak_ch_eligible_indices()
                inner = np.abs(resid[elig_chs, hw : win_len - hw])
                if inner.size == 0:
                    break
                masked_inner = np.where(inner >= (0.90 * ch_thr[elig_chs])[:, None], inner, -1.0)
                flat_max = int(np.argmax(masked_inner))
                row_idx = flat_max // inner.shape[1]
                ch_peak = int(elig_chs[row_idx])
                t_rel = (flat_max % inner.shape[1]) + hw
                peak_val = float(masked_inner[row_idx, t_rel - hw])
                if peak_val < 0.0:
                    break

                ch_idx = self._patch_channels(ch_peak)
                if self._is_pad_tail(resid, ch_peak, t_rel, ch_idx, peak_val):
                    resid[ch_peak, max(hw, t_rel - 4) : min(win_len - hw, t_rel + 5)] = 0.0
                    continue
                cands = self._local_candidates(ch_peak)
                best_u, best_obj, best_tau, best_amp, best_corr = self._score_local_patch(
                    resid, win_lo, win_len, ch_peak, t_rel, ch_idx, cands, last_unit_t, refract
                )
                if best_u == -1:
                    t_opp = self._find_opp_sign_peak(resid[ch_peak], hw, t_rel, float(ch_thr[ch_peak]))
                    if t_opp >= 0:
                        best_u, best_obj, best_tau, best_amp, best_corr = self._score_local_patch(
                            resid, win_lo, win_len, ch_peak, t_opp, ch_idx, cands, last_unit_t, refract
                        )
                        if best_u != -1:
                            t_rel = t_opp

                in_owned = self._is_owned_channel(ch_peak)
                if peel == 0 and in_owned:
                    recent_vernier.append((resid.copy(), t_rel, ch_peak))
                    if len(recent_vernier) > 8:
                        recent_vernier.pop(0)

                need_periodic = self.enable_drift and peel == 0 and in_owned and len(recent_vernier) >= 4 and (win_lo - last_audit_t >= audit_interval)
                need_loss = self.enable_drift and peel == 0 and in_owned and (best_u == -1 or best_corr < 0.78)
                if need_loss:
                    low_conf_streak += 1
                need_streak = 2 if vernier_fail_streak == 0 else (1 if vernier_fail_streak == 1 else (2 if vernier_fail_streak == 2 else 8))
                trigger_loss = low_conf_streak >= need_streak and len(recent_vernier) >= 2
                if self.enable_drift and peel == 0 and (trigger_loss or need_periodic):
                    if need_periodic:
                        last_audit_t = win_lo
                    ver_slice = recent_vernier[-3:] if (trigger_loss and not need_periodic) else recent_vernier
                    _, cur_mc_arr = self._score_vernier_batch(ver_slice, np.array([self._cached_gi], dtype=np.int32))
                    new_dz, new_corr = self._relock_coarse_drift_vernier(ver_slice, dz_est)
                    cur_mc = float(cur_mc_arr[0])
                    accept_strong = new_corr >= max(0.76, cur_mc + 0.06)
                    accept_recovery = (cur_mc < 0.45) and (new_corr >= 0.67) and (new_corr >= cur_mc + 0.25)
                    if (accept_strong or accept_recovery) and abs(new_dz - dz_est) > 3.0:
                        low_conf_streak = 0
                        vernier_fail_streak = 0
                        dz_est = new_dz
                        self._ensure_finny_cache(dz_est)
                        cands = self._local_candidates(ch_peak)
                        best_u, best_obj, best_tau, best_amp, best_corr = self._score_local_patch(
                            resid, win_lo, win_len, ch_peak, t_rel, ch_idx, cands, last_unit_t, refract
                        )
                    elif trigger_loss:
                        low_conf_streak = 0
                        if vernier_fail_streak < 10:
                            vernier_fail_streak += 1
                if best_u == -1 or best_obj <= 0.0:
                    unmatched_skips += 1
                    if unmatched_skips > 4:
                        break
                    resid[ch_idx, max(hw, t_rel - 6) : min(win_len - hw, t_rel + 7)] = 0.0
                    continue

                low_conf_streak = 0
                if best_corr >= 0.80 and vernier_fail_streak > 0:
                    vernier_fail_streak -= 1
                global_t = win_lo + best_tau
                detected.append((global_t, best_u))
                last_unit_t[best_u] = global_t

                next_dz = dz_est
                if self.enable_drift and peel == 0 and best_corr >= 0.72:
                    patch_full = resid[ch_idx, best_tau - hw : best_tau + hw + 1]
                    wu = self._cached_W[best_u, ch_idx, :]
                    dwu = self._cached_dW_dz[best_u, ch_idx, :]
                    err = patch_full - best_amp * wu
                    num = float(np.sum(err * (best_amp * dwu)))
                    den = float(np.sum((best_amp * dwu) ** 2)) + 1e3
                    self.total_macs += int(2 * patch_full.size)
                    step_dz = float(np.clip(num / den, -8.0, 8.0))
                    next_dz = float(np.clip(dz_est + 0.55 * step_dz, -self._lim_dz, self._lim_dz))

                resid[:, best_tau - hw : best_tau + hw + 1] -= best_amp * self._cached_W[best_u]
                self.total_macs += int(len(ch_idx) * self.tw)
                if next_dz != dz_est:
                    dz_est = next_dz
                    self._ensure_finny_cache(dz_est)
            prev_resid = resid
            prev_win_lo = win_lo
            prev_win_hi = win_hi

        drift_trace[last_drift_pos:] = dz_est
        detected.sort(key=lambda x: x[0])
        return {
            "detected_spikes": detected,
            "drift_trace_um": drift_trace,
            "event_windows": n_event_windows,
            **self._power_report(n_ch, n_t, time.perf_counter() - t0, "python"),
        }


class NonRigidFinnySorter:
    """Piecewise Non-Rigid Depth-Band Lie-Group Finny Sorter (1D/2D, Batch & Stateful Streaming)."""

    def __init__(
        self,
        templates_0: np.ndarray,
        pitch_um: float = 20.0,
        fs_hz: float = 30_000.0,
        n_bands: int = 2,
        overlap_ch: int = 8,
        detect_thresh_uv: Optional[float] = None,
        max_drift_um: float = 110.0,
        enable_drift: bool = True,
        enable_peeling: bool = True,
        lut_mode: str = "finny_lut",
        probe: Optional[ProbeGeometry] = None,
        amp_bounds: Tuple[float, float] = (0.58, 1.55),
    ) -> None:
        if lut_mode not in ("finny_lut", "asic_on_the_fly", "auto"):
            raise ValueError(f"lut_mode must be 'finny_lut', 'asic_on_the_fly', or 'auto', got {lut_mode!r}")
        self.templates_0 = np.asarray(templates_0, dtype=np.float64)
        self.n_units, self.n_channels, self.tw = self.templates_0.shape
        self.probe = probe if probe is not None else ProbeGeometry.linear(self.n_channels, pitch_um=pitch_um)
        self.pitch_um = float(self.probe.effective_y_pitch_um if probe is not None else pitch_um)
        self.fs_hz = float(fs_hz)
        self.n_bands = max(1, min(int(n_bands), self.n_channels))
        self.overlap_ch = int(overlap_ch)
        self.detect_thresh_uv = _resolve_detect_thresh_uv(self.templates_0, detect_thresh_uv)
        self.max_drift_um = float(max_drift_um)
        self.enable_drift = bool(enable_drift)
        self.enable_peeling = bool(enable_peeling)
        self.lut_mode = str(lut_mode)
        self.amp_bounds = (float(amp_bounds[0]), float(amp_bounds[1]))
        self._is_1d_linear = self.probe.is_1d_uniform_linear
        self.unit_peak_ch0 = np.array(
            [int(np.argmax(np.max(np.abs(self.templates_0[u]), axis=1))) for u in range(self.n_units)],
            dtype=np.int32,
        )

        self._single_sorter: Optional[ZeroBulkFinnySorter] = None
        # Each band spec: (b_idx, ch_indices_array, u_ids, sorter_b)
        self._band_specs: List[Tuple[int, np.ndarray, List[int], ZeroBulkFinnySorter]] = []
        self._band_uid_map: Dict[int, List[int]] = {}
        self._stream_last_unit_t: List[int] = [-100000] * self.n_units
        self._stream_recent_events: List[Tuple[int, int, int, np.ndarray, ZeroBulkFinnySorter]] = []
        self._stream_work_tail: Optional[np.ndarray] = None
        self._stream_sample_offset: int = 0
        self._band_shanks: np.ndarray = np.zeros(self.n_bands, dtype=np.int32)
        self._n_eff_bands: int = self.n_bands
        self._stream_last_band_dz: np.ndarray = np.zeros(self.n_bands, dtype=np.float64)
        self._en_floor = float(min(1000.0, max(10.0, 0.25 * self.detect_thresh_uv * self.detect_thresh_uv)))
        self._band_pool: Optional[ThreadPoolExecutor] = None

        if self.n_bands == 1 and len(np.unique(self.probe.shank_ids)) == 1:
            self._band_centers_y = np.array([float(np.mean(self.probe.y_um))], dtype=np.float64)
            self._band_shanks = np.array([int(self.probe.shank_ids[0])], dtype=np.int32)
            self._n_eff_bands = 1
            self._single_sorter = ZeroBulkFinnySorter(
                self.templates_0,
                pitch_um=self.pitch_um,
                fs_hz=self.fs_hz,
                detect_thresh_uv=self.detect_thresh_uv,
                max_drift_um=self.max_drift_um,
                enable_drift=self.enable_drift,
                enable_peeling=self.enable_peeling,
                lut_mode=self.lut_mode,
                probe=self.probe,
                amp_bounds=self.amp_bounds,
            )
        elif self._is_1d_linear:
            edges = np.linspace(0, self.n_channels, self.n_bands + 1).round().astype(int)
            self._band_centers_y = np.array(
                [0.5 * (self.probe.y_um[edges[b]] + self.probe.y_um[edges[b + 1] - 1]) for b in range(self.n_bands)],
                dtype=np.float64,
            )
            self._band_shanks = np.full(self.n_bands, int(self.probe.shank_ids[0]), dtype=np.int32)
            self._n_eff_bands = self.n_bands
            pad = max(self.overlap_ch, int(np.ceil(self.max_drift_um / self.pitch_um)) + 4)
            for b in range(self.n_bands):
                c_prim_lo, c_prim_hi = int(edges[b]), int(edges[b + 1])
                c_lo = max(0, c_prim_lo - pad)
                c_hi = min(self.n_channels, c_prim_hi + pad)
                u_ids = [u for u in range(self.n_units) if c_prim_lo <= int(self.unit_peak_ch0[u]) < c_prim_hi]
                if not u_ids:
                    continue
                ch_arr = np.arange(c_lo, c_hi, dtype=np.int32)
                sorter_b = ZeroBulkFinnySorter(
                    self.templates_0[u_ids, c_lo:c_hi, :],
                    pitch_um=self.pitch_um,
                    fs_hz=self.fs_hz,
                    detect_thresh_uv=self.detect_thresh_uv,
                    max_drift_um=self.max_drift_um,
                    enable_drift=self.enable_drift,
                    enable_peeling=self.enable_peeling,
                    owned_ch_range=(c_prim_lo - c_lo, c_prim_hi - c_lo),
                    lut_mode=self.lut_mode,
                    amp_bounds=self.amp_bounds,
                )
                self._band_specs.append((b, ch_arr, u_ids, sorter_b))
                self._band_uid_map[b] = u_ids
        else:
            pad_um = max(self.overlap_ch * self.pitch_um, self.max_drift_um + 4.0 * self.pitch_um)
            masks = self.probe.depth_band_masks(self.n_bands, pad_um=pad_um, per_shank=True)
            centers = []
            shanks = []
            for b, (owned_chs, padded_chs) in enumerate(masks):
                centers.append(float(np.mean(self.probe.y_um[owned_chs])) if len(owned_chs) > 0 else float(np.mean(self.probe.y_um)))
                shanks.append(int(self.probe.shank_ids[owned_chs[0]]) if len(owned_chs) > 0 else int(self.probe.shank_ids[0]))
                owned_set = set(owned_chs.tolist())
                u_ids = [u for u in range(self.n_units) if int(self.unit_peak_ch0[u]) in owned_set]
                if not u_ids or len(padded_chs) == 0:
                    continue
                sub_probe = ProbeGeometry(
                    x_um=self.probe.x_um[padded_chs],
                    y_um=self.probe.y_um[padded_chs],
                    shank_ids=self.probe.shank_ids[padded_chs],
                    name=f"{self.probe.name}_band{b}",
                )
                owned_mask = np.isin(padded_chs, owned_chs)
                sorter_b = ZeroBulkFinnySorter(
                    self.templates_0[np.ix_(u_ids, padded_chs, np.arange(self.tw))],
                    pitch_um=self.pitch_um,
                    fs_hz=self.fs_hz,
                    detect_thresh_uv=self.detect_thresh_uv,
                    max_drift_um=self.max_drift_um,
                    enable_drift=self.enable_drift,
                    enable_peeling=self.enable_peeling,
                    owned_ch_mask=owned_mask,
                    lut_mode=self.lut_mode,
                    probe=sub_probe,
                    amp_bounds=self.amp_bounds,
                )
                self._band_specs.append((b, padded_chs, u_ids, sorter_b))
                self._band_uid_map[b] = u_ids
            self._band_centers_y = np.array(centers, dtype=np.float64)
            self._band_shanks = np.array(shanks, dtype=np.int32)
            self._n_eff_bands = len(masks)
            self._stream_last_band_dz = np.zeros(self._n_eff_bands, dtype=np.float64)

        self._band_g2l_map: Dict[int, Dict[int, int]] = {
            b: {gu: idx for idx, gu in enumerate(u_ids)}
            for b, u_ids in self._band_uid_map.items()
        }
        self._dedup_nbr_cache: Dict[int, np.ndarray] = {}
        self._dedup_tmpl_cache: Dict[Tuple[int, int, int], Tuple[np.ndarray, int]] = {}
        self._interp_mat = np.zeros((self.n_channels, max(1, self._n_eff_bands)), dtype=np.float64)
        if self._single_sorter is None and self._n_eff_bands > 0:
            for c_i in range(self.n_channels):
                yi = float(self.probe.y_um[c_i])
                shk = int(self.probe.shank_ids[c_i])
                s_idx = np.flatnonzero(self._band_shanks == shk)
                if len(s_idx) == 0:
                    s_idx = np.arange(self._n_eff_bands, dtype=np.int32)
                bc = self._band_centers_y[s_idx]
                if len(s_idx) == 1:
                    self._interp_mat[c_i, int(s_idx[0])] = 1.0
                elif len(s_idx) == 2:
                    w1 = float(np.clip((yi - bc[0]) / max(1e-6, bc[1] - bc[0]), 0.0, 1.0))
                    self._interp_mat[c_i, int(s_idx[0])] = 1.0 - w1
                    self._interp_mat[c_i, int(s_idx[1])] = w1
                else:
                    b_hi = int(np.searchsorted(bc, yi))
                    if b_hi <= 0:
                        self._interp_mat[c_i, int(s_idx[0])] = 1.0
                    elif b_hi >= len(s_idx):
                        self._interp_mat[c_i, int(s_idx[-1])] = 1.0
                    else:
                        b_lo = b_hi - 1
                        w1 = float((yi - bc[b_lo]) / max(1e-6, bc[b_hi] - bc[b_lo]))
                        self._interp_mat[c_i, int(s_idx[b_lo])] = 1.0 - w1
                        self._interp_mat[c_i, int(s_idx[b_hi])] = w1

    def _interp_drift_field(self, band_drifts: np.ndarray) -> np.ndarray:
        return self._interp_mat @ band_drifts

    def _deduplicate_cross_band(
        self,
        rec_clean: np.ndarray,
        band_events: List[Tuple[int, int, int, np.ndarray, ZeroBulkFinnySorter]],
        band_drifts: np.ndarray,
    ) -> Tuple[List[Tuple[int, int]], int]:
        if len(band_events) <= 1:
            return [(t_s, u_g) for t_s, u_g, *_ in band_events], 0

        n_ch, n_t = rec_clean.shape
        hw = self.tw // 2
        refract = int(round(0.0020 * self.fs_hz))
        band_events.sort(key=lambda x: x[0])
        n_ev = len(band_events)
        kept = [True] * n_ev
        n_dropped = 0
        tmpl_cache = self._dedup_tmpl_cache
        dedup_rad = max(5.0 * self.pitch_um, 65.0)

        def _get_shifted_global_template(t_s: int, b_idx: int, ch_arr: np.ndarray, local_u: int, sorter_b: ZeroBulkFinnySorter) -> Tuple[np.ndarray, int]:
            dz = float(band_drifts[b_idx, min(n_t - 1, max(0, t_s))])
            gi = sorter_b._dz_to_gi(dz)
            key = (b_idx, local_u, gi)
            cached = tmpl_cache.get(key)
            if cached is not None:
                return cached
            w_sub, pk_loc = sorter_b._get_shifted_unit_template(local_u, dz)
            pk_g = int(ch_arr[int(pk_loc)])
            w_full = np.zeros((n_ch, self.tw), dtype=np.float64)
            w_full[ch_arr] = w_sub
            res = (w_full, pk_g)
            if len(tmpl_cache) >= 2048:
                tmpl_cache.clear()
            tmpl_cache[key] = res
            return res

        def _score_on_patch(patch: np.ndarray, w_full: np.ndarray, pk_g: int) -> Tuple[float, float, float]:
            chs = self._dedup_nbr_cache.get(pk_g)
            if chs is None:
                chs = (
                    np.arange(max(0, pk_g - 5), min(n_ch, pk_g + 6), dtype=np.int32)
                    if self._is_1d_linear
                    else self.probe.neighbors_within(pk_g, dedup_rad)
                )
                self._dedup_nbr_cache[pk_g] = chs
            wl, pl = w_full[chs], patch[chs]
            en = float(np.sum(wl * wl))
            if en < self._en_floor:
                return 0.0, 0.0, 0.0
            dot = float(np.sum(pl * wl))
            amp = dot / en
            if amp < self.amp_bounds[0] or amp > self.amp_bounds[1]:
                return 0.0, amp, en
            return 2.0 * dot - en, amp, en

        for i in range(n_ev):
            if not kept[i]:
                continue
            ti, ui, bi, chs_i, sb_i = band_events[i]
            for j in range(i + 1, n_ev):
                tj, uj, bj, chs_j, sb_j = band_events[j]
                if tj - ti > refract:
                    break
                if not kept[j]:
                    continue
                if ui == uj:
                    kept[j] = False
                    n_dropped += 1
                    continue
                if bi != bj and abs(tj - ti) <= max(4, int(round(0.000333 * self.fs_hz))):
                    if int(self.probe.shank_ids[self.unit_peak_ch0[ui]]) != int(self.probe.shank_ids[self.unit_peak_ch0[uj]]):
                        continue
                    if ti - hw < 0 or ti + hw + 1 > n_t or tj - hw < 0 or tj + hw + 1 > n_t:
                        continue
                    yi_est = float(self.probe.y_um[self.unit_peak_ch0[ui]]) + float(band_drifts[bi, min(n_t - 1, max(0, ti))])
                    yj_est = float(self.probe.y_um[self.unit_peak_ch0[uj]]) + float(band_drifts[bj, min(n_t - 1, max(0, tj))])
                    if abs(yi_est - yj_est) > 6.0 * self.pitch_um:
                        continue
                    lu_i = self._band_g2l_map[bi][ui]
                    lu_j = self._band_g2l_map[bj][uj]
                    w_i, pk_i = _get_shifted_global_template(ti, bi, chs_i, lu_i, sb_i)
                    w_j, pk_j = _get_shifted_global_template(tj, bj, chs_j, lu_j, sb_j)
                    if abs(float(self.probe.y_um[pk_i]) - float(self.probe.y_um[pk_j])) > 4.0 * self.pitch_um:
                        continue
                    win_lo = min(ti, tj) - hw
                    win_hi = max(ti, tj) + hw + 1
                    patch_win = rec_clean[:, win_lo:win_hi].copy()
                    pi_off, pj_off = ti - hw - win_lo, tj - hw - win_lo
                    obj_i, amp_i, en_i = _score_on_patch(patch_win[:, pi_off : pi_off + self.tw], w_i, pk_i)
                    obj_j, amp_j, en_j = _score_on_patch(patch_win[:, pj_off : pj_off + self.tw], w_j, pk_j)
                    if obj_i >= obj_j:
                        patch_win[:, pi_off : pi_off + self.tw] -= max(0.0, amp_i) * w_i
                        obj_j_res, amp_j_res, _ = _score_on_patch(patch_win[:, pj_off : pj_off + self.tw], w_j, pk_j)
                        if not (self.amp_bounds[0] <= amp_j_res <= self.amp_bounds[1] and obj_j_res > 0.25 * en_j):
                            kept[j] = False
                            n_dropped += 1
                    else:
                        patch_win[:, pj_off : pj_off + self.tw] -= max(0.0, amp_j) * w_j
                        obj_i_res, amp_i_res, _ = _score_on_patch(patch_win[:, pi_off : pi_off + self.tw], w_i, pk_i)
                        if not (self.amp_bounds[0] <= amp_i_res <= self.amp_bounds[1] and obj_i_res > 0.25 * en_i):
                            kept[i] = False
                            n_dropped += 1
                            break

        return [(band_events[k][0], band_events[k][1]) for k in range(n_ev) if kept[k]], n_dropped

    def _get_band_pool(self) -> Optional[ThreadPoolExecutor]:
        if len(self._band_specs) < 2:
            return None
        if self._band_pool is None:
            n_w = min(len(self._band_specs), max(2, os.cpu_count() or 2))
            self._band_pool = ThreadPoolExecutor(max_workers=n_w, thread_name_prefix="ephys_band")
        return self._band_pool

    def close(self) -> None:
        """Release background multi-band worker threads and native stream handles."""
        if self._band_pool is not None:
            self._band_pool.shutdown(wait=False)
            self._band_pool = None
        if self._single_sorter is not None and self._single_sorter._native_stream is not None:
            self._single_sorter._native_stream.close()
            self._single_sorter._native_stream = None
        for _, _, _, sb in self._band_specs:
            if sb._native_stream is not None:
                sb._native_stream.close()
                sb._native_stream = None

    def __enter__(self) -> "NonRigidFinnySorter":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass

    def reset_stream(self) -> None:
        """Reset all per-band stateful streaming sorters and cross-band deduplication buffers."""
        self._stream_last_unit_t = [-100000] * self.n_units
        self._stream_recent_events = []
        self._stream_work_tail = None
        self._stream_sample_offset = 0
        self._stream_last_band_dz = np.zeros(self._n_eff_bands, dtype=np.float64)
        if self._single_sorter is not None:
            self._single_sorter.reset_stream()
        for _, _, _, sb in self._band_specs:
            sb.reset_stream()

    def process_chunk(self, chunk_ch_t: np.ndarray, use_native: bool = True) -> Dict[str, object]:
        """Process one streaming chunk `(n_channels, n_chunk)` with persistent non-rigid drift & cross-band dedup."""
        t0 = time.perf_counter()
        rec_clean = np.asarray(chunk_ch_t, dtype=np.float64)
        if not np.all(np.isfinite(rec_clean)):
            rec_clean = np.where(np.isfinite(rec_clean), rec_clean, 0.0)
        n_ch, n_chunk = rec_clean.shape

        if self._single_sorter is not None:
            out = self._single_sorter.process_chunk(rec_clean, use_native=use_native)
            out["drift_field_um"] = np.tile(out["drift_trace_um"][None, :], (n_ch, 1))
            out["cross_band_dedup_dropped"] = 0
            return out
        if n_chunk == 0:
            return {
                "detected_spikes": [],
                "drift_trace_um": np.empty(0, dtype=np.float64),
                "drift_field_um": np.empty((n_ch, 0), dtype=np.float64),
                "band_drifts_um": np.empty((self._n_eff_bands, 0), dtype=np.float64),
                "wall_sec": round(time.perf_counter() - t0, 4),
                "realtime_factor": 0.0,
                "finny_refreshes": 0,
                "cross_band_dedup_dropped": 0,
                "extrapolated_units_1024ch": round(float(self.n_units) * (1024.0 / float(n_ch)), 1),
                "pj_per_mac_28nm_assumed": PJ_PER_MAC_28NM,
                "est_power_mw_1024ch_28nm": 0.0,
                "est_power_mw_1024ch_256u_norm_28nm": 0.0,
                "est_power_mw_1024ch_256u_quad_bound_28nm": 0.0,
                "est_afe_adc_power_mw_1024ch": round(1024.0 * (AFE_ADC_UW_PER_CH * 1e-3), 3),
                "est_total_implant_power_mw_1024ch": round(1024.0 * (AFE_ADC_UW_PER_CH * 1e-3), 3),
                "dense_power_mw_1024ch_28nm": round(256.0 * 11.0 * float(self.tw) * self.fs_hz * (PJ_PER_MAC_28NM * 1e-12) * 1e3, 1),
                "compute_reduction_vs_dense_x": 0.0,
                "sram_kb_1024ch": 0.0,
                "finny_lut_sram_mb_1024ch_local_int16": 0.0,
                "host_lut_ram_mb": 0.0,
                "lut_mode": self._band_specs[0][3].lut_mode if self._band_specs else self.lut_mode,
                "backend": "c11_stream" if use_native else "python_stream",
            }

        tail_cap = 2 * (self.tw // 2) + 8
        tail_len = 0 if self._stream_work_tail is None else int(self._stream_work_tail.shape[1])
        work_rec = rec_clean if self._stream_work_tail is None else np.hstack([self._stream_work_tail, rec_clean])
        work_origin = self._stream_sample_offset - tail_len
        work_len = work_rec.shape[1]

        band_drifts = np.zeros((self._n_eff_bands, n_chunk), dtype=np.float64)
        band_drifts_work = np.zeros((self._n_eff_bands, work_len), dtype=np.float64)
        band_events_local: List[Tuple[int, int, int, np.ndarray, ZeroBulkFinnySorter]] = []
        total_macs = 0
        total_refreshes = 0
        total_host_lut_mb = 0.0
        backend_used = "python_stream"

        from ._native import has_native_c11_stream

        run_parallel = bool(use_native and len(self._band_specs) >= 2 and has_native_c11_stream())
        if run_parallel:
            pool = self._get_band_pool()
            assert pool is not None
            futs = [
                pool.submit(sorter_b.process_chunk, rec_clean[ch_arr], True)
                for _, ch_arr, _, sorter_b in self._band_specs
            ]
            band_results = [f.result() for f in futs]
        else:
            band_results = [
                sorter_b.process_chunk(rec_clean[ch_arr], use_native=use_native)
                for _, ch_arr, _, sorter_b in self._band_specs
            ]

        for (b, ch_arr, u_ids, sorter_b), res_b in zip(self._band_specs, band_results):
            backend_used = str(res_b.get("backend", backend_used))
            band_drifts[b] = res_b["drift_trace_um"]
            if tail_len > 0:
                band_drifts_work[b, :tail_len] = self._stream_last_band_dz[b]
            band_drifts_work[b, tail_len:] = band_drifts[b]
            if n_chunk > 0:
                self._stream_last_band_dz[b] = float(band_drifts[b, -1])
            total_macs += sorter_b.total_macs
            total_refreshes += int(res_b["finny_refreshes"])
            total_host_lut_mb += float(res_b.get("host_lut_ram_mb", 0.0))
            for t_s, local_u in res_b["detected_spikes"]:
                t_loc = int(t_s) - work_origin
                if 0 <= t_loc < work_len:
                    band_events_local.append((t_loc, int(u_ids[local_u]), b, ch_arr, sorter_b))

        # Include recent boundary events from the prior chunk so spikes straddling a chunk edge
        # across adjacent bands are deduplicated seamlessly without re-emitting prior events.
        refract = int(round(0.0020 * self.fs_hz))
        prior_event_set = set()
        for t_prev, ug_prev, b_prev, chs_prev, sb_prev in self._stream_recent_events:
            t_loc_p = int(t_prev) - work_origin
            if 0 <= t_loc_p < work_len:
                band_events_local.append((t_loc_p, ug_prev, b_prev, chs_prev, sb_prev))
                prior_event_set.add((t_loc_p, ug_prev))

        # Full physics-based cross-band collision deduplication + cross-chunk refractory guard!
        dedup_local, n_cross_dropped = self._deduplicate_cross_band(work_rec, band_events_local, band_drifts_work)
        ev_meta_by_key = {(ev[0], ev[1]): ev for ev in band_events_local}
        deduped: List[Tuple[int, int]] = []
        new_recent: List[Tuple[int, int, int, np.ndarray, ZeroBulkFinnySorter]] = []
        n_ref_dropped = 0
        next_offset = self._stream_sample_offset + n_chunk
        for t_loc, ug in dedup_local:
            ts = int(t_loc) + work_origin
            if (t_loc, ug) in prior_event_set:
                if next_offset - ts <= refract:
                    ev = ev_meta_by_key.get((t_loc, ug))
                    if ev is not None:
                        new_recent.append((ts, ug, ev[2], ev[3], ev[4]))
                continue
            if abs(ts - self._stream_last_unit_t[ug]) < refract:
                n_ref_dropped += 1
                continue
            self._stream_last_unit_t[ug] = ts
            deduped.append((ts, ug))
            if next_offset - ts <= refract:
                ev = ev_meta_by_key.get((t_loc, ug))
                if ev is not None:
                    new_recent.append((ts, ug, ev[2], ev[3], ev[4]))

        self._stream_recent_events = new_recent
        keep_t = min(work_len, tail_cap)
        self._stream_work_tail = work_rec[:, work_len - keep_t :].copy()
        self._stream_sample_offset = next_offset
        n_dropped = n_cross_dropped + n_ref_dropped

        drift_field = self._interp_drift_field(band_drifts)
        wall_sec = time.perf_counter() - t0
        rec_sec = n_chunk / self.fs_hz
        macs_1024 = (total_macs / max(1e-6, rec_sec)) * (1024.0 / float(n_ch))
        extrap_u_1024 = float(self.n_units) * (1024.0 / float(n_ch))
        dense_1024 = 256.0 * 11.0 * float(self.tw) * self.fs_hz
        mw_28 = macs_1024 * (PJ_PER_MAC_28NM * 1e-12) * 1e3
        d_rat = 256.0 / max(1.0, extrap_u_1024)
        mw_28_256u = mw_28 * d_rat
        mw_28_256u_quad = mw_28 * (d_rat * d_rat)
        mw_afe = 1024.0 * (AFE_ADC_UW_PER_CH * 1e-3)
        mem_ref = self._band_specs[0][3].lut_memory_breakdown() if self._band_specs else {
            "active_template_sram_kb_1024ch": 341.0,
            "total_streaming_sram_kb_1024ch": 608.0,
            "finny_lut_sram_mb_1024ch_local_int16": 0.0,
        }
        return {
            "detected_spikes": deduped,
            "drift_trace_um": np.mean(band_drifts, axis=0),
            "drift_field_um": drift_field,
            "band_drifts_um": band_drifts,
            "wall_sec": round(wall_sec, 4),
            "realtime_factor": round(rec_sec / max(1e-6, wall_sec), 2),
            "finny_refreshes": total_refreshes,
            "cross_band_dedup_dropped": int(n_dropped),
            "extrapolated_units_1024ch": round(extrap_u_1024, 1),
            "pj_per_mac_28nm_assumed": PJ_PER_MAC_28NM,
            "est_power_mw_1024ch_28nm": round(mw_28, 3),
            "est_power_mw_1024ch_256u_norm_28nm": round(mw_28_256u, 3),
            "est_power_mw_1024ch_256u_quad_bound_28nm": round(mw_28_256u_quad, 3),
            "est_afe_adc_power_mw_1024ch": round(mw_afe, 3),
            "est_total_implant_power_mw_1024ch": round(mw_28 + mw_afe, 3),
            "dense_power_mw_1024ch_28nm": round(dense_1024 * (PJ_PER_MAC_28NM * 1e-12) * 1e3, 1),
            "compute_reduction_vs_dense_x": round(dense_1024 / max(1.0, macs_1024), 1),
            "sram_kb_1024ch": mem_ref["active_template_sram_kb_1024ch"],
            "total_streaming_sram_kb_1024ch": mem_ref["total_streaming_sram_kb_1024ch"],
            "finny_lut_sram_mb_1024ch_local_int16": mem_ref["finny_lut_sram_mb_1024ch_local_int16"],
            "host_lut_ram_mb": round(total_host_lut_mb, 2),
            "lut_mode": self._band_specs[0][3].lut_mode if self._band_specs else self.lut_mode,
            "backend": backend_used,
        }

    def sort_recording(self, recording: np.ndarray, use_native: bool = True) -> Dict[str, object]:
        t0 = time.perf_counter()
        rec_clean = np.asarray(recording, dtype=np.float64)
        if not np.all(np.isfinite(rec_clean)):
            rec_clean = np.where(np.isfinite(rec_clean), rec_clean, 0.0)
        n_ch, n_t = rec_clean.shape
        if self._single_sorter is not None:
            out = self._single_sorter.sort_recording(rec_clean, use_native=use_native)
            out["drift_field_um"] = np.tile(out["drift_trace_um"][None, :], (n_ch, 1))
            out["cross_band_dedup_dropped"] = 0
            return out

        band_drifts = np.zeros((self._n_eff_bands, n_t), dtype=np.float64)
        band_events: List[Tuple[int, int, int, np.ndarray, ZeroBulkFinnySorter]] = []
        total_macs = 0
        total_refreshes = 0
        total_host_lut_mb = 0.0
        backend_used = "python"

        from ._native import has_native_c11

        run_parallel = bool(use_native and len(self._band_specs) >= 2 and has_native_c11())
        if run_parallel:
            pool = self._get_band_pool()
            assert pool is not None
            futs = [
                pool.submit(sorter_b.sort_recording, rec_clean[ch_arr], True)
                for _, ch_arr, _, sorter_b in self._band_specs
            ]
            band_results = [f.result() for f in futs]
        else:
            band_results = [
                sorter_b.sort_recording(rec_clean[ch_arr], use_native=use_native)
                for _, ch_arr, _, sorter_b in self._band_specs
            ]

        for (b, ch_arr, u_ids, sorter_b), res_b in zip(self._band_specs, band_results):
            backend_used = str(res_b.get("backend", backend_used))
            band_drifts[b] = res_b["drift_trace_um"]
            total_macs += sorter_b.total_macs
            total_refreshes += int(res_b["finny_refreshes"])
            total_host_lut_mb += float(res_b.get("host_lut_ram_mb", 0.0))
            for t_s, local_u in res_b["detected_spikes"]:
                band_events.append((int(t_s), int(u_ids[local_u]), b, ch_arr, sorter_b))

        all_detected, n_dedup_dropped = self._deduplicate_cross_band(rec_clean, band_events, band_drifts)
        drift_field = self._interp_drift_field(band_drifts)

        wall_sec = time.perf_counter() - t0
        rec_sec = n_t / self.fs_hz
        macs_per_sec_1024 = (total_macs / max(1e-6, rec_sec)) * (1024.0 / float(n_ch))
        extrap_u_1024 = float(self.n_units) * (1024.0 / float(n_ch))
        dense_macs_1024 = 256.0 * 11.0 * float(self.tw) * self.fs_hz
        mw_28nm_1024 = macs_per_sec_1024 * (PJ_PER_MAC_28NM * 1e-12) * 1e3
        d_rat = 256.0 / max(1.0, extrap_u_1024)
        mw_28nm_1024_256u = mw_28nm_1024 * d_rat
        mw_28nm_1024_256u_quad = mw_28nm_1024 * (d_rat * d_rat)
        mw_afe_adc = 1024.0 * (AFE_ADC_UW_PER_CH * 1e-3)
        mem_ref = self._band_specs[0][3].lut_memory_breakdown() if self._band_specs else {
            "active_template_sram_kb_1024ch": 341.0,
            "total_streaming_sram_kb_1024ch": 608.0,
            "finny_lut_sram_mb_1024ch_local_int16": 0.0,
        }

        return {
            "detected_spikes": all_detected,
            "drift_trace_um": np.mean(band_drifts, axis=0),
            "drift_field_um": drift_field,
            "band_drifts_um": band_drifts,
            "wall_sec": round(wall_sec, 4),
            "realtime_factor": round(rec_sec / max(1e-6, wall_sec), 2),
            "finny_refreshes": total_refreshes,
            "cross_band_dedup_dropped": int(n_dedup_dropped),
            "extrapolated_units_1024ch": round(extrap_u_1024, 1),
            "pj_per_mac_28nm_assumed": PJ_PER_MAC_28NM,
            "est_power_mw_1024ch_28nm": round(mw_28nm_1024, 3),
            "est_power_mw_1024ch_256u_norm_28nm": round(mw_28nm_1024_256u, 3),
            "est_power_mw_1024ch_256u_quad_bound_28nm": round(mw_28nm_1024_256u_quad, 3),
            "est_afe_adc_power_mw_1024ch": round(mw_afe_adc, 3),
            "est_total_implant_power_mw_1024ch": round(mw_28nm_1024 + mw_afe_adc, 3),
            "dense_power_mw_1024ch_28nm": round(dense_macs_1024 * (PJ_PER_MAC_28NM * 1e-12) * 1e3, 1),
            "compute_reduction_vs_dense_x": round(dense_macs_1024 / max(1.0, macs_per_sec_1024), 1),
            "sram_kb_1024ch": mem_ref["active_template_sram_kb_1024ch"],
            "total_streaming_sram_kb_1024ch": mem_ref["total_streaming_sram_kb_1024ch"],
            "finny_lut_sram_mb_1024ch_local_int16": mem_ref["finny_lut_sram_mb_1024ch_local_int16"],
            "host_lut_ram_mb": round(total_host_lut_mb, 2),
            "lut_mode": self._band_specs[0][3].lut_mode if self._band_specs else self.lut_mode,
            "backend": backend_used,
        }


def _split_channel_snippets_pca(
    snips: np.ndarray,
    min_spikes: int,
    max_clusters: int,
    merge_corr: float,
) -> List[Tuple[int, np.ndarray]]:
    """Separate multiple neurons peaking on the same electrode via SVD-PCA + deterministic k-means."""
    n_sp = snips.shape[0]
    if n_sp < 2 * min_spikes or max_clusters < 2:
        return [(n_sp, np.median(snips, axis=0))]
    X = snips.reshape(n_sp, -1)
    Xc = X - X.mean(axis=0, keepdims=True)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    k_pc = min(3, U.shape[1])
    Z = U[:, :k_pc] * S[:k_pc][None, :]

    best_clusters = [(n_sp, np.median(snips, axis=0))]
    for k in range(2, min(max_clusters, n_sp // min_spikes) + 1):
        # Deterministic farthest-point seeding in PC space
        idx_seeds = [int(np.argmax(np.linalg.norm(Z, axis=1)))]
        for _ in range(1, k):
            d2 = np.min([np.sum((Z - Z[s]) ** 2, axis=1) for s in idx_seeds], axis=0)
            idx_seeds.append(int(np.argmax(d2)))
        centers = Z[idx_seeds].copy()
        labels = np.zeros(n_sp, dtype=np.int32)
        for _ in range(15):
            dists = np.sum((Z[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            new_labels = np.argmin(dists, axis=1).astype(np.int32)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for ci in range(k):
                m_ci = labels == ci
                if np.any(m_ci):
                    centers[ci] = Z[m_ci].mean(axis=0)
        groups = [snips[labels == ci] for ci in range(k) if int(np.sum(labels == ci)) >= min_spikes]
        if len(groups) < 2:
            continue
        meds = [np.median(g, axis=0) for g in groups]
        # Accept split only if every pair of discovered waveforms is genuinely distinct
        distinct = True
        for i in range(len(meds)):
            ni = max(1e-6, float(np.linalg.norm(meds[i])))
            for j in range(i + 1, len(meds)):
                nj = max(1e-6, float(np.linalg.norm(meds[j])))
                if float(np.sum(meds[i] * meds[j]) / (ni * nj)) >= merge_corr:
                    distinct = False
                    break
            if not distinct:
                break
        if distinct:
            best_clusters = [(int(len(g)), m) for g, m in zip(groups, meds)]
    return best_clusters


def extract_templates_cold_start(
    recording: np.ndarray,
    template_samples: int = 31,
    thresh_sigma: float = 5.5,
    min_spikes_per_unit: int = 5,
    max_units: int = 32,
    patch_half_ch: int = 5,
    merge_corr: float = 0.88,
    cluster_per_channel: bool = False,
    max_clusters_per_channel: int = 3,
    fs_hz: float = 30_000.0,
    probe: Optional[ProbeGeometry] = None,
    detect_polarity: str = "negative",
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Cold-start template bootstrapper with optional 2D ProbeGeometry, multi-polarity & per-channel PCA clustering.

    Args:
      detect_polarity: `"negative"` (standard somatic troughs), `"positive"` (axonal/inverted), or `"both"`.
      probe: Optional 2D/multi-shank `ProbeGeometry` so spatial masking & deduplication respect true shank/distance.
    """
    if detect_polarity not in ("negative", "positive", "both"):
        raise ValueError(f"detect_polarity must be 'negative', 'positive', or 'both', got {detect_polarity!r}")
    rec = np.asarray(recording, dtype=np.float64)
    if not np.all(np.isfinite(rec)):
        rec = np.where(np.isfinite(rec), rec, 0.0)
    n_ch, n_t = rec.shape
    tw = int(template_samples)
    if tw % 2 == 0:
        tw += 1
    hw = tw // 2
    if n_t < tw + 20:
        return np.zeros((0, n_ch, tw), dtype=np.float64), {"n_units": 0, "spike_counts": []}

    mad = np.median(np.abs(rec[:, :: max(1, n_t // 20000)]), axis=1) * 1.4826
    mad = np.maximum(1e-3, mad)
    refract_samp = max(8, int(round(0.00067 * fs_hz)))
    use_2d = probe is not None and not probe.is_1d_uniform_linear
    pitch = float(probe.effective_y_pitch_um) if probe is not None else 20.0
    local_r = max(2.2 * pitch, 45.0)
    patch_r = max(float(patch_half_ch) * pitch, 65.0)

    raw_clusters: List[Tuple[int, int, np.ndarray]] = []
    for c0 in range(n_ch):
        tr = rec[c0]
        thr_abs = float(thresh_sigma) * float(mad[c0])
        if use_2d and probe is not None:
            nbr_local = probe.neighbors_within(c0, local_r)
            nbr_patch = probe.neighbors_within(c0, patch_r)
        else:
            nbr_local = np.arange(max(0, c0 - 2), min(n_ch, c0 + 3), dtype=np.int32)
            nbr_patch = np.arange(max(0, c0 - patch_half_ch), min(n_ch, c0 + patch_half_ch + 1), dtype=np.int32)
        c0_loc_pos = int(np.flatnonzero(nbr_local == c0)[0]) if np.any(nbr_local == c0) else 0

        if detect_polarity == "negative":
            cross = np.flatnonzero(tr[hw + 6 : n_t - hw - 6] < -thr_abs) + (hw + 6)
        elif detect_polarity == "positive":
            cross = np.flatnonzero(tr[hw + 6 : n_t - hw - 6] > thr_abs) + (hw + 6)
        else:
            cross = np.flatnonzero(np.abs(tr[hw + 6 : n_t - hw - 6]) > thr_abs) + (hw + 6)

        snips: List[np.ndarray] = []
        next_ok = hw + 6
        for k_v in cross:
            k = int(k_v)
            if k < next_ok:
                continue
            seg_pk = tr[k - 4 : min(n_t - hw - 1, k + 8)]
            if detect_polarity == "negative":
                t_pk = k - 4 + int(np.argmin(seg_pk))
                is_dom = int(np.argmin(rec[nbr_local, t_pk])) == c0_loc_pos
            elif detect_polarity == "positive":
                t_pk = k - 4 + int(np.argmax(seg_pk))
                is_dom = int(np.argmax(rec[nbr_local, t_pk])) == c0_loc_pos
            else:
                t_pk = k - 4 + int(np.argmax(np.abs(seg_pk)))
                is_dom = int(np.argmax(np.abs(rec[nbr_local, t_pk]))) == c0_loc_pos
            if is_dom:
                snips.append(rec[:, t_pk - hw : t_pk + hw + 1])
            next_ok = t_pk + refract_samp
        if len(snips) >= int(min_spikes_per_unit):
            arr_snips = np.stack(snips, axis=0)
            mask = np.zeros(n_ch, dtype=bool)
            mask[nbr_patch] = True
            arr_snips[:, ~mask, :] = 0.0
            if cluster_per_channel:
                sub = _split_channel_snippets_pca(arr_snips, int(min_spikes_per_unit), int(max_clusters_per_channel), float(merge_corr))
                for cnt, med in sub:
                    raw_clusters.append((c0, cnt, med))
            else:
                raw_clusters.append((c0, len(snips), np.median(arr_snips, axis=0)))

    raw_clusters.sort(key=lambda x: -float(np.max(np.abs(x[2][x[0]]))))
    kept: List[Tuple[int, int, np.ndarray]] = []
    for c0, cnt, tmpl in raw_clusters:
        if len(kept) >= int(max_units):
            break
        nrm = float(np.linalg.norm(tmpl))
        if nrm < 1e-6:
            continue
        is_dup = False
        for kc, _, ktmpl in kept:
            if use_2d and probe is not None:
                is_near = (
                    int(probe.shank_ids[kc]) == int(probe.shank_ids[c0])
                    and float(np.hypot(probe.x_um[kc] - probe.x_um[c0], probe.y_um[kc] - probe.y_um[c0])) <= local_r
                )
            else:
                is_near = abs(kc - c0) <= 2
            if is_near:
                corr = float(np.sum(tmpl * ktmpl) / (nrm * max(1e-6, float(np.linalg.norm(ktmpl)))))
                if corr >= float(merge_corr):
                    is_dup = True
                    break
        if not is_dup:
            kept.append((c0, cnt, tmpl))

    kept.sort(key=lambda x: x[0])
    if not kept:
        return np.zeros((0, n_ch, tw), dtype=np.float64), {"n_units": 0, "spike_counts": []}
    tmpls = np.stack([t for _, _, t in kept], axis=0)
    return tmpls, {
        "n_units": len(kept),
        "peak_channels": [c for c, _, _ in kept],
        "spike_counts": [cnt for _, cnt, _ in kept],
    }


def adapt_templates_ema(
    templates_0: np.ndarray,
    recording_ch_t: np.ndarray,
    detected_spikes: List[Tuple[int, int]],
    *,
    alpha: float = 0.02,
    min_corr: float = 0.80,
    amp_bounds: Tuple[float, float] = (0.70, 1.35),
    isolation_samples: int = 24,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Opt-in slow-EMA template waveform adaptation for chronic non-rigid waveform remodeling (v0.2.0).

    Updates each unit's template strictly from isolated, high-correlation, amplitude-bounded
    matched spikes (`corr >= min_corr`, `amp in amp_bounds`, no neighboring spike within
    `isolation_samples`) so multi-unit overlaps and noise bursts NEVER poison templates.
    Returns `(adapted_templates, stats)` with per-unit update counts and waveform cosine drift.
    """
    tmpls = np.asarray(templates_0, dtype=np.float64).copy()
    rec = np.asarray(recording_ch_t, dtype=np.float64)
    n_u, n_ch, tw = tmpls.shape
    n_t = rec.shape[1]
    hw = tw // 2
    a = float(np.clip(alpha, 0.0, 0.5))
    if a <= 0.0 or len(detected_spikes) == 0:
        return tmpls, {"updates_per_unit": [0] * n_u, "waveform_cosine_vs_init": [1.0] * n_u}

    init_tmpls = tmpls.copy()
    sp_sorted = sorted((int(t), int(u)) for t, u in detected_spikes if 0 <= int(u) < n_u)
    times = np.array([t for t, _ in sp_sorted], dtype=np.int64)
    updates = [0] * n_u
    peak_t = [int(np.argmax(np.max(np.abs(tmpls[u]), axis=0))) for u in range(n_u)]

    for idx_s, (t_s, u_id) in enumerate(sp_sorted):
        # Skip temporally overlapping spikes so templates adapt only on clean isolated waveforms
        if idx_s > 0 and (t_s - int(times[idx_s - 1])) < isolation_samples:
            continue
        if idx_s + 1 < len(sp_sorted) and (int(times[idx_s + 1]) - t_s) < isolation_samples:
            continue
        c_t = t_s + (hw - peak_t[u_id])
        lo = c_t - hw
        hi = lo + tw
        if lo < 0 or hi > n_t:
            continue
        snip = rec[:, lo:hi]
        if not np.all(np.isfinite(snip)):
            continue
        cur = tmpls[u_id]
        en = float(np.sum(cur * cur))
        if en < 1e-6:
            continue
        # Restrict correlation & update to unit's active spatial support (prevents far-channel noise creep)
        ch_en = np.sum(cur * cur, axis=1)
        act_ch = ch_en >= (0.02 * float(np.max(ch_en)))
        dot = float(np.sum(snip[act_ch] * cur[act_ch]))
        amp = dot / en
        if not (amp_bounds[0] <= amp <= amp_bounds[1]):
            continue
        snip_en = float(np.sum(snip[act_ch] * snip[act_ch]))
        corr = dot / math.sqrt(max(1e-12, snip_en * en))
        if corr < min_corr:
            continue
        tmpls[u_id, act_ch, :] = (1.0 - a) * cur[act_ch, :] + a * snip[act_ch, :]
        updates[u_id] += 1

    cos_drift = []
    for u in range(n_u):
        n0 = float(np.linalg.norm(init_tmpls[u]))
        n1 = float(np.linalg.norm(tmpls[u]))
        cos_drift.append(float(np.sum(init_tmpls[u] * tmpls[u]) / max(1e-12, n0 * n1)))
    return tmpls, {"updates_per_unit": updates, "waveform_cosine_vs_init": cos_drift}


def unit_health_report(
    detected_spikes: List[Tuple[int, int]],
    n_units: int,
    n_samples: int,
    fs_hz: float = 30_000.0,
    expected_rates_hz: Optional[List[float]] = None,
    decay_ratio_thresh: float = 0.35,
) -> Dict[str, object]:
    """Chronic per-unit health telemetry flagging silent, dropped, or rate-decaying units (v0.2.0)."""
    dur_s = max(1e-6, float(n_samples) / float(fs_hz))
    half_t = n_samples // 2
    counts_early = np.zeros(n_units, dtype=np.int64)
    counts_late = np.zeros(n_units, dtype=np.int64)
    for t_s, u_id in detected_spikes:
        if 0 <= int(u_id) < n_units:
            if int(t_s) < half_t:
                counts_early[int(u_id)] += 1
            else:
                counts_late[int(u_id)] += 1

    units_info: List[Dict[str, object]] = []
    n_healthy = 0
    n_decay = 0
    n_silent = 0
    for u in range(n_units):
        c_e, c_l = int(counts_early[u]), int(counts_late[u])
        tot = c_e + c_l
        rate_hz = tot / dur_s
        r_e = c_e / (0.5 * dur_s)
        r_l = c_l / (0.5 * dur_s)
        ratio = (r_l / r_e) if r_e > 1e-6 else (1.0 if r_l == 0.0 else float("inf"))
        if tot == 0:
            status = "silent"
            n_silent += 1
        elif (c_e >= 4 and ratio < decay_ratio_thresh) or (
            expected_rates_hz is not None and u < len(expected_rates_hz) and expected_rates_hz[u] > 0.5 and rate_hz < decay_ratio_thresh * expected_rates_hz[u]
        ):
            status = "rate_decay"
            n_decay += 1
        else:
            status = "healthy"
            n_healthy += 1
        units_info.append({
            "unit_id": u,
            "total_spikes": tot,
            "rate_hz": round(rate_hz, 3),
            "early_rate_hz": round(r_e, 3),
            "late_rate_hz": round(r_l, 3),
            "late_to_early_ratio": round(ratio, 3) if math.isfinite(ratio) else None,
            "status": status,
        })
    return {
        "duration_s": round(dur_s, 3),
        "n_units": int(n_units),
        "n_healthy": n_healthy,
        "n_rate_decay": n_decay,
        "n_silent": n_silent,
        "units": units_info,
    }
