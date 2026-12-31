"""Stage 1 Core Operators: Physics-First Closed-Loop Stimulation Artifact Erasure.

Separates nonlinear, pulse-varying Randles / Constant-Phase-Element (CPE) / Warburg
electrochemical relaxation tails from localized biphasic action potentials on a single pulse
with zero training and zero multi-trial buffer:
  - `JointWarburgSparseEraser`: Signed biphasic Warburg exponential manifold + Huber-IRLS +
    fs-scaled 2nd-difference curvature spike masking (preserves time-locked evoked spikes;
    auto-dispatches to compiled C11/OpenMP).
  - `BiphasicWarburgEraser`: Signed biphasic Warburg Huber-IRLS without outer curvature peeling.
  - `WarburgBernsteinEraser`: Completely-monotone non-negative NNLS cone projector.

Latency & Memory Contract:
  - Algorithmic latency is one post-pulse window fill (`window_samples / fs_hz`, e.g., 2.6 ms
    for 78 samples @ 30 kHz) plus compute time.
  - Persistent per-channel state is 492 B; actual C11 default stack buffer is 20.5 KB
    (`EPHYS_STACK_MAX_L=512`, `double`), configurable at compile time via `-DEPHYS_STACK_MAX_L`.

Synthetic simulators, baselines, and evaluators live in `ephys_ops.benchmarks.artifact_sim`
and are re-exported here for backward compatibility.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import nnls

# Backward-compatible re-exports from benchmarks layer
from .benchmarks.artifact_sim import (
    StimArtifactConfig,
    baseline_ema_template_online,
    baseline_eraasr_full_3stage,
    baseline_eraasr_pca,
    baseline_eraasr_upsampled_3stage,
    baseline_highpass_butter,
    baseline_median_template,
    baseline_salpa,
    baseline_smarta_online,
    baseline_smarta_plus_online,
    detect_spikes_mad,
    evaluate_artifact_removal,
    generate_pink_noise,
    make_biphasic_spike,
    run_stim_artifact_benchmark,
    simulate_closed_loop_stim_dataset,
)


def _detect_desaturation_idx(
    trace: np.ndarray,
    rail_uv: Optional[float] = 3000.0,
    margin: int = 2,
) -> int:
    """Detect first unsaturated sample index + recovery margin for a single trace.

    Handles both leading-edge saturation and delayed/biphasic rail plateaus (where the
    signal briefly crosses zero during the interphase gap before hitting the opposite rail).
    When `rail_uv` is provided, treats `|x| >= 0.96 * rail_uv` as saturated.
    When `rail_uv is None`, uses zero-parameter flat-top plateau detection to infer the
    hardware ADC rail automatically (safe across MaxWell +/-1650 uV, NP +/-625-1250 uV,
    and Intan +/-6390 uV without hardcoding amplifier gain).
    """
    n_t = len(trace)
    if n_t == 0:
        return 0
    arr = np.asarray(trace, dtype=np.float64)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return max(0, n_t - 1)
    first_fin = int(np.flatnonzero(finite)[0])

    if rail_uv is None:
        abs_fin = np.abs(arr[finite])
        peak_abs = float(np.max(abs_fin))
        robust_sigma = 1.4826 * float(np.median(abs_fin))
        # Require a realistic amplifier-rail amplitude floor so normal int16-quantized spikes
        # (e.g. -250 to -450 uV on Neuropixels) with 2 repeated trough samples never false-trigger.
        min_rail_uv = max(500.0, 20.0 * robust_sigma)
        if peak_abs < min_rail_uv:
            return min(max(0, n_t - 1), first_fin + (int(margin) if first_fin > 0 else 0))
        near_peak = finite & (np.abs(arr) >= 0.96 * peak_abs)
        # Detect flat-topped clipped plateau (consecutive same-polarity samples stuck at the rail).
        # Require >= 3 flat samples (or >= 2 on high-voltage >= 1200 uV rails).
        min_run = 2 if peak_abs >= 1200.0 else 3
        tol = max(1e-3, 1e-4 * peak_abs)
        sat_rail = np.zeros(n_t, dtype=bool)
        run_start = -1
        for i in range(n_t):
            if near_peak[i]:
                if run_start < 0:
                    run_start = i
                elif abs(float(arr[i]) - float(arr[i - 1])) > tol or (float(arr[i]) * float(arr[i - 1]) < 0.0):
                    if i - run_start >= min_run:
                        sat_rail[run_start:i] = True
                    run_start = i
            else:
                if run_start >= 0:
                    if i - run_start >= min_run:
                        sat_rail[run_start:i] = True
                    run_start = -1
        if run_start >= 0 and (n_t - run_start) >= min_run:
            sat_rail[run_start:n_t] = True
    else:
        sat_rail = finite & (np.abs(arr) >= 0.96 * float(rail_uv))

    if np.any(sat_rail):
        last_sat = int(np.flatnonzero(sat_rail)[-1])
        return min(max(0, n_t - 1), max(first_fin, last_sat + 1) + int(margin))
    return min(max(0, n_t - 1), first_fin + (int(margin) if first_fin > 0 else 0))


class WarburgBernsteinEraser:
    """0-Parameter Completely-Monotone Warburg/CPE Cone Projector with Huber-IRLS."""

    def __init__(
        self,
        fs_hz: float = 30_000.0,
        n_modes: int = 12,
        tau_min_ms: float = 0.12,
        tau_max_ms: float = 40.0,
        huber_delta_uv: float = 32.0,
        n_irls_iters: int = 3,
        ridge_eps: float = 1e-4,
        use_huber: bool = True,
    ) -> None:
        self.fs_hz = float(fs_hz)
        self.n_modes = int(n_modes)
        self.taus_ms = np.geomspace(tau_min_ms, tau_max_ms, self.n_modes)
        self.huber_delta_uv = float(huber_delta_uv)
        self.n_irls_iters = int(n_irls_iters)
        self.ridge_eps = float(ridge_eps)
        self.use_huber = bool(use_huber)
        self._basis_cache: Dict[int, np.ndarray] = {}

    def memory_bytes(self) -> int:
        return int((self.n_modes + (self.n_modes + 1) ** 2 + 2 * self.n_modes) * 4)

    def _get_basis(self, length: int) -> np.ndarray:
        if length not in self._basis_cache:
            t_ms = np.arange(length, dtype=np.float64) * (1000.0 / self.fs_hz)
            Phi_exp = np.exp(-t_ms[:, None] / self.taus_ms[None, :])
            ones = np.ones((length, 1), dtype=np.float64)
            self._basis_cache[length] = np.hstack([Phi_exp, ones, -ones])
        return self._basis_cache[length]

    def erase_single_trace(
        self,
        trace: np.ndarray,
        rail_uv: float = 3000.0,
        sat_idx: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        n_t = len(trace)
        if sat_idx is None:
            sat_idx = _detect_desaturation_idx(trace, rail_uv=rail_uv, margin=2)
        sat_idx = min(max(0, int(sat_idx)), n_t - 1)

        seg_raw = np.asarray(trace[sat_idx:], dtype=np.float64)
        L = len(seg_raw)
        if L < self.n_modes + 4:
            return np.zeros(n_t, dtype=np.float64), np.where(np.isfinite(trace), np.asarray(trace, dtype=np.float64), 0.0)

        fin = np.isfinite(seg_raw)
        if int(np.sum(fin)) < self.n_modes + 4:
            return np.zeros(n_t, dtype=np.float64), np.where(np.isfinite(trace), np.asarray(trace, dtype=np.float64), 0.0)
        seg = np.where(fin, seg_raw, 0.0)

        early_fin = seg[: min(12, L)][fin[: min(12, L)]]
        late_fin = seg[int(0.6 * L) :][fin[int(0.6 * L) :]]
        early_val = float(np.median(early_fin)) if len(early_fin) > 0 else 0.0
        late_val = float(np.median(late_fin)) if len(late_fin) > 0 else 0.0
        sign = 1.0 if (early_val - late_val) >= 0.0 else -1.0
        y = sign * seg
        Phi = self._get_basis(L)
        K_tot = Phi.shape[1]

        reg_diag = np.full(K_tot, self.ridge_eps, dtype=np.float64)
        reg_diag[-2:] = 1e-3

        w = fin.astype(np.float64)
        c = np.zeros(K_tot, dtype=np.float64)
        n_iters = self.n_irls_iters if self.use_huber else 1

        for it in range(n_iters):
            Phi_w = Phi * w[:, None]
            G = Phi_w.T @ Phi
            G[np.diag_indices(K_tot)] += reg_diag
            rhs = Phi_w.T @ y
            L_chol = np.linalg.cholesky(G)
            z = np.linalg.solve(L_chol, rhs)
            c, _ = nnls(L_chol.T, z)

            res = np.where(fin, y - Phi @ c, 0.0)
            if not self.use_huber or it == n_iters - 1:
                break
            mad = float(np.median(np.abs(res[fin]))) * 1.4826
            delta = max(self.huber_delta_uv, 2.2 * mad)
            abs_r = np.abs(res)
            w = np.where(fin, np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-8)), 0.0)
            w[: min(6, L)] = np.where(fin[: min(6, L)], np.maximum(w[: min(6, L)], 0.5), 0.0)

        est_seg = sign * (Phi @ c)
        est_art = np.where(np.isfinite(trace), np.asarray(trace, dtype=np.float64), 0.0)
        est_art[sat_idx:] = est_seg
        cleaned = np.zeros(n_t, dtype=np.float64)
        cleaned[sat_idx:] = np.where(fin, seg - est_seg, 0.0)
        return cleaned, est_art


class BiphasicWarburgEraser:
    """Online 0-Parameter Signed Biphasic Warburg-Bernstein Huber-IRLS Artifact Eraser."""

    def __init__(
        self,
        fs_hz: float = 30_000.0,
        n_modes: int = 8,
        tau_min_ms: float = 0.16,
        tau_max_ms: float = 10.0,
        huber_delta_uv: float = 18.0,
        n_irls_iters: int = 6,
        ridge_eps: float = 5e-3,
    ) -> None:
        self.fs_hz = float(fs_hz)
        self.n_modes = int(n_modes)
        self.taus_ms = np.geomspace(tau_min_ms, tau_max_ms, self.n_modes)
        self.tau_min_ms = float(tau_min_ms)
        self.huber_delta_uv = float(huber_delta_uv)
        self.n_irls_iters = int(n_irls_iters)
        self.ridge_eps = float(ridge_eps)
        self._basis_cache: Dict[int, np.ndarray] = {}

    def memory_bytes(self) -> int:
        k = self.n_modes + 1
        return int((self.n_modes + k * k + 2 * k) * 4)

    def _get_basis(self, length: int) -> np.ndarray:
        if length not in self._basis_cache:
            t_ms = np.arange(length, dtype=np.float64) * (1000.0 / self.fs_hz)
            self._basis_cache[length] = np.hstack(
                [np.exp(-t_ms[:, None] / self.taus_ms[None, :]), np.ones((length, 1), dtype=np.float64)]
            )
        return self._basis_cache[length]

    def erase_single_trace(
        self,
        trace: np.ndarray,
        sat_idx: Optional[int] = 22,
        rail_uv: Optional[float] = 3000.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        n_t = len(trace)
        if sat_idx is None:
            sat_idx = _detect_desaturation_idx(trace, rail_uv=rail_uv, margin=2)
        sat_idx = min(max(0, int(sat_idx)), n_t - 1)
        y_raw = np.asarray(trace[sat_idx:], dtype=np.float64)
        L = len(y_raw)
        if L < self.n_modes + 3:
            return np.zeros(n_t, dtype=np.float64), np.where(np.isfinite(trace), np.asarray(trace, dtype=np.float64), 0.0)
        fin = np.isfinite(y_raw)
        if int(np.sum(fin)) < self.n_modes + 3:
            return np.zeros(n_t, dtype=np.float64), np.where(np.isfinite(trace), np.asarray(trace, dtype=np.float64), 0.0)
        y = np.where(fin, y_raw, 0.0)

        A = self._get_basis(L)
        reg_diag = np.r_[self.ridge_eps * (self.tau_min_ms / self.taus_ms) ** 0.75, 1e-6]
        R_mat = np.diag(reg_diag)

        w_irls = fin.astype(np.float64)
        c = np.zeros(A.shape[1], dtype=np.float64)
        for _ in range(self.n_irls_iters):
            Aw = A * w_irls[:, None]
            c = np.linalg.solve(Aw.T @ A + R_mat, Aw.T @ y)
            res = np.where(fin, y - A @ c, 0.0)
            mad = float(np.median(np.abs(res[fin]))) * 1.4826 + 1e-6
            delta = max(self.huber_delta_uv, 2.2 * mad)
            abs_r = np.abs(res)
            w_irls = np.where(fin, np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-9)), 0.0)

        est_seg = A @ c
        est_art = np.where(np.isfinite(trace), np.asarray(trace, dtype=np.float64), 0.0)
        est_art[sat_idx:] = est_seg
        cleaned = np.zeros(n_t, dtype=np.float64)
        cleaned[sat_idx:] = np.where(fin, y - est_seg, 0.0)
        return cleaned, est_art


class JointWarburgSparseEraser:
    """Single-Pulse Biphasic Warburg + Sparse Curvature Spike-Mask Peeling Artifact Eraser.

    Preserves strictly time-locked evoked spikes and adapts on a single pulse with zero
    multi-trial buffer. Supports fixed or per-channel auto-desaturation (`sat_idx=None`),
    sampling-rate-scaled curvature masking, and continuous baseline-preserving pulse stitching
    (`erase_continuous_pulses`) to prevent edge discontinuities on broadband/LFP recordings.
    """

    def __init__(
        self,
        fs_hz: float = 30_000.0,
        n_modes: int = 8,
        tau_min_ms: float = 0.16,
        tau_max_ms: float = 10.0,
        huber_delta_uv: float = 16.0,
        n_outer_peel: int = 3,
        n_irls_iters: int = 4,
        ridge_eps: float = 4e-3,
        mask_half_samples: Optional[int] = None,
        spike_mad_thresh: float = 3.5,
        ringing_freqs_hz: Sequence[float] = (),
        ringing_tau_ms: float = 1.0,
    ) -> None:
        self.fs_hz = float(fs_hz)
        self.n_modes = int(n_modes)
        self.taus_ms = np.geomspace(tau_min_ms, tau_max_ms, self.n_modes)
        self.tau_min_ms = float(tau_min_ms)
        self.huber_delta_uv = float(huber_delta_uv)
        self.n_outer_peel = int(n_outer_peel)
        self.n_irls_iters = int(n_irls_iters)
        self.ridge_eps = float(ridge_eps)
        self.mask_half_samples = (
            max(2, int(np.floor(5.0 * self.fs_hz / 30_000.0 + 0.5)))
            if mask_half_samples is None
            else int(mask_half_samples)
        )
        self.spike_mad_thresh = float(spike_mad_thresh)
        self.ringing_freqs_hz = tuple(float(f) for f in ringing_freqs_hz if float(f) > 0.0)
        self.ringing_tau_ms = max(0.05, float(ringing_tau_ms))
        self._curv_lag = max(2, int(np.floor(4.0 * self.fs_hz / 30_000.0 + 0.5)))
        self._basis_cache: Dict[int, np.ndarray] = {}

    def memory_bytes(self) -> int:
        """Persistent per-channel state SRAM in bytes (excludes transient IRLS window scratch)."""
        n_basis_modes = self.n_modes + 2 * len(self.ringing_freqs_hz)
        k = n_basis_modes + 1
        return int((n_basis_modes + k * k + 2 * k) * 4 + 64)

    def memory_breakdown_bytes(self, window_samples: int = 78, sat_idx: int = 22) -> Dict[str, int]:
        """Transparent breakdown of persistent state, actual C11 default stack, and f32 MCU scratch.

        Note: Because `cond(A^T A + R) ~ 1.3e6` on short 2.6 ms windows, embedded MCU ports
        should accumulate the tiny `(n_basis_modes+1)^2` normal matrix in `float64`
        (`normal_eq_f64_bytes`, 648 B for 8 modes) or use Givens QR rather than pure `float32`
        normal equations.
        """
        L = max(0, int(window_samples) - int(sat_idx))
        n_basis_modes = self.n_modes + 2 * len(self.ringing_freqs_hz)
        persistent = self.memory_bytes()
        scratch_f64 = 5 * L * 8 + L
        scratch_f32_mcu = 5 * L * 4 + L
        normal_eq_f64 = ((n_basis_modes + 1) ** 2) * 8
        c11_default_stack_bytes = 5 * 512 * 8 + 512  # EPHYS_STACK_MAX_L=512 default in csrc/ephys_artifact.c
        return {
            "persistent_state_bytes": persistent,
            "normal_eq_f64_bytes": normal_eq_f64,
            "working_scratch_bytes_f64": scratch_f64,
            "working_scratch_bytes_f32_mcu": scratch_f32_mcu,
            "c11_default_stack_bytes": c11_default_stack_bytes,
            "total_sram_bytes_f64": persistent + scratch_f64,
            "total_sram_bytes_f32_mcu": persistent + scratch_f32_mcu,
            "window_post_blank_samples": L,
            "n_basis_modes": n_basis_modes,
        }

    def _get_basis(self, length: int) -> np.ndarray:
        if length not in self._basis_cache:
            t_ms = np.arange(length, dtype=np.float64) * (1000.0 / self.fs_hz)
            cols = [np.exp(-t_ms[:, None] / self.taus_ms[None, :])]
            if self.ringing_freqs_hz:
                env = np.exp(-t_ms / self.ringing_tau_ms)
                for f_hz in self.ringing_freqs_hz:
                    ang = 2.0 * np.pi * f_hz * (t_ms * 1e-3)
                    cols.append((env * np.cos(ang))[:, None])
                    cols.append((env * np.sin(ang))[:, None])
            cols.append(np.ones((length, 1), dtype=np.float64))
            self._basis_cache[length] = np.hstack(cols)
        return self._basis_cache[length]

    def _reg_diag(self) -> np.ndarray:
        base = self.ridge_eps * (self.tau_min_ms / self.taus_ms) ** 0.75
        if self.ringing_freqs_hz:
            ring_reg = np.full(2 * len(self.ringing_freqs_hz), self.ridge_eps, dtype=np.float64)
            return np.r_[base, ring_reg, 1e-6]
        return np.r_[base, 1e-6]

    def _c_params(self):
        from ._native import CArtifactParams

        return CArtifactParams(
            fs_hz=float(self.fs_hz),
            n_modes=int(self.n_modes),
            tau_min_ms=float(self.tau_min_ms),
            tau_max_ms=float(self.taus_ms[-1]),
            huber_delta_uv=float(self.huber_delta_uv),
            n_outer_peel=int(self.n_outer_peel),
            n_irls_iters=int(self.n_irls_iters),
            ridge_eps=float(self.ridge_eps),
            mask_half_samples=int(self.mask_half_samples),
            spike_mad_thresh=float(self.spike_mad_thresh),
        )

    def erase_single_trace(
        self,
        trace: np.ndarray,
        sat_idx: Optional[int] = 22,
        use_native: bool = False,
        rail_uv: Optional[float] = 3000.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        n_t = len(trace)
        if sat_idx is None:
            sat_idx = _detect_desaturation_idx(trace, rail_uv=rail_uv, margin=2)
        sat_idx = min(max(0, int(sat_idx)), n_t - 1)
        if use_native and not self.ringing_freqs_hz:
            from ._native import has_native_c11, native_erase_single_f32

            if has_native_c11():
                c_res = native_erase_single_f32(self._c_params(), np.asarray(trace, dtype=np.float32), sat_idx)
                if c_res is not None:
                    return c_res

        y_raw = np.asarray(trace[sat_idx:], dtype=np.float64)
        L = len(y_raw)
        n_basis_modes = self.n_modes + 2 * len(self.ringing_freqs_hz)
        if L < n_basis_modes + 4:
            return np.zeros(n_t, dtype=np.float64), np.where(np.isfinite(trace), np.asarray(trace, dtype=np.float64), 0.0)

        fin = np.isfinite(y_raw)
        n_fin = int(np.sum(fin))
        if n_fin < n_basis_modes + 5:
            return np.zeros(n_t, dtype=np.float64), np.where(np.isfinite(trace), np.asarray(trace, dtype=np.float64), 0.0)
        y = np.where(fin, y_raw, 0.0)

        A = self._get_basis(L)
        reg_diag = self._reg_diag()
        R_mat = np.diag(reg_diag)

        spike_mask = fin.astype(np.float64)
        c = np.zeros(A.shape[1], dtype=np.float64)
        clag = self._curv_lag

        for outer in range(self.n_outer_peel):
            w_irls = spike_mask.copy()
            for _ in range(self.n_irls_iters):
                Aw = A * w_irls[:, None]
                c = np.linalg.solve(Aw.T @ A + R_mat, Aw.T @ y)
                res = np.where(fin, y - A @ c, 0.0)
                unm = (spike_mask > 0.5) & fin
                ref_r = res[unm] if int(np.sum(unm)) >= 12 else res[fin]
                mad = float(np.median(np.abs(ref_r))) * 1.4826 + 1e-6
                delta = max(self.huber_delta_uv, 2.0 * mad)
                abs_r = np.abs(res)
                w_hub = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-9))
                w_irls = np.where(fin, spike_mask * w_hub, 0.0)

            if outer == self.n_outer_peel - 1:
                break

            res = np.where(fin, y - A @ c, 0.0)
            curv = np.zeros(L, dtype=np.float64)
            mad_c = 10.0
            if L > 2 * clag:
                fin_curv = fin[clag:-clag] & fin[: -2 * clag] & fin[2 * clag :]
                curv_inner = np.where(fin_curv, np.abs(res[clag:-clag] - 0.5 * (res[: -2 * clag] + res[2 * clag :])), 0.0)
                curv[clag:-clag] = curv_inner
                if np.any(fin_curv):
                    mad_c = float(np.median(curv_inner[fin_curv])) * 1.4826 + 1e-6
            thr_c = max(self.huber_delta_uv * 1.8, self.spike_mad_thresh * mad_c)
            new_mask = fin.astype(np.float64)
            cand = np.where(curv[clag:-clag] > thr_c)[0] + clag if L > 2 * clag else np.empty(0, dtype=np.int64)
            if len(cand) > 0:
                hw = self.mask_half_samples
                for idx_c in cand:
                    lo = max(clag, int(idx_c) - hw)
                    hi = min(L, int(idx_c) + hw + 1)
                    new_mask[lo:hi] = np.where(fin[lo:hi], 0.08, 0.0)
            if float(np.sum(new_mask > 0.5)) >= 0.55 * float(n_fin):
                spike_mask = new_mask

        est_seg = A @ c
        est_art = np.where(np.isfinite(trace), np.asarray(trace, dtype=np.float64), 0.0)
        est_art[sat_idx:] = est_seg
        cleaned = np.zeros(n_t, dtype=np.float64)
        cleaned[sat_idx:] = np.where(fin, y - est_seg, 0.0)
        return cleaned, est_art

    def erase_array_pulse(
        self,
        traces_ch_t: np.ndarray,
        sat_idx: Optional[int] = 22,
        spatial_common_mode: bool = False,
        use_native: bool = True,
        rail_uv: Optional[float] = 3000.0,
    ) -> np.ndarray:
        """Online single-pulse multi-channel erasure (supports scalar or auto per-channel `sat_idx=None`)."""
        traces = np.asarray(traces_ch_t, dtype=np.float64)
        n_ch, n_t = traces.shape
        n_basis_modes = self.n_modes + 2 * len(self.ringing_freqs_hz)
        if sat_idx is None:
            # Per-channel auto-desaturation: supports explicit `rail_uv` (last-saturated sample, safe
            # for biphasic & delayed-onset pulses) or zero-param flat-top rail detection (`rail_uv=None`).
            if rail_uv is None:
                sat_chs = np.array(
                    [_detect_desaturation_idx(traces[ch], rail_uv=None, margin=2) for ch in range(n_ch)],
                    dtype=np.int32,
                )
            else:
                fin_m = np.isfinite(traces)
                has_fin = np.any(fin_m, axis=1)
                first_fin = np.where(has_fin, np.argmax(fin_m, axis=1), max(0, n_t - 1))
                sat_rail = fin_m & (np.abs(traces) >= 0.96 * float(rail_uv))
                has_sat = np.any(sat_rail, axis=1)
                last_sat = (n_t - 1) - np.argmax(sat_rail[:, ::-1], axis=1)
                sat_when_sat = np.minimum(max(0, n_t - 1), np.maximum(first_fin, last_sat + 1) + 2)
                sat_when_unsat = np.minimum(max(0, n_t - 1), first_fin + np.where(first_fin > 0, 2, 0))
                sat_chs = np.where(
                    has_fin,
                    np.where(has_sat, sat_when_sat, sat_when_unsat),
                    max(0, n_t - 1),
                ).astype(np.int32)

            if use_native and not self.ringing_freqs_hz:
                from ._native import has_native_c11, native_erase_array_perch_f32

                if has_native_c11():
                    c_out = native_erase_array_perch_f32(self._c_params(), traces, sat_chs, spatial_common_mode)
                    if c_out is not None:
                        return c_out

            out = np.zeros((n_ch, n_t), dtype=np.float64)
            for ch in range(n_ch):
                out[ch], _ = self.erase_single_trace(traces[ch], sat_idx=int(sat_chs[ch]), use_native=use_native)
            min_len = n_basis_modes + 4
            min_fin_ch = n_basis_modes + 5
            healthy = np.zeros(n_ch, dtype=bool)
            for ch in range(n_ch):
                s_c = int(sat_chs[ch])
                if (n_t - s_c) >= min_len and int(np.sum(np.isfinite(traces[ch, s_c:]))) >= min_fin_ch:
                    healthy[ch] = True
            if spatial_common_mode and int(np.sum(healthy)) >= 4 and n_t >= min_len:
                s_cm_min = int(np.min(sat_chs[healthy]))
                L_cm = n_t - s_cm_min
                if L_cm >= min_len:
                    cm = np.zeros(L_cm, dtype=np.float64)
                    cm_valid = np.zeros(L_cm, dtype=bool)
                    for t_rel in range(L_cm):
                        ta = s_cm_min + t_rel
                        elig = healthy & (sat_chs <= ta) & np.isfinite(traces[:, ta]) & np.isfinite(out[:, ta])
                        if int(np.sum(elig)) >= 4:
                            cm[t_rel] = float(np.median(out[elig, ta]))
                            cm_valid[t_rel] = True
                    if int(np.sum(cm_valid)) >= min_len:
                        A_cm = self._get_basis(L_cm)
                        reg_cm = np.diag(self._reg_diag())
                        A_v = A_cm[cm_valid]
                        coef_cm = np.linalg.solve(A_v.T @ A_v + reg_cm, A_v.T @ cm[cm_valid])
                        cm_smooth = A_cm @ coef_cm
                        for ch in np.flatnonzero(healthy):
                            s_c = int(sat_chs[ch])
                            rel_sl = slice(s_c - s_cm_min, L_cm)
                            v_mask = cm_valid[rel_sl] & np.isfinite(traces[ch, s_c:]) & np.isfinite(out[ch, s_c:])
                            if not np.any(v_mask):
                                continue
                            cs_sub = cm_smooth[rel_sl][v_mask]
                            denom_c = float(np.dot(cs_sub, cs_sub)) + 1e-9
                            if denom_c > 1.0:
                                alpha = float(np.clip(np.dot(out[ch, s_c:][v_mask], cs_sub) / denom_c, -2.5, 2.5))
                                seg_ch = out[ch, s_c:]
                                seg_ch[v_mask] -= alpha * cs_sub
            return out

        sat_idx = min(max(0, int(sat_idx)), n_t - 1)
        L = n_t - sat_idx
        if L < n_basis_modes + 4:
            return np.zeros((n_ch, n_t), dtype=np.float64)

        if use_native and not self.ringing_freqs_hz:
            from ._native import has_native_c11, native_erase_array_f32

            if has_native_c11():
                c_out = native_erase_array_f32(self._c_params(), traces, sat_idx, spatial_common_mode)
                if c_out is not None:
                    return c_out

        Y_raw = traces[:, sat_idx:]
        fin = np.isfinite(Y_raw)
        n_fin_ch = np.sum(fin, axis=1)
        valid_ch = n_fin_ch >= (n_basis_modes + 5)
        Y = np.where(fin, Y_raw, 0.0)
        A = self._get_basis(L)
        K = A.shape[1]
        reg_diag = self._reg_diag()
        R_mat = np.diag(reg_diag)[None, :, :]
        AA_flat = (A[:, :, None] * A[:, None, :]).reshape(L, K * K)

        spike_mask = fin.astype(np.float64)
        coef = np.zeros((n_ch, K), dtype=np.float64)
        any_nonfin = not bool(np.all(fin))
        clag = self._curv_lag

        for outer in range(self.n_outer_peel):
            w_irls = spike_mask.copy()
            unm = (spike_mask > 0.5) & fin
            row_has_mask = np.any(~unm, axis=1)
            any_masked = bool(np.any(row_has_mask))
            unm_ok = np.sum(unm, axis=1) >= 12

            for _ in range(self.n_irls_iters):
                G = (w_irls @ AA_flat).reshape(n_ch, K, K) + R_mat
                rhs = (w_irls * Y) @ A
                coef = np.linalg.solve(G, rhs[:, :, None])[..., 0]
                res = np.where(fin, Y - coef @ A.T, 0.0)
                abs_r = np.abs(res)
                mad = np.median(abs_r, axis=1)
                if any_masked or any_nonfin:
                    for ch_m in np.flatnonzero(row_has_mask | ~valid_ch):
                        if not valid_ch[ch_m]:
                            mad[ch_m] = 0.0
                        elif unm_ok[ch_m]:
                            mad[ch_m] = float(np.median(abs_r[ch_m, unm[ch_m]]))
                        else:
                            mad[ch_m] = float(np.median(abs_r[ch_m, fin[ch_m]]))
                mad = mad * 1.4826 + 1e-6
                delta = np.maximum(self.huber_delta_uv, 2.0 * mad)[:, None]
                w_hub = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-9))
                w_irls = np.where(fin, spike_mask * w_hub, 0.0)

            if outer == self.n_outer_peel - 1:
                break

            res = np.where(fin, Y - coef @ A.T, 0.0)
            if L > 2 * clag:
                fin_curv = fin[:, clag:-clag] & fin[:, : -2 * clag] & fin[:, 2 * clag :]
                curv_inner = np.where(
                    fin_curv,
                    np.abs(res[:, clag:-clag] - 0.5 * (res[:, : -2 * clag] + res[:, 2 * clag :])),
                    0.0,
                )
                if not any_nonfin:
                    mad_c = np.median(curv_inner, axis=1) * 1.4826 + 1e-6
                else:
                    mad_c = np.full(n_ch, 10.0, dtype=np.float64)
                    for ch_m in range(n_ch):
                        if np.any(fin_curv[ch_m]):
                            mad_c[ch_m] = float(np.median(curv_inner[ch_m, fin_curv[ch_m]])) * 1.4826 + 1e-6
                thr_c = np.maximum(self.huber_delta_uv * 1.8, self.spike_mad_thresh * mad_c)[:, None]
                cand = np.zeros((n_ch, L), dtype=bool)
                cand[:, clag:-clag] = (curv_inner > thr_c) & fin_curv
                hw = self.mask_half_samples
                if hw > 0 and np.any(cand):
                    padded = np.pad(cand, ((0, 0), (hw, hw)), mode="constant", constant_values=False)
                    dilated = np.lib.stride_tricks.sliding_window_view(padded, 2 * hw + 1, axis=1).any(axis=-1)
                else:
                    dilated = cand
                dilated[:, :clag] = False
                new_mask = np.where(fin, np.where(dilated, 0.08, 1.0), 0.0)
                keep_ch = np.sum(new_mask > 0.5, axis=1) >= (0.55 * np.maximum(1, n_fin_ch))
                spike_mask = np.where(keep_ch[:, None], new_mask, spike_mask)

        out = np.zeros((n_ch, n_t), dtype=np.float64)
        out[:, sat_idx:] = np.where(fin & valid_ch[:, None], Y - coef @ A.T, 0.0)

        if spatial_common_mode and int(np.sum(valid_ch)) >= 4 and L >= n_basis_modes + 4:
            seg = out[:, sat_idx:]
            if not any_nonfin and bool(np.all(valid_ch)):
                cm = np.median(seg, axis=0)
                cm_smooth = A @ np.linalg.solve(A.T @ A + R_mat[0], A.T @ cm)
                denom = float(np.dot(cm_smooth, cm_smooth)) + 1e-9
                if denom > 1.0:
                    alphas = np.clip((seg @ cm_smooth) / denom, -2.5, 2.5)
                    out[:, sat_idx:] -= alphas[:, None] * cm_smooth[None, :]
            else:
                # Dead-channel & NaN-resilient CM aggregation: exclude dead channels & non-finite input samples
                cm = np.zeros(L, dtype=np.float64)
                cm_valid = np.zeros(L, dtype=bool)
                for t_rel in range(L):
                    elig = valid_ch & fin[:, t_rel]
                    if int(np.sum(elig)) >= 4:
                        cm[t_rel] = float(np.median(seg[elig, t_rel]))
                        cm_valid[t_rel] = True
                if int(np.sum(cm_valid)) >= n_basis_modes + 4:
                    A_v = A[cm_valid]
                    cm_smooth = A @ np.linalg.solve(A_v.T @ A_v + R_mat[0], A_v.T @ cm[cm_valid])
                    for ch in np.flatnonzero(valid_ch):
                        v_mask = cm_valid & fin[ch]
                        if not np.any(v_mask):
                            continue
                        cs_sub = cm_smooth[v_mask]
                        denom_c = float(np.dot(cs_sub, cs_sub)) + 1e-9
                        if denom_c > 1.0:
                            alpha = float(np.clip(np.dot(seg[ch, v_mask], cs_sub) / denom_c, -2.5, 2.5))
                            seg[ch, v_mask] -= alpha * cs_sub
        return out

    @staticmethod
    def _safe_row_median(mat: np.ndarray, fallback: Optional[np.ndarray] = None) -> np.ndarray:
        """Per-channel median ignoring NaN/Inf without warning or poisoning healthy samples."""
        n_ch = mat.shape[0]
        if mat.shape[1] == 0:
            return np.zeros(n_ch, dtype=np.float64) if fallback is None else fallback.copy()
        fin = np.isfinite(mat)
        if bool(np.all(fin)):
            return np.median(mat, axis=1)
        out = np.zeros(n_ch, dtype=np.float64) if fallback is None else fallback.copy()
        for ch in range(n_ch):
            vals = mat[ch, fin[ch]]
            if len(vals) > 0:
                out[ch] = float(np.median(vals))
        return out

    def erase_continuous_pulses(
        self,
        voltage_ch_t: np.ndarray,
        stim_pulse_starts: Sequence[int],
        window_samples: int = 78,
        sat_blank_samples: Optional[int] = 22,
        spatial_common_mode: bool = False,
        preserve_baseline: bool = True,
        edge_taper_samples: int = 6,
        rail_uv: Optional[float] = 3000.0,
        use_native: bool = True,
    ) -> np.ndarray:
        """Erase pulses inside a continuous recording without creating DC/LFP step discontinuities.

        Sorts `stim_pulse_starts` chronologically and automatically clamps each pulse's erasure
        window to `min(window_samples, next_pulse_start - p0, n_t - p0)` so high-rate stimulation
        trains (e.g., 200-333 Hz ICMS where `IPI < window_samples`) never fit across the next
        pulse's saturation rail.

        When `preserve_baseline=True`, anchors each cleaned window back to the local pre/post
        baseline (ignoring non-finite samples so isolated NaNs never poison a pulse window) and
        applies a raised-cosine blend over the final `edge_taper_samples` into the trailing trace.
        """
        cleaned = np.asarray(voltage_ch_t, dtype=np.float64).copy()
        n_ch, n_t = cleaned.shape
        sorted_starts = sorted(int(p) for p in stim_pulse_starts)
        n_pulses = len(sorted_starts)

        for idx_p, p0 in enumerate(sorted_starts):
            if p0 < 0 or p0 >= n_t:
                continue
            next_p0 = sorted_starts[idx_p + 1] if (idx_p + 1 < n_pulses) else n_t
            eff_win = min(int(window_samples), next_p0 - p0, n_t - p0)
            if eff_win <= 0:
                continue
            sat_eff: Optional[int] = (
                None if sat_blank_samples is None else min(max(0, int(sat_blank_samples)), eff_win - 1)
            )
            seg = cleaned[:, p0 : p0 + eff_win]
            erased = self.erase_array_pulse(
                seg,
                sat_idx=sat_eff,
                spatial_common_mode=spatial_common_mode,
                use_native=use_native,
                rail_uv=rail_uv,
            )
            if preserve_baseline:
                seg_has_fin = np.any(np.isfinite(seg), axis=1)
                pre_lo = max(0, p0 - 16)
                pre_base = self._safe_row_median(cleaned[:, pre_lo:p0]) if p0 > pre_lo else np.zeros(n_ch)
                post_start = p0 + eff_win
                # Only sample post-pulse baseline if it does not collide with the next pulse!
                post_hi = min(next_p0, post_start + 16)
                post_base = (
                    self._safe_row_median(cleaned[:, post_start:post_hi], fallback=pre_base)
                    if post_hi > post_start
                    else pre_base
                )
                ramp = np.linspace(0.0, 1.0, eff_win, dtype=np.float64)[None, :]
                local_base = (1.0 - ramp) * pre_base[:, None] + ramp * post_base[:, None]
                erased = np.where(seg_has_fin[:, None], erased + local_base, 0.0)

                # Raised-cosine edge taper over the final `edge_taper_samples` when not clipped by next pulse
                taper_n = min(max(0, int(edge_taper_samples)), max(0, eff_win - (sat_eff or 0) - 4))
                if taper_n >= 2 and post_hi > post_start:
                    # Estimate trailing residual offset robustly across the final few samples (spike-resistant)
                    tail_k = min(5, taper_n)
                    tail_end = self._safe_row_median(erased[:, -tail_k:], fallback=post_base)
                    edge_diff = np.where(seg_has_fin, post_base - tail_end, 0.0)[:, None]
                    w_cos = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, taper_n, dtype=np.float64)))[None, :]
                    # Smoothly close any residual DC seam offset while capping correction to protect seam spikes
                    erased[:, -taper_n:] = erased[:, -taper_n:] + w_cos * np.clip(edge_diff, -40.0, 40.0)
            cleaned[:, p0 : p0 + eff_win] = erased
        return cleaned


class StreamingWarburgRLSEraser:
    """Ultra-low-latency strictly causal sample-by-sample Warburg RLS artifact eraser (v0.2.0).

    Solves the block-window algorithmic latency bottleneck of `JointWarburgSparseEraser`
    (`2.6–15 ms` window fill): warms up over just `warmup_samples` (default `10` samples =
    **`0.33 ms` @ 30 kHz**), then emits each cleaned sample causally with `1`-sample (`33 µs`)
    latency using Huber-gated Recursive Least Squares on the signed Warburg exponential basis.
    Dispatches automatically to zero-`malloc` C11 `ephys_artifact_erase_rls_f32` when compiled.
    """

    def __init__(
        self,
        fs_hz: float = 30_000.0,
        n_modes: int = 5,
        tau_min_ms: float = 0.16,
        tau_max_ms: float = 8.0,
        huber_delta_uv: float = 16.0,
        ridge_eps: float = 2e-2,
        warmup_samples: int = 10,
        lambda_rls: float = 1.0,
    ) -> None:
        self.fs_hz = float(fs_hz)
        self.n_modes = int(n_modes)
        self.tau_min_ms = float(tau_min_ms)
        self.tau_max_ms = float(tau_max_ms)
        self.taus_ms = np.geomspace(self.tau_min_ms, self.tau_max_ms, self.n_modes)
        self.huber_delta_uv = float(huber_delta_uv)
        self.ridge_eps = float(ridge_eps)
        self.warmup_samples = max(0, int(warmup_samples))
        self.lambda_rls = float(lambda_rls)

    def algorithmic_latency_ms(self) -> float:
        return (1000.0 * self.warmup_samples) / self.fs_hz

    def memory_bytes(self) -> int:
        K = self.n_modes + 1
        return int((K * K + 3 * K) * 8)  # f64 P matrix + theta + decay + phi

    def _c_params(self):
        from ._native import CArtifactParams

        return CArtifactParams(
            fs_hz=float(self.fs_hz),
            n_modes=int(self.n_modes),
            tau_min_ms=float(self.tau_min_ms),
            tau_max_ms=float(self.tau_max_ms),
            huber_delta_uv=float(self.huber_delta_uv),
            n_outer_peel=1,
            n_irls_iters=1,
            ridge_eps=float(self.ridge_eps),
            mask_half_samples=5,
            spike_mad_thresh=3.5,
        )

    def erase_single_trace(
        self,
        trace: np.ndarray,
        sat_idx: Optional[int] = 22,
        rail_uv: Optional[float] = 3000.0,
        use_native: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        tr = np.asarray(trace, dtype=np.float64)
        n_t = len(tr)
        if sat_idx is None:
            sat_idx = _detect_desaturation_idx(tr, rail_uv=rail_uv, margin=2)
        sat_idx = min(max(0, int(sat_idx)), n_t)

        if use_native:
            from ._native import has_native_c11, native_erase_rls_f32

            if has_native_c11():
                res = native_erase_rls_f32(
                    self._c_params(), tr, sat_idx, self.warmup_samples, self.lambda_rls
                )
                if res is not None:
                    return res

        cleaned = np.zeros(n_t, dtype=np.float64)
        artifact = np.where(np.isfinite(tr), tr, 0.0)
        L = n_t - sat_idx
        if L <= 0:
            return cleaned, artifact

        M = self.n_modes
        K = M + 1
        dt_ms = 1000.0 / self.fs_hz
        decay = np.exp(-dt_ms / self.taus_ms)
        reg_diag = np.empty(K, dtype=np.float64)
        reg_diag[:M] = self.ridge_eps * (self.tau_min_ms / self.taus_ms) ** 0.75
        reg_diag[M] = 1e-3

        P = np.diag(1.0 / np.maximum(reg_diag, 1e-8))
        theta = np.zeros(K, dtype=np.float64)
        e_cur = np.ones(M, dtype=np.float64)
        phi = np.ones(K, dtype=np.float64)
        lam = self.lambda_rls
        inv_lam = 1.0 / lam
        huber_d = max(1.0, self.huber_delta_uv)
        refract_samples = int(np.floor(0.0011 * self.fs_hz + 0.5))
        ema_abs_e = 0.5 * huber_d
        freeze_cnt = 0
        wu = min(self.warmup_samples, L)

        for t in range(L):
            phi[:M] = e_cur
            e_cur *= decay
            phi[M] = 1.0
            y = tr[sat_idx + t]
            if not np.isfinite(y):
                cleaned[sat_idx + t] = 0.0
                artifact[sat_idx + t] = float(phi @ theta)
                continue
            pred = float(phi @ theta)
            err = float(y) - pred
            w = 1.0
            if t >= wu:
                if freeze_cnt > 0:
                    w = 0.0
                    freeze_cnt -= 1
                else:
                    delta = max(huber_d, 2.2 * ema_abs_e)
                    ae = abs(err)
                    if ae > 2.2 * delta:
                        w = 0.0
                        freeze_cnt = refract_samples
                    elif ae > delta:
                        u = (ae - delta) / (1.2 * delta)
                        t_w = 1.0 - u * u
                        w = t_w * t_w
                    if ae <= 2.2 * delta:
                        ema_abs_e = 0.92 * ema_abs_e + 0.08 * ae
            if w > 1e-9:
                Pphi = P @ phi
                denom = max(1e-12, lam + w * float(phi @ Pphi))
                gain = (w / denom) * Pphi
                theta += gain * err
                P = (P - np.outer(gain, Pphi)) * inv_lam
                P = 0.5 * (P + P.T)
                idx_d = np.diag_indices(K)
                P[idx_d] = np.maximum(P[idx_d], 1e-10)
            art_emit = float(phi @ theta) if t < wu else pred
            cleaned[sat_idx + t] = float(y) - art_emit
            artifact[sat_idx + t] = art_emit

        return cleaned, artifact

    def erase_array_pulse(
        self,
        traces_ch_t: np.ndarray,
        sat_idx: Optional[int] = 22,
        rail_uv: Optional[float] = 3000.0,
        use_native: bool = True,
    ) -> np.ndarray:
        traces = np.asarray(traces_ch_t, dtype=np.float64)
        n_ch, n_t = traces.shape
        out = np.zeros((n_ch, n_t), dtype=np.float64)
        for ch in range(n_ch):
            out[ch], _ = self.erase_single_trace(traces[ch], sat_idx=sat_idx, rail_uv=rail_uv, use_native=use_native)
        return out
