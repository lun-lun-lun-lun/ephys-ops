"""Stage 3 Core Operators: Organoid Interior Forecasting & Cross-Population Transfer.

Implements:
  - `MoriZwanzigBoundaryOperator`: Linear multi-timescale Laguerre Generalized Langevin
    forecaster + permutation-invariant intrinsic geodesic distance extractors.
  - `NonlinearVolterraMoriZwanzig`: Closed-form 2nd-order Volterra-Laguerre / NG-RC
    forecaster (centered 1-SVD, unpenalized intercept, temporal CV embargo, optional
    companion-matrix oscillatory pole spectroscopy, data-adaptive forecast clipping bounds,
    vectorized `lfilter` Laguerre recursion, and true `int16 x int16 -> int64` Q1.15 export).
  - `entropic_gromov_wasserstein` & `GromovWassersteinOrganoidTransfer`: Entropic GW /
    Fused GW (FGW) and Spectral-MDS + Orthogonal Procrustes + Sinkhorn OT alignment.

Synthetic simulators and benchmarks live in `ephys_ops.benchmarks.organoid_sim` and are
re-exported here for backward compatibility.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import lfilter
from scipy.sparse.csgraph import shortest_path

from .benchmarks.organoid_sim import (
    OrganoidSimConfig,
    _create_3d_organoid,
    _r2_score,
    run_organoid_mz_gw_benchmark,
    simulate_organoid_rollout,
)


def _laguerre_filter_causal(Y: np.ndarray, alpha: float) -> np.ndarray:
    """Exact causal leaky-integrator recursion `z[t] = a*z[t-1] + (1-a)*Y[t-1]` via vectorized `lfilter`."""
    T, m = Y.shape
    if T <= 1:
        return np.zeros((T, m), dtype=np.float64)
    prev = np.vstack([np.zeros((1, m), dtype=np.float64), Y[:-1]])
    if alpha == 0.0:
        return prev
    return lfilter([1.0 - float(alpha)], [1.0, -float(alpha)], prev, axis=0)


class MoriZwanzigBoundaryOperator:
    """0-Backprop Linear Mori-Zwanzig Generalized Langevin Boundary Predictor."""

    def __init__(
        self,
        alphas: Tuple[float, ...] = (0.0, 0.35, 0.62, 0.80, 0.92),
        ridge: float = 1e-2,
    ) -> None:
        self.alphas = tuple(float(a) for a in alphas)
        self.ridge = float(ridge)
        self.W_out: Optional[np.ndarray] = None
        self.m_obs: int = 0
        self.d_u: int = 0

    def _build_memory_features(self, Y: np.ndarray, U: np.ndarray) -> np.ndarray:
        T, m = Y.shape
        J = len(self.alphas)
        if J > 0:
            Z = np.stack([_laguerre_filter_causal(Y, a) for a in self.alphas], axis=1)
            Z_flat = Z.reshape(T, J * m)
        else:
            Z_flat = np.zeros((T, 0), dtype=np.float64)
        return np.hstack([Y, Z_flat, U, np.ones((T, 1), dtype=np.float64)])

    def fit(self, Y_list: List[np.ndarray], U_list: List[np.ndarray]) -> "MoriZwanzigBoundaryOperator":
        X_rows, Y_rows = [], []
        for Y, U in zip(Y_list, U_list):
            X_rows.append(self._build_memory_features(Y[:-1], U[:-1]))
            Y_rows.append(Y[1:])
        X = np.vstack(X_rows)
        Y_tgt = np.vstack(Y_rows)
        self.m_obs = Y_tgt.shape[1]
        self.d_u = U_list[0].shape[1]
        d_f = X.shape[1]
        reg = self.ridge * np.eye(d_f, dtype=np.float64)
        reg[-1, -1] = 1e-6
        self.W_out = np.linalg.solve(X.T @ X + reg, X.T @ Y_tgt)
        return self

    def predict_one_step(self, Y: np.ndarray, U: np.ndarray) -> np.ndarray:
        assert self.W_out is not None
        return self._build_memory_features(Y[:-1], U[:-1]) @ self.W_out

    def rollout_multi_step(self, y0: np.ndarray, U: np.ndarray, warmup_Y: Optional[np.ndarray] = None) -> np.ndarray:
        assert self.W_out is not None
        T = U.shape[0]
        m = self.m_obs
        J = len(self.alphas)
        Y_pred = np.zeros((T, m), dtype=np.float64)
        Z_state = np.zeros((J, m), dtype=np.float64)

        if warmup_Y is not None and len(warmup_Y) > 0:
            w_len = min(len(warmup_Y), T)
            for t in range(w_len):
                Y_pred[t] = warmup_Y[t]
                if t > 0:
                    for j, a in enumerate(self.alphas):
                        Z_state[j] = warmup_Y[t - 1] if a == 0.0 else a * Z_state[j] + (1.0 - a) * warmup_Y[t - 1]
            start_t = w_len
        else:
            Y_pred[0] = y0
            start_t = 1

        for t in range(start_t, T):
            prev_y = Y_pred[t - 1]
            if t >= 2 and (warmup_Y is None or len(warmup_Y) == 0 or t > start_t):
                prev2_y = Y_pred[t - 2]
                for j, a in enumerate(self.alphas):
                    Z_state[j] = prev2_y if a == 0.0 else a * Z_state[j] + (1.0 - a) * prev2_y
            feat = np.concatenate([prev_y, Z_state.ravel(), U[t - 1], [1.0]])
            Y_pred[t] = feat @ self.W_out
        return Y_pred

    def extract_intrinsic_memory_distance(self, Y_unlabeled: List[np.ndarray]) -> np.ndarray:
        """Build permutation- & rotation-invariant multi-lag functional geodesic distance matrix."""
        Y_all = np.vstack(Y_unlabeled)
        if not np.all(np.isfinite(Y_all)):
            Y_all = np.nan_to_num(Y_all, nan=0.0, posinf=0.0, neginf=0.0)
        m = Y_all.shape[1]
        Yn = (Y_all - Y_all.mean(axis=0, keepdims=True)) / np.maximum(1e-6, Y_all.std(axis=0, keepdims=True))

        C_total = np.zeros((m, m), dtype=np.float64)
        for lag, w in ((0, 0.50), (1, 0.25), (2, 0.15), (3, 0.10)):
            if lag == 0:
                C = (Yn.T @ Yn) / len(Yn)
            else:
                C_fwd = (Yn[:-lag].T @ Yn[lag:]) / (len(Yn) - lag)
                C = 0.5 * (C_fwd + C_fwd.T)
            C_total += w * C

        D_raw = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - np.clip(C_total, -1.0, 1.0))))
        np.fill_diagonal(D_raw, 0.0)

        k_nn = min(5, max(3, m // 3))
        G = np.full((m, m), np.inf, dtype=np.float64)
        np.fill_diagonal(G, 0.0)
        for i in range(m):
            for j in np.argsort(D_raw[i])[1 : k_nn + 1]:
                G[i, j] = D_raw[i, j]
                G[j, i] = D_raw[i, j]
        D_geo = shortest_path(G, directed=False)
        if not np.all(np.isfinite(D_geo)):
            D_geo = D_raw
        else:
            D_geo = 0.65 * (D_geo / max(1e-6, float(np.median(D_geo[D_geo > 0])))) + 0.35 * (
                D_raw / max(1e-6, float(np.median(D_raw[D_raw > 0])))
            )
        np.fill_diagonal(D_geo, 0.0)
        med = float(np.median(D_geo[D_geo > 0])) if np.any(D_geo > 0) else 1.0
        return D_geo / max(1e-6, med)

    def extract_koopman_mz_distance(self, Y_unlabeled: List[np.ndarray]) -> np.ndarray:
        """Multi-timescale causal Laguerre transfer geodesic distance matrix."""
        Y_all = np.vstack(Y_unlabeled)
        if not np.all(np.isfinite(Y_all)):
            Y_all = np.nan_to_num(Y_all, nan=0.0, posinf=0.0, neginf=0.0)
        T, m = Y_all.shape
        Yz = (Y_all - Y_all.mean(axis=0, keepdims=True)) / np.maximum(1e-6, Y_all.std(axis=0, keepdims=True))
        S_tot = np.zeros((m, m), dtype=np.float64)
        for alpha, w in zip((0.0, 0.55, 0.85), (0.35, 0.35, 0.30)):
            M = Yz if alpha == 0.0 else lfilter([1.0 - alpha], [1.0, -alpha], Yz, axis=0)
            C_inst = np.nan_to_num(np.corrcoef(M.T), nan=0.0)
            C_fwd = (M[:-1].T @ Yz[1:]) / max(1, T - 1)
            C_sym = 0.5 * (C_inst + 0.5 * (C_fwd + C_fwd.T))
            S_tot += w * np.clip(C_sym, -1.0, 1.0)
        np.fill_diagonal(S_tot, 1.0)
        D_raw = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - np.clip(S_tot, -1.0, 1.0))))
        k_nn = min(8, max(3, m // 4))
        G = np.full((m, m), np.inf, dtype=np.float64)
        np.fill_diagonal(G, 0.0)
        for i in range(m):
            for j in np.argsort(D_raw[i])[1 : k_nn + 1]:
                G[i, j] = D_raw[i, j]
                G[j, i] = D_raw[i, j]
        D_geo = shortest_path(G, directed=False)
        if not np.all(np.isfinite(D_geo)):
            fmax = float(np.max(D_geo[np.isfinite(D_geo)])) if np.any(np.isfinite(D_geo)) else 1.0
            D_geo = np.where(np.isfinite(D_geo), D_geo, fmax * 1.2)
        np.fill_diagonal(D_geo, 0.0)
        med = float(np.median(D_geo[D_geo > 0])) if np.any(D_geo > 0) else 1.0
        return D_geo / max(1e-6, med)


class NonlinearVolterraMoriZwanzig:
    """Closed-Form Nonlinear Volterra-Laguerre Mori-Zwanzig Operator (0 Backprop, 1 SVD).

    Bridges Mori-Zwanzig projection, 2nd-order Laguerre-Volterra Kernels (Marmarelis 1993),
    and Next-Generation Reservoir Computing / NG-RC (Gauthier et al. 2021).

    Fixes vs. naive fixed-scale regressors:
      - Learns data-adaptive safety bounds during `fit()` (`[min - 4*std, max + 4*std]`,
        overridable via `clip_bounds`) so un-normalized signals (Hz, uV) are NEVER silently
        clipped at `[-8, 12]`.
      - Optional `scale_ridge=True` rescales `ridge_grid` by mean feature variance so low- or
        high-amplitude signals never suffer over/under-regularization.
      - Vectorized `lfilter` Laguerre recursion + true `int16 x int16 -> int64` Q1.15 export.
    """

    def __init__(
        self,
        alphas: Tuple[float, ...] = (0.0, 0.35, 0.65, 0.82, 0.92),
        ridge_grid: Tuple[float, ...] = (30.0, 60.0, 120.0, 250.0, 500.0, 1000.0, 2000.0, 5000.0, 12000.0, 30000.0),
        nonlin_scale: float = 0.45,
        auto_complex_pole: bool = False,
        pole_mode: str = "unit",
        pole_omega_thresh: float = 0.05,
        pole_max_lag: int = 12,
        clip_bounds: Optional[Tuple[float, float]] = None,
        scale_ridge: bool = True,
        u_alphas: Tuple[float, ...] = (),
    ) -> None:
        self.alphas = tuple(float(a) for a in alphas)
        self.u_alphas = tuple(float(a) for a in u_alphas)
        self.ridge_grid = tuple(float(r) for r in ridge_grid)
        self.nonlin_scale = float(nonlin_scale)
        self._eff_nonlin_scale = float(nonlin_scale)
        self._y_offset: Optional[np.ndarray] = None
        self._y_scale: float = 1.0
        self._u_scale: Optional[np.ndarray] = None
        self.auto_complex_pole = bool(auto_complex_pole)
        self.pole_mode = str(pole_mode)
        self.pole_omega_thresh = float(pole_omega_thresh)
        self.pole_max_lag = int(pole_max_lag)
        self.clip_bounds = clip_bounds
        self.scale_ridge = bool(scale_ridge)
        self.discovered_pole: Optional[Tuple[float, float]] = None
        self.W_out: Optional[np.ndarray] = None
        self.W_horizons: Optional[List[np.ndarray]] = None
        self.horizon_ridges: List[float] = []
        self.best_ridge: float = 300.0
        self.m_obs: int = 0
        self.d_u: int = 0
        self._adaptive_lo: float = -8.0
        self._adaptive_hi: float = 12.0

    def _update_adaptive_bounds(self, Y_tgt: np.ndarray) -> None:
        y_min = float(np.min(Y_tgt))
        y_max = float(np.max(Y_tgt))
        y_sd = max(1.0, float(np.std(Y_tgt)))
        self._adaptive_lo = min(-8.0, y_min - 4.0 * y_sd)
        self._adaptive_hi = max(12.0, y_max + 4.0 * y_sd)

    def _calibrate_nonlin_scale(
        self, Y_list: List[np.ndarray], U_list: Optional[List[np.ndarray]] = None
    ) -> None:
        """Auto-calibrate internal affine scale (`_y_offset`, `_y_scale`) and `_u_scale` for exact equivariance across all positive scales `(0, inf)` (V/uV/Hz/z-score and A/uA) with zero dead zone."""
        Y_all = np.vstack(Y_list)
        y_mean = np.mean(Y_all, axis=0)
        y_std = float(np.std(Y_all))
        y_rms = float(np.sqrt(np.mean(Y_all ** 2)))
        max_abs_mean = float(np.max(np.abs(y_mean)))
        if self.scale_ridge and y_std > 1e-12 and max_abs_mean > 5.0 * y_std:
            # True large DC offset relative to signal fluctuations (e.g., raw Volts 10 mV DC + 100 uV AC,
            # raw uV LFP, or tonic high-baseline firing rates): center before scaling so fixed ridge grid
            # never crushes dynamical variance regardless of physical unit magnitude.
            self._y_offset = y_mean.astype(np.float64)
            self._y_scale = y_std
        else:
            self._y_offset = None
            self._y_scale = y_rms if (self.scale_ridge and y_rms > 1e-12) else 1.0
        if U_list is not None and len(U_list) > 0:
            U_all = np.vstack(U_list)
            u_sc = np.ones(U_all.shape[1], dtype=np.float64)
            if self.scale_ridge:
                for j in range(U_all.shape[1]):
                    u_peak = float(np.max(np.abs(U_all[:, j])))
                    if u_peak > 1e-12:
                        u_sc[j] = u_peak
            self._u_scale = u_sc
        else:
            self._u_scale = None
        self._eff_nonlin_scale = self.nonlin_scale

    def _to_work_y(self, Y: np.ndarray) -> np.ndarray:
        out = Y - self._y_offset if self._y_offset is not None else Y
        return out / self._y_scale if self._y_scale != 1.0 else out

    def _from_work_y(self, Y_work: np.ndarray) -> np.ndarray:
        out = Y_work * self._y_scale if self._y_scale != 1.0 else Y_work
        return out + self._y_offset if self._y_offset is not None else out

    def _scale_u(self, U: np.ndarray) -> np.ndarray:
        if self._u_scale is None or np.all(self._u_scale == 1.0):
            return U
        return U / self._u_scale[None, :]

    def _clip_pred(self, arr: np.ndarray) -> np.ndarray:
        if self.clip_bounds is not None:
            # `clip_bounds` is specified in physical output units; convert to internal scaled/centered space.
            lo_p = float(self.clip_bounds[0])
            hi_p = float(self.clip_bounds[1])
            if self._y_offset is not None:
                lo_w = (lo_p - self._y_offset) / self._y_scale
                hi_w = (hi_p - self._y_offset) / self._y_scale
                return np.clip(arr, lo_w, hi_w)
            inv = 1.0 / self._y_scale
            return np.clip(arr, lo_p * inv, hi_p * inv)
        return np.clip(arr, self._adaptive_lo, self._adaptive_hi)

    def _effective_ridge_grid(self, evals: np.ndarray) -> Tuple[float, ...]:
        # With `_y_scale` and `_u_scale` normalizing arbitrary-unit Y/U to O(1) RMS, the native
        # ridge grid is already scale-equivariant across V/uV/Hz and A/uA without shrinking
        # regularization on z-scored trajectories (preventing multi-step rollout under-regularization).
        del evals
        return self.ridge_grid

    @staticmethod
    def discover_dominant_oscillatory_pole(
        Y_list: List[np.ndarray],
        max_lag: int = 12,
        omega_thresh: float = 0.05,
    ) -> Optional[Tuple[float, float]]:
        """Zero-backprop companion-matrix spectroscopy discovering intrinsic burst oscillation."""
        X_parts, y_parts = [], []
        for Y in Y_list:
            if len(Y) <= max_lag + 8:
                continue
            pop = np.mean(Y, axis=1)
            X_parts.append(np.column_stack([pop[max_lag - 1 - k : len(pop) - 1 - k] for k in range(max_lag)]))
            y_parts.append(pop[max_lag:])
        if not X_parts:
            return None
        Xp, yp = np.vstack(X_parts), np.concatenate(y_parts)
        if len(yp) < max_lag + 10:
            return None
        a_pop = np.linalg.solve(Xp.T @ Xp + 20.0 * np.eye(max_lag, dtype=np.float64), Xp.T @ yp)
        comp = np.zeros((max_lag, max_lag), dtype=np.float64)
        comp[0, :] = a_pop
        comp[1:, :-1] = np.eye(max_lag - 1, dtype=np.float64)
        eigs = np.linalg.eigvals(comp)
        dom = eigs[int(np.argmax(np.abs(eigs)))]
        om = float(abs(np.angle(dom)))
        if om <= omega_thresh:
            return None
        return (float(np.clip(abs(dom), 0.30, 0.94)), om)

    @staticmethod
    def quantize_array_q15(arr: np.ndarray) -> Tuple[np.ndarray, float]:
        sc = max(1e-6, float(np.max(np.abs(arr))))
        q15 = np.clip(np.round((arr / sc) * 32767.0), -32767.0, 32767.0).astype(np.int16)
        return q15, sc

    @staticmethod
    def quantize_matrix_q15(W: np.ndarray, per_column: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        if not per_column or W.ndim != 2:
            q, sc = NonlinearVolterraMoriZwanzig.quantize_array_q15(W)
            return q, np.full((W.shape[1] if W.ndim == 2 else 1,), sc, dtype=np.float64)
        col_sc = np.maximum(1e-6, np.max(np.abs(W), axis=0)).astype(np.float64)
        q15 = np.clip(np.round((W / col_sc[None, :]) * 32767.0), -32767.0, 32767.0).astype(np.int16)
        return q15, col_sc

    @staticmethod
    def _q15_matvec_int64(feat: np.ndarray, W_q15: np.ndarray, col_scales: np.ndarray) -> np.ndarray:
        """True fixed-point `int16 x int16 -> int64` accumulate MAC (ARM CMSIS-DSP `q63_t`)."""
        fq, fsc = NonlinearVolterraMoriZwanzig.quantize_array_q15(feat)
        acc_i64 = fq.astype(np.int64) @ W_q15.astype(np.int64)
        return acc_i64.astype(np.float64) * ((fsc * col_scales) / (32767.0 * 32767.0))

    def quantize_weights_q15(self, per_column: bool = True) -> Dict[str, object]:
        assert self.W_out is not None, "Call fit() or fit_direct_horizon() before quantizing."
        q_out, sc_cols = self.quantize_matrix_q15(self.W_out, per_column=per_column)
        y_off_f32 = None if self._y_offset is None else self._y_offset.astype(np.float32)
        u_sc_f32 = None if self._u_scale is None else self._u_scale.astype(np.float32)
        out: Dict[str, object] = {
            "W_out_q15": q_out,
            "W_out_scale": float(np.max(sc_cols)),
            "W_out_col_scales": sc_cols.astype(np.float32),
            "per_column": bool(per_column),
            "n_bytes_w_out": int(q_out.nbytes + sc_cols.astype(np.float32).nbytes),
            "discovered_pole": self.discovered_pole,
            # Complete embedded deployment metadata so MCU/DSP firmware can execute directly on physical units
            "y_offset": y_off_f32,
            "y_scale": float(self._y_scale),
            "u_scale": u_sc_f32,
            "clip_lo_work": float(self._adaptive_lo),
            "clip_hi_work": float(self._adaptive_hi),
            "alphas": tuple(self.alphas),
            "u_alphas": tuple(self.u_alphas),
            "nonlin_scale": float(self._eff_nonlin_scale),
            "pole_mode": str(self.pole_mode),
        }
        if self.W_horizons is not None:
            q_hs, sc_hs = zip(*(self.quantize_matrix_q15(W, per_column=per_column) for W in self.W_horizons))
            out["W_horizons_q15"] = list(q_hs)
            out["W_horizons_scales"] = [s.astype(np.float32) for s in sc_hs]
            out["n_bytes_horizons"] = int(sum(q.nbytes + s.astype(np.float32).nbytes for q, s in zip(q_hs, sc_hs)))
        return out

    def _featurize_step(
        self,
        y_cur: np.ndarray,
        Z_state: np.ndarray,
        u_cur: np.ndarray,
        c_state: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        zu_state: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        s = self._eff_nonlin_scale
        J = Z_state.shape[0]
        y_sat = np.tanh(s * y_cur)
        pop_y = float(np.mean(y_cur))
        pop_z = np.mean(Z_state, axis=1) if J > 0 else np.empty(0, dtype=np.float64)
        tp_y = float(np.tanh(s * pop_y))
        tp_z = np.tanh(s * pop_z)
        if J >= 2:
            cross_dep = np.array([tp_y * tp_z[-1], tp_z[0] * tp_z[-1], tp_z[min(1, J - 1)] * tp_z[-1]])
            unit_ref = y_sat * tp_z[-1]
        elif J == 1:
            cross_dep = np.array([tp_y * tp_z[0]])
            unit_ref = y_sat * tp_z[0]
        else:
            cross_dep = np.empty(0, dtype=np.float64)
            unit_ref = np.empty(0, dtype=np.float64)
        pop_feats = np.concatenate([[tp_y, tp_y ** 2], tp_z, tp_z ** 2, cross_dep])
        u_part = np.concatenate([u_cur, zu_state.ravel()]) if (zu_state is not None and zu_state.size > 0) else u_cur
        if self.discovered_pole is not None and c_state is not None:
            sr, si = c_state
            c_part = (
                np.array([float(np.tanh(s * sr[0])), float(np.tanh(s * si[0]))], dtype=np.float64)
                if self.pole_mode == "pop"
                else np.concatenate([sr, si])
            )
            return np.concatenate([y_cur, Z_state.ravel(), c_part, y_sat, unit_ref, pop_feats, u_part, [1.0]])
        return np.concatenate([y_cur, Z_state.ravel(), y_sat, unit_ref, pop_feats, u_part, [1.0]])

    def _build_features(self, Y: np.ndarray, U: np.ndarray) -> np.ndarray:
        T, m = Y.shape
        J = len(self.alphas)
        Z_all = (
            np.stack([_laguerre_filter_causal(Y, a) for a in self.alphas], axis=1)
            if J > 0
            else np.zeros((T, 0, m), dtype=np.float64)
        )
        Ju = len(self.u_alphas)
        if Ju > 0:
            Zu_all = np.stack([_laguerre_filter_causal(U, a) for a in self.u_alphas], axis=1)
            U_part = np.hstack([U, Zu_all.reshape(T, Ju * U.shape[1])])
        else:
            U_part = U

        s = self._eff_nonlin_scale
        c_part: Optional[np.ndarray] = None
        if self.discovered_pole is not None:
            r_p, om_p = self.discovered_pole
            ar, ai = r_p * float(np.cos(om_p)), r_p * float(np.sin(om_p))
            inp_g = 1.0 - r_p
            if self.pole_mode == "pop":
                pop = np.mean(Y, axis=1)
                cr, ci = np.zeros((T, 1)), np.zeros((T, 1))
                sr_f = si_f = 0.0
                for t in range(T):
                    py_f = float(pop[t - 1]) if t > 0 else 0.0
                    sr_f, si_f = ar * sr_f - ai * si_f + inp_g * py_f, ai * sr_f + ar * si_f
                    cr[t, 0], ci[t, 0] = sr_f, si_f
                c_part = np.hstack([np.tanh(s * cr), np.tanh(s * ci)])
            else:
                cr, ci = np.zeros((T, m)), np.zeros((T, m))
                sr_v, si_v = np.zeros(m), np.zeros(m)
                for t in range(T):
                    py_v = Y[t - 1] if t > 0 else np.zeros(m)
                    sr_v, si_v = ar * sr_v - ai * si_v + inp_g * py_v, ai * sr_v + ar * si_v
                    cr[t], ci[t] = sr_v, si_v
                c_part = np.hstack([cr, ci])

        y_sat = np.tanh(s * Y)
        pop_y = np.mean(Y, axis=1, keepdims=True)
        pop_z = np.mean(Z_all, axis=2) if J > 0 else np.zeros((T, 0))
        tp_y = np.tanh(s * pop_y)
        tp_z = np.tanh(s * pop_z)
        if J >= 2:
            cross_dep = np.column_stack(
                [tp_y[:, 0] * tp_z[:, -1], tp_z[:, 0] * tp_z[:, -1], tp_z[:, min(1, J - 1)] * tp_z[:, -1]]
            )
            unit_ref = y_sat * tp_z[:, -1:]
        elif J == 1:
            cross_dep = (tp_y[:, 0] * tp_z[:, 0])[:, None]
            unit_ref = y_sat * tp_z[:, 0:1]
        else:
            cross_dep = np.zeros((T, 0))
            unit_ref = np.zeros((T, 0))
        pop_feats = np.hstack([tp_y, tp_y ** 2, tp_z, tp_z ** 2, cross_dep])
        if c_part is not None:
            return np.hstack([Y, Z_all.reshape(T, J * m), c_part, y_sat, unit_ref, pop_feats, U_part, np.ones((T, 1))])
        return np.hstack([Y, Z_all.reshape(T, J * m), y_sat, unit_ref, pop_feats, U_part, np.ones((T, 1))])

    @staticmethod
    def _svd_ridge_factors(Xc: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Condition-preserving thin SVD of centered design matrix `Xc` via tall-skinny QR + SVD.

        Returns `(Q_or_U, S, V, Ur)` so projections `U.T @ Yc` compute `Ur.T @ (Q.T @ Yc)` without
        materializing the expensive `Q @ Ur` product (exact thin SVD, never squares `cond(Xc)`).
        """
        n_rows, n_cols = Xc.shape
        if n_rows > 2 * n_cols:
            Q, R = np.linalg.qr(Xc, mode="reduced")
            Ur, S, Vt = np.linalg.svd(R, full_matrices=False)
            return Q, S, Vt.T, Ur
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        return U, S, Vt.T, None

    @staticmethod
    def _project_ut_y(Q_or_U: np.ndarray, Ur: Optional[np.ndarray], Yc: np.ndarray) -> np.ndarray:
        proj = Q_or_U.T @ Yc
        return (Ur.T @ proj) if Ur is not None else proj

    @staticmethod
    def _solve_centered_ridge_from_svd(
        S: np.ndarray,
        V: np.ndarray,
        UtYc: np.ndarray,
        x_mean: np.ndarray,
        y_mean: np.ndarray,
        ridge: float,
    ) -> np.ndarray:
        filt = S / (S * S + float(ridge))
        W_feat = V @ (filt[:, None] * UtYc)
        b = y_mean - x_mean @ W_feat
        return np.vstack([W_feat, b[None, :]])

    def fit(self, Y_list: List[np.ndarray], U_list: List[np.ndarray]) -> "NonlinearVolterraMoriZwanzig":
        Y_clean = [np.nan_to_num(np.asarray(Y, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0) for Y in Y_list]
        U_clean = [np.nan_to_num(np.asarray(U, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0) for U in U_list]
        self._calibrate_nonlin_scale(Y_clean, U_clean)
        Y_work = [self._to_work_y(Y) for Y in Y_clean]
        U_work = [self._scale_u(U) for U in U_clean]
        self.discovered_pole = (
            self.discover_dominant_oscillatory_pole(
                Y_work, max_lag=self.pole_max_lag, omega_thresh=self.pole_omega_thresh
            )
            if self.auto_complex_pole
            else None
        )
        X_rows, Y_rows = [], []
        for Y, U in zip(Y_work, U_work):
            X_rows.append(self._build_features(Y[:-1], U[:-1]))
            Y_rows.append(Y[1:])
        X = np.vstack(X_rows)
        Y_tgt = np.vstack(Y_rows)
        self.m_obs = Y_tgt.shape[1]
        self.d_u = U_clean[0].shape[1]
        self._update_adaptive_bounds(Y_tgt)
        n_tot = X.shape[0]
        X_f = X[:, :-1]

        embargo = min(12, max(1, n_tot // 20))
        n_tr = max(20, int(0.80 * n_tot) - embargo)
        n_va_start = n_tr + embargo
        if n_tot - n_va_start >= 15 and len(self.ridge_grid) > 1:
            X_tr_f, Y_tr = X_f[:n_tr], Y_tgt[:n_tr]
            X_va, Y_va = X[n_va_start:], Y_tgt[n_va_start:]
            xm_tr, ym_tr = X_tr_f.mean(axis=0), Y_tr.mean(axis=0)
            Xc_tr, Yc_tr = X_tr_f - xm_tr[None, :], Y_tr - ym_tr[None, :]
            U_tr, S_tr, V_tr, Ur_tr = self._svd_ridge_factors(Xc_tr)
            UtYc_tr = self._project_ut_y(U_tr, Ur_tr, Yc_tr)
            eff_grid = self._effective_ridge_grid(S_tr * S_tr)
            best_mse, best_r = float("inf"), eff_grid[0]
            for r in eff_grid:
                W_try = self._solve_centered_ridge_from_svd(S_tr, V_tr, UtYc_tr, xm_tr, ym_tr, r)
                mse = float(np.mean((Y_va - X_va @ W_try) ** 2))
                if mse < best_mse:
                    best_mse, best_r = mse, r
            self.best_ridge = float(best_r)
        else:
            self.best_ridge = float(self.ridge_grid[len(self.ridge_grid) // 2])

        xm_full, ym_full = X_f.mean(axis=0), Y_tgt.mean(axis=0)
        Xc_full, Yc_full = X_f - xm_full[None, :], Y_tgt - ym_full[None, :]
        U_full, S_full, V_full, Ur_full = self._svd_ridge_factors(Xc_full)
        self.W_out = self._solve_centered_ridge_from_svd(
            S_full, V_full, self._project_ut_y(U_full, Ur_full, Yc_full), xm_full, ym_full, self.best_ridge
        )
        return self

    def fit_direct_horizon(
        self,
        Y_list: List[np.ndarray],
        U_list: Optional[List[np.ndarray]] = None,
        horizon: int = 10,
        warmup_discard: int = 15,
    ) -> "NonlinearVolterraMoriZwanzig":
        """Direct multi-horizon conditional expectation `E[Y_{t+h} | F_t]` (past/current Y and U up to t)."""
        Y_clean = [np.nan_to_num(np.asarray(Y, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0) for Y in Y_list]
        U_clean = (
            [np.zeros((len(Y), 1), dtype=np.float64) for Y in Y_clean]
            if U_list is None
            else [np.nan_to_num(np.asarray(U, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0) for U in U_list]
        )
        self._calibrate_nonlin_scale(Y_clean, U_clean)
        Y_work = [self._to_work_y(Y) for Y in Y_clean]
        U_work = [self._scale_u(U) for U in U_clean]
        self.discovered_pole = (
            self.discover_dominant_oscillatory_pole(
                Y_work, max_lag=self.pole_max_lag, omega_thresh=self.pole_omega_thresh
            )
            if self.auto_complex_pole
            else None
        )
        X_rows = []
        Y_h_rows: List[List[np.ndarray]] = [[] for _ in range(horizon)]
        for Y, U in zip(Y_work, U_work):
            if len(Y) <= warmup_discard + horizon + 2:
                continue
            Phi = self._build_features(Y, U)
            t0, t1 = warmup_discard, len(Y) - horizon
            X_rows.append(Phi[t0:t1])
            for h in range(1, horizon + 1):
                Y_h_rows[h - 1].append(Y[t0 + h : t1 + h])

        X = np.vstack(X_rows)
        Y_hs = [np.vstack(rows) for rows in Y_h_rows]
        self.m_obs = Y_hs[0].shape[1]
        self.d_u = U_clean[0].shape[1]
        self._update_adaptive_bounds(Y_hs[0])
        n_tot = X.shape[0]
        X_f = X[:, :-1]

        embargo = max(int(horizon), min(12, max(1, n_tot // 20)))
        n_tr = max(25, int(0.80 * n_tot) - embargo)
        n_va_start = n_tr + embargo
        use_cv = (n_tot - n_va_start >= 20) and (len(self.ridge_grid) > 1)
        if use_cv:
            xm_tr = X_f[:n_tr].mean(axis=0)
            Xc_tr = X_f[:n_tr] - xm_tr[None, :]
            U_tr, S_tr, V_tr, Ur_tr = self._svd_ridge_factors(Xc_tr)
            eff_grid = self._effective_ridge_grid(S_tr * S_tr)
            X_va = X[n_va_start:]

        xm_full = X_f.mean(axis=0)
        Xc_full = X_f - xm_full[None, :]
        U_full, S_full, V_full, Ur_full = self._svd_ridge_factors(Xc_full)
        self.W_horizons, self.horizon_ridges = [], []
        for h in range(horizon):
            Yh = Y_hs[h]
            if use_cv:
                ym_tr = Yh[:n_tr].mean(axis=0)
                Yc_tr = Yh[:n_tr] - ym_tr[None, :]
                UtYc_tr = self._project_ut_y(U_tr, Ur_tr, Yc_tr)
                Y_va = Yh[n_va_start:]
                best_mse, best_r = float("inf"), eff_grid[len(eff_grid) // 2]
                for r in eff_grid:
                    W_try = self._solve_centered_ridge_from_svd(S_tr, V_tr, UtYc_tr, xm_tr, ym_tr, r)
                    mse = float(np.mean((Y_va - X_va @ W_try) ** 2))
                    if mse < best_mse:
                        best_mse, best_r = mse, r
            else:
                best_r = float(self.ridge_grid[len(self.ridge_grid) // 2])
            self.horizon_ridges.append(float(best_r))
            ym_full = Yh.mean(axis=0)
            Yc_full = Yh - ym_full[None, :]
            W_h = self._solve_centered_ridge_from_svd(
                S_full, V_full, self._project_ut_y(U_full, Ur_full, Yc_full), xm_full, ym_full, best_r
            )
            self.W_horizons.append(W_h)

        self.W_out = self.W_horizons[0]
        self.best_ridge = float(np.median(self.horizon_ridges))
        return self

    def predict_direct_horizon(
        self,
        warmup_Y: np.ndarray,
        warmup_U: Optional[np.ndarray] = None,
        horizon: Optional[int] = None,
        quantize_q15: bool = False,
    ) -> np.ndarray:
        assert self.W_horizons is not None, "Call fit_direct_horizon() first."
        H = len(self.W_horizons) if horizon is None else min(int(horizon), len(self.W_horizons))
        if warmup_U is None:
            warmup_U = np.zeros((len(warmup_Y), self.d_u), dtype=np.float64)
        warm_s = self._to_work_y(warmup_Y)
        warm_u_s = self._scale_u(warmup_U)
        feat_now = self._build_features(warm_s, warm_u_s)[-1]
        if quantize_q15:
            preds = []
            for h in range(H):
                wq, wsc = self.quantize_matrix_q15(self.W_horizons[h], per_column=True)
                preds.append(self._clip_pred(self._q15_matvec_int64(feat_now, wq, wsc)))
            out = np.stack(preds, axis=0)
            return self._from_work_y(out)
        out = np.stack([self._clip_pred(feat_now @ self.W_horizons[h]) for h in range(H)], axis=0)
        return self._from_work_y(out)

    def predict_one_step(self, Y: np.ndarray, U: np.ndarray) -> np.ndarray:
        assert self.W_out is not None
        Ys = self._to_work_y(Y)
        Us = self._scale_u(U)
        out = self._build_features(Ys[:-1], Us[:-1]) @ self.W_out
        return self._from_work_y(out)

    def rollout_multi_step(
        self,
        y0: np.ndarray,
        U: np.ndarray,
        warmup_Y: Optional[np.ndarray] = None,
        quantize_q15: bool = False,
    ) -> np.ndarray:
        assert self.W_out is not None
        T, m, J = U.shape[0], self.m_obs, len(self.alphas)
        Ju = len(self.u_alphas)
        y0_s = self._to_work_y(y0)
        warm_s = self._to_work_y(warmup_Y) if warmup_Y is not None else None
        U_s = self._scale_u(U)
        Y_pred = np.zeros((T, m), dtype=np.float64)
        Z_state = np.zeros((J, m), dtype=np.float64)
        Zu_state = np.zeros((Ju, U_s.shape[1]), dtype=np.float64) if Ju > 0 else None

        has_pole = self.discovered_pole is not None
        if has_pole:
            r_p, om_p = self.discovered_pole
            ar, ai, inp_g = r_p * float(np.cos(om_p)), r_p * float(np.sin(om_p)), 1.0 - r_p
            c_dim = 1 if self.pole_mode == "pop" else m
            c_re, c_im = np.zeros(c_dim), np.zeros(c_dim)

            def _upd_complex(y_in: np.ndarray) -> None:
                nonlocal c_re, c_im
                v = np.array([float(np.mean(y_in))], dtype=np.float64) if self.pole_mode == "pop" else y_in
                c_re, c_im = ar * c_re - ai * c_im + inp_g * v, ai * c_re + ar * c_im
        else:
            c_re = c_im = np.empty(0, dtype=np.float64)

        w_q15, w_col_scales = self.quantize_matrix_q15(self.W_out, per_column=True) if quantize_q15 else (None, None)

        if warm_s is not None and len(warm_s) > 0:
            w_len = min(len(warm_s), T)
            for t in range(w_len):
                Y_pred[t] = warm_s[t]
                if t > 0:
                    for j, a in enumerate(self.alphas):
                        Z_state[j] = warm_s[t - 1] if a == 0.0 else a * Z_state[j] + (1.0 - a) * warm_s[t - 1]
                    if Zu_state is not None:
                        for ju, au in enumerate(self.u_alphas):
                            Zu_state[ju] = U_s[t - 1] if au == 0.0 else au * Zu_state[ju] + (1.0 - au) * U_s[t - 1]
                    if has_pole:
                        _upd_complex(warm_s[t - 1])
            start_t = w_len
        else:
            Y_pred[0] = y0_s
            start_t = 1

        for t in range(start_t, T):
            prev_y = Y_pred[t - 1]
            if t >= 2 and (warm_s is None or len(warm_s) == 0 or t > start_t):
                prev2_y = Y_pred[t - 2]
                for j, a in enumerate(self.alphas):
                    Z_state[j] = prev2_y if a == 0.0 else a * Z_state[j] + (1.0 - a) * prev2_y
                if Zu_state is not None:
                    prev2_u = U_s[t - 2]
                    for ju, au in enumerate(self.u_alphas):
                        Zu_state[ju] = prev2_u if au == 0.0 else au * Zu_state[ju] + (1.0 - au) * prev2_u
                if has_pole:
                    _upd_complex(prev2_y)
            feat = self._featurize_step(
                prev_y,
                Z_state,
                U_s[t - 1],
                c_state=(c_re, c_im) if has_pole else None,
                zu_state=Zu_state,
            )
            if quantize_q15 and w_q15 is not None and w_col_scales is not None:
                Y_pred[t] = self._clip_pred(self._q15_matvec_int64(feat, w_q15, w_col_scales))
            else:
                Y_pred[t] = self._clip_pred(feat @ self.W_out)
        return self._from_work_y(Y_pred)


def _sinkhorn_log(cost: np.ndarray, p: np.ndarray, q: np.ndarray, eps: float, n_iters: int = 80) -> np.ndarray:
    K = -cost / max(1e-6, eps)
    log_p = np.log(np.maximum(p, 1e-15))
    log_q = np.log(np.maximum(q, 1e-15))
    u = np.zeros_like(p)
    v = np.zeros_like(q)
    for _ in range(n_iters):
        M_u = K + v[None, :]
        m_u = np.max(M_u, axis=1)
        u = log_p - (m_u + np.log(np.maximum(1e-30, np.sum(np.exp(M_u - m_u[:, None]), axis=1))))
        M_v = K + u[:, None]
        m_v = np.max(M_v, axis=0)
        v = log_q - (m_v + np.log(np.maximum(1e-30, np.sum(np.exp(M_v - m_v[None, :]), axis=0))))
    return np.exp(K + u[:, None] + v[None, :])


def entropic_gromov_wasserstein(
    D_a: np.ndarray,
    D_b: np.ndarray,
    eps: float = 0.025,
    n_outer: int = 45,
    n_restarts: int = 16,
    seed: int = 0,
    anchor_cost: Optional[np.ndarray] = None,
    anchor_weight: float = 0.0,
) -> Tuple[np.ndarray, float]:
    """Solve Fused Entropic Gromov-Wasserstein (FGW) optimal transport between mismatched populations."""
    m_a, m_b = D_a.shape[0], D_b.shape[0]
    p = np.full(m_a, 1.0 / m_a, dtype=np.float64)
    q = np.full(m_b, 1.0 / m_b, dtype=np.float64)
    const_c = ((D_a ** 2) @ p)[:, None] + ((D_b ** 2) @ q)[None, :]

    def gw_objective(T: np.ndarray) -> float:
        val = float(np.sum((const_c - 2.0 * (D_a @ T @ D_b.T)) * T))
        if anchor_cost is not None and anchor_weight > 0.0:
            val += anchor_weight * float(np.sum(anchor_cost * T))
        return val

    rng = np.random.default_rng(seed)
    best_T = np.outer(p, q)
    best_loss = 1e18

    for r in range(n_restarts):
        if r == 0 and anchor_cost is not None and anchor_weight > 0.0:
            T = _sinkhorn_log(anchor_cost, p, q, eps=0.08, n_iters=40)
        elif r == 1:
            T = np.outer(p, q)
        else:
            noise_c = rng.uniform(0.0, 1.0, size=(m_a, m_b))
            if anchor_cost is not None and anchor_weight > 0.0:
                noise_c = 0.25 * noise_c + anchor_cost
            T = _sinkhorn_log(noise_c, p, q, eps=0.12, n_iters=30)

        for _ in range(n_outer):
            # Exact Fréchet gradient of GW(T) + anchor_weight * <A, T> (Peyré et al. 2016 / POT)
            M = 2.0 * (const_c - 2.0 * (D_a @ T @ D_b.T))
            if anchor_cost is not None and anchor_weight > 0.0:
                M = M + anchor_weight * anchor_cost
            T_new = _sinkhorn_log(M, p, q, eps=eps, n_iters=120)
            if np.max(np.abs(T_new - T)) < 1e-6:
                T = T_new
                break
            T = 0.65 * T_new + 0.35 * T

        loss = gw_objective(T)
        if loss < best_loss:
            best_loss = loss
            best_T = T.copy()

    return best_T, best_loss


def _classical_mds(D: np.ndarray, dim: int = 3) -> np.ndarray:
    n = D.shape[0]
    k_dim = max(1, min(int(dim), n - 1))
    H = np.eye(n) - np.ones((n, n)) / float(n)
    B = -0.5 * (H @ (D ** 2) @ H)
    eigvals, eigvecs = np.linalg.eigh(B)
    order = np.argsort(eigvals)[::-1][:k_dim]
    Z = eigvecs[:, order] * np.sqrt(np.maximum(1e-8, eigvals[order]))[None, :]
    return Z / max(1e-6, float(np.mean(np.linalg.norm(Z, axis=1))))


def _classical_mds_3d(D: np.ndarray) -> np.ndarray:
    return _classical_mds(D, dim=3)


class GromovWassersteinOrganoidTransfer:
    """Cross-Population Transfer via Mori-Zwanzig Geodesic Geometry + Spectral-OT / FGW."""

    def __init__(
        self,
        eps: float = 0.025,
        ridge: float = 4.0,
        mds_dim: int = 3,
        trial_window: Optional[Tuple[Optional[int], Optional[int]]] = None,
    ) -> None:
        self.eps = float(eps)
        self.ridge = float(ridge)
        self.mds_dim = int(mds_dim)
        self.trial_window = trial_window
        self.W_dec_a: Optional[np.ndarray] = None
        self.b_dec_a: Optional[np.ndarray] = None
        self.T_map: Optional[np.ndarray] = None
        self.mean_a: Optional[np.ndarray] = None
        self.std_a: Optional[np.ndarray] = None

    def _trial_summary_vec(self, obs: np.ndarray) -> np.ndarray:
        if obs.ndim == 1:
            return obs
        if self.trial_window is not None:
            lo, hi = self.trial_window
            seg = obs[lo:hi]
            return np.mean(seg, axis=0) if len(seg) > 0 else np.mean(obs, axis=0)
        return np.mean(obs[2:12], axis=0) if len(obs) >= 12 else np.mean(obs, axis=0)

    def fit_source_decoder(self, trials_a: List[np.ndarray], labels_a: np.ndarray, n_classes: int = 8) -> None:
        X = np.stack([self._trial_summary_vec(tr) for tr in trials_a], axis=0)
        self.mean_a = X.mean(axis=0)
        self.std_a = np.maximum(1e-6, X.std(axis=0))
        Xn = (X - self.mean_a) / self.std_a
        Y = np.eye(n_classes, dtype=np.float64)[labels_a]
        Xa = np.hstack([Xn, np.ones((len(Xn), 1))])
        reg = self.ridge * np.eye(Xa.shape[1])
        reg[-1, -1] = 1e-6
        W_all = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ Y)
        self.W_dec_a, self.b_dec_a = W_all[:-1], W_all[-1]

    def fit_transport(
        self,
        spont_a: List[np.ndarray],
        spont_b: List[np.ndarray],
        anchor_trials_a: Optional[List[np.ndarray]] = None,
        anchor_labels_a: Optional[np.ndarray] = None,
        anchor_trials_b: Optional[List[np.ndarray]] = None,
        anchor_labels_b: Optional[np.ndarray] = None,
        anchor_classes: Optional[List[int]] = None,
        device: str = "cpu",
        anchor_method: str = "fgw",
        fgw_anchor_weight: float = 0.5,
    ) -> Tuple[np.ndarray, float]:
        mz = MoriZwanzigBoundaryOperator()
        D_a = mz.extract_intrinsic_memory_distance(spont_a)
        D_b = mz.extract_intrinsic_memory_distance(spont_b)
        use_gpu_path = device.lower().strip() in ("auto", "cuda", "mps", "metal")

        has_anchors = (
            anchor_trials_a is not None
            and anchor_labels_a is not None
            and anchor_trials_b is not None
            and anchor_labels_b is not None
            and anchor_classes is not None
        )
        anchor_cost = None
        anchor_w = 0.0

        if has_anchors:
            sp_a_all, sp_b_all = np.vstack(spont_a), np.vstack(spont_b)
            mu_a, sd_a = sp_a_all.mean(axis=0), np.maximum(1e-6, sp_a_all.std(axis=0))
            mu_b, sd_b = sp_b_all.mean(axis=0), np.maximum(1e-6, sp_b_all.std(axis=0))
            Xa = (np.stack([self._trial_summary_vec(tr) for tr in anchor_trials_a], axis=0) - mu_a) / sd_a
            Xb = (np.stack([self._trial_summary_vec(tr) for tr in anchor_trials_b], axis=0) - mu_b) / sd_b
            n_anc = len(anchor_classes)

            # Validate every anchor class is present on both sides (prevents silent NaN!)
            for k in anchor_classes:
                if not np.any(anchor_labels_a == k) or not np.any(anchor_labels_b == k):
                    raise ValueError(f"Anchor class {k} has zero samples in source or target anchor labels.")

            if anchor_method == "fgw":
                prof_a = np.zeros((D_a.shape[0], n_anc), dtype=np.float64)
                prof_b = np.zeros((D_b.shape[0], n_anc), dtype=np.float64)
                for idx_k, k in enumerate(anchor_classes):
                    prof_a[:, idx_k] = Xa[anchor_labels_a == k].mean(axis=0)
                    prof_b[:, idx_k] = Xb[anchor_labels_b == k].mean(axis=0)
                prof_a /= np.maximum(1e-6, np.linalg.norm(prof_a, axis=1, keepdims=True))
                prof_b /= np.maximum(1e-6, np.linalg.norm(prof_b, axis=1, keepdims=True))
                anchor_cost = np.sum((prof_a[:, None, :] - prof_b[None, :, :]) ** 2, axis=-1)
                anchor_w = float(fgw_anchor_weight)
            else:
                Z_a = _classical_mds(D_a, dim=self.mds_dim)
                Z_b = _classical_mds(D_b, dim=self.mds_dim)
                d_eff = min(Z_a.shape[1], Z_b.shape[1])
                Z_a, Z_b = Z_a[:, :d_eff], Z_b[:, :d_eff]

                C_a, C_b = np.zeros((n_anc, d_eff)), np.zeros((n_anc, d_eff))
                for idx_k, k in enumerate(anchor_classes):
                    pa = np.maximum(0.0, Xa[anchor_labels_a == k].mean(axis=0)) ** 2
                    pb = np.maximum(0.0, Xb[anchor_labels_b == k].mean(axis=0)) ** 2
                    C_a[idx_k] = (pa / max(1e-8, float(np.sum(pa)))) @ Z_a
                    C_b[idx_k] = (pb / max(1e-8, float(np.sum(pb)))) @ Z_b

                U_p, _, Vt_p = np.linalg.svd(C_b.T @ C_a)
                Z_b_aligned = Z_b @ (U_p @ Vt_p)
                cost_nd = np.sum((Z_a[:, None, :] - Z_b_aligned[None, :, :]) ** 2, axis=-1)
                if use_gpu_path:
                    from .gpu_gw import sinkhorn_ot_gpu

                    T, loss = sinkhorn_ot_gpu(cost_nd, eps=self.eps, n_iters=100, device=device)
                else:
                    m_a, m_b = D_a.shape[0], D_b.shape[0]
                    T = _sinkhorn_log(cost_nd, np.full(m_a, 1.0 / m_a), np.full(m_b, 1.0 / m_b), eps=self.eps, n_iters=100)
                    loss = float(np.sum(cost_nd * T))
                self.T_map = T
                return T, loss

        if use_gpu_path:
            from .gpu_gw import entropic_gromov_wasserstein_gpu

            T, loss = entropic_gromov_wasserstein_gpu(
                D_a, D_b, eps=self.eps, n_outer=50, n_restarts=18, seed=7,
                anchor_cost=anchor_cost, anchor_weight=anchor_w, device=device,
            )
        else:
            T, loss = entropic_gromov_wasserstein(
                D_a, D_b, eps=self.eps, n_outer=50, n_restarts=18, seed=7,
                anchor_cost=anchor_cost, anchor_weight=anchor_w,
            )
        self.T_map = T
        return T, loss

    def predict_target(self, trials_b: List[np.ndarray], mean_b: np.ndarray, std_b: np.ndarray) -> np.ndarray:
        assert self.W_dec_a is not None and self.b_dec_a is not None and self.T_map is not None
        Xb = np.stack([self._trial_summary_vec(tr) for tr in trials_b], axis=0)
        Xbn = (Xb - mean_b) / np.maximum(1e-6, std_b)
        X_in_a = Xbn @ (self.T_map * self.T_map.shape[0]).T
        return np.argmax(X_in_a @ self.W_dec_a + self.b_dec_a, axis=1)
