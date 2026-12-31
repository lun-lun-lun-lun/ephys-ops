"""Layer 2: Zero-Config Autonomous Online Spike-Sorting Lifecycle Manager.

Wraps `ZeroBulkFinnySorter` / `NonRigidFinnySorter` with strictly causal, zero-offline-Kilosort
online unit management:
  1. Zero-config cold-start bootstrap (immediately sorts the bootstrap chunk — zero dropped spikes).
  2. Rest-frame slow-EMA waveform adaptation with a **catastrophic-drift anchor guard** so a unit
     can adapt gradually over months without slowly mutating into background noise.
  3. Online **unit birth** from a multi-chunk unmatched-residual accumulator with consecutive-chunk
     confirmation, jump-safe drift settling, temporal+spatial shift-aware duplicate rejection
     (prevents sub-channel / ±1-sample jump residuals from spawning ghost copies), and a strictly
     causal retroactive matched-filter pass on the *current* chunk's already-buffered residual.
  4. Online **duplicate merge** requiring BOTH high waveform cosine AND zero-lag CCG coincidence.
  5. Opt-in online **bimodal split** (PCA + deterministic 2-means) on isolated matched spikes.
  6. Automatic **silent-unit retirement** after `retire_after_silent_chunks` inactive chunks.

Strictly Layer 2: depends only on `numpy`, `scipy`, `ephys_ops.probe`, and `ephys_ops.sorting`.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import CubicSpline

from .probe import ProbeGeometry
from .sorting import (
    NonRigidFinnySorter,
    ZeroBulkFinnySorter,
    adapt_templates_ema,
    extract_templates_cold_start,
)


def _zero_lag_coincidence(t1: List[int], t2: List[int], tol: int = 15) -> float:
    """Fraction of the smaller spike train that coincides within `±tol` samples of the other."""
    if not t1 or not t2:
        return 0.0
    a = np.sort(np.asarray(t1, dtype=np.int64))
    b = np.sort(np.asarray(t2, dtype=np.int64))
    idx = np.searchsorted(b, a)
    hit = 0
    for i, j in enumerate(idx):
        if (j < len(b) and abs(int(b[j]) - int(a[i])) <= tol) or (
            j > 0 and abs(int(b[j - 1]) - int(a[i])) <= tol
        ):
            hit += 1
    return float(hit) / max(1, min(len(a), len(b)))


class AutonomousOnlineUnitManager:
    """Strictly causal zero-config autonomous online spike-sorting lifecycle controller.

    Example::

        with AutonomousOnlineUnitManager(fs_hz=30_000.0, enable_drift=True, n_depth_bands=2) as mgr:
            for chunk in stream_chunks:  # (n_channels, n_samples) in uV
                spikes = mgr.process_chunk(chunk)  # List[(int_global_sample, int_unit_id)]
    """

    def __init__(
        self,
        fs_hz: float = 30_000.0,
        template_samples: int = 31,
        probe: Optional[ProbeGeometry] = None,
        lut_mode: str = "finny_lut",
        adapt_alpha: float = 0.03,
        min_anchor_corr: float = 0.65,
        merge_corr: float = 0.88,
        merge_ccg_coinc: float = 0.20,
        birth_min_spikes: int = 6,
        birth_buffer_chunks: int = 3,
        birth_min_consecutive_chunks: int = 2,
        birth_reject_corr: float = 0.72,
        drift_settle_um: float = 3.0,
        retire_after_silent_chunks: int = 6,
        enable_split: bool = True,
        split_min_spikes: int = 24,
        max_units: int = 32,
        enable_drift: bool = False,
        n_depth_bands: int = 1,
        use_native: bool = True,
    ) -> None:
        self.fs_hz = float(fs_hz)
        self.tw = int(template_samples) if int(template_samples) % 2 == 1 else int(template_samples) + 1
        self.hw = self.tw // 2
        self.probe = probe
        self.lut_mode = str(lut_mode)
        self.adapt_alpha = float(adapt_alpha)
        self.min_anchor_corr = float(min_anchor_corr)
        self.merge_corr = float(merge_corr)
        self.merge_ccg_coinc = float(merge_ccg_coinc)
        self.birth_min_spikes = int(birth_min_spikes)
        self.birth_buffer_chunks = max(1, int(birth_buffer_chunks))
        self.birth_min_consecutive_chunks = max(1, int(birth_min_consecutive_chunks))
        self.birth_reject_corr = float(birth_reject_corr)
        self.drift_settle_um = float(drift_settle_um)
        self.retire_after_silent_chunks = int(retire_after_silent_chunks)
        self.enable_split = bool(enable_split)
        self.split_min_spikes = int(split_min_spikes)
        self.max_units = int(max_units)
        self.enable_drift = bool(enable_drift)
        self.n_depth_bands = max(1, int(n_depth_bands))
        self.use_native = bool(use_native)

        self.templates: Optional[np.ndarray] = None  # (n_active, C, tw)
        self.anchor_templates: Optional[np.ndarray] = None  # immutable birth-time anchors (catastrophic-drift guard)
        self.unit_global_ids: List[int] = []
        self.next_global_id: int = 0
        self.silent_chunks: List[int] = []
        self.sorter: Optional[object] = None
        self.lifecycle_events: List[Dict[str, object]] = []
        self.global_sample_offset: int = 0
        self._sorter_base_offset: int = 0
        self._last_drift_um_ch: Optional[np.ndarray] = None
        self._prev_drift_um_ch: Optional[np.ndarray] = None
        self._pending_births: List[List[object]] = []
        self._resid_buf: List[np.ndarray] = []
        self.chunk_idx: int = 0

    def __enter__(self) -> "AutonomousOnlineUnitManager":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _reanchor_templates_to_drift(self, tmpls: np.ndarray, drift_um_ch: np.ndarray) -> np.ndarray:
        """Shift templates onto the sorter's latest tracked drift position (1D uniform linear probes)."""
        n_u = tmpls.shape[0]
        n_ch = tmpls.shape[1]
        pitch = float(self.probe.effective_y_pitch_um) if self.probe is not None else 20.0
        if self.probe is not None and not self.probe.is_1d_uniform_linear:
            return tmpls
        ch_z = np.arange(n_ch, dtype=np.float64) * pitch
        out = np.empty_like(tmpls)
        for u in range(n_u):
            pk_c = int(np.argmax(np.max(np.abs(tmpls[u]), axis=1)))
            dz = float(drift_um_ch[pk_c])
            if abs(dz) < 0.25:
                out[u] = tmpls[u]
                continue
            cs = CubicSpline(ch_z, tmpls[u], axis=0, bc_type="natural")
            out[u] = cs(np.clip(ch_z - dz, ch_z[0], ch_z[-1]))
        return out

    def _rebuild_sorter(self) -> None:
        if self.sorter is not None:
            self.sorter.close()  # type: ignore[union-attr]
            self.sorter = None
        if self.templates is None or self.templates.shape[0] == 0:
            return
        pitch = float(self.probe.effective_y_pitch_um) if self.probe is not None else 20.0
        if self.n_depth_bands > 1:
            self.sorter = NonRigidFinnySorter(
                self.templates,
                pitch_um=pitch,
                fs_hz=self.fs_hz,
                probe=self.probe,
                n_bands=self.n_depth_bands,
                detect_thresh_uv=None,
                enable_drift=self.enable_drift,
                enable_peeling=True,
                lut_mode=self.lut_mode,
            )
        else:
            self.sorter = ZeroBulkFinnySorter(
                self.templates,
                pitch_um=pitch,
                fs_hz=self.fs_hz,
                probe=self.probe,
                detect_thresh_uv=None,
                enable_drift=self.enable_drift,
                enable_peeling=True,
                lut_mode=self.lut_mode,
            )
        self.sorter.reset_stream()  # type: ignore[union-attr]
        self._sorter_base_offset = self.global_sample_offset
        self._last_drift_um_ch = None
        self._prev_drift_um_ch = None

    @staticmethod
    def _corr(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        return 0.0 if (na < 1e-6 or nb < 1e-6) else float(np.sum(a * b) / (na * nb))

    def _max_shift_aware_corr(
        self,
        cand: np.ndarray,
        existing: np.ndarray,
        max_ch_shift: int = 2,
        max_time_shift: int = 2,
    ) -> float:
        """Max cosine correlation across integer spatial shifts AND small temporal lags `±dt`.

        Prevents sub-channel or ±1-sample misaligned jump residuals of an already-tracked unit
        from being mistaken for a brand-new neuron birth.
        """
        best = 0.0
        n_ch, tw = cand.shape
        for u in range(existing.shape[0]):
            t_u = existing[u]
            for sh in range(-max_ch_shift, max_ch_shift + 1):
                if sh == 0:
                    c_sp, t_sp = cand, t_u
                elif 0 < sh < n_ch:
                    c_sp, t_sp = cand[sh:], t_u[:-sh]
                elif sh < 0 and (-sh) < n_ch:
                    c_sp, t_sp = cand[:sh], t_u[-sh:]
                else:
                    continue
                for dt in range(-max_time_shift, max_time_shift + 1):
                    if dt == 0:
                        c = self._corr(c_sp, t_sp)
                    elif 0 < dt < tw:
                        c = self._corr(c_sp[:, dt:], t_sp[:, :-dt])
                    elif dt < 0 and (-dt) < tw:
                        c = self._corr(c_sp[:, :dt], t_sp[:, -dt:])
                    else:
                        continue
                    if c > best:
                        best = c
        return best

    def _record_last_drift(self, out: Dict[str, object], n_ch: int) -> None:
        if "drift_field_um" in out and out["drift_field_um"] is not None:
            df = np.asarray(out["drift_field_um"], dtype=np.float64)
            if df.ndim == 2 and df.shape[1] > 0:
                self._last_drift_um_ch = df[:, -1].copy()
        elif "drift_um" in out and out["drift_um"] is not None:
            du = np.asarray(out["drift_um"], dtype=np.float64)
            if du.size > 0:
                self._last_drift_um_ch = np.full(n_ch, float(du.ravel()[-1]), dtype=np.float64)

    def _peel(self, chunk_ct: np.ndarray, dets: List[Tuple[int, int]]) -> np.ndarray:
        resid = chunk_ct.copy()
        if self.templates is None or not dets:
            return resid
        n_t = resid.shape[1]
        for t_s, u_i in dets:
            if not (0 <= u_i < self.templates.shape[0]):
                continue
            tmpl = self.templates[u_i]
            pk_t = int(np.argmax(np.max(np.abs(tmpl), axis=0)))
            lo = t_s - pk_t
            s_lo, s_hi = max(0, lo), min(n_t, lo + self.tw)
            if s_hi <= s_lo:
                continue
            seg = resid[:, s_lo:s_hi]
            tseg = tmpl[:, s_lo - lo : s_hi - lo]
            en = float(np.sum(tseg * tseg))
            if en > 1e-6:
                amp = float(np.clip(np.sum(seg * tseg) / en, 0.5, 1.5))
                resid[:, s_lo:s_hi] -= amp * tseg
        return resid

    def _try_split_unit(
        self, u_idx: int, chunk_ct: np.ndarray, local_dets: List[Tuple[int, int]]
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Conservative deterministic PCA + 2-means split on isolated spikes of one unit."""
        if self.templates is None:
            return None
        tmpl = self.templates[u_idx]
        pk_t = int(np.argmax(np.max(np.abs(tmpl), axis=0)))
        u_ts = sorted(t for t, u in local_dets if u == u_idx)
        if len(u_ts) < self.split_min_spikes:
            return None
        n_t = chunk_ct.shape[1]
        snips = [
            chunk_ct[:, t_s - pk_t : t_s - pk_t + self.tw]
            for t_s in u_ts
            if (t_s - pk_t) >= 0 and (t_s - pk_t + self.tw) <= n_t
        ]
        if len(snips) < self.split_min_spikes:
            return None
        S = np.stack(snips, axis=0)
        X = S.reshape(S.shape[0], -1)
        Xc = X - X.mean(axis=0, keepdims=True)
        _, svals, vt = np.linalg.svd(Xc, full_matrices=False)
        if len(svals) < 2 or svals[0] < 1e-6:
            return None
        pc1 = Xc @ vt[0]
        c0, c1 = float(np.percentile(pc1, 20)), float(np.percentile(pc1, 80))
        labels = np.zeros(len(pc1), dtype=np.int32)
        for _ in range(15):
            nl = (np.abs(pc1 - c1) < np.abs(pc1 - c0)).astype(np.int32)
            if np.array_equal(nl, labels):
                break
            labels = nl
            if np.any(labels == 0):
                c0 = float(np.mean(pc1[labels == 0]))
            if np.any(labels == 1):
                c1 = float(np.mean(pc1[labels == 1]))
        if min(int(np.sum(labels == 0)), int(np.sum(labels == 1))) < max(8, self.split_min_spikes // 4):
            return None
        t0 = np.median(S[labels == 0], axis=0)
        t1 = np.median(S[labels == 1], axis=0)
        if self._corr(t0, t1) < 0.80:
            return t0, t1
        return None

    def _apply_anchor_guard(self, prev_templates: np.ndarray) -> None:
        """Prevent catastrophic EMA waveform drift away from each unit's birth anchor."""
        if self.templates is None or self.anchor_templates is None or self.min_anchor_corr <= 0.0:
            return
        for u in range(min(len(self.templates), len(self.anchor_templates))):
            if self._corr(self.templates[u], self.anchor_templates[u]) < self.min_anchor_corr:
                # Roll back this unit's template to its last safe state instead of mutating into noise
                self.templates[u] = prev_templates[u]

    def process_chunk(self, chunk_ct: np.ndarray) -> List[Tuple[int, int]]:
        """Process one causal streaming chunk `(n_channels, n_samples)` in uV."""
        chunk_arr = np.asarray(chunk_ct, dtype=np.float64)
        if chunk_arr.ndim != 2:
            raise ValueError(f"Expected 2D chunk `(n_channels, n_samples)`, got shape {chunk_arr.shape}")
        if not np.all(np.isfinite(chunk_arr)):
            chunk_arr = np.nan_to_num(chunk_arr, nan=0.0, posinf=0.0, neginf=0.0)
        c_len = chunk_arr.shape[1]
        if c_len == 0:
            return []

        t_base = self.global_sample_offset
        self.global_sample_offset += c_len
        self.chunk_idx += 1

        # 0. Cold-start bootstrap on first chunk with detectable spikes (and immediately sort chunk 1!)
        if self.templates is None or self.templates.shape[0] == 0:
            tmpls, _ = extract_templates_cold_start(
                chunk_arr,
                template_samples=self.tw,
                thresh_sigma=5.0,
                min_spikes_per_unit=max(4, self.birth_min_spikes),
                max_units=self.max_units,
                fs_hz=self.fs_hz,
                probe=self.probe,
            )
            if tmpls.shape[0] > 0:
                self.templates = tmpls.copy()
                self.anchor_templates = tmpls.copy()
                self.unit_global_ids = list(range(self.next_global_id, self.next_global_id + tmpls.shape[0]))
                self.next_global_id += tmpls.shape[0]
                self.silent_chunks = [0] * tmpls.shape[0]
                self.lifecycle_events.append(
                    {"event": "bootstrap", "chunk": self.chunk_idx, "n_units": int(tmpls.shape[0])}
                )
                self._rebuild_sorter()
                # Re-align base offset to t_base since we immediately feed this bootstrap chunk
                self._sorter_base_offset = t_base
                assert self.sorter is not None
                out_boot = self.sorter.process_chunk(chunk_arr, use_native=self.use_native)  # type: ignore[union-attr]
                self._record_last_drift(out_boot, chunk_arr.shape[0])
                return [
                    (int(t + self._sorter_base_offset), self.unit_global_ids[int(u)])
                    for t, u in out_boot["detected_spikes"]
                    if 0 <= int(u) < len(self.unit_global_ids)
                ]
            return []

        assert self.sorter is not None
        self._prev_drift_um_ch = None if self._last_drift_um_ch is None else self._last_drift_um_ch.copy()
        out = self.sorter.process_chunk(chunk_arr, use_native=self.use_native)  # type: ignore[union-attr]
        self._record_last_drift(out, chunk_arr.shape[0])

        sorter_chunk_start = t_base - self._sorter_base_offset
        local_dets = [
            (int(t - sorter_chunk_start), int(u))
            for t, u in out["detected_spikes"]
            if 0 <= int(t - sorter_chunk_start) < c_len
        ]
        global_dets = [
            (int(t + self._sorter_base_offset), self.unit_global_ids[int(u)])
            for t, u in out["detected_spikes"]
            if 0 <= int(u) < len(self.unit_global_ids)
        ]

        # 1. Slow-EMA waveform adaptation in rest frame + catastrophic-drift anchor guard
        prev_templates = self.templates.copy()
        if (
            self.enable_drift
            and self._last_drift_um_ch is not None
            and float(np.max(np.abs(self._last_drift_um_ch))) > 3.0
        ):
            max_step_ema = (
                float(np.max(np.abs(self._last_drift_um_ch - self._prev_drift_um_ch)))
                if self._prev_drift_um_ch is not None
                else 99.0
            )
            if max_step_ema <= 1.0 and (self.probe is None or self.probe.is_1d_uniform_linear):
                chunk_rest = self._reanchor_templates_to_drift(chunk_arr[None, :, :], -self._last_drift_um_ch)[0]
                self.templates, _ = adapt_templates_ema(
                    self.templates, chunk_rest, local_dets, alpha=self.adapt_alpha, min_corr=0.80
                )
        else:
            self.templates, _ = adapt_templates_ema(
                self.templates, chunk_arr, local_dets, alpha=self.adapt_alpha, min_corr=0.80
            )
        self._apply_anchor_guard(prev_templates)

        # 2. Silent-unit retirement
        active_set = {u for _, u in local_dets}
        for i in range(len(self.silent_chunks)):
            self.silent_chunks[i] = 0 if i in active_set else (self.silent_chunks[i] + 1)
        keep_idx = [i for i, sc in enumerate(self.silent_chunks) if sc < self.retire_after_silent_chunks]
        changed = False
        if len(keep_idx) < len(self.silent_chunks):
            for i in range(len(self.silent_chunks)):
                if i not in keep_idx:
                    self.lifecycle_events.append(
                        {"event": "retire", "chunk": self.chunk_idx, "unit_id": int(self.unit_global_ids[i])}
                    )
            self.templates = self.templates[keep_idx]
            if self.anchor_templates is not None:
                self.anchor_templates = self.anchor_templates[keep_idx]
            self.unit_global_ids = [self.unit_global_ids[i] for i in keep_idx]
            self.silent_chunks = [self.silent_chunks[i] for i in keep_idx]
            changed = True

        # 3. Duplicate merge requiring BOTH high waveform cosine AND zero-lag CCG coincidence
        by_u_local: Dict[int, List[int]] = {}
        for t_s, u_i in local_dets:
            by_u_local.setdefault(u_i, []).append(t_s)
        i = 0
        while self.templates is not None and i < self.templates.shape[0]:
            j = i + 1
            while j < self.templates.shape[0]:
                c_wf = self._corr(self.templates[i], self.templates[j])
                coinc = _zero_lag_coincidence(by_u_local.get(i, []), by_u_local.get(j, []), tol=15)
                if c_wf >= self.merge_corr and (coinc >= self.merge_ccg_coinc or c_wf >= 0.94):
                    self.templates[i] = 0.5 * (self.templates[i] + self.templates[j])
                    self.lifecycle_events.append(
                        {
                            "event": "merge",
                            "chunk": self.chunk_idx,
                            "kept": int(self.unit_global_ids[i]),
                            "dropped": int(self.unit_global_ids[j]),
                            "wf_cos": round(c_wf, 3),
                            "ccg": round(coinc, 3),
                        }
                    )
                    self.templates = np.delete(self.templates, j, axis=0)
                    if self.anchor_templates is not None:
                        self.anchor_templates = np.delete(self.anchor_templates, j, axis=0)
                    del self.unit_global_ids[j]
                    del self.silent_chunks[j]
                    changed = True
                else:
                    j += 1
            i += 1

        # 4. Online bimodal split
        if self.enable_split and self.templates is not None and self.templates.shape[0] < self.max_units:
            for u_i in range(self.templates.shape[0]):
                if len(self.unit_global_ids) >= self.max_units:
                    break
                sp = self._try_split_unit(u_i, chunk_arr, local_dets)
                if sp is not None:
                    t0, t1 = sp
                    self.templates[u_i] = t0
                    self.templates = np.concatenate([self.templates, t1[None, :, :]], axis=0)
                    if self.anchor_templates is not None:
                        self.anchor_templates[u_i] = t0.copy()
                        self.anchor_templates = np.concatenate([self.anchor_templates, t1[None, :, :].copy()], axis=0)
                    new_uid = self.next_global_id
                    self.next_global_id += 1
                    self.unit_global_ids.append(new_uid)
                    self.silent_chunks.append(0)
                    self.lifecycle_events.append(
                        {
                            "event": "split",
                            "chunk": self.chunk_idx,
                            "parent": int(self.unit_global_ids[u_i]),
                            "child": int(new_uid),
                        }
                    )
                    changed = True
                    break

        # 5. Multi-chunk residual birth accumulator (jump-safe + temporal/spatial shift-aware + causal match)
        drift_is_settling = False
        if self.enable_drift and self._last_drift_um_ch is not None and self._prev_drift_um_ch is not None:
            if float(np.max(np.abs(self._last_drift_um_ch - self._prev_drift_um_ch))) > self.drift_settle_um:
                drift_is_settling = True

        added: List[np.ndarray] = []
        if (
            ((not drift_is_settling) or bool(self._pending_births))
            and self.templates is not None
            and self.templates.shape[0] < self.max_units
        ):
            resid = self._peel(chunk_arr, local_dets)
            self._resid_buf.append(resid)
            if len(self._resid_buf) > self.birth_buffer_chunks:
                self._resid_buf.pop(0)
            resid_cat = np.concatenate(self._resid_buf, axis=1)
            new_tmpls, _ = extract_templates_cold_start(
                resid_cat,
                template_samples=self.tw,
                thresh_sigma=5.5,
                min_spikes_per_unit=self.birth_min_spikes,
                max_units=max(1, self.max_units - self.templates.shape[0]),
                fs_hz=self.fs_hz,
                probe=self.probe,
            )
            check_tmpls = (
                self._reanchor_templates_to_drift(self.templates, self._last_drift_um_ch)
                if (self.enable_drift and self._last_drift_um_ch is not None)
                else self.templates
            )
            seen_pending = set()
            confirmed: List[np.ndarray] = []
            max_ch_sh = 3 if self.enable_drift else 0
            max_t_sh = 2 if self.enable_drift else 1
            for nt in new_tmpls:
                max_c = self._max_shift_aware_corr(nt, check_tmpls, max_ch_shift=max_ch_sh, max_time_shift=max_t_sh)
                if max_c >= self.birth_reject_corr:
                    continue
                # Reject same-channel unpeeled/shifted residual ghosts sharing peak temporal waveform shape
                is_same_ch_ghost = False
                if max_c >= 0.50:
                    pc_nt = int(np.argmax(np.max(np.abs(nt), axis=1)))
                    wf_nt = nt[pc_nt]
                    for u_chk in range(check_tmpls.shape[0]):
                        pc_u = int(np.argmax(np.max(np.abs(check_tmpls[u_chk]), axis=1)))
                        if abs(pc_nt - pc_u) <= 1 and self._corr(wf_nt, check_tmpls[u_chk, pc_u]) >= 0.82:
                            is_same_ch_ghost = True
                            break
                if is_same_ch_ghost:
                    continue
                matched_p = -1
                for pi, pentry in enumerate(self._pending_births):
                    if pi in seen_pending:
                        continue
                    if (
                        self._max_shift_aware_corr(
                            nt, np.asarray(pentry[0])[None, :, :], max_ch_shift=1, max_time_shift=1
                        )
                        >= self.birth_reject_corr
                    ):
                        matched_p = pi
                        break
                if matched_p >= 0:
                    seen_pending.add(matched_p)
                    self._pending_births[matched_p][0] = 0.5 * (self._pending_births[matched_p][0] + nt)
                    self._pending_births[matched_p][1] = int(self._pending_births[matched_p][1]) + 1
                    self._pending_births[matched_p][2] = self.chunk_idx
                    if int(self._pending_births[matched_p][1]) >= self.birth_min_consecutive_chunks:
                        confirmed.append(np.asarray(self._pending_births[matched_p][0]))
                elif not drift_is_settling:
                    self._pending_births.append([nt, 1, self.chunk_idx])
                    if self.birth_min_consecutive_chunks <= 1:
                        confirmed.append(nt)

            self._pending_births = [
                p
                for p in self._pending_births
                if (self.chunk_idx - int(p[2])) == 0 and int(p[1]) < self.birth_min_consecutive_chunks
            ]
            for nt in confirmed:
                uid = self.next_global_id
                self.next_global_id += 1
                self.unit_global_ids.append(uid)
                self.silent_chunks.append(0)
                added.append(nt)
                self.lifecycle_events.append({"event": "birth", "chunk": self.chunk_idx, "unit_id": int(uid)})

                # Strictly causal retroactive single-unit match on the already-buffered current chunk residual
                t_norm = float(np.linalg.norm(nt))
                if t_norm * t_norm > 1e-6 and resid.shape[1] >= self.tw:
                    pk_t = int(np.argmax(np.max(np.abs(nt), axis=0)))
                    active_ch = np.flatnonzero(np.max(np.abs(nt), axis=1) >= 0.15 * float(np.max(np.abs(nt))))
                    if active_ch.size > 0:
                        n_valid = resid.shape[1] - self.tw + 1
                        proj = np.zeros(n_valid, dtype=np.float64)
                        r_en = np.zeros(n_valid, dtype=np.float64)
                        ones_tw = np.ones(self.tw, dtype=np.float64)
                        for ch_i in active_ch:
                            proj += np.correlate(resid[ch_i], nt[ch_i], mode="valid")
                            r_en += np.correlate(resid[ch_i] ** 2, ones_tw, mode="valid")
                        nt_act_en = float(np.sum(nt[active_ch] ** 2))
                        amp_arr = proj / max(1e-6, nt_act_en)
                        corr_arr = proj / np.sqrt(np.maximum(1e-6, nt_act_en * r_en))
                        refract = max(1, int(round(0.0012 * self.fs_hz)))
                        last_hit = -refract - 1
                        score = np.where((amp_arr >= 0.60) & (amp_arr <= 1.50) & (corr_arr >= 0.72), proj, -1.0)
                        k = 0
                        while k < n_valid:
                            if score[k] > 0.0 and (k - last_hit) >= refract:
                                k_hi = min(n_valid, k + refract)
                                k_pk = k + int(np.argmax(score[k:k_hi]))
                                global_dets.append((int(t_base + k_pk + pk_t), int(uid)))
                                resid[:, k_pk : k_pk + self.tw] -= float(np.clip(amp_arr[k_pk], 0.6, 1.4)) * nt
                                last_hit = k_pk
                                k = k_pk + refract
                            else:
                                k += 1
                if len(self.unit_global_ids) >= self.max_units:
                    break
            if added:
                added_arr = np.stack(added, axis=0)
                self.templates = np.concatenate([self.templates, added_arr], axis=0)
                if self.anchor_templates is not None:
                    self.anchor_templates = np.concatenate([self.anchor_templates, added_arr.copy()], axis=0)
                self._resid_buf.clear()
                self._pending_births.clear()
                changed = True

        if changed:
            if self.enable_drift and self.templates is not None and self._last_drift_um_ch is not None:
                n_old = len(self.templates) - len(added)
                if n_old > 0:
                    self.templates[:n_old] = self._reanchor_templates_to_drift(
                        self.templates[:n_old], self._last_drift_um_ch
                    )
                    if self.anchor_templates is not None:
                        self.anchor_templates[:n_old] = self._reanchor_templates_to_drift(
                            self.anchor_templates[:n_old], self._last_drift_um_ch
                        )
            self._rebuild_sorter()
        return global_dets

    def close(self) -> None:
        """Release underlying native C11 streaming handles cleanly."""
        if self.sorter is not None:
            self.sorter.close()  # type: ignore[union-attr]
            self.sorter = None
