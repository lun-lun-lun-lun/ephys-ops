"""Ecosystem & Hardware Integrations (`ephys_ops.integrations`).

Zero-mandatory-dependency adapters connecting `ephys-ops` operators to the tools
electrophysiologists and wetware engineers actually run in December 2026:
  1. **SpikeInterface Preprocessor (`remove_stim_artifacts_spikeinterface`)**:
     Wraps `JointWarburgSparseEraser` as a genuine `spikeinterface.preprocessing.BasePreprocessor`
     when `spikeinterface` is installed (filling the gap where `si.preprocessing.remove_artifacts`
     only supports zeroing, linear/cubic interpolation, or median subtraction), and falls back to
     a lazy duck-typed `ArtifactErasedRecordingView` when `spikeinterface` is not installed.
     Chunk-boundary safe: automatically expands fetch padding to cover any pulse overlapping
     `[start_frame, end_frame)` (even when a pulse starts before `start_frame`).
  2. **Hardware MEA Pulse Exporters & Native SDK Builders**:
     Deterministic intermediate payload serializers + optional native SDK builders (when
     `cl-sdk`, `neuroplatformv2`, or `maxlab` are installed) with December 2026 platform
     hardware-constraint checks:
       - Cortical Labs CL1 (`cl-sdk`, 25 kHz, 3.0 nC charge cap, 20 us step grid, restricted ref chs)
       - FinalSpark Neuroplatform (`neuroplatformv2` / Intan RHS, 30 kHz, 33.33 us sample grid, 5 s upload settle)
       - MaxWell Biosystems MaxOne / MaxTwo (`maxlab`, 20 kHz, 50 us/sample, voltage/current DAC mode, <=32 stim units)
       - Open Ephys / PulsePal biphasic trigger payloads
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .artifact import JointWarburgSparseEraser
from .plasticity import BiphasicPulseSpec
from .probe import ProbeGeometry

# Real December 2026 platform hardware specifications
CL1_RESTRICTED_CHANNELS = frozenset({0, 4, 7, 56, 63})
CL1_MAX_AMP_UA: float = 3.0
CL1_MAX_CHARGE_NC: float = 3.0
CL1_PULSE_STEP_US: float = 20.0
MAXWELL_MAX_STIM_UNITS: int = 32
MAXWELL_DAC_CHANNELS = (0, 1, 2)
FINALSPARK_POST_UPLOAD_WAIT_S: float = 5.0


def _cast_back_dtype(arr: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Safely convert float microvolt/count array back to original recording dtype without int wraparound."""
    dt = np.dtype(dtype)
    if np.issubdtype(dt, np.integer):
        info = np.iinfo(dt)
        return np.clip(np.rint(arr), float(info.min), float(info.max)).astype(dt)
    return arr.astype(dt, copy=False)


try:
    from spikeinterface.core import BaseRecording as _SIBaseRecording
    from spikeinterface.preprocessing.basepreprocessor import (
        BasePreprocessor as _SIBasePreprocessor,
        BasePreprocessorSegment as _SIBasePreprocessorSegment,
    )

    _HAS_SPIKEINTERFACE = True
except ImportError:  # pragma: no cover
    _SIBaseRecording = None  # type: ignore[assignment]
    _SIBasePreprocessor = object  # type: ignore[assignment]
    _SIBasePreprocessorSegment = object  # type: ignore[assignment]
    _HAS_SPIKEINTERFACE = False


if _HAS_SPIKEINTERFACE:

    class WarburgArtifactRemovalSegment(_SIBasePreprocessorSegment):  # type: ignore[misc]
        """Top-level picklable SpikeInterface preprocessor segment with uV gain/offset scaling."""

        def __init__(
            self,
            parent_recording_segment: object,
            trigs_seg: Sequence[int],
            fs_hz: float,
            win_samp: int,
            blank_samp: Optional[int],
            spatial_common_mode: bool,
            preserve_baseline: bool,
            gains: Optional[np.ndarray],
            offsets: Optional[np.ndarray],
            n_total_channels: int,
            eraser_kwargs: Dict[str, object],
            rail_uv: Optional[float] = 3000.0,
        ) -> None:
            super().__init__(parent_recording_segment)
            self._trigs = np.sort(np.asarray(trigs_seg, dtype=np.int64))
            self._fs_hz = float(fs_hz)
            self._win_samp = int(win_samp)
            self._blank_samp = blank_samp
            self._spatial_common_mode = bool(spatial_common_mode)
            self._preserve_baseline = bool(preserve_baseline)
            self._gains = None if gains is None else np.asarray(gains, dtype=np.float64)
            self._offsets = None if offsets is None else np.asarray(offsets, dtype=np.float64)
            self._n_total_channels = int(n_total_channels)
            self._eraser_kwargs = dict(eraser_kwargs)
            self._rail_uv = None if rail_uv is None else float(rail_uv)
            self._eraser = JointWarburgSparseEraser(**self._eraser_kwargs)

        def get_traces(self, start_frame, end_frame, channel_indices):
            sf = 0 if start_frame is None else int(start_frame)
            n_tot = self.get_num_samples()
            ef = n_tot if end_frame is None else int(end_frame)
            fetch_lo, fetch_hi, rel_trigs = _compute_chunk_fetch_bounds(
                self._trigs, sf, ef, n_tot, self._win_samp
            )
            if channel_indices is None:
                req_n_ch = self._n_total_channels
            elif isinstance(channel_indices, slice):
                req_n_ch = len(range(*channel_indices.indices(self._n_total_channels)))
            else:
                req_n_ch = len(channel_indices)
            need_full_cm = (
                bool(rel_trigs)
                and self._spatial_common_mode
                and channel_indices is not None
                and req_n_ch < self._n_total_channels
            )
            fetch_ch = slice(None) if need_full_cm else channel_indices
            raw = self.parent_recording_segment.get_traces(fetch_lo, fetch_hi, fetch_ch)
            if rel_trigs:
                raw_f = np.asarray(raw, dtype=np.float64)
                if self._gains is not None:
                    g = self._gains if need_full_cm or channel_indices is None else self._gains[channel_indices]
                    o = (
                        self._offsets
                        if (self._offsets is not None and (need_full_cm or channel_indices is None))
                        else (self._offsets[channel_indices] if self._offsets is not None else np.zeros_like(g))
                    )
                    uv_in = raw_f * g[None, :] + o[None, :]
                else:
                    g = o = None
                    uv_in = raw_f

                cln_uv = self._eraser.erase_continuous_pulses(
                    uv_in.T,
                    stim_pulse_starts=rel_trigs,
                    window_samples=self._win_samp,
                    sat_blank_samples=self._blank_samp,
                    spatial_common_mode=self._spatial_common_mode,
                    preserve_baseline=self._preserve_baseline,
                    rail_uv=self._rail_uv,
                ).T

                if g is not None and o is not None:
                    safe_g = np.where(np.abs(g) > 1e-12, g, 1.0)
                    raw_cln = (cln_uv - o[None, :]) / safe_g[None, :]
                else:
                    raw_cln = cln_uv
                if need_full_cm and channel_indices is not None:
                    raw_cln = raw_cln[:, channel_indices]
                out = _cast_back_dtype(raw_cln, raw.dtype)
            else:
                out = raw
            rel_lo = sf - fetch_lo
            return out[rel_lo : rel_lo + (ef - sf)]

    class WarburgArtifactRemovalRecording(_SIBasePreprocessor):  # type: ignore[misc]
        """Top-level picklable SpikeInterface `BasePreprocessor` wrapping `JointWarburgSparseEraser`."""

        name = "ephys_ops_warburg_artifact_removal"

        def __init__(
            self,
            recording: object,
            list_triggers: Sequence[Sequence[int]],
            ms_after: float = 2.6,
            ms_blank: Optional[float] = 0.733,
            spatial_common_mode: bool = False,
            preserve_baseline: bool = True,
            eraser: Optional[JointWarburgSparseEraser] = None,
            eraser_kwargs: Optional[Dict[str, object]] = None,
            rail_uv: Optional[float] = 3000.0,
        ) -> None:
            super().__init__(recording)
            fs = float(recording.get_sampling_frequency())
            win_samp = max(16, int(round(float(ms_after) * fs / 1000.0)))
            blank_samp = None if ms_blank is None else max(0, int(round(float(ms_blank) * fs / 1000.0)))
            if eraser is not None:
                op = eraser
            elif eraser_kwargs is not None:
                op = JointWarburgSparseEraser(**eraser_kwargs)
            else:
                op = JointWarburgSparseEraser(fs_hz=fs)
            ser_eraser_kwargs: Dict[str, object] = {
                "fs_hz": op.fs_hz,
                "n_modes": op.n_modes,
                "tau_min_ms": op.tau_min_ms,
                "tau_max_ms": float(op.taus_ms[-1]),
                "huber_delta_uv": op.huber_delta_uv,
                "n_outer_peel": op.n_outer_peel,
                "n_irls_iters": op.n_irls_iters,
                "ridge_eps": op.ridge_eps,
                "mask_half_samples": op.mask_half_samples,
                "spike_mad_thresh": op.spike_mad_thresh,
                "ringing_freqs_hz": list(op.ringing_freqs_hz),
                "ringing_tau_ms": op.ringing_tau_ms,
            }
            gains = offsets = None
            if hasattr(recording, "has_scaleable_traces") and recording.has_scaleable_traces():
                gains = np.asarray(recording.get_channel_gains(), dtype=np.float64)
                offsets = np.asarray(recording.get_channel_offsets(), dtype=np.float64)
            n_ch = int(recording.get_num_channels())
            segs = getattr(recording, "_recording_segments", getattr(recording, "recording_segments", []))
            for seg_i, parent_seg in enumerate(segs):
                t_seg = list_triggers[seg_i] if seg_i < len(list_triggers) else []
                self.add_recording_segment(
                    WarburgArtifactRemovalSegment(
                        parent_recording_segment=parent_seg,
                        trigs_seg=t_seg,
                        fs_hz=fs,
                        win_samp=win_samp,
                        blank_samp=blank_samp,
                        spatial_common_mode=spatial_common_mode,
                        preserve_baseline=preserve_baseline,
                        gains=gains,
                        offsets=offsets,
                        n_total_channels=n_ch,
                        eraser_kwargs=ser_eraser_kwargs,
                        rail_uv=rail_uv,
                    )
                )
            self._kwargs = {
                "recording": recording,
                "list_triggers": [list(map(int, s)) for s in list_triggers],
                "ms_after": float(ms_after),
                "ms_blank": ms_blank,
                "spatial_common_mode": bool(spatial_common_mode),
                "preserve_baseline": bool(preserve_baseline),
                "eraser_kwargs": ser_eraser_kwargs,
                "rail_uv": None if rail_uv is None else float(rail_uv),
            }


def _compute_chunk_fetch_bounds(
    trigs: np.ndarray,
    sf: int,
    ef: int,
    n_total: int,
    win_samp: int,
    baseline_pad: int = 16,
) -> Tuple[int, int, List[int]]:
    """Compute exact padded `[fetch_lo, fetch_hi]` covering EVERY pulse overlapping `[sf, ef)`."""
    if len(trigs) == 0:
        return sf, ef, []
    # Any pulse p overlaps [sf, ef) iff p < ef and p + win_samp > sf
    ov_mask = (trigs < ef) & (trigs + win_samp > sf)
    if not np.any(ov_mask):
        return sf, ef, []
    ov_trigs = trigs[ov_mask]
    fetch_lo = max(0, min(sf, int(ov_trigs[0])) - baseline_pad)
    fetch_hi = min(n_total, max(ef, int(ov_trigs[-1]) + win_samp) + baseline_pad)
    # Include any adjacent pulse that falls inside [fetch_lo, fetch_hi) so overlapping-IPI clamping is exact
    full_mask = (trigs >= fetch_lo) & (trigs < fetch_hi)
    rel_trigs = (trigs[full_mask] - fetch_lo).tolist()
    return fetch_lo, fetch_hi, rel_trigs


class ArtifactErasedRecordingView:
    """Lazy, chunk-boundary-safe duck-typed recording view applying Stage 1 erasure on `get_traces()`.

    Matches the core `spikeinterface.BaseRecording` read interface (`get_sampling_frequency`,
    `get_num_channels`, `get_num_frames`, `get_traces`) without requiring SpikeInterface to be installed.
    """

    def __init__(
        self,
        recording: object,
        list_triggers: Sequence[Sequence[int]],
        ms_after: float = 2.6,
        ms_blank: Optional[float] = 0.733,
        spatial_common_mode: bool = False,
        preserve_baseline: bool = True,
        eraser: Optional[JointWarburgSparseEraser] = None,
        rail_uv: Optional[float] = 3000.0,
    ) -> None:
        self._rec = recording
        self._fs = float(recording.get_sampling_frequency())
        self._triggers = [np.sort(np.asarray(t, dtype=np.int64)) for t in list_triggers]
        self._win_samp = max(16, int(round(float(ms_after) * self._fs / 1000.0)))
        self._blank_samp = None if ms_blank is None else max(0, int(round(float(ms_blank) * self._fs / 1000.0)))
        self._cm = bool(spatial_common_mode)
        self._preserve_baseline = bool(preserve_baseline)
        self._rail_uv = None if rail_uv is None else float(rail_uv)
        self._eraser = eraser or JointWarburgSparseEraser(fs_hz=self._fs)

    def get_sampling_frequency(self) -> float:
        return self._fs

    def get_num_channels(self) -> int:
        return int(self._rec.get_num_channels())

    def get_num_segments(self) -> int:
        return int(self._rec.get_num_segments()) if hasattr(self._rec, "get_num_segments") else len(self._triggers)

    def get_num_frames(self, segment_index: int = 0) -> int:
        if hasattr(self._rec, "get_num_frames"):
            return int(self._rec.get_num_frames(segment_index=segment_index))
        return int(self._rec.get_num_samples(segment_index=segment_index))

    def get_num_samples(self, segment_index: int = 0) -> int:
        return self.get_num_frames(segment_index=segment_index)

    def get_traces(
        self,
        segment_index: int = 0,
        start_frame: Optional[int] = None,
        end_frame: Optional[int] = None,
        channel_indices: Optional[Union[Sequence[int], slice]] = None,
        return_scaled: bool = True,
        return_in_uV: Optional[bool] = None,
    ) -> np.ndarray:
        """Return `(n_frames, n_channels)` SpikeInterface-convention traces with all overlapping pulses erased.

        Supports both SpikeInterface >=0.103 (`return_in_uV`) and <=0.102 (`return_scaled`) keywords.
        """
        eff_scaled = bool(return_scaled) if return_in_uV is None else bool(return_in_uV)
        sf = 0 if start_frame is None else int(start_frame)
        n_total = self.get_num_frames(segment_index)
        ef = n_total if end_frame is None else int(end_frame)
        trigs = self._triggers[segment_index] if segment_index < len(self._triggers) else np.empty(0, dtype=np.int64)
        fetch_lo, fetch_hi, rel_trigs = _compute_chunk_fetch_bounds(trigs, sf, ef, n_total, self._win_samp)

        n_ch_tot = self.get_num_channels()
        if channel_indices is None:
            req_n_ch = n_ch_tot
        elif isinstance(channel_indices, slice):
            req_n_ch = len(range(*channel_indices.indices(n_ch_tot)))
        else:
            req_n_ch = len(channel_indices)
        need_full_cm = (
            bool(rel_trigs)
            and self._cm
            and channel_indices is not None
            and req_n_ch < n_ch_tot
        )
        fetch_ch = None if need_full_cm else channel_indices

        # Try SpikeInterface 0.103+ (`return_in_uV`), then <=0.102 (`return_scaled`), then bare fallback
        raw_orig: Optional[np.ndarray] = None
        for kw in (
            {"channel_indices": fetch_ch, "return_in_uV": eff_scaled},
            {"channel_indices": fetch_ch, "return_scaled": eff_scaled},
        ):
            try:
                raw_orig = np.asarray(
                    self._rec.get_traces(
                        segment_index=segment_index,
                        start_frame=fetch_lo,
                        end_frame=fetch_hi,
                        **kw,
                    )
                )
                break
            except TypeError:
                continue
        if raw_orig is None:
            raw_orig = np.asarray(
                self._rec.get_traces(
                    segment_index=segment_index,
                    start_frame=fetch_lo,
                    end_frame=fetch_hi,
                )
            )
            if eff_scaled and hasattr(self._rec, "has_scaleable_traces") and self._rec.has_scaleable_traces():
                gains = np.asarray(self._rec.get_channel_gains(), dtype=np.float64)
                offsets = np.asarray(self._rec.get_channel_offsets(), dtype=np.float64)
                raw_orig = raw_orig.astype(np.float64) * gains[None, :] + offsets[None, :]
            if fetch_ch is not None:
                raw_orig = raw_orig[:, fetch_ch]

        if rel_trigs:
            raw_t_ch = np.asarray(raw_orig, dtype=np.float64)
            # If caller requested unscaled raw counts on a scaleable recording, erase in physical uV and convert back!
            g_conv = o_conv = None
            if (not eff_scaled) and hasattr(self._rec, "has_scaleable_traces") and self._rec.has_scaleable_traces():
                gains_all = np.asarray(self._rec.get_channel_gains(), dtype=np.float64)
                offsets_all = np.asarray(self._rec.get_channel_offsets(), dtype=np.float64)
                g_conv = gains_all if fetch_ch is None else gains_all[fetch_ch]
                o_conv = offsets_all if fetch_ch is None else offsets_all[fetch_ch]
                uv_t_ch = raw_t_ch * g_conv[None, :] + o_conv[None, :]
            else:
                uv_t_ch = raw_t_ch

            cleaned_ch_t = self._eraser.erase_continuous_pulses(
                uv_t_ch.T,
                stim_pulse_starts=rel_trigs,
                window_samples=self._win_samp,
                sat_blank_samples=self._blank_samp,
                spatial_common_mode=self._cm,
                preserve_baseline=self._preserve_baseline,
                rail_uv=self._rail_uv,
            )
            out_t_ch = cleaned_ch_t.T
            if g_conv is not None and o_conv is not None:
                safe_g = np.where(np.abs(g_conv) > 1e-12, g_conv, 1.0)
                out_t_ch = _cast_back_dtype((out_t_ch - o_conv[None, :]) / safe_g[None, :], raw_orig.dtype)
            if need_full_cm and channel_indices is not None:
                out_t_ch = out_t_ch[:, channel_indices]
        else:
            out_t_ch = raw_orig if not eff_scaled else np.asarray(raw_orig, dtype=np.float64)

        rel_lo = sf - fetch_lo
        rel_hi = rel_lo + (ef - sf)
        return out_t_ch[rel_lo:rel_hi]


def remove_stim_artifacts_spikeinterface(
    recording: object,
    list_triggers: Union[Sequence[int], Sequence[Sequence[int]]],
    ms_after: float = 2.6,
    ms_blank: Optional[float] = 0.733,
    spatial_common_mode: bool = False,
    preserve_baseline: bool = True,
    eraser: Optional[JointWarburgSparseEraser] = None,
    rail_uv: Optional[float] = 3000.0,
) -> object:
    """Apply `JointWarburgSparseEraser` lazily to a SpikeInterface `BaseRecording` (or duck-typed recording).

    Pass `ms_blank=None` for per-channel auto-desaturation, and set `rail_uv` to your amplifier's
    saturation rail in uV (e.g., `1650.0` for MaxWell, `1250.0` for NP1 AP gain 500) or `rail_uv=None`
    for zero-parameter flat-top rail auto-detection.

    If `spikeinterface` is installed AND `recording` is a `BaseRecording`, returns a genuine
    `BasePreprocessor` subclass compatible with `si.run_sorter`, `SortingAnalyzer`, and `.save()`.
    Otherwise returns an `ArtifactErasedRecordingView`.
    """
    if len(list_triggers) == 0:
        norm_trigs: List[List[int]] = [[]]
    elif isinstance(list_triggers[0], (int, np.integer)):
        norm_trigs = [[int(x) for x in list_triggers]]  # type: ignore[union-attr]
    else:
        norm_trigs = [[int(x) for x in seg] for seg in list_triggers]  # type: ignore[union-attr]

    if not _HAS_SPIKEINTERFACE or _SIBaseRecording is None or not isinstance(recording, _SIBaseRecording):
        return ArtifactErasedRecordingView(
            recording=recording,
            list_triggers=norm_trigs,
            ms_after=ms_after,
            ms_blank=ms_blank,
            spatial_common_mode=spatial_common_mode,
            preserve_baseline=preserve_baseline,
            eraser=eraser,
            rail_uv=rail_uv,
        )

    return WarburgArtifactRemovalRecording(
        recording=recording,
        list_triggers=norm_trigs,
        ms_after=ms_after,
        ms_blank=ms_blank,
        spatial_common_mode=spatial_common_mode,
        preserve_baseline=preserve_baseline,
        eraser=eraser,
        rail_uv=rail_uv,
    )


def templates_from_spikeinterface(
    source: object,
    probe: Optional[object] = None,
    template_samples: Optional[int] = None,
    unit_ids: Optional[Sequence[object]] = None,
    causal_filter_fs_hz: Optional[float] = None,
    bandpass_low_hz: float = 300.0,
    bandpass_high_hz: float = 6000.0,
    source_filtered: bool = False,
) -> Tuple[np.ndarray, Optional[ProbeGeometry], Dict[str, object]]:
    """Convert SpikeInterface `SortingAnalyzer` / `WaveformExtractor` / `(U, T, C)` templates to `ephys-ops` `(U, C, T)`.

    Bridges offline Kilosort4 / DARTsort / SpikeInterface curation directly into real-time
    `NonRigidFinnySorter` and `ClosedLoopEphysFrontEnd` deployment with zero mandatory
    SpikeInterface dependency. Optionally aligns offline zero-phase templates to the causal
    Butterworth filter (`causal_filter_fs_hz`): pass `source_filtered=True` if templates were
    extracted from an already-bandpassed recording to apply pure all-pass phase matching
    without double-attenuating the passband.
    """
    raw_tmpls: Optional[np.ndarray] = None
    inferred_probe: Optional[object] = probe
    inferred_unit_ids: Optional[List[object]] = None
    rec_for_geom: Optional[object] = None

    def _try_extract_geom_obj(obj: object) -> Optional[object]:
        if hasattr(obj, "get_probe"):
            try:
                return obj.get_probe()
            except Exception:
                pass
        if hasattr(obj, "get_probegroup"):
            try:
                return obj.get_probegroup()
            except Exception:
                pass
        return None

    if isinstance(source, np.ndarray):
        arr = np.asarray(source, dtype=np.float64)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D templates array `(n_units, n_samples, n_channels)`, got shape {arr.shape}")
        raw_tmpls = arr
    elif hasattr(source, "get_extension"):
        ext = source.get_extension("templates")
        if ext is None:
            raise ValueError("SortingAnalyzer has no 'templates' extension; run `analyzer.compute('templates')` first.")
        raw_tmpls = np.asarray(ext.get_data(), dtype=np.float64)
        if hasattr(source, "unit_ids"):
            inferred_unit_ids = list(source.unit_ids)
        rec_for_geom = getattr(source, "recording", None)
        if inferred_probe is None:
            inferred_probe = _try_extract_geom_obj(source)
        if inferred_probe is None and rec_for_geom is not None:
            inferred_probe = _try_extract_geom_obj(rec_for_geom)
    elif hasattr(source, "get_all_templates"):
        raw_tmpls = np.asarray(source.get_all_templates(), dtype=np.float64)
        if hasattr(source, "sorting") and hasattr(source.sorting, "unit_ids"):
            inferred_unit_ids = list(source.sorting.unit_ids)
        rec_for_geom = getattr(source, "recording", None)
        if inferred_probe is None and rec_for_geom is not None:
            inferred_probe = _try_extract_geom_obj(rec_for_geom)
    else:
        raise TypeError(
            "Expected a SpikeInterface SortingAnalyzer, WaveformExtractor, or numpy `(n_units, n_samples, n_channels)` array."
        )

    assert raw_tmpls is not None
    # Transpose SpikeInterface (n_units, n_samples, n_channels) -> ephys-ops (n_units, n_channels, n_samples)
    tmpls_uct = np.transpose(raw_tmpls, (0, 2, 1)).astype(np.float64, copy=True)
    if not np.all(np.isfinite(tmpls_uct)):
        tmpls_uct = np.where(np.isfinite(tmpls_uct), tmpls_uct, 0.0)

    if unit_ids is not None and inferred_unit_ids is not None:
        id_to_i = {uid: i for i, uid in enumerate(inferred_unit_ids)}
        sel = [id_to_i[uid] for uid in unit_ids if uid in id_to_i]
        tmpls_uct = tmpls_uct[sel]
        inferred_unit_ids = [inferred_unit_ids[i] for i in sel]

    # Optionally center-crop/pad to odd `template_samples` around peak trough
    if template_samples is not None:
        tw = int(template_samples)
        if tw % 2 == 0:
            tw += 1
        cur_t = tmpls_uct.shape[2]
        if cur_t != tw:
            out_t = np.zeros((tmpls_uct.shape[0], tmpls_uct.shape[1], tw), dtype=np.float64)
            hw = tw // 2
            for u in range(tmpls_uct.shape[0]):
                pk_ch = int(np.argmax(np.max(np.abs(tmpls_uct[u]), axis=1)))
                pk_t = int(np.argmax(np.abs(tmpls_uct[u, pk_ch])))
                src_lo = max(0, pk_t - hw)
                src_hi = min(cur_t, pk_t + hw + 1)
                dst_lo = hw - (pk_t - src_lo)
                dst_hi = dst_lo + (src_hi - src_lo)
                out_t[u, :, dst_lo:dst_hi] = tmpls_uct[u, :, src_lo:src_hi]
            tmpls_uct = out_t

    if causal_filter_fs_hz is not None:
        from .sorting import match_templates_to_causal_filter

        tmpls_uct = match_templates_to_causal_filter(
            tmpls_uct,
            fs_hz=float(causal_filter_fs_hz),
            low_hz=bandpass_low_hz,
            high_hz=bandpass_high_hz,
            source_filtered=source_filtered,
        )

    geom: Optional[ProbeGeometry] = None
    if inferred_probe is not None:
        cand_geom = inferred_probe if isinstance(inferred_probe, ProbeGeometry) else ProbeGeometry.from_probeinterface(inferred_probe)
        if cand_geom.n_channels == tmpls_uct.shape[1]:
            geom = cand_geom
    if geom is None:
        # Fallback for multi-probe recordings or channel-location-only SpikeInterface objects
        for loc_src in (source, rec_for_geom):
            if loc_src is None or not hasattr(loc_src, "get_channel_locations"):
                continue
            try:
                locs = np.asarray(loc_src.get_channel_locations(), dtype=np.float64)
                if locs.ndim == 2 and locs.shape[0] == tmpls_uct.shape[1] and locs.shape[1] >= 2:
                    shks = np.zeros(locs.shape[0], dtype=np.int32)
                    if hasattr(loc_src, "get_property"):
                        try:
                            grp = loc_src.get_property("group")
                            if grp is not None and len(grp) == locs.shape[0]:
                                uniq_g = {v: i for i, v in enumerate(dict.fromkeys(np.asarray(grp).tolist()))}
                                shks = np.array([uniq_g[v] for v in np.asarray(grp).tolist()], dtype=np.int32)
                        except Exception:
                            pass
                    geom = ProbeGeometry(x_um=locs[:, 0], y_um=locs[:, 1], shank_ids=shks, name="spikeinterface_locations")
                    break
            except Exception:
                continue

    meta: Dict[str, object] = {
        "n_units": int(tmpls_uct.shape[0]),
        "n_channels": int(tmpls_uct.shape[1]),
        "template_samples": int(tmpls_uct.shape[2]),
        "unit_ids": inferred_unit_ids if inferred_unit_ids is not None else list(range(tmpls_uct.shape[0])),
        "causal_filter_matched": causal_filter_fs_hz is not None,
    }
    return tmpls_uct, geom, meta


def export_pulses_cl1(
    pulses: Sequence[BiphasicPulseSpec],
    fs_hz: float = 25_000.0,
    strict_hardware_check: bool = False,
) -> List[Dict[str, object]]:
    """Serialize pulses into structured Cortical Labs CL1 (`cl-sdk`, 25 kHz) command payloads.

    Validates December 2026 CL1 hardware specs (`cl.app.model`):
      - Charge per phase `<= 3.0 nC` (`CL1_MAX_CHARGE_NC`) and amplitude `<= 3.0 uA`.
      - Pulse widths on the `20 us` CL1 hardware step grid (`CL1_PULSE_STEP_US`).
      - Restricted reference/control channels `{0, 4, 7, 56, 63}` and valid range `[0, 63]`.
    When `strict_hardware_check=True`, raises `ValueError` on any violation; otherwise records
    warnings in `hardware_warnings` for transparent downstream inspection.
    """
    out: List[Dict[str, object]] = []
    for p in pulses:
        an_ua = float(p.anodic_amplitude_ua or p.amplitude_ua)
        an_us = float(p.anodic_phase_width_us or p.phase_width_us)
        warnings: List[str] = []
        if not (0 <= int(p.electrode_id) <= 63):
            warnings.append(f"channel {p.electrode_id} outside CL1 range [0, 63]")
        if int(p.electrode_id) in CL1_RESTRICTED_CHANNELS:
            warnings.append(f"channel {p.electrode_id} is a restricted CL1 reference/control channel {sorted(CL1_RESTRICTED_CHANNELS)}")
        if max(p.charge_per_phase_nc, p.anodic_charge_nc) > CL1_MAX_CHARGE_NC + 1e-9:
            warnings.append(f"charge {max(p.charge_per_phase_nc, p.anodic_charge_nc):.3f} nC exceeds CL1 3.0 nC limit")
        if max(p.amplitude_ua, an_ua) > CL1_MAX_AMP_UA + 1e-9:
            warnings.append(f"amplitude exceeds CL1 {CL1_MAX_AMP_UA} uA limit")
        if abs(p.phase_width_us % CL1_PULSE_STEP_US) > 1e-6 or abs(an_us % CL1_PULSE_STEP_US) > 1e-6:
            warnings.append(f"phase width ({p.phase_width_us}, {an_us}) us not divisible by CL1 20 us step")
        if p.interphase_gap_us > 0.0 and abs(p.interphase_gap_us % CL1_PULSE_STEP_US) > 1e-6:
            warnings.append(f"interphase gap {p.interphase_gap_us} us not divisible by CL1 20 us step")
        q_p1_us = int(round(p.phase_width_us / CL1_PULSE_STEP_US) * CL1_PULSE_STEP_US)
        q_p2_us = int(round(an_us / CL1_PULSE_STEP_US) * CL1_PULSE_STEP_US)
        q_net_dc_nc = (an_ua * q_p2_us - float(p.amplitude_ua) * q_p1_us) * 1e-3
        if abs(q_net_dc_nc) > 1e-6:
            warnings.append(
                f"20 us quantization breaks charge balance: quantized net_dc={q_net_dc_nc:.4f} nC "
                f"(q_p1={q_p1_us} us, q_p2={q_p2_us} us)"
            )
        if strict_hardware_check and warnings:
            raise ValueError(f"CL1 hardware constraint violation: {'; '.join(warnings)}")

        out.append({
            "platform": "cortical_labs_cl1",
            "frame_index": int(round(p.time_ms * fs_hz / 1000.0)),
            "time_ms": round(p.time_ms, 4),
            "channel": int(p.electrode_id),
            "phase1_current_ua": -float(p.amplitude_ua),
            "phase1_duration_us": float(p.phase_width_us),
            "interphase_delay_us": float(p.interphase_gap_us),
            "phase2_current_ua": an_ua,
            "phase2_duration_us": an_us,
            "cl_sdk_stim_design_args": [q_p1_us, -float(p.amplitude_ua), q_p2_us, an_ua],
            "charge_balanced_nc": round(p.net_dc_charge_nc, 12),
            "quantized_net_dc_nc": round(q_net_dc_nc, 12),
            "hardware_warnings": warnings,
            "role": p.phase_role,
        })
    return out


def build_cl1_stim_designs(pulses: Sequence[BiphasicPulseSpec], strict_hardware_check: bool = True) -> List[Tuple[float, object, object]]:
    """Build native `(time_ms, cl.ChannelSet, cl.StimDesign)` objects (requires optional `cl-sdk`)."""
    try:
        import cl  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Install `cl-sdk` to build native Cortical Labs CL1 StimDesign objects.") from exc
    payloads = export_pulses_cl1(pulses, strict_hardware_check=strict_hardware_check)
    built: List[Tuple[float, object, object]] = []
    for item in payloads:
        if strict_hardware_check and float(item["interphase_delay_us"]) > 0.0:
            raise ValueError(
                f"4-argument cl.StimDesign does not encode non-zero interphase_delay_us={item['interphase_delay_us']}; "
                "set interphase_gap_us=0.0 (or platform_profile='cortical_labs_cl1') for exact CL1 execution."
            )
        args = item["cl_sdk_stim_design_args"]
        built.append((float(item["time_ms"]), cl.ChannelSet(int(item["channel"])), cl.StimDesign(*args)))
    return built


def export_pulses_finalspark(
    pulses: Sequence[BiphasicPulseSpec],
    fs_hz: float = 30_000.0,
    strict_hardware_check: bool = False,
) -> List[Dict[str, object]]:
    """Serialize pulses into FinalSpark Neuroplatform (`neuroplatformv2` / Intan RHS, 30 kHz) payloads.

    Quantizes durations onto the Intan RHS sample clock (`1e6 / fs_hz = 33.333 us/sample`),
    verifies post-quantization DC charge balance, assigns Intan static `trigger_key` slots
    (`0..15`), and annotates the required `post_upload_wait_s = 5.0` recording-resume settle
    window after `IntanController.upload_stimparam()`. Note that because uploading new
    `StimParam` tables halts FinalSpark recording for >= 5 s, fast (< 1 s) closed-loop trials
    must pre-quantize stimulation waveforms into <= 16 static trigger keys.
    """
    sample_us = 1_000_000.0 / float(fs_hz)
    max_trigger_keys = 16
    profile_to_key: Dict[Tuple[int, float, int, float, int, int], int] = {}
    out: List[Dict[str, object]] = []
    for p in pulses:
        an_ua = float(p.anodic_amplitude_ua or p.amplitude_ua)
        an_us = float(p.anodic_phase_width_us or p.phase_width_us)
        d1_samp = max(1, int(round(p.phase_width_us / sample_us)))
        d2_samp = max(1, int(round(an_us / sample_us)))
        gap_samp = max(0, int(round(p.interphase_gap_us / sample_us)))
        q_d1_us = d1_samp * sample_us
        q_d2_us = d2_samp * sample_us
        q_net_dc_nc = (an_ua * q_d2_us - float(p.amplitude_ua) * q_d1_us) * 1e-3

        prof_key = (int(p.electrode_id), round(float(p.amplitude_ua), 6), d1_samp, round(an_ua, 6), d2_samp, gap_samp)
        if prof_key not in profile_to_key:
            profile_to_key[prof_key] = len(profile_to_key)
        raw_tkey = profile_to_key[prof_key]
        tkey = raw_tkey % max_trigger_keys

        warnings: List[str] = []
        if abs(p.phase_width_us - q_d1_us) > 0.5:
            warnings.append(f"phase1 {p.phase_width_us} us quantized to {d1_samp} samples ({q_d1_us:.2f} us)")
        if abs(an_us - q_d2_us) > 0.5:
            warnings.append(f"phase2 {an_us} us quantized to {d2_samp} samples ({q_d2_us:.2f} us)")
        if p.interphase_gap_us > 0.0 and abs(p.interphase_gap_us - gap_samp * sample_us) > 0.5:
            warnings.append(f"interphase {p.interphase_gap_us} us quantized to {gap_samp} samples ({gap_samp * sample_us:.2f} us)")
        if abs(q_net_dc_nc) > 1e-6:
            warnings.append(
                f"33.33 us quantization breaks charge balance: quantized net_dc={q_net_dc_nc:+.4f} nC "
                f"(d1={d1_samp} samp, d2={d2_samp} samp)"
            )
        if raw_tkey >= max_trigger_keys:
            warnings.append(
                f"{raw_tkey + 1} unique stimulation profiles exceed FinalSpark {max_trigger_keys} static "
                f"Intan trigger keys (online re-upload halts recording for {FINALSPARK_POST_UPLOAD_WAIT_S:.1f} s)"
            )
        if strict_hardware_check and warnings:
            raise ValueError(f"FinalSpark Intan RHS hardware constraint violation: {'; '.join(warnings)}")

        out.append({
            "platform": "finalspark_neuroplatform",
            "sample_index": int(round(p.time_ms * fs_hz / 1000.0)),
            "time_ms": round(p.time_ms, 4),
            "electrode": int(p.electrode_id),
            "trigger_key": int(tkey),
            "max_static_trigger_keys": max_trigger_keys,
            "polarity": "NegativeFirst",
            "current_ua": float(p.amplitude_ua),
            "phase_duration_us": float(p.phase_width_us),
            "phase_duration_samples": d1_samp,
            "interphase_us": float(p.interphase_gap_us),
            "interphase_samples": gap_samp,
            "anodic_current_ua": an_ua,
            "anodic_duration_us": an_us,
            "anodic_duration_samples": d2_samp,
            "quantized_net_dc_nc": round(q_net_dc_nc, 6),
            "post_upload_wait_s": FINALSPARK_POST_UPLOAD_WAIT_S,
            "hardware_warnings": warnings,
            "role": p.phase_role,
        })
    return out


def build_finalspark_stim_params(
    pulses: Sequence[BiphasicPulseSpec],
    fs_hz: float = 30_000.0,
    strict_hardware_check: bool = True,
) -> List[Tuple[float, object]]:
    """Build native `(time_ms, StimParam)` objects for FinalSpark Neuroplatform (`neuroplatformv2` / `neuroplatform`).

    Supports both modern Dec 2026 `neuroplatformv2` Pydantic schemas (`neuroplatformv2.utils.schemas.StimParam`
    and `neuroplatformv2.utils.enumerations.{StimPolarity, StimShape}`) and legacy root-level `StimParam`
    classes seamlessly.
    """
    stim_param_cls = None
    pol_enum = None
    shape_enum = None

    for mod_path in ("neuroplatformv2.utils.schemas", "neuroplatformv2", "neuroplatform"):
        try:
            mod = __import__(mod_path, fromlist=["StimParam", "StimPolarity", "StimShape"])
            if hasattr(mod, "StimParam"):
                stim_param_cls = getattr(mod, "StimParam")
                if pol_enum is None and hasattr(mod, "StimPolarity"):
                    pol_enum = getattr(mod, "StimPolarity")
                if shape_enum is None and hasattr(mod, "StimShape"):
                    shape_enum = getattr(mod, "StimShape")
                break
        except ImportError:
            continue

    if pol_enum is None or shape_enum is None:
        for enum_path in ("neuroplatformv2.utils.enumerations", "neuroplatformv2", "neuroplatform"):
            try:
                emod = __import__(enum_path, fromlist=["StimPolarity", "StimShape"])
                if pol_enum is None and hasattr(emod, "StimPolarity"):
                    pol_enum = getattr(emod, "StimPolarity")
                if shape_enum is None and hasattr(emod, "StimShape"):
                    shape_enum = getattr(emod, "StimShape")
            except ImportError:
                continue

    if stim_param_cls is None:  # pragma: no cover
        raise ImportError(
            "Install `neuroplatformv2` (or `neuroplatform`) to build native FinalSpark StimParam objects."
        )

    payloads = export_pulses_finalspark(pulses, fs_hz=fs_hz, strict_hardware_check=strict_hardware_check)
    neg_first = getattr(pol_enum, "NegativeFirst", "NegativeFirst") if pol_enum is not None else "NegativeFirst"
    biphasic_shape = getattr(shape_enum, "Biphasic", "Biphasic") if shape_enum is not None else "Biphasic"
    biphasic_interphase = (
        getattr(shape_enum, "BiphasicWithInterphaseDelay", biphasic_shape)
        if shape_enum is not None
        else "BiphasicWithInterphaseDelay"
    )

    model_fields = getattr(stim_param_cls, "model_fields", None) or getattr(stim_param_cls, "__fields__", None)
    built: List[Tuple[float, object]] = []
    for item in payloads:
        has_gap = float(item["interphase_us"]) > 0.0
        kwargs: Dict[str, object] = {
            "index": int(item["electrode"]),
            "enable": True,
            "trigger_key": int(item["trigger_key"]),
            "stim_shape": biphasic_interphase if has_gap else biphasic_shape,
            "polarity": neg_first,
            "phase_amplitude1": float(item["current_ua"]),
            "phase_duration1": float(item["phase_duration_us"]),
            "phase_amplitude2": float(item["anodic_current_ua"]),
            "phase_duration2": float(item["anodic_duration_us"]),
            "nb_pulse": 1,
        }
        if has_gap and (model_fields is None or "interphase_delay" in model_fields):
            kwargs["interphase_delay"] = float(item["interphase_us"])
        if model_fields is not None:
            kwargs = {k: v for k, v in kwargs.items() if k in model_fields}
        try:
            sp = stim_param_cls(**kwargs)
        except TypeError:
            sp = stim_param_cls()
            for k, v in kwargs.items():
                if hasattr(sp, k):
                    setattr(sp, k, v)
        built.append((float(item["time_ms"]), sp))
    return built


def export_pulses_maxwell(
    pulses: Sequence[BiphasicPulseSpec],
    fs_hz: float = 20_000.0,
    mode: str = "current",
    dac_baseline: int = 512,
    dac_lsb_mv: float = 2.93,
    dac_lsb_ua: float = 0.02,
    electrode_impedance_kohm: float = 200.0,
    max_voltage_mv: float = 1000.0,
    strict_hardware_check: bool = False,
) -> List[Dict[str, object]]:
    """Serialize pulses into MaxWell Biosystems MaxOne/MaxTwo (`maxlab`, 20 kHz, 50 us/sample) payloads.

    Supports both `mode="current"` (exact constant-current DAC codes via `dac_lsb_ua`, recommended
    for precise charge-controlled stimulation) and `mode="voltage"` (inverting voltage-mode DAC
    codes via first-order ohmic approximation `V_mV = I_uA * Z_kOhm`; note that real capacitive
    double-layer / CPE interfaces draw a transient charging spike under constant-voltage pulses).
    Checks the 32-stimulation-unit MaxOne/MaxTwo simultaneous routing limit, MaxWell hardware
    voltage ceiling (`max_voltage_mv=1000.0` mV for MaxOne/MaxTwo; pass `600.0` for MaxOne+),
    and post-quantization DAC charge balance.
    """
    if mode not in ("current", "voltage"):
        raise ValueError(f"MaxWell mode must be 'current' or 'voltage', got {mode!r}")
    unique_elecs = {int(p.electrode_id) for p in pulses}
    global_warnings: List[str] = []
    if len(unique_elecs) > MAXWELL_MAX_STIM_UNITS:
        global_warnings.append(
            f"{len(unique_elecs)} unique stimulation electrodes exceed MaxWell {MAXWELL_MAX_STIM_UNITS}-unit routing limit"
        )
    if strict_hardware_check and global_warnings:
        raise ValueError(f"MaxWell hardware constraint violation: {'; '.join(global_warnings)}")

    sample_us = 1_000_000.0 / float(fs_hz)  # 50 us @ 20 kHz
    out: List[Dict[str, object]] = []
    for p in pulses:
        an_ua = float(p.anodic_amplitude_ua or p.amplitude_ua)
        an_us = float(p.anodic_phase_width_us or p.phase_width_us)
        c_samp = max(1, int(round(p.phase_width_us / sample_us)))
        g_samp = max(0, int(round(p.interphase_gap_us / sample_us)))
        a_samp = max(1, int(round(an_us / sample_us)))
        # MaxWell MaxOne/MaxTwo stimulation units are INVERTING around dac_baseline=512:
        # cathodic (negative) phase -> DAC > 512 (`512 + offset`), anodic (positive) phase -> DAC < 512 (`512 - offset`).
        # Compute cathodic AND anodic offsets independently so asymmetric biphasic pulses stay balanced.
        v_cat_mv = v_an_mv = 0.0
        if mode == "voltage":
            v_cat_mv = float(p.amplitude_ua * electrode_impedance_kohm)  # First-order ohmic V = I * Z (ignores C_dl)
            v_an_mv = float(an_ua * electrode_impedance_kohm)
            cat_offset = int(round(v_cat_mv / max(1e-6, float(dac_lsb_mv))))
            an_offset = int(round(v_an_mv / max(1e-6, float(dac_lsb_mv))))
        else:
            cat_offset = int(round(float(p.amplitude_ua) / max(1e-6, float(dac_lsb_ua))))
            an_offset = int(round(an_ua / max(1e-6, float(dac_lsb_ua))))
        dac1 = max(0, min(1023, int(dac_baseline + cat_offset)))  # cathodic (negative) phase -> >512
        dac2 = max(0, min(1023, int(dac_baseline - an_offset)))   # anodic (positive) phase -> <512
        cat_lsb_s = (dac1 - int(dac_baseline)) * c_samp
        an_lsb_s = (int(dac_baseline) - dac2) * a_samp
        dac_net_imb = an_lsb_s - cat_lsb_s

        warnings = list(global_warnings)
        if mode == "voltage" and max(v_cat_mv, v_an_mv) > float(max_voltage_mv) + 1e-6:
            warnings.append(
                f"voltage-mode amplitude {max(v_cat_mv, v_an_mv):.1f} mV exceeds MaxWell "
                f"{float(max_voltage_mv):.0f} mV hardware safety ceiling"
            )
        if dac_baseline + cat_offset > 1023 or dac_baseline - an_offset < 0:
            warnings.append(f"{mode}-mode DAC offsets (+{cat_offset}, -{an_offset}) saturate 10-bit DAC [0, 1023]")
        if abs(dac_net_imb) > max(2, int(round(0.05 * max(1, cat_lsb_s)))):
            warnings.append(
                f"{mode}-mode quantized DAC charge imbalance {dac_net_imb:+d} LSB*samples "
                f"(cathodic={cat_lsb_s}, anodic={an_lsb_s})"
            )
        if strict_hardware_check and warnings:
            raise ValueError(f"MaxWell hardware constraint violation: {'; '.join(warnings)}")

        entry: Dict[str, object] = {
            "platform": "maxwell_hd_mea",
            "mode": mode,
            "frame_index": int(round(p.time_ms * fs_hz / 1000.0)),
            "time_ms": round(p.time_ms, 4),
            "electrode_id": int(p.electrode_id),
            "cathodic_ua": float(p.amplitude_ua),
            "cathodic_samples": c_samp,
            "interphase_samples": g_samp,
            "anodic_ua": an_ua,
            "anodic_samples": a_samp,
            "dac_baseline": int(dac_baseline),
            "dac_phase1_code": dac1,
            "dac_phase2_code": dac2,
            "dac_net_charge_imbalance_lsb_samples": int(dac_net_imb),
            "hardware_warnings": warnings,
            "role": p.phase_role,
        }
        if mode == "voltage":
            entry["ohmic_voltage_approximation"] = True
        else:
            entry["requires_stim_unit_current_mode"] = True
            entry["dac_lsb_ua_assumed"] = float(dac_lsb_ua)
        out.append(entry)
    return out


def build_maxwell_sequence(
    pulses: Sequence[BiphasicPulseSpec],
    dac_channel: int = 0,
    mode: str = "current",
    dac_baseline: int = 512,
    dac_lsb_mv: float = 2.93,
    dac_lsb_ua: float = 0.02,
    electrode_impedance_kohm: float = 200.0,
    max_voltage_mv: float = 1000.0,
    electrode_to_dac: Optional[Dict[int, int]] = None,
    allow_shared_dac: bool = False,
) -> object:
    """Build a native `maxlab.Sequence()` with multi-DAC routing & strict collision detection (requires `maxlab`).

    Note: Standard MaxLab Live scripts initialize `StimulationUnit`s via `.set_voltage_mode()`
    and `maxlab.util.query_DAC_lsb_mV()`. Because `Sequence` only emits `DAC(dch, code)`
    commands, pass `mode="voltage"` when driving voltage-mode units, or ensure your stimulation
    units are explicitly configured for current mode with matching `dac_lsb_ua` when using the
    default `mode="current"`.
    """
    try:
        import maxlab  # type: ignore[import-not-found]
        import maxlab.chip  # type: ignore[import-not-found]
        import maxlab.system  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Install `maxlab` to build native MaxWell Biosystems sequences.") from exc

    payloads = export_pulses_maxwell(
        pulses, mode=mode, dac_baseline=dac_baseline, dac_lsb_mv=dac_lsb_mv, dac_lsb_ua=dac_lsb_ua,
        electrode_impedance_kohm=electrode_impedance_kohm, max_voltage_mv=max_voltage_mv,
        strict_hardware_check=True,
    )
    unique_elecs = sorted({int(item["electrode_id"]) for item in payloads})
    if electrode_to_dac is None:
        if len(unique_elecs) > 1 and not allow_shared_dac:
            raise ValueError(
                f"Pulses target {len(unique_elecs)} distinct electrodes {unique_elecs} without `electrode_to_dac` "
                "mapping. Supply `electrode_to_dac={eid: dac_ch}` (MaxWell DACs 0..2) or set `allow_shared_dac=True` "
                "if all electrodes are intentionally connected to one stimulation DAC."
            )
        routing = {eid: int(dac_channel) for eid in unique_elecs}
    else:
        missing = [eid for eid in unique_elecs if eid not in electrode_to_dac]
        if missing:
            raise ValueError(f"Electrodes {missing} missing from `electrode_to_dac` routing map.")
        routing = {int(k): int(v) for k, v in electrode_to_dac.items()}

    # Validate non-overlapping pulse frames per DAC and build exact event timeline across DACs
    dac_busy_until: Dict[int, int] = {}
    events: List[Tuple[int, int, int]] = []  # (frame, dac_ch, dac_code)
    for item in sorted(payloads, key=lambda x: int(x["frame_index"])):
        dch = routing[int(item["electrode_id"])]
        if dch not in MAXWELL_DAC_CHANNELS:
            raise ValueError(
                f"Invalid MaxWell DAC channel {dch} for electrode {item['electrode_id']}; "
                f"MaxOne/MaxTwo support DAC channels {MAXWELL_DAC_CHANNELS}."
            )
        f0 = int(item["frame_index"])
        c_s = int(item["cathodic_samples"])
        g_s = int(item["interphase_samples"])
        a_s = int(item["anodic_samples"])
        f_end = f0 + c_s + g_s + a_s
        if f0 < dac_busy_until.get(dch, 0):
            raise ValueError(
                f"Overlapping pulses on MaxWell DAC {dch} (electrode {item['electrode_id']}): "
                f"frame {f0} starts before previous pulse finishes at frame {dac_busy_until[dch]}."
            )
        dac_busy_until[dch] = f_end
        events.append((f0, dch, int(item["dac_phase1_code"])))
        if g_s > 0:
            events.append((f0 + c_s, dch, int(dac_baseline)))
            events.append((f0 + c_s + g_s, dch, int(item["dac_phase2_code"])))
        else:
            events.append((f0 + c_s, dch, int(item["dac_phase2_code"])))
        events.append((f_end, dch, int(dac_baseline)))

    # Collapse zero-gap colliding (frame, dac_ch) commands so back-to-back pulses skip redundant baseline resets
    merged_events: Dict[Tuple[int, int], int] = {}
    for f_ev, dch, code in events:
        merged_events[(f_ev, dch)] = code
    ordered_events = sorted((f_ev, dch, code) for (f_ev, dch), code in merged_events.items())
    seq = maxlab.Sequence()
    cur_frame = 0
    for f_ev, dch, code in ordered_events:
        if f_ev > cur_frame:
            seq.append(maxlab.system.DelaySamples(f_ev - cur_frame))
            cur_frame = f_ev
        seq.append(maxlab.chip.DAC(dch, code))
    return seq


def export_pulses_pulsepal(
    pulses: Sequence[BiphasicPulseSpec],
    channel_map: Optional[Dict[int, int]] = None,
    isolator_gain_ua_per_volt: float = 100.0,
    max_voltage_v: float = 10.0,
    strict_hardware_check: bool = False,
) -> List[Dict[str, object]]:
    """Serialize pulses into Open Ephys / PulsePal v1/v2 (4-channel ±10 V) trigger payloads.

    PulsePal hardware provides 4 voltage output channels (`1..4`, ±10 V) driving external
    constant-current stimulus isolators (e.g. A-M Systems 2200/3800 or Digitimer DS4). Maps
    logical electrode IDs via `channel_map`, converts microamp current to isolator command
    voltages (`Phase1Voltage`, `Phase2Voltage`), and enforces channel `{1..4}` and `±10 V`
    compliance limits.
    """
    gain = float(isolator_gain_ua_per_volt)
    if gain <= 0.0:
        raise ValueError(f"isolator_gain_ua_per_volt must be positive, got {gain}")
    out: List[Dict[str, object]] = []
    for p in pulses:
        an_ua = float(p.anodic_amplitude_ua or p.amplitude_ua)
        an_us = float(p.anodic_phase_width_us or p.phase_width_us)
        out_ch = int(channel_map[int(p.electrode_id)]) if (channel_map is not None and int(p.electrode_id) in channel_map) else int(p.electrode_id)
        v1 = -float(p.amplitude_ua) / gain
        v2 = an_ua / gain
        warnings: List[str] = []
        if channel_map is not None and int(p.electrode_id) not in channel_map:
            warnings.append(f"electrode {p.electrode_id} not in PulsePal channel_map")
        if out_ch not in (1, 2, 3, 4):
            warnings.append(f"output_channel {out_ch} outside PulsePal hardware range {{1, 2, 3, 4}}")
        if max(abs(v1), abs(v2)) > float(max_voltage_v) + 1e-9:
            warnings.append(
                f"command voltage ({v1:+.3f} V, {v2:+.3f} V) exceeds PulsePal +/-{float(max_voltage_v):.1f} V ceiling"
            )
        if strict_hardware_check and warnings:
            raise ValueError(f"PulsePal hardware constraint violation: {'; '.join(warnings)}")
        out.append({
            "platform": "pulsepal",
            "onset_ms": round(p.time_ms, 4),
            "electrode_id": int(p.electrode_id),
            "output_channel": out_ch,
            "is_biphasic": True,
            "IsBiphasic": 1,
            "phase1_ua": -float(p.amplitude_ua),
            "phase1_us": float(p.phase_width_us),
            "interphase_us": float(p.interphase_gap_us),
            "phase2_ua": an_ua,
            "phase2_us": an_us,
            "Phase1Voltage": round(v1, 6),
            "Phase2Voltage": round(v2, 6),
            "isolator_gain_ua_per_volt": gain,
            "Phase1Duration": round(p.phase_width_us * 1e-6, 9),
            "InterPhaseInterval": round(p.interphase_gap_us * 1e-6, 9),
            "Phase2Duration": round(an_us * 1e-6, 9),
            "hardware_warnings": warnings,
            "role": p.phase_role,
        })
    return out
