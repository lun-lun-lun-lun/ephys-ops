"""Optional C11 & CUDA Native Runtime Bridge (`ephys_ops._native`).

Automatically discovers and binds compiled `ephys_ops.{dll,so,dylib}` (Stage 1 & 2 C11 core,
including stateful `EphysSortStream` streaming API) and `ephys_ops_cuda.{dll,so,dylib}`
(Stage 3b native CUDA GW solver) via Python `ctypes`. Falls back cleanly to vectorized
NumPy / PyTorch when native binaries are absent.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


class CArtifactParams(ctypes.Structure):
    _fields_ = [
        ("fs_hz", ctypes.c_float),
        ("n_modes", ctypes.c_int32),
        ("tau_min_ms", ctypes.c_float),
        ("tau_max_ms", ctypes.c_float),
        ("huber_delta_uv", ctypes.c_float),
        ("n_outer_peel", ctypes.c_int32),
        ("n_irls_iters", ctypes.c_int32),
        ("ridge_eps", ctypes.c_float),
        ("mask_half_samples", ctypes.c_int32),
        ("spike_mad_thresh", ctypes.c_float),
    ]


class CSortParams(ctypes.Structure):
    _fields_ = [
        ("n_units", ctypes.c_int32),
        ("n_channels", ctypes.c_int32),
        ("tw", ctypes.c_int32),
        ("n_grid", ctypes.c_int32),
        ("dz_min_um", ctypes.c_float),
        ("dz_step_um", ctypes.c_float),
        ("pitch_um", ctypes.c_float),
        ("fs_hz", ctypes.c_float),
        ("patch_half_ch", ctypes.c_int32),
        ("detect_thresh_uv", ctypes.c_float),
        ("max_peels", ctypes.c_int32),
        ("enable_drift", ctypes.c_int32),
        ("enable_peeling", ctypes.c_int32),
        ("owned_ch_lo", ctypes.c_int32),
        ("owned_ch_hi", ctypes.c_int32),
        ("max_drift_um", ctypes.c_float),
    ]


class CProbeLayout2D(ctypes.Structure):
    _fields_ = [
        ("n_channels", ctypes.c_int32),
        ("n_cols", ctypes.c_int32),
        ("col_offsets", ctypes.POINTER(ctypes.c_int32)),
        ("col_channels", ctypes.POINTER(ctypes.c_int32)),
        ("col_y_um", ctypes.POINTER(ctypes.c_float)),
        ("nbr_offsets", ctypes.POINTER(ctypes.c_int32)),
        ("nbr_channels", ctypes.POINTER(ctypes.c_int32)),
        ("owned_mask", ctypes.POINTER(ctypes.c_uint8)),
    ]


def _pack_layout_2d(layout_dict: Optional[dict]) -> Tuple[Optional[CProbeLayout2D], tuple]:
    """Convert contiguous NumPy CSR arrays into a `CProbeLayout2D` keeping buffers alive."""
    if layout_dict is None:
        return None, ()
    col_off = np.ascontiguousarray(layout_dict["col_offsets"], dtype=np.int32)
    col_chs = np.ascontiguousarray(layout_dict["col_channels"], dtype=np.int32)
    col_y = np.ascontiguousarray(layout_dict["col_y_um"], dtype=np.float32)
    nbr_off = np.ascontiguousarray(layout_dict["nbr_offsets"], dtype=np.int32)
    nbr_chs = np.ascontiguousarray(layout_dict["nbr_channels"], dtype=np.int32)
    own_raw = layout_dict.get("owned_mask", None)
    own_u8 = np.ascontiguousarray(own_raw, dtype=np.uint8) if own_raw is not None else None
    own_ptr = (
        own_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        if own_u8 is not None
        else ctypes.POINTER(ctypes.c_uint8)()
    )
    c_lay = CProbeLayout2D(
        n_channels=int(layout_dict["n_channels"]),
        n_cols=int(layout_dict["n_cols"]),
        col_offsets=col_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        col_channels=col_chs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        col_y_um=col_y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        nbr_offsets=nbr_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nbr_channels=nbr_chs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        owned_mask=own_ptr,
    )
    return c_lay, (col_off, col_chs, col_y, nbr_off, nbr_chs, own_u8)


def _lib_filenames(stem: str) -> Tuple[str, ...]:
    if sys.platform == "win32":
        return (f"{stem}.dll", f"lib{stem}.dll")
    if sys.platform == "darwin":
        return (f"lib{stem}.dylib", f"{stem}.dylib")
    return (f"lib{stem}.so", f"{stem}.so")


def _find_library(stem: str, env_var: str) -> Optional[Path]:
    env_p = os.environ.get(env_var)
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    pkg_dir = Path(__file__).resolve().parent
    pkg_root = pkg_dir.parent
    search_dirs = [
        pkg_dir,
        pkg_dir / "_libs",
        pkg_root / "csrc" / "build",
        pkg_root / "csrc" / "build" / "Release",
        pkg_root / "build",
        pkg_root / "build" / "Release",
    ]
    for d in search_dirs:
        for fn in _lib_filenames(stem):
            cand = d / fn
            if cand.is_file():
                return cand
    return None


_C11_LIB: Optional[ctypes.CDLL] = None
_C11_SEARCHED = False
_C11_HAS_STREAM = False
_C11_HAS_EX = False
_CUDA_LIB: Optional[ctypes.CDLL] = None
_CUDA_SEARCHED = False


def reset_native_cache() -> None:
    """Clear cached native library handles (useful after changing env vars or rebuilding)."""
    global _C11_LIB, _C11_SEARCHED, _C11_HAS_STREAM, _C11_HAS_EX, _CUDA_LIB, _CUDA_SEARCHED
    _C11_LIB = None
    _C11_SEARCHED = False
    _C11_HAS_STREAM = False
    _C11_HAS_EX = False
    _CUDA_LIB = None
    _CUDA_SEARCHED = False


def get_c11_library() -> Optional[ctypes.CDLL]:
    """Load compiled C11 `ephys_ops` shared library if present, else return None."""
    global _C11_LIB, _C11_SEARCHED, _C11_HAS_STREAM, _C11_HAS_EX
    if _C11_SEARCHED:
        return _C11_LIB
    _C11_SEARCHED = True
    path = _find_library("ephys_ops", "EPHYS_OPS_NATIVE_LIB")
    if path is None:
        return None
    try:
        lib = ctypes.CDLL(str(path))
        lib.ephys_artifact_erase_single_f32.argtypes = [
            ctypes.POINTER(CArtifactParams),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.ephys_artifact_erase_single_f32.restype = ctypes.c_int32

        lib.ephys_artifact_erase_array_f32.argtypes = [
            ctypes.POINTER(CArtifactParams),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.ephys_artifact_erase_array_f32.restype = ctypes.c_int32

        if hasattr(lib, "ephys_artifact_erase_array_perch_f32"):
            lib.ephys_artifact_erase_array_perch_f32.argtypes = [
                ctypes.POINTER(CArtifactParams),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_float),
            ]
            lib.ephys_artifact_erase_array_perch_f32.restype = ctypes.c_int32

        if hasattr(lib, "ephys_artifact_erase_rls_f32"):
            lib.ephys_artifact_erase_rls_f32.argtypes = [
                ctypes.POINTER(CArtifactParams),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
            ]
            lib.ephys_artifact_erase_rls_f32.restype = ctypes.c_int32

        lib.ephys_sort_band_f32.argtypes = [
            ctypes.POINTER(CSortParams),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.ephys_sort_band_f32.restype = ctypes.c_int32

        lib.ephys_sort_band_asic_f32.argtypes = [
            ctypes.POINTER(CSortParams),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.ephys_sort_band_asic_f32.restype = ctypes.c_int32

        # Bind optional stateful streaming API if exported by the compiled DLL/SO
        if hasattr(lib, "ephys_sort_stream_create"):
            lib.ephys_sort_stream_create.argtypes = [
                ctypes.POINTER(CSortParams),
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_float,
            ]
            lib.ephys_sort_stream_create.restype = ctypes.c_void_p

            lib.ephys_sort_stream_reset.argtypes = [ctypes.c_void_p]
            lib.ephys_sort_stream_reset.restype = None

            lib.ephys_sort_stream_destroy.argtypes = [ctypes.c_void_p]
            lib.ephys_sort_stream_destroy.restype = None

            lib.ephys_sort_stream_chunk_f32.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int64),
            ]
            lib.ephys_sort_stream_chunk_f32.restype = ctypes.c_int32

            lib.ephys_sort_stream_chunk_asic_f32.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int64),
            ]
            lib.ephys_sort_stream_chunk_asic_f32.restype = ctypes.c_int32
            _C11_HAS_STREAM = True

        if hasattr(lib, "ephys_sort_band_ex_f32") and hasattr(lib, "ephys_sort_stream_create_ex"):
            lib.ephys_sort_band_ex_f32.argtypes = [
                ctypes.POINTER(CSortParams),
                ctypes.POINTER(CProbeLayout2D),
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int64),
            ]
            lib.ephys_sort_band_ex_f32.restype = ctypes.c_int32

            lib.ephys_sort_stream_create_ex.argtypes = [
                ctypes.POINTER(CSortParams),
                ctypes.POINTER(CProbeLayout2D),
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_float,
            ]
            lib.ephys_sort_stream_create_ex.restype = ctypes.c_void_p

            lib.ephys_sort_stream_chunk_i64_f32.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int64),
            ]
            lib.ephys_sort_stream_chunk_i64_f32.restype = ctypes.c_int32

            lib.ephys_sort_stream_chunk_asic_i64_f32.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int64),
            ]
            lib.ephys_sort_stream_chunk_asic_i64_f32.restype = ctypes.c_int32
            if hasattr(lib, "ephys_sort_stream_drain_overflow_i64"):
                lib.ephys_sort_stream_drain_overflow_i64.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_int64),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.c_int32,
                ]
                lib.ephys_sort_stream_drain_overflow_i64.restype = ctypes.c_int32
            _C11_HAS_EX = True

        _C11_LIB = lib
    except (OSError, AttributeError):
        _C11_LIB = None
        _C11_HAS_STREAM = False
        _C11_HAS_EX = False
    return _C11_LIB


def get_cuda_library() -> Optional[ctypes.CDLL]:
    """Load compiled CUDA `ephys_ops_cuda` shared library if present, else return None."""
    global _CUDA_LIB, _CUDA_SEARCHED
    if _CUDA_SEARCHED:
        return _CUDA_LIB
    _CUDA_SEARCHED = True
    path = _find_library("ephys_ops_cuda", "EPHYS_OPS_CUDA_LIB")
    if path is None:
        return None
    try:
        lib = ctypes.CDLL(str(path))
        lib.ephys_gw_solve_cuda_f32.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.ephys_gw_solve_cuda_f32.restype = ctypes.c_int32
        _CUDA_LIB = lib
    except (OSError, AttributeError):
        _CUDA_LIB = None
    return _CUDA_LIB


def has_native_c11() -> bool:
    """Return True if the compiled C11 shared library is loaded and active."""
    return get_c11_library() is not None


def has_native_c11_stream() -> bool:
    """Return True if the compiled C11 shared library exports the stateful streaming API."""
    get_c11_library()
    return _C11_HAS_STREAM


def has_native_c11_2d() -> bool:
    """Return True if the compiled C11 shared library exports 2D probe + int64 streaming APIs."""
    get_c11_library()
    return _C11_HAS_EX


def has_native_cuda() -> bool:
    """Return True if the compiled native CUDA GW shared library is loaded and active."""
    return get_cuda_library() is not None


class NativeSortStream:
    """RAII wrapper around a C11 `EphysSortStream*` stateful streaming handle (1D & 2D, int64 timestamps)."""

    def __init__(
        self,
        params: CSortParams,
        asic_mode: bool = False,
        amp_min: float = 0.58,
        amp_max: float = 1.55,
        layout_2d: Optional[dict] = None,
    ) -> None:
        lib = get_c11_library()
        if lib is None or not _C11_HAS_STREAM:
            raise RuntimeError("Compiled C11 streaming API not available.")
        self._lib = lib
        self._asic = bool(asic_mode)
        self._params = params
        self._use_i64 = bool(_C11_HAS_EX)
        if layout_2d is not None:
            if not _C11_HAS_EX:
                raise RuntimeError("Compiled C11 2D streaming API not available.")
            c_lay, _keep = _pack_layout_2d(layout_2d)
            assert c_lay is not None
            self._handle: Optional[int] = lib.ephys_sort_stream_create_ex(
                ctypes.byref(params), ctypes.byref(c_lay), 1 if self._asic else 0, float(amp_min), float(amp_max)
            )
        else:
            self._handle = lib.ephys_sort_stream_create(
                ctypes.byref(params), 1 if self._asic else 0, float(amp_min), float(amp_max)
            )
        if not self._handle:
            raise RuntimeError("ephys_sort_stream_create returned NULL.")

    def reset(self) -> None:
        if self._handle:
            self._lib.ephys_sort_stream_reset(self._handle)

    def close(self) -> None:
        if self._handle:
            self._lib.ephys_sort_stream_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass

    def process_chunk_finny(
        self,
        lut_W: np.ndarray,
        lut_dW: np.ndarray,
        lut_peak_ch: np.ndarray,
        unit_peak_t: np.ndarray,
        chunk: np.ndarray,
        max_spikes: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        chunk_f32 = np.ascontiguousarray(chunk, dtype=np.float32)
        n_chunk = int(chunk_f32.shape[1])
        max_sp = (
            max(1, int(max_spikes))
            if max_spikes is not None
            else max(1024, int(self._params.n_units * (n_chunk / max(1.0, self._params.fs_hz)) * 400.0))
        )
        out_u = np.empty(max_sp, dtype=np.int32)
        out_d = np.empty(n_chunk, dtype=np.float32)
        refs = ctypes.c_int32(0)
        macs = ctypes.c_int64(0)
        if self._use_i64:
            out_t = np.empty(max_sp, dtype=np.int64)
            n_det = self._lib.ephys_sort_stream_chunk_i64_f32(
                self._handle,
                np.ascontiguousarray(lut_W, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                np.ascontiguousarray(lut_dW, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                np.ascontiguousarray(lut_peak_ch, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                np.ascontiguousarray(unit_peak_t, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                chunk_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                n_chunk,
                out_t.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                out_u.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                max_sp,
                out_d.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(refs),
                ctypes.byref(macs),
            )
        else:
            out_t = np.empty(max_sp, dtype=np.int32)
            n_det = self._lib.ephys_sort_stream_chunk_f32(
                self._handle,
                np.ascontiguousarray(lut_W, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                np.ascontiguousarray(lut_dW, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                np.ascontiguousarray(lut_peak_ch, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                np.ascontiguousarray(unit_peak_t, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                chunk_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                n_chunk,
                out_t.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_u.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                max_sp,
                out_d.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(refs),
                ctypes.byref(macs),
            )
        if n_det < 0:
            raise RuntimeError(f"ephys_sort_stream_chunk_f32 failed with code {n_det}")
        keep = min(n_det, max_sp)
        if n_det > max_sp and hasattr(self._lib, "ephys_sort_stream_drain_overflow_i64"):
            ov_need = int(n_det - max_sp)
            ov_t = np.empty(ov_need, dtype=np.int64)
            ov_u = np.empty(ov_need, dtype=np.int32)
            got = self._lib.ephys_sort_stream_drain_overflow_i64(
                self._handle,
                ov_t.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ov_u.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ov_need,
            )
            if got > 0:
                all_t = np.concatenate([out_t[:keep].astype(np.int64), ov_t[:got]])
                all_u = np.concatenate([out_u[:keep], ov_u[:got]])
                return all_t, all_u, out_d.astype(np.float64), int(refs.value), int(macs.value)
        return out_t[:keep].copy(), out_u[:keep].copy(), out_d.astype(np.float64), int(refs.value), int(macs.value)

    def process_chunk_asic(
        self,
        templates_0: np.ndarray,
        unit_peak_ch0: np.ndarray,
        unit_peak_t: np.ndarray,
        chunk: np.ndarray,
        max_spikes: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        chunk_f32 = np.ascontiguousarray(chunk, dtype=np.float32)
        n_chunk = int(chunk_f32.shape[1])
        max_sp = (
            max(1, int(max_spikes))
            if max_spikes is not None
            else max(1024, int(self._params.n_units * (n_chunk / max(1.0, self._params.fs_hz)) * 400.0))
        )
        out_u = np.empty(max_sp, dtype=np.int32)
        out_d = np.empty(n_chunk, dtype=np.float32)
        refs = ctypes.c_int32(0)
        macs = ctypes.c_int64(0)
        if self._use_i64:
            out_t = np.empty(max_sp, dtype=np.int64)
            n_det = self._lib.ephys_sort_stream_chunk_asic_i64_f32(
                self._handle,
                np.ascontiguousarray(templates_0, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                np.ascontiguousarray(unit_peak_ch0, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                np.ascontiguousarray(unit_peak_t, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                chunk_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                n_chunk,
                out_t.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                out_u.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                max_sp,
                out_d.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(refs),
                ctypes.byref(macs),
            )
        else:
            out_t = np.empty(max_sp, dtype=np.int32)
            n_det = self._lib.ephys_sort_stream_chunk_asic_f32(
                self._handle,
                np.ascontiguousarray(templates_0, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                np.ascontiguousarray(unit_peak_ch0, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                np.ascontiguousarray(unit_peak_t, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                chunk_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                n_chunk,
                out_t.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_u.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                max_sp,
                out_d.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(refs),
                ctypes.byref(macs),
            )
        if n_det < 0:
            raise RuntimeError(f"ephys_sort_stream_chunk_asic_f32 failed with code {n_det}")
        keep = min(n_det, max_sp)
        if n_det > max_sp and hasattr(self._lib, "ephys_sort_stream_drain_overflow_i64"):
            ov_need = int(n_det - max_sp)
            ov_t = np.empty(ov_need, dtype=np.int64)
            ov_u = np.empty(ov_need, dtype=np.int32)
            got = self._lib.ephys_sort_stream_drain_overflow_i64(
                self._handle,
                ov_t.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ov_u.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ov_need,
            )
            if got > 0:
                all_t = np.concatenate([out_t[:keep].astype(np.int64), ov_t[:got]])
                all_u = np.concatenate([out_u[:keep], ov_u[:got]])
                return all_t, all_u, out_d.astype(np.float64), int(refs.value), int(macs.value)
        return out_t[:keep].copy(), out_u[:keep].copy(), out_d.astype(np.float64), int(refs.value), int(macs.value)


def native_erase_single_f32(
    params: CArtifactParams,
    trace_1d: np.ndarray,
    sat_idx: int,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    lib = get_c11_library()
    if lib is None:
        return None
    inp = np.ascontiguousarray(trace_1d, dtype=np.float32)
    cleaned = np.empty_like(inp)
    art = np.empty_like(inp)
    rc = lib.ephys_artifact_erase_single_f32(
        ctypes.byref(params),
        inp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(inp.shape[0]),
        int(sat_idx),
        cleaned.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        art.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return (cleaned.astype(np.float64), art.astype(np.float64)) if rc == 0 else None


def native_erase_array_f32(
    params: CArtifactParams,
    traces_ch_t: np.ndarray,
    sat_idx: int,
    spatial_common_mode: bool,
) -> Optional[np.ndarray]:
    lib = get_c11_library()
    if lib is None:
        return None
    inp = np.ascontiguousarray(traces_ch_t, dtype=np.float32)
    out = np.empty_like(inp)
    rc = lib.ephys_artifact_erase_array_f32(
        ctypes.byref(params),
        inp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(inp.shape[0]),
        int(inp.shape[1]),
        int(sat_idx),
        1 if spatial_common_mode else 0,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out.astype(np.float64) if rc == 0 else None


def native_erase_array_perch_f32(
    params: CArtifactParams,
    traces_ch_t: np.ndarray,
    sat_idx_per_ch: np.ndarray,
    spatial_common_mode: bool,
) -> Optional[np.ndarray]:
    lib = get_c11_library()
    if lib is None or not hasattr(lib, "ephys_artifact_erase_array_perch_f32"):
        return None
    inp = np.ascontiguousarray(traces_ch_t, dtype=np.float32)
    sats = np.ascontiguousarray(sat_idx_per_ch, dtype=np.int32)
    out = np.empty_like(inp)
    rc = lib.ephys_artifact_erase_array_perch_f32(
        ctypes.byref(params),
        inp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(inp.shape[0]),
        int(inp.shape[1]),
        sats.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        1 if spatial_common_mode else 0,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out.astype(np.float64) if rc == 0 else None


def native_sort_band_f32(
    params: CSortParams,
    lut_W: np.ndarray,
    lut_dW: np.ndarray,
    lut_peak_ch: np.ndarray,
    unit_peak_t: np.ndarray,
    recording: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]]:
    lib = get_c11_library()
    if lib is None:
        return None
    rec_f32 = np.ascontiguousarray(recording, dtype=np.float32)
    lut_W_c = np.ascontiguousarray(lut_W, dtype=np.float32)
    lut_dW_c = np.ascontiguousarray(lut_dW, dtype=np.float32)
    lut_pk_c = np.ascontiguousarray(lut_peak_ch, dtype=np.int32)
    peak_t_c = np.ascontiguousarray(unit_peak_t, dtype=np.int32)
    n_samples = int(rec_f32.shape[1])
    max_spikes = max(4096, int(params.n_units * (n_samples / max(1.0, params.fs_hz)) * 300.0))

    for _attempt in range(2):
        out_times = np.empty(max_spikes, dtype=np.int32)
        out_units = np.empty(max_spikes, dtype=np.int32)
        out_drift = np.empty(n_samples, dtype=np.float32)
        refreshes = ctypes.c_int32(0)
        macs = ctypes.c_int64(0)

        n_det = lib.ephys_sort_band_f32(
            ctypes.byref(params),
            lut_W_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            lut_dW_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            lut_pk_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            peak_t_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            rec_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_samples,
            out_times.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_units.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            max_spikes,
            out_drift.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(refreshes),
            ctypes.byref(macs),
        )
        if n_det < 0:
            return None
        if n_det <= max_spikes:
            return (
                out_times[:n_det].copy(),
                out_units[:n_det].copy(),
                out_drift.astype(np.float64),
                int(refreshes.value),
                int(macs.value),
            )
        max_spikes = int(n_det) + 1024
    return None


def native_sort_band_asic_f32(
    params: CSortParams,
    templates_0: np.ndarray,
    unit_peak_ch0: np.ndarray,
    unit_peak_t: np.ndarray,
    recording: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]]:
    lib = get_c11_library()
    if lib is None:
        return None
    rec_f32 = np.ascontiguousarray(recording, dtype=np.float32)
    t0_f32 = np.ascontiguousarray(templates_0, dtype=np.float32)
    pk0_i32 = np.ascontiguousarray(unit_peak_ch0, dtype=np.int32)
    pkt_i32 = np.ascontiguousarray(unit_peak_t, dtype=np.int32)
    n_samples = int(rec_f32.shape[1])
    max_spikes = max(4096, int(params.n_units * (n_samples / max(1.0, params.fs_hz)) * 300.0))

    for _attempt in range(2):
        out_times = np.empty(max_spikes, dtype=np.int32)
        out_units = np.empty(max_spikes, dtype=np.int32)
        out_drift = np.empty(n_samples, dtype=np.float32)
        refreshes = ctypes.c_int32(0)
        macs = ctypes.c_int64(0)

        n_det = lib.ephys_sort_band_asic_f32(
            ctypes.byref(params),
            t0_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pk0_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            pkt_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            rec_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_samples,
            out_times.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_units.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            max_spikes,
            out_drift.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(refreshes),
            ctypes.byref(macs),
        )
        if n_det < 0:
            return None
        if n_det <= max_spikes:
            return (
                out_times[:n_det].copy(),
                out_units[:n_det].copy(),
                out_drift.astype(np.float64),
                int(refreshes.value),
                int(macs.value),
            )
        max_spikes = int(n_det) + 1024
    return None


def native_sort_band_ex_f32(
    params: CSortParams,
    asic_mode: bool,
    amp_min: float,
    amp_max: float,
    unit_peak_t: np.ndarray,
    recording: np.ndarray,
    layout_2d: Optional[dict] = None,
    lut_W: Optional[np.ndarray] = None,
    lut_dW: Optional[np.ndarray] = None,
    lut_peak_ch: Optional[np.ndarray] = None,
    templates_0: Optional[np.ndarray] = None,
    unit_peak_ch0: Optional[np.ndarray] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]]:
    lib = get_c11_library()
    if lib is None or not _C11_HAS_EX:
        return None
    rec_f32 = np.ascontiguousarray(recording, dtype=np.float32)
    pkt_i32 = np.ascontiguousarray(unit_peak_t, dtype=np.int32)
    n_samples = int(rec_f32.shape[1])
    max_spikes = max(4096, int(params.n_units * (n_samples / max(1.0, params.fs_hz)) * 300.0))

    c_lay, _keep_lay = _pack_layout_2d(layout_2d)
    lay_ptr = ctypes.byref(c_lay) if c_lay is not None else ctypes.POINTER(CProbeLayout2D)()

    null_f = ctypes.POINTER(ctypes.c_float)()
    null_i = ctypes.POINTER(ctypes.c_int32)()
    lut_W_c = np.ascontiguousarray(lut_W, dtype=np.float32) if lut_W is not None else None
    lut_dW_c = np.ascontiguousarray(lut_dW, dtype=np.float32) if lut_dW is not None else None
    lut_pk_c = np.ascontiguousarray(lut_peak_ch, dtype=np.int32) if lut_peak_ch is not None else None
    t0_c = np.ascontiguousarray(templates_0, dtype=np.float32) if templates_0 is not None else None
    pk0_c = np.ascontiguousarray(unit_peak_ch0, dtype=np.int32) if unit_peak_ch0 is not None else None

    for _attempt in range(2):
        out_times = np.empty(max_spikes, dtype=np.int32)
        out_units = np.empty(max_spikes, dtype=np.int32)
        out_drift = np.empty(n_samples, dtype=np.float32)
        refreshes = ctypes.c_int32(0)
        macs = ctypes.c_int64(0)

        n_det = lib.ephys_sort_band_ex_f32(
            ctypes.byref(params),
            lay_ptr,
            1 if asic_mode else 0,
            float(amp_min),
            float(amp_max),
            lut_W_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if lut_W_c is not None else null_f,
            lut_dW_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if lut_dW_c is not None else null_f,
            lut_pk_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if lut_pk_c is not None else null_i,
            t0_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if t0_c is not None else null_f,
            pk0_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if pk0_c is not None else null_i,
            pkt_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            rec_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_samples,
            out_times.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_units.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            max_spikes,
            out_drift.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(refreshes),
            ctypes.byref(macs),
        )
        if n_det < 0:
            return None
        if n_det <= max_spikes:
            return (
                out_times[:n_det].copy(),
                out_units[:n_det].copy(),
                out_drift.astype(np.float64),
                int(refreshes.value),
                int(macs.value),
            )
        max_spikes = int(n_det) + 1024
    return None


def native_gw_solve_cuda_f32(
    D_a: np.ndarray,
    D_b: np.ndarray,
    eps: float = 0.025,
    n_outer: int = 45,
    n_sinkhorn: int = 60,
    n_restarts: int = 16,
    seed: int = 0,
    anchor_cost: Optional[np.ndarray] = None,
    anchor_weight: float = 0.0,
) -> Optional[Tuple[np.ndarray, float]]:
    lib = get_cuda_library()
    if lib is None:
        return None
    Da_f = np.ascontiguousarray(D_a, dtype=np.float32)
    Db_f = np.ascontiguousarray(D_b, dtype=np.float32)
    m_a, m_b = int(Da_f.shape[0]), int(Db_f.shape[0])
    anc_ptr = ctypes.POINTER(ctypes.c_float)()
    anc_f: Optional[np.ndarray] = None
    if anchor_cost is not None and anchor_weight > 0.0:
        anc_f = np.ascontiguousarray(anchor_cost, dtype=np.float32)
        anc_ptr = anc_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    T_out = np.empty((m_a, m_b), dtype=np.float32)
    loss_out = ctypes.c_float(0.0)
    rc = lib.ephys_gw_solve_cuda_f32(
        Da_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        m_a,
        Db_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        m_b,
        anc_ptr,
        float(anchor_weight),
        float(eps),
        int(n_outer),
        int(n_sinkhorn),
        int(max(1, n_restarts)),
        int(seed) & 0xFFFFFFFFFFFFFFFF,
        T_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(loss_out),
    )
    if rc != 0:
        return None
    return T_out.astype(np.float64), float(loss_out.value)


def native_erase_rls_f32(
    params: CArtifactParams,
    trace: np.ndarray,
    sat_idx: int,
    warmup_samples: int = 10,
    lambda_rls: float = 0.995,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    lib = get_c11_library()
    if lib is None or not hasattr(lib, "ephys_artifact_erase_rls_f32"):
        return None
    tr_f32 = np.ascontiguousarray(trace, dtype=np.float32)
    n_t = int(tr_f32.shape[0])
    cl_out = np.empty(n_t, dtype=np.float32)
    art_out = np.empty(n_t, dtype=np.float32)
    rc = lib.ephys_artifact_erase_rls_f32(
        ctypes.byref(params),
        tr_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_t,
        int(sat_idx),
        int(warmup_samples),
        float(lambda_rls),
        cl_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        art_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        return None
    return cl_out.astype(np.float64), art_out.astype(np.float64)
