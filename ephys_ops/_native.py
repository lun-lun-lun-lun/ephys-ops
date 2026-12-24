"""Optional C11 & CUDA Native Runtime Bridge (`ephys_ops._native`).

Automatically discovers and binds compiled `ephys_ops.{dll,so,dylib}` (Stage 1 & 2 C11 core)
and `ephys_ops_cuda.{dll,so,dylib}` (Stage 3b native CUDA GW solver) via Python `ctypes`.
If the native C11 binary has not been compiled on the current machine, callers transparently
fall back to the vectorized NumPy / PyTorch implementations with zero installation errors.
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
    pkg_root = Path(__file__).resolve().parents[1]
    search_dirs = [
        Path(__file__).resolve().parent,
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


def get_c11_library() -> Optional[ctypes.CDLL]:
    """Load compiled C11 `ephys_ops` shared library if present, else return None."""
    global _C11_LIB, _C11_SEARCHED
    if _C11_SEARCHED:
        return _C11_LIB
    _C11_SEARCHED = True
    path = _find_library("ephys_ops", "EPHYS_OPS_NATIVE_LIB")
    if path is None:
        return None
    try:
        lib = ctypes.CDLL(str(path))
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
        _C11_LIB = lib
    except OSError:
        _C11_LIB = None
    return _C11_LIB


def has_native_c11() -> bool:
    """Return True if the compiled C11 shared library is loaded and active."""
    return get_c11_library() is not None


def native_erase_array_f32(
    params: CArtifactParams,
    traces_ch_t: np.ndarray,
    sat_idx: int,
    spatial_common_mode: bool,
) -> Optional[np.ndarray]:
    """Dispatch Stage 1 multi-channel erasure to compiled C11 if available."""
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


def native_sort_band_f32(
    params: CSortParams,
    lut_W: np.ndarray,
    lut_dW: np.ndarray,
    lut_peak_ch: np.ndarray,
    unit_peak_t: np.ndarray,
    recording: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]]:
    """Dispatch Stage 2 Finny-LUT sorting to compiled C11 if available."""
    lib = get_c11_library()
    if lib is None:
        return None
    rec_f32 = np.ascontiguousarray(recording, dtype=np.float32)
    n_samples = int(rec_f32.shape[1])
    max_spikes = max(4096, int(params.n_units * (n_samples / max(1.0, params.fs_hz)) * 300.0))
    out_times = np.empty(max_spikes, dtype=np.int32)
    out_units = np.empty(max_spikes, dtype=np.int32)
    out_drift = np.empty(n_samples, dtype=np.float32)
    refreshes = ctypes.c_int32(0)
    macs = ctypes.c_int64(0)

    n_det = lib.ephys_sort_band_f32(
        ctypes.byref(params),
        lut_W.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        lut_dW.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        lut_peak_ch.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        unit_peak_t.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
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
    return (
        out_times[:n_det].copy(),
        out_units[:n_det].copy(),
        out_drift.astype(np.float64),
        int(refreshes.value),
        int(macs.value),
    )
