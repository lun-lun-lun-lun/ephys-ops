"""Probe geometry primitives (`ephys_ops.probe`) for 1D linear, 2D staggered, and HD-MEA arrays.

Provides explicit physical electrode coordinates `(x_um, y_um, shank_id)` and column-wise
depth grouping so spatial drift interpolation (Stage 2) operates strictly along probe depth `y`
within each `(shank, x)` column rather than smearing across staggered columns (e.g. Neuropixels
1.0/2.0) or 2D MEA grids (Utah, MaxWell MaxOne/MaxTwo, Cortical Labs CL1, FinalSpark).

Interoperates cleanly with `probeinterface` when installed (zero mandatory dependency).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class ProbeGeometry:
    """Immutable physical electrode layout in micrometers."""

    x_um: np.ndarray
    y_um: np.ndarray
    shank_ids: np.ndarray
    name: str = "custom"

    def __post_init__(self) -> None:
        x = np.asarray(self.x_um, dtype=np.float64).ravel()
        y = np.asarray(self.y_um, dtype=np.float64).ravel()
        s = np.asarray(self.shank_ids, dtype=np.int32).ravel()
        if not (len(x) == len(y) == len(s) and len(x) > 0):
            raise ValueError(
                f"x_um ({len(x)}), y_um ({len(y)}), and shank_ids ({len(s)}) must have equal non-zero length."
            )
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            raise ValueError("Probe coordinates x_um and y_um must be strictly finite.")
        object.__setattr__(self, "x_um", x)
        object.__setattr__(self, "y_um", y)
        object.__setattr__(self, "shank_ids", s)

    @property
    def n_channels(self) -> int:
        return int(len(self.y_um))

    @property
    def n_shanks(self) -> int:
        """Number of distinct shanks present in this probe geometry."""
        return int(len(np.unique(self.shank_ids)))

    @property
    def positions_um(self) -> np.ndarray:
        """Return `(n_channels, 2)` array of `(x_um, y_um)` coordinates."""
        return np.column_stack([self.x_um, self.y_um])

    @property
    def is_1d_uniform_linear(self) -> bool:
        """True if contacts form a single shank, single x-column, uniformly ascending in y."""
        if len(np.unique(self.shank_ids)) > 1:
            return False
        if float(np.ptp(self.x_um)) > 1e-6:
            return False
        if self.n_channels <= 1:
            return True
        dy = np.diff(self.y_um)
        if float(np.min(dy)) <= 0.0:
            return False
        return bool(np.allclose(dy, dy[0], rtol=1e-4, atol=1e-4))

    @property
    def column_y_pitch_um(self) -> float:
        """Median positive depth spacing along each `(shank, x)` column (e.g. 40 um on staggered NP1)."""
        diffs: List[float] = []
        for _, col_idx in self.column_groups():
            if len(col_idx) >= 2:
                ys = self.y_um[col_idx]
                dy = np.diff(ys)
                pos = dy[dy > 1e-6]
                if len(pos) > 0:
                    diffs.append(float(np.median(pos)))
        if diffs:
            return float(np.median(diffs))
        return 20.0

    @property
    def effective_y_pitch_um(self) -> float:
        """Median positive vertical row spacing per shank (e.g. 20 um on staggered NP1, 15 um on NP2)."""
        shank_diffs: List[float] = []
        for shk in np.unique(self.shank_ids):
            ys = np.unique(np.round(self.y_um[self.shank_ids == shk], 3))
            if len(ys) >= 2:
                dy = np.diff(ys)
                pos = dy[dy > 1e-6]
                if len(pos) > 0:
                    shank_diffs.append(float(np.median(pos)))
        if shank_diffs:
            return float(np.median(shank_diffs))
        return self.column_y_pitch_um

    def column_groups(self, x_tol_um: float = 1.0) -> List[Tuple[Tuple[int, float], np.ndarray]]:
        """Group channel indices by `(shank_id, quantized_x)` sorted by ascending depth `y_um`.

        For staggered probes (e.g. Neuropixels 1.0 with 4 x-offsets `0, 16, 32, 48 um`),
        each `(shank, x)` column is interpolated strictly along its own vertical axis `y`,
        avoiding cross-column waveform distortion.
        """
        buckets: Dict[Tuple[int, int], List[int]] = {}
        for ch in range(self.n_channels):
            key = (int(self.shank_ids[ch]), int(round(float(self.x_um[ch]) / max(1e-6, x_tol_um))))
            buckets.setdefault(key, []).append(ch)

        groups: List[Tuple[Tuple[int, float], np.ndarray]] = []
        for (shk, _), chs in sorted(buckets.items()):
            arr = np.array(chs, dtype=np.int32)
            order = np.argsort(self.y_um[arr], kind="mergesort")
            arr_sorted = arr[order]
            x_rep = float(np.mean(self.x_um[arr_sorted]))
            groups.append(((shk, x_rep), arr_sorted))
        return groups

    def neighbors_within(self, center_ch: int, radius_um: float) -> np.ndarray:
        """Return all same-shank channel indices within Euclidean `radius_um` of `center_ch`."""
        shk = int(self.shank_ids[center_ch])
        dx = self.x_um - self.x_um[center_ch]
        dy = self.y_um - self.y_um[center_ch]
        dist = np.hypot(dx, dy)
        mask = (self.shank_ids == shk) & (dist <= float(radius_um) + 1e-9)
        return np.flatnonzero(mask).astype(np.int32)

    def depth_band_masks(
        self,
        n_bands: int,
        pad_um: float,
        per_shank: bool = False,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Partition probe into depth zones returning `(owned_chs, padded_chs)` per band.

        When `per_shank=True` on multi-shank probes (e.g. 4-shank Neuropixels 2.0), partitions
        each shank independently so physically separated shanks never share one drift scalar.
        """
        n_b = max(1, int(n_bands))
        unique_shanks = np.unique(self.shank_ids)
        out: List[Tuple[np.ndarray, np.ndarray]] = []
        if per_shank and len(unique_shanks) > 1:
            for shk in unique_shanks:
                shk_chs = np.flatnonzero(self.shank_ids == shk).astype(np.int32)
                if len(shk_chs) == 0:
                    continue
                ys = self.y_um[shk_chs]
                y_min, y_max = float(np.min(ys)), float(np.max(ys))
                edges = np.linspace(y_min, y_max + 1e-6, n_b + 1)
                for b in range(n_b):
                    lo, hi = float(edges[b]), float(edges[b + 1])
                    owned = shk_chs[(ys >= lo) & (ys < hi)]
                    padded = shk_chs[(ys >= lo - pad_um) & (ys <= hi + pad_um)]
                    out.append((owned.astype(np.int32), padded.astype(np.int32)))
            return out
        y_min, y_max = float(np.min(self.y_um)), float(np.max(self.y_um))
        edges = np.linspace(y_min, y_max + 1e-6, n_b + 1)
        for b in range(n_b):
            lo, hi = float(edges[b]), float(edges[b + 1])
            owned = np.flatnonzero((self.y_um >= lo) & (self.y_um < hi)).astype(np.int32)
            padded = np.flatnonzero((self.y_um >= lo - pad_um) & (self.y_um <= hi + pad_um)).astype(np.int32)
            out.append((owned, padded))
        return out

    @classmethod
    def linear(cls, n_channels: int, pitch_um: float = 20.0, name: str = "linear") -> "ProbeGeometry":
        """1D vertical linear probe along y."""
        return cls(
            x_um=np.zeros(n_channels, dtype=np.float64),
            y_um=np.arange(n_channels, dtype=np.float64) * float(pitch_um),
            shank_ids=np.zeros(n_channels, dtype=np.int32),
            name=name,
        )

    @classmethod
    def neuropixels_1(cls, n_channels: int = 384) -> "ProbeGeometry":
        """Standard Imec Neuropixels 1.0 staggered 2-column checkerboard geometry (20 um vertical pitch)."""
        x_pattern = np.array([16.0, 48.0, 0.0, 32.0], dtype=np.float64)
        idx = np.arange(n_channels, dtype=np.int32)
        x_um = x_pattern[idx % 4]
        y_um = (idx // 2).astype(np.float64) * 20.0
        return cls(x_um=x_um, y_um=y_um, shank_ids=np.zeros(n_channels, dtype=np.int32), name="neuropixels_1.0")

    @classmethod
    def neuropixels_2_4shank(cls, n_channels: int = 384, shank_pitch_um: float = 250.0) -> "ProbeGeometry":
        """Standard Imec Neuropixels 2.0 4-shank geometry (2 columns/shank, 32 um x-pitch, 15 um y-pitch)."""
        n_shanks = 4
        per_shank = max(2, int(n_channels) // n_shanks)
        xs, ys, shks = [], [], []
        rem = int(n_channels)
        for s in range(n_shanks):
            cnt = per_shank if s < n_shanks - 1 else rem
            if cnt <= 0:
                break
            rem -= cnt
            idx = np.arange(cnt, dtype=np.int32)
            xs.append(float(s) * float(shank_pitch_um) + (idx % 2).astype(np.float64) * 32.0)
            ys.append((idx // 2).astype(np.float64) * 15.0)
            shks.append(np.full(cnt, s, dtype=np.int32))
        return cls(
            x_um=np.concatenate(xs),
            y_um=np.concatenate(ys),
            shank_ids=np.concatenate(shks),
            name="neuropixels_2.0_4shank",
        )

    @classmethod
    def grid_mea(
        cls,
        n_rows: int,
        n_cols: int,
        pitch_x_um: float = 17.5,
        pitch_y_um: float = 17.5,
        name: str = "grid_mea",
    ) -> "ProbeGeometry":
        """2D planar MEA grid (e.g., MaxWell HD-MEA 17.5 um pitch, Utah array 400 um pitch, CL1/FinalSpark)."""
        xs, ys = np.meshgrid(
            np.arange(n_cols, dtype=np.float64) * float(pitch_x_um),
            np.arange(n_rows, dtype=np.float64) * float(pitch_y_um),
        )
        return cls(
            x_um=xs.ravel(),
            y_um=ys.ravel(),
            shank_ids=np.zeros(n_rows * n_cols, dtype=np.int32),
            name=name,
        )

    @classmethod
    def from_probeinterface(cls, probe: object, name: str = "probeinterface") -> "ProbeGeometry":
        """Construct from any `probeinterface.Probe` or `ProbeGroup` duck-typed object.

        Respects `device_channel_indices` when wired contacts are present: filters out unwired
        sites (`device_channel_indices < 0` or NaN/None, e.g. inactive Neuropixels/MaxWell sites)
        and reorders contacts by ascending `device_channel_indices` so row `c` matches
        `recording.get_traces()[:, c]`. Also disambiguates `shank_ids` across multi-probe
        `ProbeGroup`s using `probe_index`.
        """
        def _parse_dev_indices(raw_vals: object, n_tot: int) -> Optional[np.ndarray]:
            if raw_vals is None:
                return None
            out_idx = np.full(n_tot, -1, dtype=np.int64)
            for i, val in enumerate(raw_vals):  # type: ignore[arg-type]
                if val is None:
                    continue
                try:
                    fv = float(val)
                    if np.isfinite(fv) and int(round(fv)) >= 0:
                        out_idx[i] = int(round(fv))
                except (TypeError, ValueError):
                    continue
            return out_idx if np.any(out_idx >= 0) else None

        if hasattr(probe, "to_dataframe"):
            df = probe.to_dataframe()
            x = np.asarray(df["x"], dtype=np.float64)
            y = np.asarray(df["y"], dtype=np.float64)
            n_tot = len(x)
            has_pidx = "probe_index" in df.columns
            has_shk = "shank_ids" in df.columns
            if has_pidx and has_shk:
                raw_keys = list(zip(np.asarray(df["probe_index"]).tolist(), np.asarray(df["shank_ids"]).tolist()))
            elif has_pidx:
                raw_keys = np.asarray(df["probe_index"]).tolist()
            elif has_shk:
                raw_keys = np.asarray(df["shank_ids"]).tolist()
            else:
                raw_keys = [0] * n_tot
            dev_idx = (
                _parse_dev_indices(np.asarray(df["device_channel_indices"]).tolist(), n_tot)
                if "device_channel_indices" in df.columns
                else None
            )
            if dev_idx is not None:
                wired = np.flatnonzero(dev_idx >= 0)
                order = wired[np.argsort(dev_idx[wired], kind="mergesort")]
                x = x[order]
                y = y[order]
                raw_keys = [raw_keys[int(i)] for i in order]
            uniq = {v: i for i, v in enumerate(dict.fromkeys(raw_keys))}
            s = np.array([uniq[v] for v in raw_keys], dtype=np.int32)
            return cls(x_um=x, y_um=y, shank_ids=s, name=name)
        if hasattr(probe, "contact_positions"):
            pos = np.asarray(probe.contact_positions, dtype=np.float64)
            n_tot = len(pos)
            s_raw = getattr(probe, "shank_ids", None)
            raw_keys = [0] * n_tot if s_raw is None else np.asarray(s_raw).tolist()
            dev_idx = _parse_dev_indices(getattr(probe, "device_channel_indices", None), n_tot)
            if dev_idx is not None:
                wired = np.flatnonzero(dev_idx >= 0)
                order = wired[np.argsort(dev_idx[wired], kind="mergesort")]
                pos = pos[order]
                raw_keys = [raw_keys[int(i)] for i in order]
            uniq = {v: i for i, v in enumerate(dict.fromkeys(raw_keys))}
            s = np.array([uniq[v] for v in raw_keys], dtype=np.int32)
            return cls(x_um=pos[:, 0], y_um=pos[:, 1], shank_ids=s, name=name)
        raise TypeError("Expected a probeinterface.Probe / ProbeGroup object with `contact_positions` or `to_dataframe()`.")

    def to_probeinterface(self) -> object:
        """Convert to a `probeinterface.Probe` (requires optional `probeinterface` package)."""
        try:
            import probeinterface as pi
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Install optional dependency `probeinterface` to export Probe objects.") from exc
        pr = pi.Probe(ndim=2, si_units="um")
        pr.set_contacts(positions=self.positions_um, shapes="square", shape_params={"width": 12.0})
        pr.set_shank_ids(self.shank_ids.astype(str))
        pr.set_device_channel_indices(np.arange(self.n_channels, dtype=np.int32))
        return pr
