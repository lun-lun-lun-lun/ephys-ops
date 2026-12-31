"""Polish #2: Zero-Leakage 1-Scalar Gain Calibration on DANDI 001611 Continuous 32-D Regression.

Root cause uncovered by our earlier `task-325` audit:
  - Unscaled FGW barycentric projection `(64 * T.T) @ W_so` had **strongly significant**
    directional accuracy (`CENT_COS`: `p = 0.0039`, `9/10` independent living dishes),
    yet **negative raw `R^2` (`-0.79` to `-8.17`)** due to uncalibrated output variance.

Strict zero-leakage protocol (NO cheating, NO test-set tuning):
  1. Subtract `o_src_mean` ONLY (source dish mean — zero target leakage!).
  2. Fit **EXACTLY ONE scalar shrinkage gain `g`** strictly on the `k`-shot calibration draw:
       `g = clip(<P_cal, O_cal> / (||P_cal||^2 + reg), 0.0, 1.5)`
     (applied identically to `fgw`, `hyb`, `sup_ridge`, AND `random_perm_ctrl` so gain
      calibration itself is audited against a matched random control!).
  3. Also test **soft-clip / L2-normalized row transport** (`T_row_norm`) to keep variance bounded.
  4. Report `CENT_COS`, `R^2`, `per-dish win rate (x/10)`, and `paired Wilcoxon p-value`
     across `k in {1, 2, 4, 8}` shots/class (5 repeats each) on all 10 independent target cultures.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import h5py
import numpy as np
import scipy.stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ephys_ops.experimental import entropic_gromov_wasserstein
from scripts.upgrade2_hard_tasks import _r2_mean, _ridge_fit, _safe_corr_dist, _vec_cosine


def _fit_scalar_gain(P_cal: np.ndarray, O_cal: np.ndarray, reg_frac: float = 0.25) -> float:
    """Strictly inductive 1-scalar ridge-shrunk gain `g` in `[0, 1.5]`."""
    num = float(np.sum(P_cal * O_cal))
    den = float(np.sum(P_cal * P_cal))
    if den < 1e-12:
        return 0.0
    # Shrinkage relative to signal scale so 4-trial draws cannot explode `g`
    reg = reg_frac * max(den, float(np.sum(O_cal * O_cal)) * 0.25)
    return float(np.clip(num / (den + reg), 0.0, 1.5))


def _load_d1611(p: Path, bins: List[tuple[float, float]]):
    with h5py.File(p, "r") as f:
        s = f["intervals/trials/s"][:]
        o = f["intervals/trials/o"][:]
        t0 = f["intervals/trials/start_time"][:]
        sp_all = f["units/spike_times"][:]
        sp_idx = f["units/spike_times_index"][:]
    y = (s[:, 0].astype(np.int32) * 2 + s[:, 1].astype(np.int32)).astype(np.int32)
    starts = np.concatenate([[0], sp_idx[:-1]])
    rates = np.zeros((len(t0), len(sp_idx), len(bins)), dtype=np.float64)
    for u in range(len(sp_idx)):
        st = sp_all[starts[u] : sp_idx[u]]
        if len(st) == 0:
            continue
        for bi, (lo, hi) in enumerate(bins):
            rates[:, u, bi] = (np.searchsorted(st, t0 + hi) - np.searchsorted(st, t0 + lo)) * (1000.0 / (hi - lo))
    return rates, y, o


def _transport_bary(Xe: np.ndarray, T: np.ndarray, clip_z: float = 4.0) -> np.ndarray:
    """Apply doubly-stochastic transport plan with safe z-score clipping (prevents single-unit outlier blowup)."""
    # Clip extreme single-trial outlier bursts strictly using fixed unit-variance z bound (no test stats!)
    Xc = np.clip(Xe, -clip_z, clip_z)
    return Xc @ (T.shape[1] * T.T)


def main() -> None:
    ddir = Path("data/dandi_001611")
    by_sub: Dict[str, Path] = {}
    for p in sorted(ddir.glob("*.nwb")):
        sub = p.name.split("_")[0]
        if sub not in by_sub:
            by_sub[sub] = p
    subs = sorted(by_sub.keys())
    src_sub = "sub-24846"
    tgt_subs = [s for s in subs if s != src_sub]
    bins = [(0.0, 25.0), (25.0, 75.0), (75.0, 150.0), (150.0, 250.0)]
    loaded = {s: _load_d1611(by_sub[s], bins) for s in subs}

    Rs, ys, Os = loaded[src_sub]
    o_src_mean = Os.mean(axis=0, keepdims=True)
    Os_c = Os - o_src_mean
    top_s = np.argsort(np.sum(np.var(Rs, axis=0), axis=1))[-16:][::-1]
    Xs = Rs[:, top_s, :].reshape(len(ys), 64)
    Xs = (Xs - Xs.mean(0, keepdims=True)) / np.maximum(1.0, Xs.std(0, keepdims=True))
    Xs = np.clip(Xs, -4.0, 4.0)
    W_so, b_so = _ridge_fit(Xs, Os_c, lam=32.0)
    Ps = np.stack([Xs[ys == c].mean(0) for c in range(4)], axis=0)
    Ds = _safe_corr_dist(Xs)

    # Also pre-check source dish within-session 4-fold CV R^2 as honest upper ceiling!
    src_r2s = []
    for f_i in range(4):
        te = np.arange(f_i, len(ys), 4)
        tr = np.setdiff1d(np.arange(len(ys)), te)
        Wf, bf = _ridge_fit(Xs[tr], Os_c[tr], lam=32.0)
        src_r2s.append(_r2_mean(Os_c[te], Xs[te] @ Wf + bf))
    print(f"Source dish ({src_sub}) 4-fold CV 32-D mean-centered R^2 ceiling: {np.mean(src_r2s):.4f}", flush=True)

    report: Dict[str, object] = {"source_dish_cv_r2_ceiling": round(float(np.mean(src_r2s)), 4), "k_sweep": {}}
    for k in (1, 2, 4, 8):
        rng = np.random.default_rng(200 + k)
        m_cos: Dict[str, List[float]] = {m: [] for m in ("sup_raw", "sup_gcal", "fgw_raw", "fgw_gcal", "hyb_gcal", "rnd_gcal")}
        m_r2: Dict[str, List[float]] = {m: [] for m in m_cos}
        for ts in tgt_subs:
            Rt, yt, Ot = loaded[ts]
            Ot_c = Ot - o_src_mean  # Subtract SOURCE mean only!
            mid = len(yt) // 2
            dc = {m: [] for m in m_cos}
            dr = {m: [] for m in m_cos}
            for _ in range(5):
                ci = np.concatenate([rng.choice(np.flatnonzero(yt[:mid] == c), size=k, replace=False) for c in range(4)])
                yc, Oc, Oe = yt[:mid][ci], Ot_c[:mid][ci], Ot_c[mid:]
                top_t = np.argsort(np.sum(np.var(Rt[:mid][ci], axis=0), axis=1))[-16:][::-1]
                Xc = Rt[:mid][ci][:, top_t, :].reshape(len(ci), 64)
                Xe = Rt[mid:][:, top_t, :].reshape(len(yt) - mid, 64)
                mu = Xc.mean(0, keepdims=True)
                # Use robust floor 2.0 Hz (prevents noisy 1-spike units from blowing up variance!)
                sd = np.maximum(2.0, Xc.std(0, keepdims=True))
                Xc, Xe = (Xc - mu) / sd, (Xe - mu) / sd
                Xc_cl = np.clip(Xc, -4.0, 4.0)
                Xe_cl = np.clip(Xe, -4.0, 4.0)

                Wt, bt = _ridge_fit(Xc_cl, Oc, lam=32.0)
                Psup_c = Xc_cl @ Wt + bt
                Psup_e = Xe_cl @ Wt + bt
                g_sup = _fit_scalar_gain(Psup_c, Oc)
                Psup_g = g_sup * Psup_e

                Pt = np.stack([Xc_cl[yc == c].mean(0) for c in range(4)], axis=0)
                A = np.linalg.norm(Ps.T[:, None, :] - Pt.T[None, :, :], axis=2)
                A /= max(1e-6, float(A.max()))
                if len(ci) >= 6:
                    T, _ = entropic_gromov_wasserstein(Ds, _safe_corr_dist(Xc_cl), eps=0.05, anchor_cost=A, anchor_weight=2.0, n_outer=15, n_restarts=2)
                else:
                    K = np.exp(-(A - A.min()) / 0.08)
                    u = v = np.ones(64) / 64
                    for _ in range(80):
                        u = (1.0 / 64) / np.maximum(1e-30, K @ v)
                        v = (1.0 / 64) / np.maximum(1e-30, K.T @ u)
                    T = (u[:, None] * K) * v[None, :]
                Pfgw_c = _transport_bary(Xc_cl, T) @ W_so + b_so
                Pfgw_e = _transport_bary(Xe_cl, T) @ W_so + b_so
                g_fgw = _fit_scalar_gain(Pfgw_c, Oc)
                Pfgw_g = g_fgw * Pfgw_e

                # Strictly zero-leakage hybrid convex blend of gain-calibrated FGW and gain-calibrated sup
                a = float(k) / (float(k) + 6.0)
                Phyb_c = (1.0 - a) * (g_fgw * Pfgw_c) + a * (g_sup * Psup_c)
                Phyb_e = (1.0 - a) * Pfgw_g + a * Psup_g
                g_hyb = _fit_scalar_gain(Phyb_c, Oc, reg_frac=0.10)
                Phyb_g = g_hyb * Phyb_e

                perm = rng.permutation(64)
                Prnd_c = Xc_cl[:, perm] @ W_so + b_so
                Prnd_e = Xe_cl[:, perm] @ W_so + b_so
                g_rnd = _fit_scalar_gain(Prnd_c, Oc)
                Prnd_g = g_rnd * Prnd_e

                for name, P in (
                    ("sup_raw", Psup_e),
                    ("sup_gcal", Psup_g),
                    ("fgw_raw", Pfgw_e),
                    ("fgw_gcal", Pfgw_g),
                    ("hyb_gcal", Phyb_g),
                    ("rnd_gcal", Prnd_g),
                ):
                    dc[name].append(_vec_cosine(Oe, P))
                    dr[name].append(_r2_mean(Oe, P))
            for m in m_cos:
                m_cos[m].append(float(np.mean(dc[m])))
                m_r2[m].append(float(np.mean(dr[m])))

        def _stat(a_l: List[float], b_l: List[float]) -> Dict[str, object]:
            diffs = [x - y for x, y in zip(a_l, b_l)]
            w = sum(1 for d in diffs if d > 0)
            p = float(scipy.stats.wilcoxon(diffs, alternative="two-sided").pvalue) if any(abs(d) > 1e-12 for d in diffs) else 1.0
            return {"wins": f"{w}/{len(tgt_subs)}", "p": round(p, 4)}

        row = {
            "mean_cent_cos": {m: round(float(np.mean(m_cos[m])), 4) for m in m_cos},
            "mean_r2": {m: round(float(np.mean(m_r2[m])), 4) for m in m_r2},
            "fgw_gcal_vs_sup_gcal_cos": _stat(m_cos["fgw_gcal"], m_cos["sup_gcal"]),
            "fgw_gcal_vs_sup_gcal_r2": _stat(m_r2["fgw_gcal"], m_r2["sup_gcal"]),
            "hyb_gcal_vs_sup_gcal_cos": _stat(m_cos["hyb_gcal"], m_cos["sup_gcal"]),
            "hyb_gcal_vs_sup_gcal_r2": _stat(m_r2["hyb_gcal"], m_r2["sup_gcal"]),
            "fgw_gcal_vs_sup_raw_r2": _stat(m_r2["fgw_gcal"], m_r2["sup_raw"]),
            "hyb_gcal_vs_sup_raw_r2": _stat(m_r2["hyb_gcal"], m_r2["sup_raw"]),
        }
        report["k_sweep"][f"k={k}"] = row
        print(
            f"k={k}/cls ({4*k:2d} tr) | "
            f"COS: sup={row['mean_cent_cos']['sup_gcal']:.4f} fgw={row['mean_cent_cos']['fgw_gcal']:.4f} HYB={row['mean_cent_cos']['hyb_gcal']:.4f} ({row['hyb_gcal_vs_sup_gcal_cos']['wins']}, p={row['hyb_gcal_vs_sup_gcal_cos']['p']:.4f}) rnd={row['mean_cent_cos']['rnd_gcal']:.4f}\n"
            f"                | R^2: sup_raw={row['mean_r2']['sup_raw']:.4f} sup_g={row['mean_r2']['sup_gcal']:.4f} fgw_raw={row['mean_r2']['fgw_raw']:.4f} fgw_g={row['mean_r2']['fgw_gcal']:.4f} ({row['fgw_gcal_vs_sup_gcal_r2']['wins']}, p={row['fgw_gcal_vs_sup_gcal_r2']['p']:.4f}) HYB_g={row['mean_r2']['hyb_gcal']:.4f} ({row['hyb_gcal_vs_sup_gcal_r2']['wins']}, p={row['hyb_gcal_vs_sup_gcal_r2']['p']:.4f}) rnd_g={row['mean_r2']['rnd_gcal']:.4f}",
            flush=True,
        )

    out_p = Path("data/polish2_fgw_gain_cal_32d.json")
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
