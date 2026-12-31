"""Upgrade #2 Reviewer-Proof Ablation (11 Distinct Living Cortical Cultures, Zero Leakage).

Answers the exact 3 adversarial-reviewer questions on `multibin_4x_16u` cross-culture transfer:
  1. Does FGW / HYB STILL win under `spatial_only` (per-trial global mean subtracted)?
  2. Does FGW beat stronger `pca_procrustes_16d` and `supervised_target_ridge` with BOTH
     exact accuracy AND balanced `macro_f1`, per-dish win rate (`x/10`), and paired Wilcoxon p-value?
  3. **Killer time-bin confound check:** Is the `multibin` FGW jump real cross-culture
     spatio-temporal transfer, OR just matching `[0-25 ms]` to `[0-25 ms]` globally?
     - `timebin_mean_4d`: averages across all 16 neurons inside each time bin (4 features only!)
     - `within_bin_perm_ctrl`: keeps exact time-bin identity, randomly permutes neurons inside each bin!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import scipy.stats
from scipy.linalg import orthogonal_procrustes

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ephys_ops.experimental import entropic_gromov_wasserstein
from scripts.upgrade2_cross_culture_rigor import (
    _class_protos,
    _fit_ridge_clf,
    _macro_f1,
    _pca_basis_safe,
    _pred_scores,
    _sample_k_per_class,
    _select_and_norm_strict,
    load_raw_culture,
)


def _safe_unit_corr_dist(X: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(axis=0, keepdims=True)
    sd = Xc.std(axis=0, keepdims=True)
    valid = (sd > 1e-9).ravel()
    C = np.zeros((X.shape[1], X.shape[1]), dtype=np.float64)
    if np.any(valid):
        Xn = np.zeros_like(Xc)
        Xn[:, valid] = Xc[:, valid] / sd[:, valid]
        C = (Xn.T @ Xn) / max(1, X.shape[0])
    C = np.clip(C, -1.0, 1.0)
    D = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - C)))
    np.fill_diagonal(D, 0.0)
    return D


def _timebin_means(X_flat: np.ndarray, n_u: int, n_b: int) -> np.ndarray:
    return X_flat.reshape(X_flat.shape[0], n_u, n_b).mean(axis=1)  # (N, n_b)


def _permute_within_bin(X_flat: np.ndarray, n_u: int, n_b: int, rng: np.random.Generator) -> np.ndarray:
    X3 = X_flat.reshape(X_flat.shape[0], n_u, n_b).copy()
    for bi in range(n_b):
        X3[:, :, bi] = X3[:, rng.permutation(n_u), bi]
    return X3.reshape(X_flat.shape[0], n_u * n_b)


def eval_pair_reviewer(
    src_raw: Dict[str, object],
    tgt_raw: Dict[str, object],
    k_shots: int,
    max_units: int,
    n_b: int,
    spatial_only: bool,
    n_repeats: int = 5,
    seed: int = 0,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    Rs, ys = src_raw["rates"], src_raw["y"]
    Rt, yt = tgt_raw["rates"], tgt_raw["y"]
    mid = len(yt) // 2
    Rt_pool, yt_pool = Rt[:mid], yt[:mid]
    Rt_te, yt_te = Rt[mid:], yt[mid:]

    var_s = np.sum(np.var(Rs, axis=0), axis=1)
    top_s = np.argsort(var_s)[-max_units:][::-1]
    Xs = Rs[:, top_s, :].reshape(Rs.shape[0], max_units * n_b)
    Xs = (Xs - Xs.mean(axis=0, keepdims=True)) / np.maximum(1.0, Xs.std(axis=0, keepdims=True))
    if spatial_only:
        Xs = Xs - Xs.mean(axis=1, keepdims=True)
    d_f = Xs.shape[1]
    W_s, b_s = _fit_ridge_clf(Xs, ys, lam=float(d_f) * 0.5)
    Ps = _class_protos(Xs, ys)
    Ds = _safe_unit_corr_dist(Xs)

    # PCA-16D source space (stronger comparator!)
    Us16 = _pca_basis_safe(Xs, 16)
    Zs16 = Xs @ Us16
    Cs16 = _class_protos(Zs16, ys)
    W_p16, b_p16 = _fit_ridge_clf(Zs16, ys, lam=5.0)

    # Time-bin mean (4D only, no unit identity!)
    W_tb, b_tb = _fit_ridge_clf(_timebin_means(Xs, max_units, n_b), ys, lam=1.0)

    methods = [
        "sup_ridge",
        "fgw_kshot",
        "pca_procrustes_16d",
        "hyb_fgw_sup",
        "timebin_mean_4d",
        "within_bin_perm_ctrl",
    ]
    accs: Dict[str, List[float]] = {m: [] for m in methods}
    f1s: Dict[str, List[float]] = {m: [] for m in methods}

    for _ in range(n_repeats):
        cal_idx = _sample_k_per_class(yt_pool, k_shots, rng)
        y_cal = yt_pool[cal_idx]
        Xt_cal, Xt_te = _select_and_norm_strict(Rt_pool[cal_idx], Rt_te, max_units=max_units, spatial_only=spatial_only)

        W_t, b_t = _fit_ridge_clf(Xt_cal, y_cal, lam=float(d_f) * 0.5)
        sc_sup = _pred_scores(Xt_te, W_t, b_t)

        Pt = _class_protos(Xt_cal, y_cal)
        A_cost = np.linalg.norm(Ps.T[:, None, :] - Pt.T[None, :, :], axis=2)
        A_cost /= max(1e-6, float(np.max(A_cost)))
        if len(y_cal) >= 6:
            Dt = _safe_unit_corr_dist(Xt_cal)
            T_fgw, _ = entropic_gromov_wasserstein(Ds, Dt, eps=0.05, anchor_cost=A_cost, anchor_weight=2.0, n_outer=15, n_restarts=2)
        else:
            log_K = -A_cost / 0.08
            log_K -= log_K.max()
            K_ot = np.exp(log_K)
            u = np.ones(d_f) / d_f
            v = np.ones(d_f) / d_f
            for _ in range(80):
                u = (1.0 / d_f) / np.maximum(1e-30, K_ot @ v)
                v = (1.0 / d_f) / np.maximum(1e-30, K_ot.T @ u)
            T_fgw = (u[:, None] * K_ot) * v[None, :]
        sc_fgw = _pred_scores(Xt_te @ (d_f * T_fgw.T), W_s, b_s)

        # PCA-Procrustes 16D (safe rank)
        k_p = min(16, max(2, len(y_cal) - 1))
        Ut_p = _pca_basis_safe(Xt_cal, k_p)
        Zt_cal = Xt_cal @ Ut_p
        Zt_te = Xt_te @ Ut_p
        Ct_p = _class_protos(Zt_cal, y_cal)
        if k_p < Us16.shape[1]:
            R_pad = np.zeros((k_p, Us16.shape[1]), dtype=np.float64)
            R_sub, _ = orthogonal_procrustes(Ct_p, Cs16[:, :k_p])
            R_pad[:, :k_p] = R_sub
            sc_p16 = _pred_scores(Zt_te @ R_pad, W_p16, b_p16)
        else:
            R_p, _ = orthogonal_procrustes(Ct_p, Cs16)
            sc_p16 = _pred_scores(Zt_te @ R_p, W_p16, b_p16)

        alpha_sup = float(k_shots) / (float(k_shots) + 6.0)
        s_fgw = max(1e-3, float(np.std(_pred_scores(Xt_cal @ (d_f * T_fgw.T), W_s, b_s))))
        s_sup = max(1e-3, float(np.std(_pred_scores(Xt_cal, W_t, b_t))))
        sc_hyb = (1.0 - alpha_sup) * (sc_fgw / s_fgw) + alpha_sup * (sc_sup / s_sup)

        sc_tb = _pred_scores(_timebin_means(Xt_te, max_units, n_b), W_tb, b_tb)
        sc_wbp = _pred_scores(_permute_within_bin(Xt_te, max_units, n_b, rng), W_s, b_s)

        for name, sc in (
            ("sup_ridge", sc_sup),
            ("fgw_kshot", sc_fgw),
            ("pca_procrustes_16d", sc_p16),
            ("hyb_fgw_sup", sc_hyb),
            ("timebin_mean_4d", sc_tb),
            ("within_bin_perm_ctrl", sc_wbp),
        ):
            yp = np.argmax(sc, axis=1)
            accs[name].append(float(np.mean(yt_te == yp)))
            f1s[name].append(_macro_f1(yt_te, yp))

    return {
        "acc": {m: float(np.mean(accs[m])) for m in methods},
        "f1": {m: float(np.mean(f1s[m])) for m in methods},
    }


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
    loaded = {s: load_raw_culture(by_sub[s], bins) for s in subs}

    report: Dict[str, object] = {"source": src_sub, "n_targets": len(tgt_subs), "bins_ms": bins}
    for cfg_name, sp_only in (("multibin_4x_16u_raw", False), ("multibin_4x_16u_spatial_only", True)):
        print(f"\n=== REVIEWER-PROOF CONFIG: {cfg_name} (n=10 independent dishes) ===", flush=True)
        cfg_out: Dict[str, object] = {}
        for k in (2, 4, 8, 16, 32):
            per_dish = [
                eval_pair_reviewer(loaded[src_sub], loaded[ts], k_shots=k, max_units=16, n_b=4, spatial_only=sp_only, n_repeats=5, seed=k * 100 + i)
                for i, ts in enumerate(tgt_subs)
            ]
            methods = list(per_dish[0]["acc"].keys())
            mean_acc = {m: round(float(np.mean([d["acc"][m] for d in per_dish])), 4) for m in methods}
            mean_f1 = {m: round(float(np.mean([d["f1"][m] for d in per_dish])), 4) for m in methods}
            hyb_wins = sum(1 for d in per_dish if d["acc"]["hyb_fgw_sup"] > d["acc"]["sup_ridge"])
            fgw_wins = sum(1 for d in per_dish if d["acc"]["fgw_kshot"] > d["acc"]["pca_procrustes_16d"])
            diffs = [d["acc"]["hyb_fgw_sup"] - d["acc"]["sup_ridge"] for d in per_dish]
            p_wilc = float(scipy.stats.wilcoxon(diffs, alternative="two-sided").pvalue) if any(abs(x) > 1e-12 for x in diffs) else 1.0
            cfg_out[f"k={k}"] = {
                "mean_acc": mean_acc,
                "mean_macro_f1": mean_f1,
                "hyb_beats_sup_dishes": f"{hyb_wins}/{len(tgt_subs)}",
                "fgw_beats_pca16_dishes": f"{fgw_wins}/{len(tgt_subs)}",
                "wilcoxon_p_hyb_vs_sup": round(p_wilc, 4),
            }
            print(
                f"  k={k:2d}/cls: sup={mean_acc['sup_ridge']:.3f} | fgw={mean_acc['fgw_kshot']:.3f} | "
                f"pca16={mean_acc['pca_procrustes_16d']:.3f} | HYB={mean_acc['hyb_fgw_sup']:.3f} "
                f"(f1={mean_f1['hyb_fgw_sup']:.3f}, wins={hyb_wins}/10, p={p_wilc:.3f}) | "
                f"tb4d={mean_acc['timebin_mean_4d']:.3f} | wbin_perm={mean_acc['within_bin_perm_ctrl']:.3f}",
                flush=True,
            )
        report[cfg_name] = cfg_out

    out_p = Path("data/upgrade2_reviewer_proof.json")
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
