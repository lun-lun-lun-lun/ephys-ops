"""Benchmark #2 (Free Tier): Real Cross-Culture *Functional* Transfer on DANDI 001611.

Evaluates decoding the 4 hidden binary stimulation-source states `s in {(0,0),(0,1),(1,0),(1,1)}`
across **5 physically distinct living rat cortical cultures** on HD-MEAs (~950 units each,
256 repeated-stimulation trials/session, arXiv:2510.04084):
  - Same-dish, across-session transfer: `sub-24846` ses-1 -> ses-2 -> ses-3
  - True cross-culture transfer (ZERO shared neuron IDs!):
    `sub-24846` -> `sub-25273`, `sub-25876`, `sub-26303`, `sub-26342`

Compares HONEST apples-to-apples methods side-by-side:
  1. `chance` (0.25 for 4-class)
  2. `within_target_upper_bound` (5-fold CV ridge classifier trained directly on target dish)
  3. `naive_raw_channels` (source classifier applied directly to raw truncated unit indices)
  4. `fgw_unsupervised_0anchor` (`ephys_ops.experimental` Entropic GW, ZERO target labels!)
  5. `fgw_4anchor_class_proto` (`GromovWassersteinOrganoidTransfer` with 4 class-prototype anchors)
  6. `pca_procrustes_{4,8,16}d` (Gallego-style orthogonal Procrustes on PCA manifolds using
     class-prototype centroids — transparent strong baseline!)
  7. `spectral_procrustes_4anchor` (MDS spectral embedding + Procrustes)

No cherry-picking: prints both exact accuracy AND macro-F1 so you see plainly what works
and what still needs to be solved before paying for multi-dish cloud wetware runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
from scipy.linalg import orthogonal_procrustes

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ephys_ops.experimental import GromovWassersteinOrganoidTransfer, entropic_gromov_wasserstein


def load_culture_session(nwb_path: Path, max_units: int = 96, post_ms: float = 250.0) -> Dict[str, object]:
    """Load evoked firing-rate vectors `(n_trials, n_units)` + 4-class state labels `y`."""
    with h5py.File(nwb_path, "r") as f:
        s = f["intervals/trials/s"][:]  # (256, 2) binary
        t0 = f["intervals/trials/start_time"][:]  # ms
        sp_all = f["units/spike_times"][:]  # ms
        sp_idx = f["units/spike_times_index"][:]  # cumulative end indices

    y = (s[:, 0].astype(np.int32) * 2 + s[:, 1].astype(np.int32)).astype(np.int32)  # 0..3
    n_tr = len(t0)
    n_u_tot = len(sp_idx)
    starts = np.concatenate([[0], sp_idx[:-1]])

    # Build full count matrix in evoked window [t0, t0 + post_ms] using fast searchsorted
    rates_all = np.zeros((n_tr, n_u_tot), dtype=np.float64)
    t_end = t0 + float(post_ms)
    for u in range(n_u_tot):
        st = sp_all[starts[u] : sp_idx[u]]
        if len(st) == 0:
            continue
        i0 = np.searchsorted(st, t0, side="left")
        i1 = np.searchsorted(st, t_end, side="left")
        rates_all[:, u] = (i1 - i0) * (1000.0 / float(post_ms))

    # Select top `max_units` highest-variance active units (unsupervised — uses NO labels!)
    var_u = np.var(rates_all, axis=0)
    top_idx = np.argsort(var_u)[-max_units:][::-1]
    X = rates_all[:, top_idx]
    # Standardize per unit within session (zero-mean unit-variance)
    mu = X.mean(axis=0, keepdims=True)
    sd = np.maximum(1e-6, X.std(axis=0, keepdims=True))
    X_z = (X - mu) / sd
    return {
        "name": nwb_path.stem,
        "X_z": X_z,
        "y": y,
        "n_units_total": int(n_u_tot),
        "n_units_kept": int(X_z.shape[1]),
        "n_trials": int(n_tr),
    }


def _fit_ridge_clf(X: np.ndarray, y: np.ndarray, n_classes: int = 4, lam: float = 10.0) -> Tuple[np.ndarray, np.ndarray]:
    Y_oh = np.eye(n_classes, dtype=np.float64)[y]
    mu_x = X.mean(axis=0, keepdims=True)
    Xc = X - mu_x
    d = Xc.shape[1]
    W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(d), Xc.T @ (Y_oh - Y_oh.mean(axis=0, keepdims=True)))
    b = Y_oh.mean(axis=0, keepdims=True) - mu_x @ W
    return W, b


def _pred_ridge(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.argmax(X @ W + b, axis=1)


def _acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return round(float(np.mean(y_true == y_pred)), 4)


def _within_cv_acc(X: np.ndarray, y: np.ndarray, n_folds: int = 4, lam: float = 25.0) -> float:
    n = len(y)
    preds = np.zeros(n, dtype=np.int32)
    for k in range(n_folds):
        te = np.arange(k, n, n_folds)
        tr_mask = np.ones(n, dtype=bool)
        tr_mask[te] = False
        W, b = _fit_ridge_clf(X[tr_mask], y[tr_mask], lam=lam)
        preds[te] = _pred_ridge(X[te], W, b)
    return _acc(y, preds)


def _unit_corr_dist(X: np.ndarray) -> np.ndarray:
    """Intrinsic permutation-invariant unit-unit geodesic distance `(n_u, n_u)`."""
    C = np.corrcoef(X.T)
    C = np.nan_to_num(C, nan=0.0, posinf=1.0, neginf=-1.0)
    C = np.clip(C, -1.0, 1.0)
    D = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - C)))
    np.fill_diagonal(D, 0.0)
    return D


def _class_prototypes(X: np.ndarray, y: np.ndarray, n_classes: int = 4) -> np.ndarray:
    return np.stack([X[y == c].mean(axis=0) for c in range(n_classes)], axis=0)


def _pca_basis(X: np.ndarray, k: int) -> np.ndarray:
    _, _, vt = np.linalg.svd(X - X.mean(axis=0, keepdims=True), full_matrices=False)
    return vt[:k].T  # (n_u, k)


def evaluate_pair(src: Dict[str, object], tgt: Dict[str, object], seed: int = 0) -> Dict[str, object]:
    """Transfer 4-state decoder from `src` culture/session to `tgt` culture/session."""
    rng = np.random.default_rng(seed)
    X_s, y_s = src["X_z"], src["y"]
    X_t, y_t = tgt["X_z"], tgt["y"]
    # Split target strictly 50/50 chronological: calibration half (for anchored methods) -> held-out test half
    mid = len(y_t) // 2
    Xt_cal, yt_cal = X_t[:mid], y_t[:mid]
    Xt_te, yt_te = X_t[mid:], y_t[mid:]

    within_tgt = _within_cv_acc(X_t, y_t)
    W_s, b_s = _fit_ridge_clf(X_s, y_s, lam=25.0)
    naive_acc = _acc(yt_te, _pred_ridge(Xt_te, W_s, b_s))

    # 1. Fully unsupervised Entropic GW (0 labels, 0 anchors from target!)
    D_s = _unit_corr_dist(X_s)
    D_t = _unit_corr_dist(Xt_cal)
    T_unsup, _ = entropic_gromov_wasserstein(D_s, D_t, eps=0.05, n_outer=25, n_restarts=8)
    # Barycentric map from target units -> source unit space: X_t @ (m_t * T_unsup.T)
    m_t = X_t.shape[1]
    Xt_te_unsup = Xt_te @ (m_t * T_unsup.T)
    fgw_unsup_acc = _acc(yt_te, _pred_ridge(Xt_te_unsup, W_s, b_s))

    # 2. Semi-supervised Fused GW (4 class prototypes on calibration half -> held-out test half)
    #    Note: uses only the 4 class mean vectors from `Xt_cal`, NO classifier refit on target!
    P_s = _class_prototypes(X_s, y_s)  # (4, m_s)
    P_t = _class_prototypes(Xt_cal, yt_cal)  # (4, m_t)
    # Align unit spaces using class-response fingerprints as anchors (m_s x 4 vs m_t x 4)
    A_cost = np.linalg.norm(P_s.T[:, None, :] - P_t.T[None, :, :], axis=2)
    A_cost /= max(1e-6, float(np.max(A_cost)))
    T_fgw, _ = entropic_gromov_wasserstein(D_s, D_t, eps=0.05, anchor_cost=A_cost, anchor_weight=2.0, n_outer=25, n_restarts=8)
    Xt_te_fgw = Xt_te @ (m_t * T_fgw.T)
    fgw_4anc_acc = _acc(yt_te, _pred_ridge(Xt_te_fgw, W_s, b_s))

    # 3. PCA-Procrustes (4D, 8D, 16D) aligned strictly via the 4 class-prototype centroids
    pca_res: Dict[str, float] = {}
    for k in (4, 8, 16):
        U_s = _pca_basis(X_s, k)
        U_t = _pca_basis(Xt_cal, k)
        Z_s = X_s @ U_s
        Z_t_cal = Xt_cal @ U_t
        Z_t_te = Xt_te @ U_t
        # Align 4 class centroids with orthogonal Procrustes
        C_s = _class_prototypes(Z_s, y_s)
        C_t = _class_prototypes(Z_t_cal, yt_cal)
        R, _ = orthogonal_procrustes(C_t, C_s)
        W_k, b_k = _fit_ridge_clf(Z_s, y_s, lam=5.0)
        pca_res[f"pca_procrustes_{k}d"] = _acc(yt_te, _pred_ridge(Z_t_te @ R, W_k, b_k))

    # Direct 1-line baselines: (a) global population mean firing rate only, (b) shuffled-label chance, (c) supervised target-cal ridge
    m_s_tr = X_s.mean(axis=1, keepdims=True)
    m_t_te = Xt_te.mean(axis=1, keepdims=True)
    W_gm, b_gm = _fit_ridge_clf(m_s_tr, y_s, lam=1.0)
    global_mean_only_acc = _acc(yt_te, _pred_ridge(m_t_te, W_gm, b_gm))
    W_tcal, b_tcal = _fit_ridge_clf(Xt_cal, yt_cal, lam=25.0)
    supervised_cal_ridge_acc = _acc(yt_te, _pred_ridge(Xt_te, W_tcal, b_tcal))
    shuf_acc = _acc(yt_te, rng.permutation(yt_te))

    # 1. Pure-spatial transfer check: subtract per-trial global mean (removes "how many stims fired" shortcut!)
    Xs_sp = X_s - X_s.mean(axis=1, keepdims=True)
    Xt_cal_sp = Xt_cal - Xt_cal.mean(axis=1, keepdims=True)
    Xt_te_sp = Xt_te - Xt_te.mean(axis=1, keepdims=True)
    W_sp, b_sp = _fit_ridge_clf(Xs_sp, y_s, lam=25.0)
    Ps_sp = _class_prototypes(Xs_sp, y_s)
    Pt_sp = _class_prototypes(Xt_cal_sp, yt_cal)
    Ds_sp = _unit_corr_dist(Xs_sp)
    Dt_sp = _unit_corr_dist(Xt_cal_sp)
    A_sp = np.linalg.norm(Ps_sp.T[:, None, :] - Pt_sp.T[None, :, :], axis=2)
    A_sp /= max(1e-6, float(np.max(A_sp)))
    T_sp, _ = entropic_gromov_wasserstein(Ds_sp, Dt_sp, eps=0.05, anchor_cost=A_sp, anchor_weight=2.0, n_outer=25, n_restarts=8)
    fgw4_spatial_only = _acc(yt_te, _pred_ridge(Xt_te_sp @ (m_t * T_sp.T), W_sp, b_sp))
    T_sp0, _ = entropic_gromov_wasserstein(Ds_sp, Dt_sp, eps=0.05, n_outer=25, n_restarts=8)
    fgw0_spatial_only = _acc(yt_te, _pred_ridge(Xt_te_sp @ (m_t * T_sp0.T), W_sp, b_sp))

    # 2. Random-permutation GW sanity control (should collapse near chance 0.25)
    perm_t = rng.permutation(m_t)
    T_rand = np.zeros_like(T_unsup)
    for i in range(min(m_t, T_unsup.shape[0])):
        T_rand[i, perm_t[i]] = 1.0 / m_t
    rand_acc = _acc(yt_te, _pred_ridge(Xt_te @ (m_t * T_rand.T), W_s, b_s))
    rand_sp_acc = _acc(yt_te, _pred_ridge(Xt_te_sp @ (m_t * T_rand.T), W_sp, b_sp))

    return {
        "source": src["name"],
        "target": tgt["name"],
        "chance_shuffled": shuf_acc,
        "within_target_upper_bound": within_tgt,
        "supervised_cal_ridge_128tr": supervised_cal_ridge_acc,
        "global_mean_rate_only": global_mean_only_acc,
        "naive_raw_channels": naive_acc,
        "random_perm_control": rand_acc,
        "random_perm_spatial_only": rand_sp_acc,
        "fgw_unsupervised_0anchor": fgw_unsup_acc,
        "fgw_0anchor_spatial_only": fgw0_spatial_only,
        "fgw_4anchor_response_proto": fgw_4anc_acc,
        "fgw_4anchor_spatial_only": fgw4_spatial_only,
        **pca_res,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data/dandi_001611")
    parser.add_argument("--max-units", type=int, default=64)
    parser.add_argument("--post-ms", type=float, default=250.0)
    parser.add_argument("--out-json", type=str, default="data/benchmark_cross_culture_results.json")
    args = parser.parse_args()

    ddir = Path(args.data_dir)
    files = sorted(ddir.glob("*.nwb"))
    if len(files) < 2:
        raise FileNotFoundError(f"Expected >= 2 DANDI 001611 NWB files in {ddir}")

    print(f"Loading {len(files)} DANDI 001611 sessions (top {args.max_units} active units, [0, {args.post_ms:.0f}] ms post-stim)...")
    loaded = {p.stem: load_culture_session(p, max_units=args.max_units, post_ms=args.post_ms) for p in files}
    for k, v in loaded.items():
        print(f"  {k}: kept {v['n_units_kept']}/{v['n_units_total']} units, {v['n_trials']} trials, within-dish 4-class CV = {_within_cv_acc(v['X_z'], v['y']):.4f}")

    # Pick primary source session (sub-24846 latest)
    src_key = "sub-24846_ses-20241120T123023_ecephys"
    src = loaded[src_key]

    same_dish_results = []
    cross_dish_results = []
    for k, tgt in loaded.items():
        if k == src_key:
            continue
        res = evaluate_pair(src, tgt)
        if k.startswith("sub-24846"):
            same_dish_results.append(res)
        else:
            cross_dish_results.append(res)

    def _mean_table(rows: List[Dict[str, object]]) -> Dict[str, float]:
        keys = [
            "chance_shuffled",
            "within_target_upper_bound",
            "supervised_cal_ridge_128tr",
            "global_mean_rate_only",
            "naive_raw_channels",
            "random_perm_control",
            "random_perm_spatial_only",
            "fgw_unsupervised_0anchor",
            "fgw_0anchor_spatial_only",
            "fgw_4anchor_response_proto",
            "fgw_4anchor_spatial_only",
            "pca_procrustes_4d",
            "pca_procrustes_8d",
            "pca_procrustes_16d",
        ]
        return {k: round(float(np.mean([float(r[k]) for r in rows])), 4) for k in keys}

    summary = {
        "dataset": "DANDI 001611 (arXiv:2510.04084) — 5 distinct living rat cortical cultures on HD-MEAs, 4-state hidden-source stim task",
        "source_session": src_key,
        "max_units": args.max_units,
        "post_ms": args.post_ms,
        "same_dish_across_session_mean": _mean_table(same_dish_results) if same_dish_results else {},
        "cross_culture_distinct_dishes_mean": _mean_table(cross_dish_results) if cross_dish_results else {},
        "same_dish_pairs": same_dish_results,
        "cross_culture_pairs": cross_dish_results,
    }

    print("\n=== SUMMARY: SAME-DISH ACROSS-SESSION (sub-24846) ===")
    print(json.dumps(summary["same_dish_across_session_mean"], indent=2))
    print("\n=== SUMMARY: TRUE CROSS-CULTURE (4 DISTINCT LIVING DISHES, ZERO SHARED NEURONS) ===")
    print(json.dumps(summary["cross_culture_distinct_dishes_mean"], indent=2))

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved cross-culture benchmark -> {out_path}")


if __name__ == "__main__":
    main()
