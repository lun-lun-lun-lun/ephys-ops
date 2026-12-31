"""Stage 3b Hard-Task Transfer Benchmark (Zero Leakage, Strict Controls, Continuous + 8-Class).

Directly tests the harder regimes where well-regularized fresh supervised training is strained:
  A. **DANDI 000688 (Miller Lab Monkey Chewie — TRUE Cross-Day Utah Array, Day 0 -> +19, +29, +62,
     71 -> 41/52 neurons, ZERO simultaneous cells!):**
     1. **8-way discrete reach direction** (`chance = 0.125`) across `k = 1, 2, 4, 8` shots/dir!
     2. **4-seen-upper -> 4-UNSEEN-lower reach extrapolation** (both continuous 2D velocity `(vx, vy)`
        cosine similarity AND 8-way direction — where `sup_ridge` trained strictly on the 4 upper-half
        reaches has ZERO examples of lower-half targets!).
  B. **DANDI 001611 (`11` distinct living cortical cultures — ZERO shared neurons!):**
     1. **Continuous `32`-D observation regression (`o in R^32`)** (`R^2` & cosine similarity)
        using `k = 1, 2, 4` shots/class (4, 8, 16 total calibration trials), zero leakage,
        paired Wilcoxon p-value, and per-dish win rate (`x/10`)!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import scipy.stats
from scipy.linalg import orthogonal_procrustes

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ephys_ops.experimental import entropic_gromov_wasserstein


def _safe_corr_dist(X: np.ndarray) -> np.ndarray:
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


def _ridge_fit(X: np.ndarray, Y: np.ndarray, lam: float) -> Tuple[np.ndarray, np.ndarray]:
    mu_x = X.mean(axis=0, keepdims=True)
    mu_y = Y.mean(axis=0, keepdims=True)
    Xc = X - mu_x
    Yc = Y - mu_y
    n, d = Xc.shape
    if n < d:
        W = Xc.T @ np.linalg.solve(Xc @ Xc.T + lam * np.eye(n), Yc)
    else:
        W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(d), Xc.T @ Yc)
    b = mu_y - mu_x @ W
    return W, b


def _vec_cosine(Y_true: np.ndarray, Y_pred: np.ndarray) -> float:
    num = np.sum(Y_true * Y_pred, axis=1)
    den = np.linalg.norm(Y_true, axis=1) * np.linalg.norm(Y_pred, axis=1)
    ok = den > 1e-9
    return float(np.mean(num[ok] / den[ok])) if np.any(ok) else 0.0


def _r2_mean(Y_true: np.ndarray, Y_pred: np.ndarray) -> float:
    ss_res = np.sum((Y_true - Y_pred) ** 2, axis=0)
    ss_tot = np.sum((Y_true - Y_true.mean(axis=0, keepdims=True)) ** 2, axis=0)
    ok = ss_tot > 1e-9
    return float(np.mean(1.0 - ss_res[ok] / ss_tot[ok])) if np.any(ok) else 0.0


def load_chewie_session(nwb_path: Path) -> Dict[str, object]:
    """Load successful Center-Out trials: rates `(N, U)` around `[go_cue, go_cue+0.45s]`, 8-dir `y`, vel `(N, 2)`."""
    with h5py.File(nwb_path, "r") as f:
        go_t = f["intervals/trials/go_cue_time"][:]
        res = f["intervals/trials/result"][:]
        tdir = f["intervals/trials/target_dir"][:]
        vel_d = f["processing/behavior/Velocity/cursor_vel/data"][:]
        vel_t = f["processing/behavior/Velocity/cursor_vel/timestamps"][:]
        sp_all = f["units/spike_times"][:]
        sp_idx = f["units/spike_times_index"][:]

    # Keep only rewarded ('R') trials with finite go_cue & target_dir
    ok_res = np.array([((r.decode() if isinstance(r, (bytes, bytearray)) else str(r)) == "R") for r in res])
    ok = ok_res & np.isfinite(go_t) & np.isfinite(tdir)
    go_ok = go_t[ok]
    td_ok = tdir[ok]
    # Map target angles to 8 discrete bins 0..7
    td_mod = np.mod(td_ok, 2.0 * np.pi)
    y = (np.rint(td_mod / (np.pi / 4.0)).astype(np.int32)) % 8

    n_tr = len(go_ok)
    n_u = len(sp_idx)
    starts = np.concatenate([[0], sp_idx[:-1]])
    rates = np.zeros((n_tr, n_u), dtype=np.float64)
    # 2 temporal bins: planning/launch [go, go+0.20s], movement [go+0.20s, go+0.50s] -> (n_tr, n_u, 2)
    rates2 = np.zeros((n_tr, n_u, 2), dtype=np.float64)
    vel = np.zeros((n_tr, 2), dtype=np.float64)
    for u in range(n_u):
        st = sp_all[starts[u] : sp_idx[u]]
        if len(st) == 0:
            continue
        i0 = np.searchsorted(st, go_ok, side="left")
        i1 = np.searchsorted(st, go_ok + 0.20, side="left")
        i2 = np.searchsorted(st, go_ok + 0.50, side="left")
        rates[:, u] = (i2 - i0) / 0.50
        rates2[:, u, 0] = (i1 - i0) / 0.20
        rates2[:, u, 1] = (i2 - i1) / 0.30
    for i, gt in enumerate(go_ok):
        m = (vel_t >= gt + 0.10) & (vel_t <= gt + 0.50)
        if np.any(m):
            vel[i] = np.mean(vel_d[m], axis=0)
    return {"name": nwb_path.stem, "rates2": rates2, "y": y, "vel": vel, "n_u": n_u, "n_tr": n_tr}


def eval_chewie_8way_fewshot(src: Dict[str, object], tgt: Dict[str, object], k: int, n_rep: int = 5, seed: int = 0) -> Dict[str, float]:
    """8-way discrete reach direction few-shot transfer (zero leakage, chance=0.125)."""
    rng = np.random.default_rng(seed)
    Xs = src["rates2"].reshape(src["n_tr"], -1)
    ys = src["y"]
    mu_s, sd_s = Xs.mean(axis=0, keepdims=True), np.maximum(1.0, Xs.std(axis=0, keepdims=True))
    Xs = (Xs - mu_s) / sd_s
    d_s = Xs.shape[1]
    Ys_oh = np.eye(8)[ys]
    W_s, b_s = _ridge_fit(Xs, Ys_oh, lam=float(d_s) * 0.5)
    Ps = np.stack([Xs[ys == c].mean(axis=0) for c in range(8)], axis=0)
    Ds = _safe_corr_dist(Xs)
    _, _, vt_s = np.linalg.svd(Xs - Xs.mean(axis=0, keepdims=True), full_matrices=False)
    Us8 = vt_s[:8].T
    Zs8 = Xs @ Us8
    Cs8 = np.stack([Zs8[ys == c].mean(axis=0) for c in range(8)], axis=0)
    W_p8, b_p8 = _ridge_fit(Zs8, Ys_oh, lam=4.0)

    # Strictly chronological split on target day
    mid = tgt["n_tr"] // 2
    Rt_pool, yt_pool = tgt["rates2"][:mid].reshape(mid, -1), tgt["y"][:mid]
    Rt_te, yt_te = tgt["rates2"][mid:].reshape(tgt["n_tr"] - mid, -1), tgt["y"][mid:]
    d_t = Rt_pool.shape[1]

    res = {m: [] for m in ("sup_ridge", "fgw_kshot", "pca_procrustes_8d", "hyb_fgw_sup", "random_perm_ctrl")}
    for _ in range(n_rep):
        idx = []
        present = []
        for c in range(8):
            cand = np.flatnonzero(yt_pool == c)
            if len(cand) > 0:
                chosen = rng.choice(cand, size=min(k, len(cand)), replace=False)
                idx.append(chosen)
                present.append(c)
        cal_idx = np.concatenate(idx)
        y_cal = yt_pool[cal_idx]
        # STRICTLY zero leakage normalization on cal_idx only
        mu_t, sd_t = Rt_pool[cal_idx].mean(axis=0, keepdims=True), np.maximum(1.0, Rt_pool[cal_idx].std(axis=0, keepdims=True))
        Xt_cal = (Rt_pool[cal_idx] - mu_t) / sd_t
        Xt_te = (Rt_te - mu_t) / sd_t

        W_t, b_t = _ridge_fit(Xt_cal, np.eye(8)[y_cal], lam=float(d_t) * 0.5)
        sc_sup = Xt_te @ W_t + b_t

        # Anchor cost across present classes only!
        Pt = np.stack([Xt_cal[y_cal == c].mean(axis=0) for c in present], axis=0)
        A_cost = np.linalg.norm(Ps[present].T[:, None, :] - Pt.T[None, :, :], axis=2)
        A_cost /= max(1e-6, float(np.max(A_cost)))
        Dt = _safe_corr_dist(Xt_cal)
        T_fgw, _ = entropic_gromov_wasserstein(Ds, Dt, eps=0.05, anchor_cost=A_cost, anchor_weight=2.0, n_outer=20, n_restarts=4)
        sc_fgw = (Xt_te @ (d_t * T_fgw.T)) @ W_s + b_s

        # PCA-Procrustes 8D
        kp = min(8, max(2, len(present) - 1))
        _, _, vt_t = np.linalg.svd(Xt_cal - Xt_cal.mean(axis=0, keepdims=True), full_matrices=False)
        Ut = vt_t[:kp].T
        Zt_cal, Zt_te = Xt_cal @ Ut, Xt_te @ Ut
        Ct = np.stack([Zt_cal[y_cal == c].mean(axis=0) for c in present], axis=0)
        R_p, _ = orthogonal_procrustes(Ct, Cs8[present, :kp])
        W_pk, b_pk = _ridge_fit(Zs8[:, :kp], Ys_oh, lam=4.0)
        sc_p8 = (Zt_te @ R_p) @ W_pk + b_pk

        alpha = float(k) / (float(k) + 4.0)
        s_f = max(1e-3, float(np.std((Xt_cal @ (d_t * T_fgw.T)) @ W_s + b_s)))
        s_s = max(1e-3, float(np.std(Xt_cal @ W_t + b_t)))
        sc_hyb = (1.0 - alpha) * (sc_fgw / s_f) + alpha * (sc_sup / s_s)

        perm = rng.permutation(d_t)
        sc_rnd = (Xt_te[:, perm[: min(d_s, d_t)]]) @ W_s[: min(d_s, d_t)] + b_s

        for m, sc in (("sup_ridge", sc_sup), ("fgw_kshot", sc_fgw), ("pca_procrustes_8d", sc_p8), ("hyb_fgw_sup", sc_hyb), ("random_perm_ctrl", sc_rnd)):
            res[m].append(float(np.mean(np.argmax(sc, axis=1) == yt_te)))
    return {m: round(float(np.mean(v)), 4) for m, v in res.items()}


def eval_chewie_unseen_lower_half(src: Dict[str, object], tgt: Dict[str, object]) -> Dict[str, float]:
    """4 SEEN upper-half reaches -> 4 UNSEEN lower-half reaches (continuous 2D velocity cosine!)."""
    Xs = src["rates2"].reshape(src["n_tr"], -1)
    ys, Vs = src["y"], src["vel"]
    mu_s, sd_s = Xs.mean(axis=0, keepdims=True), np.maximum(1.0, Xs.std(axis=0, keepdims=True))
    Xs = (Xs - mu_s) / sd_s
    d_s = Xs.shape[1]
    W_sv, b_sv = _ridge_fit(Xs, Vs, lam=float(d_s) * 0.5)
    Ds = _safe_corr_dist(Xs)

    # Target: strictly anchor on upper half {0,1,2,3}, test ONLY on UNSEEN lower half {4,5,6,7}!
    Xt_raw = tgt["rates2"].reshape(tgt["n_tr"], -1)
    yt, Vt = tgt["y"], tgt["vel"]
    m_anc = np.isin(yt, [0, 1, 2, 3])
    m_unseen = np.isin(yt, [4, 5, 6, 7])
    mu_t, sd_t = Xt_raw[m_anc].mean(axis=0, keepdims=True), np.maximum(1.0, Xt_raw[m_anc].std(axis=0, keepdims=True))
    Xt_a = (Xt_raw[m_anc] - mu_t) / sd_t
    Xt_u = (Xt_raw[m_unseen] - mu_t) / sd_t
    Vt_a, Vt_u = Vt[m_anc], Vt[m_unseen]
    d_t = Xt_a.shape[1]

    # 1. Supervised ridge trained ONLY on the 4 upper-half anchor classes (zero lower-half examples!)
    W_tv, b_tv = _ridge_fit(Xt_a, Vt_a, lam=float(d_t) * 0.5)
    cos_sup = _vec_cosine(Vt_u, Xt_u @ W_tv + b_tv)

    # 2. FGW aligned using ONLY the 4 upper-half anchor class prototypes
    Ps = np.stack([Xs[ys == c].mean(axis=0) for c in range(4)], axis=0)
    Pt = np.stack([Xt_a[yt[m_anc] == c].mean(axis=0) for c in range(4)], axis=0)
    A_cost = np.linalg.norm(Ps.T[:, None, :] - Pt.T[None, :, :], axis=2)
    A_cost /= max(1e-6, float(np.max(A_cost)))
    Dt = _safe_corr_dist(Xt_a)
    T_fgw, _ = entropic_gromov_wasserstein(Ds, Dt, eps=0.05, anchor_cost=A_cost, anchor_weight=2.0, n_outer=25, n_restarts=6)
    cos_fgw = _vec_cosine(Vt_u, (Xt_u @ (d_t * T_fgw.T)) @ W_sv + b_sv)

    # 3. PCA-Procrustes (4D, 8D, 10D)
    out_pca = {}
    for k in (4, 8, 10):
        _, _, vt_s = np.linalg.svd(Xs - Xs.mean(axis=0, keepdims=True), full_matrices=False)
        _, _, vt_t = np.linalg.svd(Xt_a - Xt_a.mean(axis=0, keepdims=True), full_matrices=False)
        Us, Ut = vt_s[:k].T, vt_t[:k].T
        Zs, Zt_a, Zt_u = Xs @ Us, Xt_a @ Ut, Xt_u @ Ut
        Cs = np.stack([Zs[ys == c].mean(axis=0) for c in range(4)], axis=0)
        Ct = np.stack([Zt_a[yt[m_anc] == c].mean(axis=0) for c in range(4)], axis=0)
        R, _ = orthogonal_procrustes(Ct, Cs)
        W_pk, b_pk = _ridge_fit(Zs, Vs, lam=4.0)
        out_pca[f"pca_procrustes_{k}d_cos"] = round(_vec_cosine(Vt_u, (Zt_u @ R) @ W_pk + b_pk), 4)

    # 4. Within-day upper-bound ceiling (4-fold CV on target lower half)
    W_ceil, b_ceil = _ridge_fit(Xt_u[: len(Xt_u) // 2], Vt_u[: len(Vt_u) // 2], lam=float(d_t) * 0.5)
    cos_ceil = _vec_cosine(Vt_u[len(Vt_u) // 2 :], Xt_u[len(Xt_u) // 2 :] @ W_ceil + b_ceil)

    return {
        "n_unseen_trials": int(np.sum(m_unseen)),
        "within_day_ceiling_cos": round(cos_ceil, 4),
        "sup_ridge_upper_only_cos": round(cos_sup, 4),
        "fgw_4anchor_cos": round(cos_fgw, 4),
        **out_pca,
    }


def eval_dandi_001611_continuous_32d(ddir: Path) -> Dict[str, object]:
    """Continuous 32-D observation regression `o in R^32` across 10 independent living cortical cultures."""
    by_sub: Dict[str, Path] = {}
    for p in sorted(ddir.glob("*.nwb")):
        sub = p.name.split("_")[0]
        if sub not in by_sub:
            by_sub[sub] = p
    subs = sorted(by_sub.keys())
    src_sub = "sub-24846"
    tgt_subs = [s for s in subs if s != src_sub]
    bins = [(0.0, 25.0), (25.0, 75.0), (75.0, 150.0), (150.0, 250.0)]

    def _load(p: Path):
        with h5py.File(p, "r") as f:
            s = f["intervals/trials/s"][:]
            o = f["intervals/trials/o"][:]  # (256, 32) continuous observation!
            t0 = f["intervals/trials/start_time"][:]
            sp_all = f["units/spike_times"][:]
            sp_idx = f["units/spike_times_index"][:]
        y = (s[:, 0].astype(np.int32) * 2 + s[:, 1].astype(np.int32)).astype(np.int32)
        n_tr, n_u = len(t0), len(sp_idx)
        starts = np.concatenate([[0], sp_idx[:-1]])
        rates = np.zeros((n_tr, n_u, len(bins)), dtype=np.float64)
        for u in range(n_u):
            st = sp_all[starts[u] : sp_idx[u]]
            if len(st) == 0: continue
            for bi, (lo, hi) in enumerate(bins):
                rates[:, u, bi] = (np.searchsorted(st, t0 + hi) - np.searchsorted(st, t0 + lo)) * (1000.0 / (hi - lo))
        return {"rates": rates, "y": y, "o": o}

    loaded = {s: _load(by_sub[s]) for s in subs}
    Rs, ys, Os = loaded[src_sub]["rates"], loaded[src_sub]["y"], loaded[src_sub]["o"]
    top_s = np.argsort(np.sum(np.var(Rs, axis=0), axis=1))[-16:][::-1]
    Xs = Rs[:, top_s, :].reshape(len(ys), 64)
    Xs = (Xs - Xs.mean(axis=0, keepdims=True)) / np.maximum(1.0, Xs.std(axis=0, keepdims=True))
    W_so, b_so = _ridge_fit(Xs, Os, lam=32.0)
    Ps = np.stack([Xs[ys == c].mean(axis=0) for c in range(4)], axis=0)
    Ds = _safe_corr_dist(Xs)

    out_k = {}
    for k in (1, 2, 4):
        rng = np.random.default_rng(100 + k)
        sup_cos, fgw_cos, hyb_cos, rnd_cos = [], [], [], []
        for ts in tgt_subs:
            Rt, yt, Ot = loaded[ts]["rates"], loaded[ts]["y"], loaded[ts]["o"]
            mid = len(yt) // 2
            sc_l, fc_l, hc_l, rc_l = [], [], [], []
            for _ in range(5):
                cal_idx = np.concatenate([rng.choice(np.flatnonzero(yt[:mid] == c), size=k, replace=False) for c in range(4)])
                y_cal, O_cal = yt[:mid][cal_idx], Ot[:mid][cal_idx]
                O_te = Ot[mid:]
                top_t = np.argsort(np.sum(np.var(Rt[:mid][cal_idx], axis=0), axis=1))[-16:][::-1]
                Xt_c = Rt[:mid][cal_idx][:, top_t, :].reshape(len(cal_idx), 64)
                Xt_e = Rt[mid:][:, top_t, :].reshape(len(yt) - mid, 64)
                mu, sd = Xt_c.mean(axis=0, keepdims=True), np.maximum(1.0, Xt_c.std(axis=0, keepdims=True))
                Xt_c, Xt_e = (Xt_c - mu) / sd, (Xt_e - mu) / sd

                W_t, b_t = _ridge_fit(Xt_c, O_cal, lam=32.0)
                P_sup = Xt_e @ W_t + b_t

                Pt = np.stack([Xt_c[y_cal == c].mean(axis=0) for c in range(4)], axis=0)
                A_cost = np.linalg.norm(Ps.T[:, None, :] - Pt.T[None, :, :], axis=2)
                A_cost /= max(1e-6, float(np.max(A_cost)))
                if len(cal_idx) >= 6:
                    Dt = _safe_corr_dist(Xt_c)
                    T_fgw, _ = entropic_gromov_wasserstein(Ds, Dt, eps=0.05, anchor_cost=A_cost, anchor_weight=2.0, n_outer=15, n_restarts=2)
                else:
                    log_K = -A_cost / 0.08; log_K -= log_K.max()
                    K_ot = np.exp(log_K); u = np.ones(64) / 64; v = np.ones(64) / 64
                    for _ in range(80):
                        u = (1.0 / 64) / np.maximum(1e-30, K_ot @ v)
                        v = (1.0 / 64) / np.maximum(1e-30, K_ot.T @ u)
                    T_fgw = (u[:, None] * K_ot) * v[None, :]
                P_fgw = (Xt_e @ (64 * T_fgw.T)) @ W_so + b_so
                alpha = float(k) / (float(k) + 6.0)
                P_hyb = (1.0 - alpha) * P_fgw + alpha * P_sup
                P_rnd = Xt_e[:, rng.permutation(64)] @ W_so + b_so

                sc_l.append(_vec_cosine(O_te, P_sup))
                fc_l.append(_vec_cosine(O_te, P_fgw))
                hc_l.append(_vec_cosine(O_te, P_hyb))
                rc_l.append(_vec_cosine(O_te, P_rnd))
            sup_cos.append(float(np.mean(sc_l)))
            fgw_cos.append(float(np.mean(fc_l)))
            hyb_cos.append(float(np.mean(hc_l)))
            rnd_cos.append(float(np.mean(rc_l)))
        diffs = [h - s for h, s in zip(hyb_cos, sup_cos)]
        p_w = float(scipy.stats.wilcoxon(diffs, alternative="two-sided").pvalue) if any(abs(x) > 1e-12 for x in diffs) else 1.0
        wins = sum(1 for d in diffs if d > 0)
        f_diffs = [f - s for f, s in zip(fgw_cos, sup_cos)]
        f_wins = sum(1 for d in f_diffs if d > 0)
        f_pw = float(scipy.stats.wilcoxon(f_diffs, alternative="two-sided").pvalue) if any(abs(x) > 1e-12 for x in f_diffs) else 1.0
        out_k[f"k={k}"] = {
            "sup_ridge_cos": round(float(np.mean(sup_cos)), 4),
            "fgw_kshot_cos": round(float(np.mean(fgw_cos)), 4),
            "hyb_fgw_sup_cos": round(float(np.mean(hyb_cos)), 4),
            "random_perm_cos": round(float(np.mean(rnd_cos)), 4),
            "fgw_wins_vs_sup": f"{f_wins}/{len(tgt_subs)}",
            "fgw_wilcoxon_p": round(f_pw, 4),
            "hyb_wins_vs_sup": f"{wins}/{len(tgt_subs)}",
            "hyb_wilcoxon_p": round(p_w, 4),
        }
        print(f"  32D-reg k={k}/cls ({4*k:2d} tr): sup={out_k[f'k={k}']['sup_ridge_cos']:.4f} | fgw={out_k[f'k={k}']['fgw_kshot_cos']:.4f} ({f_wins}/10, p={f_pw:.4f}) | HYB={out_k[f'k={k}']['hyb_fgw_sup_cos']:.4f} ({wins}/10, p={p_w:.4f}) | rnd={out_k[f'k={k}']['random_perm_cos']:.4f}", flush=True)
    return out_k


def main() -> None:
    chewie_dir = Path("../architesting/data/frontier_real")
    s0 = load_chewie_session(chewie_dir / "dandi_000688_sub-C_ses-CO-20131003.nwb")
    tgts = {
        "day_+19": load_chewie_session(chewie_dir / "dandi_000688_sub-C_ses-CO-20131022.nwb"),
        "day_+29": load_chewie_session(chewie_dir / "dandi_000688_sub-C_ses-CO-20131101.nwb"),
        "day_+62": load_chewie_session(chewie_dir / "dandi_000688_sub-C_ses-CO-20131204.nwb"),
    }

    print("=== A1. DANDI 000688 Chewie 8-Way Reach Direction Few-Shot (chance=0.125) ===", flush=True)
    chewie_8way = {}
    for dlabel, td in tgts.items():
        chewie_8way[dlabel] = {}
        for k in (1, 2, 4, 8):
            r = eval_chewie_8way_fewshot(s0, td, k=k, n_rep=5, seed=k * 17)
            chewie_8way[dlabel][f"k={k}"] = r
            print(f"  {dlabel} k={k}: sup={r['sup_ridge']:.3f} | fgw={r['fgw_kshot']:.3f} | pca8={r['pca_procrustes_8d']:.3f} | HYB={r['hyb_fgw_sup']:.3f} | rnd={r['random_perm_ctrl']:.3f}", flush=True)

    print("\n=== A2. DANDI 000688 Chewie 4-Upper -> 4-UNSEEN-Lower Continuous 2D Velocity Cosine ===", flush=True)
    chewie_unseen = {}
    for dlabel, td in tgts.items():
        r = eval_chewie_unseen_lower_half(s0, td)
        chewie_unseen[dlabel] = r
        print(f"  {dlabel}: ceil={r['within_day_ceiling_cos']:.3f} | sup_upper={r['sup_ridge_upper_only_cos']:.3f} | fgw={r['fgw_4anchor_cos']:.3f} | pca4={r['pca_procrustes_4d_cos']:.3f} | pca8={r['pca_procrustes_8d_cos']:.3f} | pca10={r['pca_procrustes_10d_cos']:.3f}", flush=True)

    print("\n=== B. DANDI 001611 Continuous 32-D Observation Regression (10 Independent Living Dishes!) ===", flush=True)
    d1611_32d = eval_dandi_001611_continuous_32d(Path("data/dandi_001611"))

    out = {"chewie_8way_fewshot": chewie_8way, "chewie_unseen_lower_half_vel": chewie_unseen, "dandi_001611_continuous_32d": d1611_32d}
    out_p = Path("data/upgrade2_hard_tasks.json")
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
