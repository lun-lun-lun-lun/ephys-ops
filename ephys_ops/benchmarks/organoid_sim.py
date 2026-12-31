"""Stage 3 synthetic 3D cortical organoid simulator and zero-shot transfer benchmark."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class OrganoidSimConfig:
    n_neurons: int = 160
    n_surface_a: int = 32
    n_surface_b: int = 36
    n_classes: int = 8
    n_anchor_classes: int = 4
    dt_steps_per_trial: int = 24
    n_train_trials_a: int = 160
    n_test_trials_b: int = 160
    noise_std: float = 0.08
    seed: int = 42


def _create_3d_organoid(
    rng: np.random.Generator,
    n_total: int,
    n_surface: int,
    rot_matrix: np.ndarray,
    gain_scale: float = 1.0,
    permute_surface: bool = False,
) -> Dict[str, object]:
    idx_s = np.arange(n_surface, dtype=np.float64) + 0.5
    phi_s = np.arccos(1.0 - 2.0 * idx_s / n_surface)
    theta_s = np.pi * (1.0 + np.sqrt(5.0)) * idx_s
    surf_pos_canon = np.stack(
        [np.sin(phi_s) * np.cos(theta_s), np.sin(phi_s) * np.sin(theta_s), np.cos(phi_s)],
        axis=1,
    )
    if permute_surface:
        perm = rng.permutation(n_surface)
        surf_pos_canon = surf_pos_canon[perm]
    else:
        perm = np.arange(n_surface)

    n_int = n_total - n_surface
    u_dir = rng.standard_normal((n_int, 3))
    u_dir /= np.maximum(1e-8, np.linalg.norm(u_dir, axis=1, keepdims=True))
    r_int = rng.uniform(0.18, 0.82, size=(n_int, 1)) ** (1.0 / 3.0)
    int_pos_canon = u_dir * r_int

    pos_canon = np.vstack([surf_pos_canon, int_pos_canon])
    pos_lab = pos_canon @ rot_matrix.T

    dists = np.linalg.norm(pos_canon[:, None, :] - pos_canon[None, :, :], axis=-1)
    is_inh = np.zeros(n_total, dtype=bool)
    inh_idx = rng.choice(np.arange(n_surface, n_total), size=max(4, int(0.22 * n_total)), replace=False)
    is_inh[inh_idx] = True

    W_base = np.exp(-(dists ** 2) / (2.0 * 0.52 ** 2))
    np.fill_diagonal(W_base, 0.0)
    W = W_base * rng.uniform(0.75, 1.25, size=(n_total, n_total))
    W[:, is_inh] *= -2.3
    W[:n_surface, :n_surface] *= 0.25
    W[n_surface:, :n_surface] *= 1.50
    W[:n_surface, n_surface:] *= 1.50

    rho = float(np.max(np.abs(np.linalg.eigvals(W))))
    W = W * (0.91 * gain_scale / max(1e-6, rho))

    poles = np.array([[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)], dtype=np.float64)
    poles /= np.linalg.norm(poles, axis=1, keepdims=True)
    B_stim = np.zeros((n_total, 8), dtype=np.float64)
    for k in range(8):
        d_pole = np.linalg.norm(pos_canon - poles[k][None, :], axis=1)
        B_stim[:, k] = 0.90 * np.exp(-(d_pole ** 2) / (2.0 * 0.48 ** 2))

    return {
        "n_total": n_total,
        "n_surface": n_surface,
        "pos_canon": pos_canon,
        "pos_lab": pos_lab,
        "perm": perm,
        "W": W,
        "B_stim": B_stim,
        "elec_gain": rng.uniform(0.85, 1.20, size=n_surface),
        "poles": poles,
    }


def simulate_organoid_rollout(
    org: Dict[str, object],
    stim_seq: np.ndarray,
    rng: np.random.Generator,
    noise_std: float = 0.08,
    spontaneous_bursts: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate nonlinear recurrent 3D organoid with axonal delays & hidden-bulk reverberation."""
    W, B, pos_c = org["W"], org["B_stim"], org["pos_canon"]
    n_tot, m_s = int(org["n_total"]), int(org["n_surface"])
    elec_gain = org["elec_gain"]
    T = stim_seq.shape[0]

    x_hist = np.zeros((T + 4, n_tot), dtype=np.float64)
    adapt = np.zeros(n_tot, dtype=np.float64)
    obs = np.zeros((T, m_s), dtype=np.float64)

    burst_drive = np.zeros((T, n_tot), dtype=np.float64)
    if spontaneous_bursts:
        for t in range(0, T, 3):
            center = rng.standard_normal(3)
            center /= max(1e-8, float(np.linalg.norm(center)))
            d2 = np.sum((pos_c - center[None, :]) ** 2, axis=1)
            burst_drive[t] = 1.15 * np.exp(-d2 / (2.0 * 0.45 ** 2))

    for t in range(T):
        idx = t + 4
        x_prev, x_del2, x_del4 = x_hist[idx - 1], x_hist[idx - 2], x_hist[idx - 4]
        drive = (
            0.50 * (W @ x_prev)
            + 0.30 * (W @ x_del2)
            + 0.20 * (W @ x_del4)
            - 0.24 * adapt
            + (B @ stim_seq[t] if stim_seq.shape[1] == B.shape[1] else 0.0)
            + burst_drive[t]
            + rng.normal(0.0, noise_std, size=n_tot)
        )
        x_new = 0.35 * x_prev + 0.65 * np.tanh(drive)
        adapt = 0.80 * adapt + 0.20 * x_new
        x_hist[idx] = x_new
        obs[t] = elec_gain * x_new[:m_s] + rng.normal(0.0, 0.45 * noise_std, size=m_s)

    return obs, x_hist[4:]


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / max(1e-12, ss_tot)


def run_organoid_mz_gw_benchmark(cfg: Optional[OrganoidSimConfig] = None) -> Dict[str, object]:
    """Benchmark Part A (Mori-Zwanzig interior echo) & Part B (GW zero-shot transfer to 4 unseen classes)."""
    from ..organoid import GromovWassersteinOrganoidTransfer, MoriZwanzigBoundaryOperator

    cfg = cfg or OrganoidSimConfig()
    rng = np.random.default_rng(cfg.seed)

    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0

    org_a = _create_3d_organoid(rng, cfg.n_neurons, cfg.n_surface_a, np.eye(3), gain_scale=1.0, permute_surface=False)
    org_b = _create_3d_organoid(rng, cfg.n_neurons, cfg.n_surface_b, Q, gain_scale=1.06, permute_surface=True)

    def _gen_task(org, n_trials: int):
        Y_list, U_list, labels = [], [], []
        for i in range(n_trials):
            cls = int(i % cfg.n_classes)
            U = np.zeros((cfg.dt_steps_per_trial, cfg.n_classes), dtype=np.float64)
            U[1:4, cls] = 1.0
            obs, _ = simulate_organoid_rollout(org, U, rng, noise_std=cfg.noise_std)
            Y_list.append(obs)
            U_list.append(U)
            labels.append(cls)
        return Y_list, U_list, np.array(labels, dtype=np.int64)

    def _gen_spontaneous(org, n_blocks: int = 30):
        U_zero = np.zeros((32, cfg.n_classes), dtype=np.float64)
        return [simulate_organoid_rollout(org, U_zero, rng, noise_std=cfg.noise_std, spontaneous_bursts=True)[0] for _ in range(n_blocks)]

    spont_a, spont_b = _gen_spontaneous(org_a, 35), _gen_spontaneous(org_b, 35)
    Ya_tr, Ua_tr, la_tr = _gen_task(org_a, cfg.n_train_trials_a)
    Ya_te, Ua_te, la_te = _gen_task(org_a, 48)
    Yb_cal, _, lb_cal = _gen_task(org_b, 48)
    Yb_te, _, lb_te = _gen_task(org_b, cfg.n_test_trials_b)

    t0 = time.perf_counter()
    markov = MoriZwanzigBoundaryOperator(alphas=(), ridge=0.25).fit(Ya_tr, Ua_tr)
    t_markov_ms = (time.perf_counter() - t0) * 1000.0
    ar1 = MoriZwanzigBoundaryOperator(alphas=(0.0,), ridge=0.50).fit(Ya_tr, Ua_tr)
    t0 = time.perf_counter()
    mz_full = MoriZwanzigBoundaryOperator(alphas=(0.0, 0.35, 0.62, 0.80, 0.92), ridge=3.5).fit(Ya_tr, Ua_tr)
    t_mz_ms = (time.perf_counter() - t0) * 1000.0

    def _eval_rollout(model: MoriZwanzigBoundaryOperator) -> Dict[str, float]:
        r2_1, r2_m, mse_m = [], [], []
        for Y, U in zip(Ya_te, Ua_te):
            r2_1.append(_r2_score(Y[1:], model.predict_one_step(Y, U)))
            pm = model.rollout_multi_step(Y[0], U, warmup_Y=Y[:4])
            r2_m.append(_r2_score(Y[4:], pm[4:]))
            mse_m.append(float(np.mean((Y[4:] - pm[4:]) ** 2)))
        return {
            "one_step_r2": round(float(np.mean(r2_1)), 4),
            "multistep_interior_echo_r2": round(float(np.mean(r2_m)), 4),
            "multistep_mse": round(float(np.mean(mse_m)), 5),
        }

    part_a = {
        "markov_surface_only": {**_eval_rollout(markov), "fit_ms": round(t_markov_ms, 2)},
        "ar1_single_lag": _eval_rollout(ar1),
        "mori_zwanzig_5ch_operator": {**_eval_rollout(mz_full), "fit_ms": round(t_mz_ms, 2)},
    }

    anchor_classes = [0, 1, 2, 4]
    unseen_classes = [c for c in range(cfg.n_classes) if c not in anchor_classes]
    xfer = GromovWassersteinOrganoidTransfer(eps=0.025, ridge=5.0)
    xfer.fit_source_decoder(Ya_tr, la_tr, cfg.n_classes)

    Xa_te_sum = np.stack([xfer._trial_summary_vec(tr) for tr in Ya_te], axis=0)
    acc_source_a = float(np.mean(np.argmax(((Xa_te_sum - xfer.mean_a) / xfer.std_a) @ xfer.W_dec_a + xfer.b_dec_a, axis=1) == la_te))

    Xb_cal_sum = np.stack([xfer._trial_summary_vec(tr) for tr in Yb_cal], axis=0)
    mean_b, std_b = Xb_cal_sum.mean(axis=0), np.maximum(1e-6, Xb_cal_sum.std(axis=0))
    Xb_te_sum = np.stack([xfer._trial_summary_vec(tr) for tr in Yb_te], axis=0)
    Xb_te_n = (Xb_te_sum - mean_b) / std_b
    unseen_mask = np.isin(lb_te, unseen_classes)

    pred_naive = np.argmax(Xb_te_n[:, : cfg.n_surface_a] @ xfer.W_dec_a + xfer.b_dec_a, axis=1)
    anc_idx_b = np.concatenate([np.where(lb_cal == k)[0][:3] for k in anchor_classes])
    X_anc_b = (Xb_cal_sum[anc_idx_b] - mean_b) / std_b
    W_scr = np.linalg.solve(X_anc_b.T @ X_anc_b + 1.0 * np.eye(cfg.n_surface_b), X_anc_b.T @ np.eye(cfg.n_classes)[lb_cal[anc_idx_b]])
    pred_scr = np.argmax(Xb_te_n @ W_scr, axis=1)

    t0 = time.perf_counter()
    T_zero, _ = xfer.fit_transport(spont_a, spont_b)
    t_gw_ms = (time.perf_counter() - t0) * 1000.0
    pos_a_s = org_a["pos_canon"][: cfg.n_surface_a]
    pos_b_s = org_b["pos_canon"][: cfg.n_surface_b]
    D_true_a = np.linalg.norm(pos_a_s[:, None, :] - pos_a_s[None, :, :], axis=-1)
    D_true_b = np.linalg.norm(pos_b_s[:, None, :] - pos_b_s[None, :, :], axis=-1)
    top_b = np.argmax(T_zero, axis=1)
    mask_off = ~np.eye(cfg.n_surface_a, dtype=bool)
    unsupervised_geom_corr = float(np.corrcoef(D_true_a[mask_off], D_true_b[np.ix_(top_b, top_b)][mask_off])[0, 1])

    anc_idx_a = np.concatenate([np.where(la_tr == k)[0][:3] for k in anchor_classes])
    T_anc, _ = xfer.fit_transport(
        spont_a,
        spont_b,
        anchor_trials_a=[Ya_tr[i] for i in anc_idx_a],
        anchor_labels_a=la_tr[anc_idx_a],
        anchor_trials_b=[Yb_cal[i] for i in anc_idx_b],
        anchor_labels_b=lb_cal[anc_idx_b],
        anchor_classes=anchor_classes,
    )
    pred_gw = xfer.predict_target(Yb_te, mean_b, std_b)
    bary_pos_b = (T_anc * cfg.n_surface_a) @ pos_b_s
    T_rand = np.full_like(T_anc, 1.0 / T_anc.size)

    return {
        "problem": "Organoid Black-Box Interior Memory & Cross-Organoid Zero-Shot Transfer",
        "config": cfg.__dict__,
        "part_a_hidden_interior_forecasting": part_a,
        "part_b_cross_organoid_transfer": {
            "source_organoid_a_8class_acc": round(acc_source_a, 4),
            "naive_unaligned_all8_acc": round(float(np.mean(pred_naive == lb_te)), 4),
            "naive_unaligned_unseen4_acc": round(float(np.mean(pred_naive[unseen_mask] == lb_te[unseen_mask])), 4),
            "scratch_4anchor_all8_acc": round(float(np.mean(pred_scr == lb_te)), 4),
            "scratch_4anchor_unseen4_acc": round(float(np.mean(pred_scr[unseen_mask] == lb_te[unseen_mask])), 4),
            "gw_mz_transfer_all8_acc": round(float(np.mean(pred_gw == lb_te)), 4),
            "gw_mz_transfer_unseen4_zeroshot_acc": round(float(np.mean(pred_gw[unseen_mask] == lb_te[unseen_mask])), 4),
            "unsupervised_0label_spontaneous_geom_r": round(unsupervised_geom_corr, 4),
            "gw_3d_correspondence_err_vs_random": {
                "gw_err": round(float(np.mean(np.linalg.norm(bary_pos_b - pos_a_s, axis=1))), 4),
                "random_err": round(float(np.mean(np.linalg.norm((T_rand * cfg.n_surface_a) @ pos_b_s - pos_a_s, axis=1))), 4),
            },
            "gw_solve_ms": round(t_gw_ms, 2),
        },
    }
