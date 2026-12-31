"""Stage 1 synthetic stimulation dataset, honest baselines, and spike-recovery evaluator."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import butter, sosfilt


@dataclass
class StimArtifactConfig:
    fs_hz: float = 30_000.0
    window_ms: float = 15.0
    n_channels: int = 16
    n_pulses: int = 40
    rail_uv: float = 3000.0
    noise_uv: float = 12.0
    early_window_ms: Tuple[float, float] = (0.5, 3.0)
    seed: int = 42


def make_biphasic_spike(fs_hz: float, amp_uv: float = 130.0, width_ms: float = 0.85) -> np.ndarray:
    """Realistic extracellular biphasic action potential (strictly zero-mean)."""
    n_samp = max(15, int(round(width_ms * 2.2 * fs_hz / 1000.0)))
    t = np.linspace(0.0, 2.2 * width_ms, n_samp)
    t1, t2 = 0.38 * width_ms, 0.95 * width_ms
    s1, s2 = 0.14 * width_ms, 0.28 * width_ms
    wave = -np.exp(-0.5 * ((t - t1) / s1) ** 2) + 0.48 * np.exp(-0.5 * ((t - t2) / s2) ** 2)
    wave -= np.mean(wave)
    wave *= amp_uv / max(1e-8, float(np.max(np.abs(wave))))
    return wave


def generate_pink_noise(rng: np.random.Generator, n_samples: int, rms_uv: float) -> np.ndarray:
    """1/f biological background + thermal white electrode noise."""
    w = rng.standard_normal(n_samples)
    freqs = np.fft.rfftfreq(n_samples)
    scale = 1.0 / np.maximum(freqs, 1.0 / n_samples) ** 0.35
    scale[0] = 0.0
    pink = np.fft.irfft(np.fft.rfft(w) * scale, n=n_samples)
    pink = pink / max(1e-8, float(np.std(pink)))
    mix = 0.6 * pink + 0.8 * rng.standard_normal(n_samples)
    return mix * (rms_uv / max(1e-8, float(np.std(mix))))


def simulate_closed_loop_stim_dataset(cfg: StimArtifactConfig) -> Dict[str, object]:
    """Generate multi-channel nonlinear Randles+CPE+Warburg+Butler-Volmer stim dataset."""
    rng = np.random.default_rng(cfg.seed)
    n_t = int(round(cfg.window_ms * cfg.fs_hz / 1000.0))
    t_ms = np.arange(n_t, dtype=np.float64) * (1000.0 / cfg.fs_hz)

    raw_signals = np.zeros((cfg.n_pulses, cfg.n_channels, n_t), dtype=np.float64)
    true_artifacts = np.zeros_like(raw_signals)
    true_spikes_wave = np.zeros_like(raw_signals)
    spike_events: List[Tuple[int, int, int, float]] = []
    sat_end_indices = np.zeros((cfg.n_pulses, cfg.n_channels), dtype=np.int32)

    ch_alpha = rng.uniform(0.48, 0.82, size=cfg.n_channels)
    ch_gain = rng.uniform(0.7, 1.4, size=cfg.n_channels)
    ch_tau_rc = rng.uniform(0.55, 2.6, size=cfg.n_channels)
    ch_sign = rng.choice([-1.0, 1.0], size=cfg.n_channels)
    ch_templates = [
        make_biphasic_spike(cfg.fs_hz, amp_uv=1.0, width_ms=float(rng.uniform(0.75, 1.05)))
        for _ in range(cfg.n_channels)
    ]

    for p in range(cfg.n_pulses):
        pulse_charge_drift = 1.0 + 0.30 * np.sin(2.0 * np.pi * p / max(1, cfg.n_pulses)) + rng.normal(0.0, 0.14)
        pulse_tau_jitter = rng.uniform(0.78, 1.28)
        pulse_alpha_jitter = rng.normal(0.0, 0.04)

        for c in range(cfg.n_channels):
            alpha = float(np.clip(ch_alpha[c] + pulse_alpha_jitter, 0.42, 0.90))
            t0_ms = float(rng.uniform(0.12, 0.28))
            tau1 = float(ch_tau_rc[c] * pulse_tau_jitter)
            tau2 = float(rng.uniform(5.0, 18.0))
            amp_cpe = float(ch_gain[c] * pulse_charge_drift * rng.uniform(1100.0, 2100.0))
            amp_rc = float(ch_gain[c] * pulse_charge_drift * rng.uniform(900.0, 1900.0))
            amp_slow = float(ch_gain[c] * pulse_charge_drift * rng.uniform(120.0, 350.0))

            lin_decay = (
                amp_cpe * (t0_ms / (t_ms + t0_ms)) ** alpha
                + amp_rc * np.exp(-t_ms / tau1)
                + amp_slow * np.exp(-t_ms / tau2)
            )
            v_bv = 3800.0 * np.tanh(lin_decay / 3800.0)
            sat_ms = float(rng.uniform(0.24, 0.42))
            pulse_spike = 6500.0 * np.exp(-np.maximum(0.0, t_ms - 0.10) / 0.08) * (t_ms < sat_ms + 0.12)
            artifact = ch_sign[c] * (v_bv + pulse_spike)

            sig_spikes = np.zeros(n_t, dtype=np.float64)
            placed_ms: List[float] = []
            if rng.random() < 0.65:
                placed_ms.append(float(rng.uniform(0.65, 2.75)))
            for _ in range(int(rng.integers(1, 3))):
                cand = float(rng.uniform(3.2, cfg.window_ms - 1.8))
                if all(abs(cand - prev) > 1.8 for prev in placed_ms):
                    placed_ms.append(cand)

            tmpl = ch_templates[c]
            trough_offset = int(np.argmin(tmpl))
            for sp_ms in placed_ms:
                start_idx = int(round(sp_ms * cfg.fs_hz / 1000.0)) - trough_offset
                if start_idx < 0 or start_idx + len(tmpl) >= n_t:
                    continue
                amp = float(rng.uniform(95.0, 195.0))
                sig_spikes[start_idx : start_idx + len(tmpl)] += amp * tmpl
                spike_events.append((p, c, start_idx + trough_offset, amp))

            noise = generate_pink_noise(rng, n_t, cfg.noise_uv)
            combined = np.clip(artifact + sig_spikes + noise, -cfg.rail_uv, cfg.rail_uv)

            unsat = np.where(np.abs(combined) < 0.96 * cfg.rail_uv)[0]
            s_idx = int(unsat[0]) if len(unsat) > 0 else n_t - 1
            sat_end_indices[p, c] = min(n_t - 1, s_idx + 2)
            raw_signals[p, c] = combined
            true_artifacts[p, c] = np.clip(artifact, -cfg.rail_uv, cfg.rail_uv)
            true_spikes_wave[p, c] = sig_spikes

    return {
        "t_ms": t_ms,
        "raw": raw_signals,
        "true_artifact": true_artifacts,
        "true_spikes": true_spikes_wave,
        "spike_events": spike_events,
        "sat_end": sat_end_indices,
    }


def baseline_ema_template_online(
    raw: np.ndarray,
    sat_end: np.ndarray,
    ema_alpha: float = 0.25,
) -> np.ndarray:
    """Causal online EMA dynamic-template + scalar gain/DC baseline tracker.

    Honest scope note: This is a lightweight causal exponential-moving-average (EMA)
    template subtraction baseline with per-pulse scalar gain + DC fit. It is NOT the
    full manifold-shrinkage LFP algorithm SMARTA+ (which requires manifold neighbor search
    and optimal eigenvalue shrinkage for aDBS local field potentials).
    """
    n_p, n_c, n_t = raw.shape
    out = np.zeros_like(raw, dtype=np.float64)
    tmpl = np.zeros((n_c, n_t), dtype=np.float64)
    has_init = np.zeros(n_c, dtype=bool)
    for p in range(n_p):
        for c in range(n_c):
            s = min(max(0, int(sat_end[p, c])), n_t - 1)
            seg = raw[p, c, s:].astype(np.float64)
            if len(seg) < 2:
                continue
            if not has_init[c]:
                tmpl[c, s:] = seg
                has_init[c] = True
                out[p, c, s:] = seg - float(np.median(seg))
            else:
                t_seg = tmpl[c, s:]
                X = np.column_stack([t_seg, np.ones(len(seg), dtype=np.float64)])
                w, *_ = np.linalg.lstsq(X, seg, rcond=None)
                w[0] = float(np.clip(w[0], 0.2, 3.0))
                out[p, c, s:] = seg - (X @ w)
                tmpl[c, s:] = (1.0 - ema_alpha) * t_seg + ema_alpha * seg
    return out


def baseline_smarta_online(
    raw: np.ndarray,
    sat_end: np.ndarray,
    ema_alpha: float = 0.25,
) -> np.ndarray:
    """Backward-compatible alias for `baseline_ema_template_online`.

    Note: Implements causal EMA template + gain/DC tracking (not full manifold-shrinkage SMARTA+).
    Prefer calling `baseline_ema_template_online` directly in new benchmarks.
    """
    return baseline_ema_template_online(raw, sat_end, ema_alpha=ema_alpha)


def baseline_eraasr_full_3stage(
    raw: np.ndarray,
    sat_end: np.ndarray,
    n_ch_pcs: int = 3,
    n_pulse_pcs: int = 2,
    omit_ch_bw: int = 1,
    n_pulses_per_train: Optional[int] = None,
    n_trial_pcs: int = 0,
    post_hp_hz: Optional[float] = None,
    fs_hz: float = 30_000.0,
) -> np.ndarray:
    """Offline Sequential ERAASR-PCR baseline (O'Shea & Shenoy 2018).

    Supports:
      - Stage 1: Leave-bandwidth-out channel PCR per pulse.
      - Stage 2: Leave-one-out pulse PCR per channel.
      - Stage 3 (optional when `n_pulses_per_train` and `n_trial_pcs > 0`): Leave-one-out
        trial PCR matching the full 3-stage MATLAB `eraasr_example.m` pipeline.
      - Optional post-cleaning 4th-order Butterworth high-pass filter (`post_hp_hz=250.0`).
    """
    n_p, n_c, n_t = raw.shape
    s_max = int(np.max(sat_end))
    L = n_t - s_max
    if L < 8:
        return np.zeros_like(raw, dtype=np.float64)

    X = raw[:, :, s_max:].astype(np.float64).copy()

    # Stage 1: Sequential PCR across non-neighboring channels (per pulse)
    X_s1 = X.copy()
    if n_c >= 4 and n_ch_pcs > 0:
        for p in range(n_p):
            Mp = X[p]
            for ch in range(n_c):
                other_ch = [j for j in range(n_c) if abs(j - ch) > omit_ch_bw]
                if len(other_ch) < 2:
                    continue
                _, _, Vt = np.linalg.svd(Mp[other_ch], full_matrices=False)
                k = min(n_ch_pcs, Vt.shape[0])
                Bp = np.column_stack([Vt[:k].T, np.ones(L, dtype=np.float64)])
                reg = 1e-3 * np.eye(Bp.shape[1])
                coef = np.linalg.solve(Bp.T @ Bp + reg, Bp.T @ Mp[ch])
                X_s1[p, ch] = Mp[ch] - Bp @ coef

    # Stage 2: Leave-one-out PCR across pulses
    X_s2 = X_s1.copy()
    if n_p >= 4 and n_pulse_pcs > 0:
        if n_pulses_per_train is not None and n_pulses_per_train >= 3 and n_p % n_pulses_per_train == 0:
            n_tr = n_p // n_pulses_per_train
            for tr in range(n_tr):
                sl = slice(tr * n_pulses_per_train, (tr + 1) * n_pulses_per_train)
                for ch in range(n_c):
                    M_ch = X_s1[sl, ch, :]
                    for pi in range(n_pulses_per_train):
                        others = np.delete(M_ch, pi, axis=0)
                        _, _, Vt = np.linalg.svd(others, full_matrices=False)
                        k = min(n_pulse_pcs, Vt.shape[0])
                        Bp = Vt[:k].T
                        coef = np.linalg.solve(Bp.T @ Bp + 1e-3 * np.eye(k), Bp.T @ M_ch[pi])
                        X_s2[tr * n_pulses_per_train + pi, ch] = M_ch[pi] - Bp @ coef
        else:
            for ch in range(n_c):
                M_ch = X_s1[:, ch, :]
                for p in range(n_p):
                    others = np.delete(M_ch, p, axis=0)
                    _, _, Vt = np.linalg.svd(others, full_matrices=False)
                    k = min(n_pulse_pcs, Vt.shape[0])
                    Bp = Vt[:k].T
                    coef = np.linalg.solve(Bp.T @ Bp + 1e-3 * np.eye(k), Bp.T @ M_ch[p])
                    X_s2[p, ch] = M_ch[p] - Bp @ coef

    # Stage 3 (optional): Leave-one-out PCR across trials per (pulse_pos, ch)
    X_s3 = X_s2.copy()
    if (
        n_pulses_per_train is not None
        and n_trial_pcs > 0
        and n_p % n_pulses_per_train == 0
        and (n_p // n_pulses_per_train) >= 4
    ):
        n_tr = n_p // n_pulses_per_train
        X_4d = X_s2.reshape(n_tr, n_pulses_per_train, n_c, L)
        X_3out = X_4d.copy()
        for pi in range(n_pulses_per_train):
            for ch in range(n_c):
                M_t = X_4d[:, pi, ch, :]
                for tr in range(n_tr):
                    others = np.delete(M_t, tr, axis=0)
                    _, _, Vt = np.linalg.svd(others, full_matrices=False)
                    k = min(n_trial_pcs, Vt.shape[0])
                    Bp = Vt[:k].T
                    coef = np.linalg.solve(Bp.T @ Bp + 1e-3 * np.eye(k), Bp.T @ M_t[tr])
                    X_3out[tr, pi, ch] = M_t[tr] - Bp @ coef
        X_s3 = X_3out.reshape(n_p, n_c, L)

    if post_hp_hz is not None and post_hp_hz > 0.0 and L > 12:
        sos = butter(4, float(post_hp_hz) / (0.5 * fs_hz), btype="highpass", output="sos")
        for p in range(n_p):
            for ch in range(n_c):
                seg = X_s3[p, ch]
                X_s3[p, ch] = sosfilt(sos, seg - seg[0])

    out = np.zeros_like(raw, dtype=np.float64)
    out[:, :, s_max:] = X_s3
    return out


def baseline_smarta_plus_online(
    raw: np.ndarray,
    sat_end: np.ndarray,
    history_window: int = 24,
    k_neighbors: int = 10,
    max_rank: int = 3,
) -> np.ndarray:
    """Causal online manifold-shrinkage SMARTA+-style artifact baseline (k-NN local PCA + Gavish-Donoho shrinkage).

    Unlike the simple scalar-EMA `baseline_ema_template_online`, maintains a sliding ring
    buffer of recent pulse waveforms per channel, selects the `k_neighbors` closest pulses
    in Euclidean waveform space (handling non-stationary pulse-to-pulse polarization drift),
    estimates an optimal-shrinkage low-rank manifold subspace via Gavish-Donoho hard/soft
    singular-value thresholding, and subtracts the projected artifact causally.
    """
    n_p, n_c, n_t = raw.shape
    out = np.zeros_like(raw, dtype=np.float64)
    for c in range(n_c):
        hist_full: List[np.ndarray] = []
        for p in range(n_p):
            s = min(max(0, int(sat_end[p, c])), n_t - 1)
            seg = raw[p, c, s:].astype(np.float64)
            L = len(seg)
            if L < 4:
                continue
            if len(hist_full) == 0:
                out[p, c, s:] = seg - float(np.median(seg))
            elif len(hist_full) < 3:
                mu0 = np.mean(np.stack([h[s:] for h in hist_full], axis=0), axis=0)
                X0 = np.column_stack([mu0, np.ones(L, dtype=np.float64)])
                w0, *_ = np.linalg.lstsq(X0, seg, rcond=None)
                w0[0] = float(np.clip(w0[0], 0.2, 3.0))
                out[p, c, s:] = seg - (X0 @ w0)
            else:
                # Slice every stored full trace at the exact same post-pulse sample index `s:` (zero edge shift!)
                H = np.stack([h[s:] for h in hist_full], axis=0)
                dists = np.linalg.norm(H - seg[None, :], axis=1)
                k_use = min(len(H), max(3, int(k_neighbors)))
                nn_idx = np.argsort(dists)[:k_use]
                M_loc = H[nn_idx]
                mu = np.median(M_loc, axis=0)
                # First fit gain + DC on local manifold center `mu` so monotonic amplitude drift is tracked cleanly
                Xm = np.column_stack([mu, np.ones(L, dtype=np.float64)])
                wm, *_ = np.linalg.lstsq(Xm, seg, rcond=None)
                wm[0] = float(np.clip(wm[0], 0.2, 3.0))
                resid = seg - (Xm @ wm)
                # Then project residual onto Gavish-Donoho optimal-shrinkage local PCA subspace
                Xc = M_loc - mu[None, :]
                _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
                beta = min(Xc.shape) / max(1, max(Xc.shape))
                omega = 0.56 * beta ** 3 - 0.95 * beta ** 2 + 1.82 * beta + 1.43
                med_s = float(np.median(S)) if len(S) > 0 else 0.0
                tau_gd = omega * med_s
                keep = S > tau_gd
                if int(np.sum(keep)) > 0:
                    r_use = min(int(max_rank), int(np.sum(keep)))
                    B = Vt[:r_use].T
                    w_sh = np.array(
                        [max(0.0, 1.0 - (tau_gd / max(float(S[i]), 1e-9)) ** 2) for i in range(r_use)],
                        dtype=np.float64,
                    )
                    proj = B @ (w_sh * (B.T @ resid))
                    out[p, c, s:] = resid - proj
                else:
                    out[p, c, s:] = resid
            hist_full.append(raw[p, c].astype(np.float64).copy())
            if len(hist_full) > int(history_window):
                hist_full.pop(0)
    return out


def baseline_eraasr_upsampled_3stage(
    raw: np.ndarray,
    sat_end: np.ndarray,
    upsample_factor: int = 10,
    n_ch_pcs: int = 3,
    n_pulse_pcs: int = 2,
    n_pulses_per_train: Optional[int] = None,
    n_trial_pcs: int = 2,
    post_hp_hz: Optional[float] = None,
    fs_hz: float = 30_000.0,
) -> np.ndarray:
    """Faithful 10x sub-sample aligned 3-stage offline ERAASR comparator (O'Shea & Shenoy 2018).

    Upsamples post-desaturation traces by `upsample_factor` (default 10x via edge-padded
    polyphase resampling) to align sub-sample stimulation clock jitter across pulses via
    cross-correlation before running full 3-stage leave-one-out channel -> pulse -> trial PCR,
    then shifts back without wraparound edge ringing and downsamples cleanly to native `fs_hz`.
    """
    from scipy.signal import resample_poly

    def _shift_edge(arr: np.ndarray, sh: int) -> np.ndarray:
        if sh == 0:
            return arr.copy()
        res = np.empty_like(arr)
        if sh > 0:
            res[:, :sh] = arr[:, :1]
            res[:, sh:] = arr[:, :-sh]
        else:
            k = -sh
            res[:, :-k] = arr[:, k:]
            res[:, -k:] = arr[:, -1:]
        return res

    n_p, n_c, n_t = raw.shape
    s_max = int(np.max(sat_end))
    L = n_t - s_max
    if L < 12 or upsample_factor <= 1:
        return baseline_eraasr_full_3stage(
            raw, sat_end, n_ch_pcs=n_ch_pcs, n_pulse_pcs=n_pulse_pcs,
            n_pulses_per_train=n_pulses_per_train, n_trial_pcs=n_trial_pcs,
            post_hp_hz=post_hp_hz, fs_hz=fs_hz,
        )

    up = int(upsample_factor)
    X = raw[:, :, s_max:].astype(np.float64)
    # 1. Edge-padded upsample and sub-sample pulse-jitter alignment (no Gibbs step!)
    X_up = resample_poly(X, up, 1, axis=2, padtype="line")  # (n_p, n_c, L*up)
    ref_p = np.median(X_up[0], axis=0)
    shifts = np.zeros(n_p, dtype=np.int32)
    max_lag = min(up, X_up.shape[2] // 4)
    aligned = np.empty_like(X_up)
    for p in range(n_p):
        cur_p = np.median(X_up[p], axis=0)
        best_sh = 0
        best_dot = -1e30
        for sh in range(-max_lag, max_lag + 1):
            if sh == 0:
                d = float(np.dot(ref_p, cur_p))
            elif sh > 0:
                d = float(np.dot(ref_p[sh:], cur_p[:-sh]))
            else:
                d = float(np.dot(ref_p[:sh], cur_p[-sh:]))
            if d > best_dot:
                best_dot = d
                best_sh = sh
        shifts[p] = best_sh
        aligned[p] = _shift_edge(X_up[p], best_sh)

    # 2. Downsample aligned tensor, run exact 3-stage ERAASR-PCR
    X_al_ds = resample_poly(aligned, 1, up, axis=2, padtype="line")[:, :, :L]
    raw_al = np.zeros_like(raw, dtype=np.float64)
    raw_al[:, :, s_max:] = X_al_ds
    clean_al = baseline_eraasr_full_3stage(
        raw_al,
        np.full_like(sat_end, s_max),
        n_ch_pcs=n_ch_pcs,
        n_pulse_pcs=n_pulse_pcs,
        n_pulses_per_train=n_pulses_per_train,
        n_trial_pcs=n_trial_pcs,
        post_hp_hz=post_hp_hz,
        fs_hz=fs_hz,
    )

    # 3. Un-shift back to original sub-sample clock phase without circular wraparound
    C_up = resample_poly(clean_al[:, :, s_max:], up, 1, axis=2, padtype="line")
    for p in range(n_p):
        C_up[p] = _shift_edge(C_up[p], -int(shifts[p]))
    C_ds = resample_poly(C_up, 1, up, axis=2, padtype="line")[:, :, :L]

    out = np.zeros_like(raw, dtype=np.float64)
    out[:, :, s_max:] = C_ds
    return out


def baseline_highpass_butter(
    raw: np.ndarray,
    sat_end: np.ndarray,
    fs_hz: float = 30_000.0,
    cutoff_hz: float = 300.0,
) -> np.ndarray:
    """Standard causal 3rd-order 300 Hz Butterworth high-pass filter after blanking."""
    sos = butter(3, cutoff_hz / (0.5 * fs_hz), btype="highpass", output="sos")
    out = np.zeros_like(raw)
    n_p, n_c, _ = raw.shape
    for p in range(n_p):
        for c in range(n_c):
            s = int(sat_end[p, c])
            seg = raw[p, c, s:]
            if len(seg) > 12:
                out[p, c, s:] = sosfilt(sos, seg - seg[0])
    return out


def baseline_salpa(
    raw: np.ndarray,
    sat_end: np.ndarray,
    fs_hz: float = 30_000.0,
    half_win_ms: float = 1.5,
) -> np.ndarray:
    """SALPA (Wagenaar & Potter 2002): sliding local cubic polynomial subtraction."""
    hw = max(5, int(round(half_win_ms * fs_hz / 1000.0)))
    x_full = np.arange(-hw, hw + 1, dtype=np.float64)
    V_full = np.vander(x_full, N=4, increasing=True)
    center_w = np.linalg.pinv(V_full)[0]

    out = np.zeros_like(raw)
    n_p, n_c, n_t = raw.shape
    for p in range(n_p):
        for c in range(n_c):
            s = int(sat_end[p, c])
            seg = raw[p, c, s:]
            L = len(seg)
            if L <= 2 * hw + 2:
                continue
            est = np.zeros(L, dtype=np.float64)
            est[hw : L - hw] = np.convolve(seg, center_w[::-1], mode="valid")
            coef_l = np.linalg.lstsq(V_full, seg[: 2 * hw + 1], rcond=None)[0]
            est[:hw] = V_full[:hw] @ coef_l
            coef_r = np.linalg.lstsq(V_full, seg[L - (2 * hw + 1) :], rcond=None)[0]
            est[L - hw :] = V_full[hw + 1 :] @ coef_r
            out[p, c, s:] = seg - est
    return out


def baseline_median_template(raw: np.ndarray, sat_end: np.ndarray) -> np.ndarray:
    """Offline per-channel median pulse template subtraction."""
    out = np.zeros_like(raw)
    n_p, n_c, _ = raw.shape
    for c in range(n_c):
        tmpl = np.median(raw[:, c, :], axis=0)
        for p in range(n_p):
            s = int(sat_end[p, c])
            out[p, c, s:] = raw[p, c, s:] - tmpl[s:]
    return out


def baseline_eraasr_pca(raw: np.ndarray, sat_end: np.ndarray, n_pcs: int = 3) -> np.ndarray:
    """ERAASR-style multi-channel/multi-pulse PCA regression baseline (offline)."""
    out = np.zeros_like(raw)
    n_p, n_c, n_t = raw.shape
    s_max = int(np.max(sat_end))
    X = raw[:, :, s_max:].reshape(n_p * n_c, n_t - s_max)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    k = min(n_pcs, Vt.shape[0])
    recon = (U[:, :k] * S[:k]) @ Vt[:k, :]
    out[:, :, s_max:] = (X - recon).reshape(n_p, n_c, n_t - s_max)
    return out


def detect_spikes_mad(
    cleaned: np.ndarray,
    sat_end: np.ndarray,
    fs_hz: float = 30_000.0,
    thresh_sigma: float = 4.6,
    refract_ms: float = 1.0,
) -> List[Tuple[int, int, int]]:
    """Standard negative-peak threshold detector using robust late-window MAD sigma."""
    n_p, n_c, n_t = cleaned.shape
    refract = max(1, int(round(refract_ms * fs_hz / 1000.0)))
    late_start = int(round(0.45 * n_t))
    detections: List[Tuple[int, int, int]] = []
    for c in range(n_c):
        late_vals = cleaned[:, c, late_start:].ravel()
        sigma = max(4.0, float(np.median(np.abs(late_vals - np.median(late_vals)))) * 1.4826)
        thr = -thresh_sigma * sigma
        for p in range(n_p):
            s = int(sat_end[p, c])
            tr = cleaned[p, c]
            i = s + 1
            while i < n_t - 1:
                if tr[i] < thr and tr[i] <= tr[i - 1] and tr[i] <= tr[i + 1]:
                    end_w = min(n_t, i + refract)
                    best_i = i + int(np.argmin(tr[i:end_w]))
                    detections.append((p, c, best_i))
                    i = best_i + refract
                else:
                    i += 1
    return detections


def evaluate_artifact_removal(
    cleaned: np.ndarray,
    data: Dict[str, object],
    cfg: StimArtifactConfig,
    fixed_thresh_sigma: Optional[float] = None,
) -> Dict[str, float]:
    """Evaluate Early Monosynaptic F1 (0.5-3.0 ms), Full F1, Waveform r, and Artifact RMS."""
    sat_end = data["sat_end"]
    true_spikes = data["true_spikes"]
    gt_events = data["spike_events"]
    tol_samp = max(2, int(round(0.35 * cfg.fs_hz / 1000.0)))
    early_lo = int(round(cfg.early_window_ms[0] * cfg.fs_hz / 1000.0))
    early_hi = int(round(cfg.early_window_ms[1] * cfg.fs_hz / 1000.0))

    sweep_mults = (float(fixed_thresh_sigma),) if fixed_thresh_sigma is not None else (4.0, 4.5, 5.0, 5.5, 6.0)
    best_full_f1 = -1.0
    best_metrics: Dict[str, float] = {}
    fixed_4p5_f1 = 0.0
    fixed_4p5_early_f1 = 0.0
    for mult in sweep_mults:
        dets = detect_spikes_mad(cleaned, sat_end, cfg.fs_hz, thresh_sigma=mult)
        by_pc_det: Dict[Tuple[int, int], List[int]] = {}
        for p, c, idx in dets:
            by_pc_det.setdefault((p, c), []).append(idx)

        tp_all = fp_all = fn_all = 0
        tp_early = fp_early = fn_early = 0
        matched_det_keys = set()

        for p, c, gt_idx, _ in gt_events:
            if gt_idx < int(sat_end[p, c]):
                continue
            is_early = early_lo <= gt_idx <= early_hi
            cands = by_pc_det.get((p, c), [])
            best_d = None
            best_dist = tol_samp + 1
            for d_idx in cands:
                if (p, c, d_idx) in matched_det_keys:
                    continue
                dist = abs(d_idx - gt_idx)
                if dist <= tol_samp and dist < best_dist:
                    best_dist = dist
                    best_d = d_idx
            if best_d is not None:
                matched_det_keys.add((p, c, best_d))
                tp_all += 1
                if is_early:
                    tp_early += 1
            else:
                fn_all += 1
                if is_early:
                    fn_early += 1

        for p, c, d_idx in dets:
            if (p, c, d_idx) not in matched_det_keys:
                fp_all += 1
                if early_lo <= d_idx <= early_hi:
                    fp_early += 1

        f1_all = (2.0 * tp_all) / max(1, 2 * tp_all + fp_all + fn_all)
        f1_early = (2.0 * tp_early) / max(1, 2 * tp_early + fp_early + fn_early)
        if abs(mult - 4.5) < 1e-6 or fixed_thresh_sigma is not None:
            fixed_4p5_f1 = round(f1_all, 4)
            fixed_4p5_early_f1 = round(f1_early, 4)
        if f1_all > best_full_f1:
            best_full_f1 = f1_all
            best_metrics = {
                "full_f1": round(f1_all, 4),
                "early_0p5_3ms_f1": round(f1_early, 4),
                "early_recall": round(tp_early / max(1, tp_early + fn_early), 4),
                "early_precision": round(tp_early / max(1, tp_early + fp_early), 4),
                "fp_per_pulse_ch": round(fp_all / float(cfg.n_pulses * cfg.n_channels), 4),
                "best_sigma_mult": mult,
            }
    best_metrics["fixed_4p5sigma_f1"] = fixed_4p5_f1
    best_metrics["fixed_4p5sigma_early_f1"] = fixed_4p5_early_f1

    n_p, n_c, n_t = cleaned.shape
    resid_sq, wf_corrs = [], []
    half_wf = int(round(0.45 * cfg.fs_hz / 1000.0))
    for p in range(n_p):
        for c in range(n_c):
            s = int(sat_end[p, c])
            diff = cleaned[p, c, s:] - true_spikes[p, c, s:]
            resid_sq.append(float(np.mean(diff ** 2)))
    for p, c, gt_idx, _ in gt_events:
        s = int(sat_end[p, c])
        lo = max(s, gt_idx - half_wf)
        hi = min(n_t, gt_idx + half_wf)
        if hi - lo < 10:
            continue
        gt_w = true_spikes[p, c, lo:hi]
        est_w = cleaned[p, c, lo:hi]
        if np.std(gt_w) > 1e-6 and np.std(est_w) > 1e-6:
            wf_corrs.append(float(np.corrcoef(gt_w, est_w)[0, 1]))

    best_metrics["residual_rms_uv"] = round(float(np.sqrt(np.mean(resid_sq))), 2)
    best_metrics["spike_waveform_r"] = round(float(np.mean(wf_corrs)) if wf_corrs else 0.0, 4)
    return best_metrics


def run_stim_artifact_benchmark(cfg: Optional[StimArtifactConfig] = None) -> Dict[str, object]:
    """Run controlled A/B benchmark comparing Warburg-Bernstein against classical baselines."""
    from ..artifact import WarburgBernsteinEraser

    cfg = cfg or StimArtifactConfig()
    data = simulate_closed_loop_stim_dataset(cfg)
    raw, sat_end = data["raw"], data["sat_end"]
    n_traces = cfg.n_pulses * cfg.n_channels
    results: Dict[str, Dict[str, float]] = {}

    for name, fn in (
        ("butterworth_300hz", lambda: baseline_highpass_butter(raw, sat_end, cfg.fs_hz)),
        ("salpa_cubic", lambda: baseline_salpa(raw, sat_end, cfg.fs_hz)),
        ("median_template_offline", lambda: baseline_median_template(raw, sat_end)),
        ("eraasr_pca_offline", lambda: baseline_eraasr_pca(raw, sat_end, n_pcs=3)),
    ):
        t0 = time.perf_counter()
        c_out = fn()
        dt = (time.perf_counter() - t0) * 1e6 / n_traces
        results[name] = {**evaluate_artifact_removal(c_out, data, cfg), "us_per_trace": round(dt, 1)}

    for name, use_huber in (("warburg_cone_l2_ablation", False), ("warburg_bernstein_huber", True)):
        wb = WarburgBernsteinEraser(fs_hz=cfg.fs_hz, use_huber=use_huber)
        t0 = time.perf_counter()
        c_wb = np.zeros_like(raw)
        for p in range(cfg.n_pulses):
            for c in range(cfg.n_channels):
                c_wb[p, c], _ = wb.erase_single_trace(raw[p, c], cfg.rail_uv, int(sat_end[p, c]))
        dt = (time.perf_counter() - t0) * 1e6 / n_traces
        entry = {**evaluate_artifact_removal(c_wb, data, cfg), "us_per_trace": round(dt, 1)}
        if use_huber:
            entry["sram_bytes"] = wb.memory_bytes()
        results[name] = entry

    return {
        "problem": "Sub-Millisecond Closed-Loop Stimulation Artifact Erasure",
        "config": cfg.__dict__,
        "n_gt_spikes": len(data["spike_events"]),
        "arms": results,
    }
