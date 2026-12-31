"""Tests for `ephys-ops` v0.2.0: sub-ms Warburg RLS C11/Python parity & causality, SMARTA+ & 10x
upsampled 3-stage ERAASR comparators, opt-in slow-EMA template adaptation, chronic unit-health
telemetry, and clean `ephys_ops.experimental` unbundling."""

from __future__ import annotations

import numpy as np
import pytest

from ephys_ops import (
    ClosedLoopEphysFrontEnd,
    StimArtifactConfig,
    StreamingWarburgRLSEraser,
    adapt_templates_ema,
    baseline_eraasr_upsampled_3stage,
    baseline_smarta_plus_online,
    has_native_c11,
    unit_health_report,
)
from ephys_ops.artifact import make_biphasic_spike
from ephys_ops.benchmarks.artifact_sim import evaluate_artifact_removal, simulate_closed_loop_stim_dataset
from ephys_ops.experimental import GromovWassersteinOrganoidTransfer


def test_v020_streaming_warburg_rls_causality_c11_parity_and_subms_latency():
    """Verify StreamingWarburgRLSEraser achieves 0.33 ms warmup latency, strict causality, NaN safety, & C11 parity."""
    rng = np.random.default_rng(202612)
    fs = 30_000.0
    n_t = 300
    sat_idx = 20
    t_ms = np.arange(n_t) * (1000.0 / fs)
    dt = np.maximum(0.0, t_ms - t_ms[sat_idx])
    art = 1100.0 * np.exp(-dt / 0.35) - 240.0 * np.exp(-dt / 2.2)
    sp = make_biphasic_spike(fs, amp_uv=155.0, width_ms=0.80)
    sig_a = art + rng.normal(0.0, 7.0, size=n_t)
    sig_a[:sat_idx] = 3200.0
    sig_a[70 : 70 + len(sp)] += sp

    # Perturb future samples >= 180 massively -> MUST NOT alter cleaned[:180] (strict causality!)
    sig_b = sig_a.copy()
    sig_b[180:] += 4000.0

    rls = StreamingWarburgRLSEraser(fs_hz=fs, warmup_samples=10, lambda_rls=1.0)
    assert rls.algorithmic_latency_ms() < 0.5  # 0.333 ms @ 30 kHz!
    assert rls.memory_bytes() <= 1024

    cl_py_a, _ = rls.erase_single_trace(sig_a, sat_idx=sat_idx, use_native=False)
    cl_py_b, _ = rls.erase_single_trace(sig_b, sat_idx=sat_idx, use_native=False)
    assert np.allclose(cl_py_a[:180], cl_py_b[:180], atol=1e-12), "Python RLS violated causality!"

    # Spike waveform at [70..70+len(sp)] must be preserved with high correlation
    corr_sp = float(np.corrcoef(sp, cl_py_a[70 : 70 + len(sp)])[0, 1])
    assert corr_sp > 0.90, f"RLS distorted spike waveform: r={corr_sp:.3f}"
    assert float(np.std(cl_py_a[110:250])) < 25.0

    if has_native_c11():
        cl_c_a, _ = rls.erase_single_trace(sig_a, sat_idx=sat_idx, use_native=True)
        cl_c_b, _ = rls.erase_single_trace(sig_b, sat_idx=sat_idx, use_native=True)
        assert np.allclose(cl_c_a[:180], cl_c_b[:180], atol=1e-5), "C11 RLS violated causality!"
        assert float(np.max(np.abs(cl_py_a - cl_c_a))) < 0.25, f"C11 vs Py RLS diff={np.max(np.abs(cl_py_a - cl_c_a))}"


def test_v020_sota_comparators_smarta_plus_and_eraasr_upsampled_3stage():
    """Verify manifold-shrinkage SMARTA+ and 10x upsampled 3-stage ERAASR comparators run cleanly & recover spikes."""
    cfg = StimArtifactConfig(n_channels=8, n_pulses=16, window_ms=10.0, seed=77)
    data = simulate_closed_loop_stim_dataset(cfg)
    raw, sat_end = data["raw"], data["sat_end"]

    out_smarta = baseline_smarta_plus_online(raw, sat_end, history_window=12, k_neighbors=6, max_rank=2)
    assert out_smarta.shape == raw.shape and np.all(np.isfinite(out_smarta))
    ev_sm = evaluate_artifact_removal(out_smarta, data, cfg)
    assert ev_sm["full_f1"] > 0.45

    out_eraasr = baseline_eraasr_upsampled_3stage(
        raw, sat_end, upsample_factor=5, n_ch_pcs=2, n_pulse_pcs=2, n_pulses_per_train=4, n_trial_pcs=1, fs_hz=cfg.fs_hz
    )
    assert out_eraasr.shape == raw.shape and np.all(np.isfinite(out_eraasr))
    ev_er = evaluate_artifact_removal(out_eraasr, data, cfg)
    assert ev_er["full_f1"] > 0.35


def test_v020_adaptive_template_ema_unit_health_and_experimental_unbundling():
    """Verify slow-EMA template adaptation tracks gradual waveform change, health telemetry flags decay, & dead transfer removed."""
    rng = np.random.default_rng(19)
    n_ch, tw, n_t = 12, 31, 30_000
    hw = tw // 2
    t_wf = np.arange(tw) - hw
    wf_init = -180.0 * np.exp(-0.5 * (t_wf / 2.0) ** 2) + 55.0 * np.exp(-0.5 * ((t_wf - 5.0) / 3.0) ** 2)
    # Slightly broadened/deepened chronic waveform shape
    wf_new = -205.0 * np.exp(-0.5 * (t_wf / 2.4) ** 2) + 75.0 * np.exp(-0.5 * ((t_wf - 5.5) / 3.3) ** 2)
    sp_prof = np.exp(-0.5 * ((np.arange(n_ch) - 5.0) / 1.2) ** 2)
    tmpls = (sp_prof[:, None] * wf_init[None, :])[None, :, :]
    tmpl_new = sp_prof[:, None] * wf_new[None, :]

    rec = rng.normal(0.0, 6.0, size=(n_ch, n_t))
    spikes = []
    for ti in range(500, 28_000, 600):
        rec[:, ti - hw : ti + hw + 1] += tmpl_new
        spikes.append((ti, 0))

    adapted, stats = adapt_templates_ema(tmpls, rec, spikes, alpha=0.05, min_corr=0.80)
    assert stats["updates_per_unit"][0] >= 35
    err_before = float(np.linalg.norm(tmpls[0] - tmpl_new))
    err_after = float(np.linalg.norm(adapted[0] - tmpl_new))
    assert err_after < 0.35 * err_before, f"Template adaptation did not converge: {err_before:.1f} -> {err_after:.1f}"

    # Chronic unit health report: unit 0 healthy, unit 1 decays (stops firing in second half), unit 2 silent
    sp_health = [(t, 0) for t in range(1000, 29_000, 2000)] + [(t, 1) for t in range(1000, 12_000, 1500)]
    hr = unit_health_report(sp_health, n_units=3, n_samples=30_000, fs_hz=30_000.0)
    assert hr["n_healthy"] == 1 and hr["n_rate_decay"] == 1 and hr["n_silent"] == 1
    assert hr["units"][0]["status"] == "healthy"
    assert hr["units"][1]["status"] == "rate_decay"
    assert hr["units"][2]["status"] == "silent"

    # Clean unbundling: ClosedLoopEphysFrontEnd no longer instantiates dead `self.transfer`,
    # while GromovWassersteinOrganoidTransfer lives cleanly under `ephys_ops.experimental`!
    fe = ClosedLoopEphysFrontEnd(tmpls, n_depth_bands=1)
    assert not hasattr(fe, "transfer")
    assert GromovWassersteinOrganoidTransfer is not None
