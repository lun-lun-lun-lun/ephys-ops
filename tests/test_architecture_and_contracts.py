"""Architectural Boundary Sensors & Expert-Grade Contract Tests for `ephys-ops`.

Enforces:
  1. Strict one-way module dependency topology (`ARCHITECTURE.md`) via AST inspection.
  2. Documentation ↔ code single-source-of-truth parity (`PJ_PER_MAC_28NM`, harness files).
  3. Stage 1 per-channel auto-desaturation, baseline-preserving stitching, and multi-fs scaling.
  4. Stage 2 stateful causal streaming (`process_chunk`), 2D staggered Neuropixels geometry,
     burst-tolerant amplitude bounds, PCA multi-unit cold-start, and causal bandpass/CAR.
  5. Stage 3a adaptive un-clipped forecasting on raw-scale signals, `lfilter` parity, and
     Stage 3b empty-anchor validation.
  6. Stage 4 Cogan/Merrill material CIC + voltage compliance limits and ecosystem integrations
     (SpikeInterface preprocessor wrapper & CL1 / FinalSpark / MaxWell / PulsePal exporters).
"""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from ephys_ops import (
    BiphasicPulseSpec,
    ClosedLoopEphysFrontEnd,
    CL1_MAX_CHARGE_NC,
    CL1_RESTRICTED_CHANNELS,
    ELECTRODE_MATERIAL_CIC_UC_CM2,
    GromovWassersteinOrganoidTransfer,
    JointWarburgSparseEraser,
    MAXWELL_DAC_CHANNELS,
    NonRigidFinnySorter,
    NonlinearVolterraMoriZwanzig,
    PJ_PER_MAC_28NM,
    PLATFORM_SAFETY_PROFILES,
    ProbeGeometry,
    ProbeSimConfig,
    StreamingBandpassCAR,
    ZeroBulkFinnySorter,
    build_cl1_stim_designs,
    build_maxwell_sequence,
    compute_charge_density_uc_cm2,
    evaluate_spike_sorting,
    export_pulses_cl1,
    export_pulses_finalspark,
    export_pulses_maxwell,
    export_pulses_pulsepal,
    extract_templates_cold_start,
    generate_symplectic_trial_schedule,
    has_native_c11,
    has_native_c11_2d,
    has_native_c11_stream,
    match_templates_to_causal_filter,
    preprocess_bandpass_car,
    remove_stim_artifacts_spikeinterface,
    templates_from_spikeinterface,
)
from ephys_ops.artifact import make_biphasic_spike
from ephys_ops.organoid import _laguerre_filter_causal
from ephys_ops.sorting import simulate_drifting_overlapping_probe

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "ephys_ops"


# =============================================================================
# 1. Architectural Boundary Sensors & Harness Integrity (AI-Ready Guardrails)
# =============================================================================

def _internal_imports(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level >= 1 and node.module:
                found.add(node.module.split(".")[0])
            elif node.module and node.module.startswith("ephys_ops."):
                found.add(node.module.split(".")[1])
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("ephys_ops."):
                    found.add(alias.name.split(".")[1])
    return found


def test_architecture_layer_dependency_boundaries():
    """Enforce strict one-way dependency layers documented in ARCHITECTURE.md."""
    # Layer 0 primitives must have zero internal package dependencies
    for mod in ("probe.py", "_native.py"):
        assert _internal_imports(PKG_ROOT / mod) == set(), f"Layer 0 {mod} must not import sibling modules"

    # Layer 1 core operators must NEVER import composition/leaf layers
    forbidden_l1 = {"pipeline", "integrations", "cli", "scripts"}
    for mod in ("artifact.py", "sorting.py", "organoid.py", "gpu_gw.py", "plasticity.py"):
        bad = _internal_imports(PKG_ROOT / mod) & forbidden_l1
        assert not bad, f"Layer 1 {mod} violated dependency boundary by importing {bad}"

    # Layer 2 composition must NEVER import CLI or benchmarks
    forbidden_l2 = {"cli", "benchmarks", "scripts"}
    for mod in ("pipeline.py", "integrations.py", "autonomous.py"):
        bad = _internal_imports(PKG_ROOT / mod) & forbidden_l2
        assert not bad, f"Layer 2 {mod} violated dependency boundary by importing {bad}"


def test_harness_docs_and_readme_constant_parity():
    """Verify AI-harness files exist, stay concise, and README matches code power constants."""
    for rel in (
        "AGENTS.md",
        "CLAUDE.md",
        "GEMINI.md",
        ".geminiignore",
        "ARCHITECTURE.md",
        "docs/INVARIANTS.md",
        "docs/TESTING.md",
        "docs/BENCHMARKS.md",
        ".claude/rules/csrc-native.md",
        ".claude/rules/python-operators.md",
    ):
        assert (REPO_ROOT / rel).is_file(), f"Missing AI-harness file: {rel}"

    # Progressive disclosure guardrail: AGENTS.md must stay concise (<= 120 lines)
    agents_lines = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8").splitlines()
    assert len(agents_lines) <= 120, f"AGENTS.md grew to {len(agents_lines)} lines (keep <= 120)"

    # Doc-drift sensor: README power constant must match sorting.PJ_PER_MAC_28NM (10 pJ/MAC), never stale 0.3 pJ/MAC
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "0.3 pJ/MAC" not in readme, "Stale 0.3 pJ/MAC claim detected in README.md!"
    assert f"{int(PJ_PER_MAC_28NM)} pJ/MAC" in readme, f"README.md must state {int(PJ_PER_MAC_28NM)} pJ/MAC"


# =============================================================================
# 2. Stage 1 Expert Fixes: Auto-Desaturation, Continuous Stitching & Multi-fs
# =============================================================================

def test_stage1_auto_desat_baseline_stitching_and_multifs():
    rng = np.random.default_rng(2026)

    # 1. Baseline-preserving continuous stitching eliminates DC/LFP edge discontinuities
    n_ch, n_t = 8, 6000
    raw_lfp = rng.normal(0.0, 8.0, size=(n_ch, n_t)) + 250.0  # +250 uV DC/LFP offset
    t_art = np.arange(56) * (1000.0 / 30_000.0)
    raw_lfp[:, 1022:1078] += (800.0 * np.exp(-t_art / 0.3) - 200.0 * np.exp(-t_art / 2.0))[None, :]
    eraser = JointWarburgSparseEraser(fs_hz=30_000.0)
    stitched = eraser.erase_continuous_pulses(raw_lfp, [1000], window_samples=78, sat_blank_samples=22, preserve_baseline=True)
    # No 250 uV jump at either edge!
    edge_left = float(np.max(np.abs(stitched[:, 1000] - stitched[:, 999])))
    edge_right = float(np.max(np.abs(stitched[:, 1078] - stitched[:, 1077])))
    assert edge_left < 45.0 and edge_right < 60.0

    # 2. Per-channel auto-desaturation (`sat_idx=None`) handles staggered saturation times
    seg = np.zeros((4, 150), dtype=np.float64)
    for ch, sat_end in enumerate((12, 18, 26, 34)):
        seg[ch, :sat_end] = 3000.0
        dt = np.arange(150 - sat_end) / 30.0
        seg[ch, sat_end:] = 650.0 * np.exp(-dt / 0.35) + rng.normal(0.0, 5.0, size=150 - sat_end)
    cln_auto = eraser.erase_array_pulse(seg, sat_idx=None, rail_uv=3000.0)
    assert np.all(np.isfinite(cln_auto))
    assert float(np.sqrt(np.mean(cln_auto[:, 45:] ** 2))) < 20.0

    # 3. Sampling-rate scaling across 20 kHz (MaxWell), 25 kHz (CL1), and 30 kHz (FinalSpark)
    for fs_hz in (20_000.0, 25_000.0, 30_000.0):
        L_t = int(round(5.0 * fs_hz / 1000.0))
        sat_t = int(round(0.73 * fs_hz / 1000.0))
        t_ms = np.arange(L_t) * (1000.0 / fs_hz)
        art = 800.0 * np.exp(-np.maximum(0.0, t_ms - t_ms[sat_t]) / 0.35) - 200.0 * np.exp(-np.maximum(0.0, t_ms - t_ms[sat_t]) / 2.0)
        sp = make_biphasic_spike(fs_hz, amp_uv=140.0, width_ms=0.80)
        sig = art + rng.normal(0.0, 7.0, size=L_t)
        p0 = int(round(1.6 * fs_hz / 1000.0))
        sig[p0 : p0 + len(sp)] += sp
        wb_fs = JointWarburgSparseEraser(fs_hz=fs_hz)
        cl_py, _ = wb_fs.erase_single_trace(sig, sat_idx=sat_t, use_native=False)
        gt = np.zeros(L_t)
        gt[p0 : p0 + len(sp)] = sp
        assert float(np.corrcoef(gt[p0 : p0 + len(sp)], cl_py[p0 : p0 + len(sp)])[0, 1]) > 0.94
        if has_native_c11():
            cl_c, _ = wb_fs.erase_single_trace(sig, sat_idx=sat_t, use_native=True)
            assert float(np.max(np.abs(cl_py - cl_c))) < 1e-2


# =============================================================================
# 3. Stage 2 Expert Fixes: Streaming, 2D Neuropixels Geometry, Bursts & PCA
# =============================================================================

def test_stage2_stateful_streaming_causality_and_drift_retention():
    """Stateful streaming `process_chunk` must retain drift across 100 ms chunks & stay strictly causal."""
    cfg = ProbeSimConfig(duration_sec=2.0, n_channels=64, n_units=14, seed=42)
    data = simulate_drifting_overlapping_probe(cfg)

    for lut_m in ("finny_lut", "asic_on_the_fly"):
        nr = NonRigidFinnySorter(data["templates_0"], n_bands=2, lut_mode=lut_m)
        nr.reset_stream()
        dets, drifts = [], []
        n_t = data["recording"].shape[1]
        for c0 in range(0, n_t, 3000):  # 100 ms real-time chunks
            out_c = nr.process_chunk(data["recording"][:, c0 : min(n_t, c0 + 3000)])
            dets.extend(out_c["detected_spikes"])
            drifts.append(out_c["drift_trace_um"])
        ev = evaluate_spike_sorting(
            {"detected_spikes": dets, "drift_trace_um": np.concatenate(drifts)}, data, cfg
        )
        assert ev["overall_f1"] > 0.78, f"Stateful streaming {lut_m} F1={ev['overall_f1']} too low"
        assert ev["high_drift_recall"] > 0.78, f"Stateful streaming {lut_m} lost drift state!"

    # Strict causality: loud future noise in chunk 2 MUST have 0.0 effect on chunk 0-1 spikes!
    rng = np.random.default_rng(9)
    n_ch, tw = 16, 31
    hw = tw // 2
    t_wf = np.arange(tw) - hw
    wf = -140.0 * np.exp(-0.5 * (t_wf / 2.2) ** 2) + 50.0 * np.exp(-0.5 * ((t_wf - 5.0) / 3.2) ** 2)
    tmpls = np.zeros((2, n_ch, tw))
    tmpls[0] = np.exp(-0.5 * ((np.arange(n_ch) - 4) / 1.2) ** 2)[:, None] * wf[None, :]
    tmpls[1] = np.exp(-0.5 * ((np.arange(n_ch) - 11) / 1.2) ** 2)[:, None] * wf[None, :]
    rec_a = rng.normal(0.0, 10.0, size=(n_ch, 9000))
    for ti in range(400, 5600, 700):
        rec_a[:, ti - hw : ti + hw + 1] += tmpls[0]
    rec_b = rec_a.copy()
    rec_b[:, 6000:] += rng.normal(0.0, 200.0, size=(n_ch, 3000))

    s = ZeroBulkFinnySorter(tmpls, detect_thresh_uv=65.0)
    s.reset_stream()
    a0 = s.process_chunk(rec_a[:, :3000])["detected_spikes"]
    a1 = s.process_chunk(rec_a[:, 3000:6000])["detected_spikes"]
    s.reset_stream()
    b0 = s.process_chunk(rec_b[:, :3000])["detected_spikes"]
    b1 = s.process_chunk(rec_b[:, 3000:6000])["detected_spikes"]
    assert a0 == b0 and a1 == b1 and len(a0) + len(a1) >= 6
    if has_native_c11():
        assert has_native_c11_stream() is True


def test_stage2_2d_staggered_neuropixels_geometry_and_preprocessing():
    """2D staggered Neuropixels 1.0 geometry must interpolate column-wise along y without x-smearing."""
    probe = ProbeGeometry.neuropixels_1(64)
    assert not probe.is_1d_uniform_linear
    assert len(probe.column_groups()) == 4  # 4 staggered x offsets: 0, 16, 32, 48 um

    # Duck-typed ProbeInterface import check
    class _FakePIProbe:
        contact_positions = probe.positions_um
        shank_ids = np.zeros(64, dtype=int)

    probe_rt = ProbeGeometry.from_probeinterface(_FakePIProbe())
    assert np.allclose(probe_rt.positions_um, probe.positions_um)

    # Synthesize 4 units on a real 2-column staggered Neuropixels 1.0 probe with +40 um depth drift
    rng = np.random.default_rng(13)
    n_u, n_ch, tw, n_t = 4, 64, 31, 30_000
    hw = tw // 2
    t_wf = np.arange(tw) - hw
    base_wf = -190.0 * np.exp(-0.5 * (t_wf / 2.2) ** 2) + 65.0 * np.exp(-0.5 * ((t_wf - 5.0) / 3.2) ** 2)
    u_pos = np.array([[16.0, 140.0], [48.0, 220.0], [16.0, 420.0], [48.0, 500.0]])
    tmpls = np.zeros((n_u, n_ch, tw))
    for u in range(n_u):
        d = np.hypot(probe.x_um - u_pos[u, 0], probe.y_um - u_pos[u, 1])
        sp = (22.0 / np.sqrt(d ** 2 + 22.0 ** 2)) ** 1.6
        sp[d > 85.0] = 0.0
        tmpls[u] = sp[:, None] * base_wf[None, :]

    rec = rng.normal(0.0, 11.0, size=(n_ch, n_t))
    gt_cnt = 0
    for ti in range(400, n_t - 400, 360):
        u = (ti // 360) % n_u
        dz = 40.0 if ti >= 12_000 else 0.0
        d = np.hypot(probe.x_um - u_pos[u, 0], probe.y_um - (u_pos[u, 1] + dz))
        sp = (22.0 / np.sqrt(d ** 2 + 22.0 ** 2)) ** 1.6
        sp[d > 85.0] = 0.0
        rec[:, ti - hw : ti + hw + 1] += sp[:, None] * base_wf[None, :]
        gt_cnt += 1

    # Verify causal bandpass + CAR preserves SNR while stripping 400 uV DC + common-mode drift
    raw_dirty = rec + 400.0 + 120.0 * np.sin(2.0 * np.pi * 20.0 * np.arange(n_t) / 30_000.0)[None, :]
    pre = preprocess_bandpass_car(raw_dirty, fs_hz=30_000.0)
    assert abs(float(np.mean(pre[:, 2000:]))) < 2.0

    sorter_2d = NonRigidFinnySorter(tmpls, n_bands=2, detect_thresh_uv=70.0, max_drift_um=80.0, probe=probe)
    out = sorter_2d.sort_recording(rec)
    assert len(out["detected_spikes"]) >= int(0.80 * gt_cnt)
    assert float(np.mean(out["drift_trace_um"][-6000:])) > 25.0


def test_stage2_burst_amplitude_bounds_and_pca_cold_start_splitting():
    """Burst-tolerant `amp_bounds` must catch 0.48x burst spikes; PCA cold-start splits same-channel units."""
    rng = np.random.default_rng(55)
    n_ch, tw, n_t = 16, 31, 30_000
    hw = tw // 2
    t_wf = np.arange(tw) - hw
    # Two genuinely distinct neurons peaking on the EXACT SAME channel (ch=8)!
    wf_a = -210.0 * np.exp(-0.5 * (t_wf / 1.6) ** 2) + 85.0 * np.exp(-0.5 * ((t_wf - 4.0) / 2.4) ** 2)
    wf_b = -205.0 * np.exp(-0.5 * ((t_wf + 2.0) / 3.4) ** 2) + 125.0 * np.exp(-0.5 * ((t_wf - 7.0) / 3.0) ** 2)
    sp_a = np.exp(-0.5 * ((np.arange(n_ch) - 8.0) / 0.85) ** 2)
    sp_b = np.exp(-0.5 * ((np.arange(n_ch) - 8.0) / 1.35) ** 2)
    tmpl_a = sp_a[:, None] * wf_a[None, :]
    tmpl_b = sp_b[:, None] * wf_b[None, :]

    rec = rng.normal(0.0, 5.0, size=(n_ch, n_t))
    for k, ti in enumerate(range(500, n_t - 500, 600)):
        rec[:, ti - hw : ti + hw + 1] += tmpl_a if (k % 2 == 0) else tmpl_b

    t_noclust, _ = extract_templates_cold_start(rec, min_spikes_per_unit=5, cluster_per_channel=False)
    t_pca, _ = extract_templates_cold_start(rec, min_spikes_per_unit=5, cluster_per_channel=True)
    assert t_noclust.shape[0] == 1
    assert t_pca.shape[0] == 2, f"Expected PCA cold-start to separate 2 same-channel units, got {t_pca.shape[0]}"

    # Burst attenuation test: 0.48x spikes rejected by default (0.58, 1.55) but recovered by (0.40, 1.65)
    rec_burst = rng.normal(0.0, 8.0, size=(n_ch, 15_000))
    for ti in range(500, 14_000, 1000):
        rec_burst[:, ti - hw : ti + hw + 1] += 1.0 * tmpl_a
        rec_burst[:, (ti + 120) - hw : (ti + 120) + hw + 1] += 0.48 * tmpl_a
    s_strict = ZeroBulkFinnySorter(tmpl_a[None], detect_thresh_uv=60.0, enable_drift=False, amp_bounds=(0.58, 1.55))
    s_burst = ZeroBulkFinnySorter(tmpl_a[None], detect_thresh_uv=60.0, enable_drift=False, amp_bounds=(0.40, 1.65))
    n_strict = len(s_strict.sort_recording(rec_burst)["detected_spikes"])
    n_burst = len(s_burst.sort_recording(rec_burst)["detected_spikes"])
    assert n_burst >= n_strict + 8


# =============================================================================
# 4. Stage 3 Fixes: Adaptive Bounds, lfilter Parity & Empty Anchor Guard
# =============================================================================

def test_stage3_adaptive_bounds_lfilter_parity_and_anchor_validation():
    rng = np.random.default_rng(7)
    T, m = 400, 6
    Y_hz = 32.0 + 6.0 * np.sin(np.linspace(0, 18, T))[:, None] + rng.normal(0.0, 0.8, size=(T, m))
    U = np.zeros((T, 1))

    # 1. Raw-scale (32 Hz) signal must NOT be silently clipped at 12.0!
    mz = NonlinearVolterraMoriZwanzig(scale_ridge=True).fit([Y_hz[:260]], [U[:260]])
    pred = mz.rollout_multi_step(Y_hz[260], np.zeros((30, 1)), warmup_Y=Y_hz[260:280])[20:]
    assert abs(float(np.mean(pred)) - 32.0) < 6.0
    assert float(np.max(pred)) > 20.0

    # 2. Vectorized lfilter Laguerre matches recursive reference to < 1e-13
    for a in (0.0, 0.35, 0.82, 0.92):
        z_fast = _laguerre_filter_causal(Y_hz[:100], a)
        z_ref = np.zeros((100, m))
        st = np.zeros(m)
        for t in range(100):
            py = Y_hz[t - 1] if t > 0 else np.zeros(m)
            st = py if a == 0.0 else a * st + (1.0 - a) * py
            z_ref[t] = st
        assert float(np.max(np.abs(z_fast - z_ref))) < 1e-13

    # 3. Empty anchor class in Stage 3b must raise ValueError (never silent NaN)
    xf = GromovWassersteinOrganoidTransfer()
    sp = [rng.normal(0.0, 1.0, size=(60, 8))]
    tr = [rng.normal(0.0, 1.0, size=(10, 8)) for _ in range(6)]
    lbls = np.array([0, 0, 1, 1, 0, 1], dtype=np.int64)
    with pytest.raises(ValueError, match="zero samples"):
        xf.fit_transport(
            sp, sp, anchor_trials_a=tr, anchor_labels_a=lbls,
            anchor_trials_b=tr, anchor_labels_b=lbls, anchor_classes=[0, 1, 2],
            anchor_method="fgw",
        )


# =============================================================================
# 5. Stage 4 Electrochemistry CIC/Compliance & Ecosystem Integrations
# =============================================================================

def test_stage4_material_cic_and_voltage_compliance():
    # On 30 um pad (7.0686e-6 cm^2): 1.5 uA * 600 us = 0.9 nC -> D = 127.3 uC/cm^2 (> Pt 100, < TiN 500)
    assert compute_charge_density_uc_cm2(0.9, 7.0686e-6) > ELECTRODE_MATERIAL_CIC_UC_CM2["Pt"]
    with pytest.raises(ValueError, match="CIC water-window"):
        generate_symplectic_trial_schedule(
            [0], [1], [2], 1.0, 0.5, max_amp_ua=1.5, phase_width_us=600.0, electrode_material="Pt"
        )
    pulses_tin, sm_tin = generate_symplectic_trial_schedule(
        [0], [1], [2], 1.0, 0.5, max_amp_ua=1.5, phase_width_us=600.0, electrode_material="TiN"
    )
    assert len(pulses_tin) > 0 and sm_tin["cic_safe"] == 1.0

    # Voltage compliance: 1.2 uA * 10,000 kOhm = 12 V > 10 V rejected; 1,000 kOhm = 1.2 V accepted
    with pytest.raises(ValueError, match="voltage compliance"):
        generate_symplectic_trial_schedule(
            [0], [1], [2], 1.0, 0.5, max_amp_ua=1.2, electrode_impedance_kohm=10_000.0, max_compliance_v=10.0
        )
    _, sm_ok = generate_symplectic_trial_schedule(
        [0], [1], [2], 1.0, 0.5, max_amp_ua=1.2, electrode_impedance_kohm=1_000.0, max_compliance_v=10.0
    )
    assert sm_ok["compliance_safe"] == 1.0


def test_integrations_spikeinterface_adapter_exporters_and_streaming_pipeline():
    rng = np.random.default_rng(31)

    # 1. Duck-typed SpikeInterface recording adapter (n_frames, n_channels convention)
    class _MockSIRecording:
        def __init__(self, traces_t_ch: np.ndarray, fs: float = 30_000.0):
            self._data = traces_t_ch
            self._fs = fs

        def get_sampling_frequency(self):
            return self._fs

        def get_num_channels(self):
            return self._data.shape[1]

        def get_num_frames(self, segment_index=0):
            return self._data.shape[0]

        def get_traces(self, segment_index=0, start_frame=None, end_frame=None, channel_indices=None, return_scaled=True):
            sl = self._data[start_frame:end_frame]
            return sl if channel_indices is None else sl[:, channel_indices]

    traces = rng.normal(0.0, 9.0, size=(3000, 8)) + 150.0
    t_art = np.arange(56) * (1000.0 / 30_000.0)
    traces[1022:1078, :] += (900.0 * np.exp(-t_art / 0.32) - 220.0 * np.exp(-t_art / 1.8))[:, None]
    rec_clean = remove_stim_artifacts_spikeinterface(_MockSIRecording(traces), [1000], ms_after=2.6, ms_blank=0.733)
    out_t_ch = rec_clean.get_traces(start_frame=950, end_frame=1150)
    assert out_t_ch.shape == (200, 8) and np.all(np.isfinite(out_t_ch))
    # Artifact peak (900 uV) erased down to near-baseline noise!
    assert float(np.std(out_t_ch[75:125] - 150.0)) < 25.0

    # 2. Hardware MEA pulse exporters (CL1 25 kHz, FinalSpark 30 kHz, MaxWell 20 kHz, PulsePal)
    pulses, _ = generate_symplectic_trial_schedule([0, 1], [2], [3], 0.7, 0.5, electrode_material="Pt")
    cl1 = export_pulses_cl1(pulses)
    fsp = export_pulses_finalspark(pulses)
    mxw = export_pulses_maxwell(pulses)
    ppl = export_pulses_pulsepal(pulses)
    assert len(cl1) == len(fsp) == len(mxw) == len(ppl) == len(pulses)
    assert cl1[0]["platform"] == "cortical_labs_cl1" and cl1[0]["charge_balanced_nc"] == 0.0
    assert fsp[0]["platform"] == "finalspark_neuroplatform"
    assert mxw[0]["platform"] == "maxwell_hd_mea" and mxw[0]["cathodic_samples"] == 4  # 200 us @ 20 kHz
    assert ppl[0]["platform"] == "pulsepal" and ppl[0]["is_biphasic"] is True

    # 3. End-to-end stateful ClosedLoopEphysFrontEnd.process_chunk() streaming
    n_ch, tw, n_u = 16, 31, 4
    hw = tw // 2
    t_wf = np.arange(tw) - hw
    base_wf = -175.0 * np.exp(-0.5 * (t_wf / 2.2) ** 2) + 60.0 * np.exp(-0.5 * ((t_wf - 5.0) / 3.5) ** 2)
    tmpls = np.zeros((n_u, n_ch, tw))
    for u, c0 in enumerate((3, 6, 10, 13)):
        tmpls[u] = np.exp(-0.5 * ((np.arange(n_ch) - c0) / 1.2) ** 2)[:, None] * base_wf[None, :]
    fe = ClosedLoopEphysFrontEnd(tmpls, n_depth_bands=2, detect_thresh_uv=75.0)
    fe.reset_stream()
    tot_sp = 0
    for k in range(4):
        chunk = rng.normal(0.0, 10.0, size=(n_ch, 3000))
        for u in range(n_u):
            ti = 400 + u * 500
            chunk[:, ti - hw : ti + hw + 1] += tmpls[u]
        res = fe.process_chunk(chunk, stim_pulse_starts=[100] if k == 1 else None)
        tot_sp += len(res["detected_spikes"])
        assert res["budget"].strictly_charge_balanced and res["budget"].cic_safe
    assert tot_sp >= 12


# =============================================================================
# 6. Expert Audit Regression Tests (Dec 2026 P0/P1 Fixes)
# =============================================================================

def test_p0_spikeinterface_chunk_boundary_and_high_rate_overlapping_pulses():
    """Pulses starting before chunk start_frame & overlapping 300 Hz ICMS trains must erase cleanly."""
    rng = np.random.default_rng(20261228)

    class _MockRec:
        def __init__(self, d):
            self._d = d

        def get_sampling_frequency(self):
            return 30_000.0

        def get_num_channels(self):
            return self._d.shape[1]

        def get_num_frames(self, segment_index=0):
            return self._d.shape[0]

        def get_traces(self, segment_index=0, start_frame=None, end_frame=None, channel_indices=None, return_scaled=True):
            sl = self._d[start_frame:end_frame]
            return sl if channel_indices is None else sl[:, channel_indices]

    # 1. Pulse starts at 970 (30 samples BEFORE chunk start 1000) -> tail [1000:1048] must be fully erased!
    tr = rng.normal(0.0, 5.0, size=(2000, 4))
    t_art = np.arange(56) / 30.0
    tr[970 + 22 : 970 + 78, :] += (1500.0 * np.exp(-t_art / 0.35))[:, None]
    view = remove_stim_artifacts_spikeinterface(_MockRec(tr), [970], ms_after=2.6, ms_blank=0.733)
    chunk = view.get_traces(start_frame=1000, end_frame=1100)
    assert float(np.max(np.abs(chunk[:48]))) < 35.0, "SpikeInterface chunk-boundary artifact leaked!"

    # 2. High-rate 300 Hz ICMS train (IPI=100 < window_samples=150) must clamp window & never fit across next rail
    eraser = JointWarburgSparseEraser(fs_hz=30_000.0)
    raw_burst = rng.normal(0.0, 8.0, size=(4, 1000))
    t_a = np.arange(128) / 30.0
    for p0 in (200, 300, 400):
        raw_burst[:, p0 + 22 : p0 + 150] += (1000.0 * np.exp(-t_a / 0.4))[:, None].T
    cln_ov = eraser.erase_continuous_pulses(raw_burst, [400, 200, 300], window_samples=150, sat_blank_samples=22)
    assert float(np.sqrt(np.mean(cln_ov[:, 222:299] ** 2))) < 14.0
    assert float(np.sqrt(np.mean(cln_ov[:, 322:399] ** 2))) < 14.0


def test_p0_streaming_zero_tail_ghosts_cross_band_dedup_and_bandpass_state():
    """Verify zero phantom tail spikes, streaming cross-band dedup, caller immutability & stateful BP/CAR."""
    from scipy.interpolate import CubicSpline

    rng = np.random.default_rng(77)
    n_ch, tw, hw = 16, 31, 15
    t_wf = np.arange(tw) - hw
    wf0 = -200.0 * np.exp(-0.5 * (t_wf / 2.0) ** 2) + 60.0 * np.exp(-0.5 * ((t_wf - 5.0) / 3.0) ** 2)
    wf1 = -180.0 * np.exp(-0.5 * ((t_wf - 1.0) / 2.5) ** 2) + 50.0 * np.exp(-0.5 * ((t_wf - 6.0) / 3.0) ** 2)
    tmpls = np.zeros((2, n_ch, tw))
    tmpls[0] = np.exp(-0.5 * ((np.arange(n_ch) - 6.0) / 1.3) ** 2)[:, None] * wf0[None, :]
    tmpls[1] = np.exp(-0.5 * ((np.arange(n_ch) - 7.0) / 1.3) ** 2)[:, None] * wf1[None, :]

    rec = rng.normal(0.0, 5.0, size=(n_ch, 6000))
    rec[:, 2980 - hw : 2980 + hw + 1] += tmpls[0]  # 20 samples before chunk boundary
    rec_orig = rec.copy()
    for use_nat in ([False, True] if has_native_c11() else [False]):
        s = ZeroBulkFinnySorter(tmpls, detect_thresh_uv=60.0, enable_drift=False)
        s.reset_stream()
        d0 = s.process_chunk(rec[:, :3000], use_native=use_nat)["detected_spikes"]
        d1 = s.process_chunk(rec[:, 3000:], use_native=use_nat)["detected_spikes"]
        assert d0 == [(2980, 0)] and d1 == [], f"Tail ghost detected (native={use_nat}): {d0}, {d1}"
        assert np.array_equal(rec, rec_orig), "process_chunk mutated caller input array!"

    # Streaming cross-band deduplication on 24 drifted boundary spikes
    n_ch4, n_samp4 = 32, 30_000
    ch_z = np.arange(n_ch4, dtype=np.float64) * 20.0
    tmpls4 = np.zeros((2, n_ch4, tw), dtype=np.float64)
    tmpls4[0] = np.exp(-0.5 * ((np.arange(n_ch4) - 14.0) / 1.2) ** 2)[:, None] * wf0[None, :]
    tmpls4[1] = np.exp(-0.5 * ((np.arange(n_ch4) - 18.0) / 1.2) ** 2)[:, None] * wf1[None, :]
    sp0 = CubicSpline(ch_z, tmpls4[0], axis=0, bc_type="natural", extrapolate=False)
    rec_drift = rng.normal(0.0, 10.0, size=(n_ch4, n_samp4))
    for k_i, ti in enumerate(np.linspace(1000, 28_000, 24).astype(int)):
        q = ch_z - (40.0 * k_i / 23.0)
        valid = (q >= 0.0) & (q <= ch_z[-1])
        w = np.zeros((n_ch4, tw))
        w[valid] = sp0(q[valid])
        rec_drift[:, ti - hw : ti + hw + 1] += w
    nr = NonRigidFinnySorter(tmpls4, n_bands=2, detect_thresh_uv=75.0, max_drift_um=80.0)
    nr.reset_stream()
    stream_sp = []
    for c0 in range(0, n_samp4, 3000):
        stream_sp.extend(nr.process_chunk(rec_drift[:, c0 : c0 + 3000])["detected_spikes"])
    assert len(stream_sp) <= 24, f"Streaming cross-band dedup overcounted: {len(stream_sp)} > 24"

    # Stateful StreamingBandpassCAR must match full-recording preprocess_bandpass_car to machine precision
    raw_bp = rng.normal(0.0, 15.0, size=(8, 9000)) + 300.0
    full_bp = preprocess_bandpass_car(raw_bp, fs_hz=30_000.0)
    sbp = StreamingBandpassCAR(n_channels=8, fs_hz=30_000.0)
    chunks_bp = np.hstack([sbp.process_chunk(raw_bp[:, c0 : c0 + 1500]) for c0 in range(0, 9000, 1500)])
    assert float(np.max(np.abs(full_bp - chunks_bp))) < 1e-12


def test_p0_2d_staggered_neuropixels_c11_parity_missing_channel_and_hardware_checks():
    """2D staggered probes (including dropped dead contacts) must run on C11 and match Python; exporters enforce HW specs."""
    rng = np.random.default_rng(88)
    # Neuropixels 1.0 64-ch with 2 dropped dead contacts (non-uniform column spacing!)
    base_np = ProbeGeometry.neuropixels_1(64)
    keep_chs = np.array([c for c in range(64) if c not in (12, 37)], dtype=np.int32)
    probe_drop = ProbeGeometry(
        x_um=base_np.x_um[keep_chs], y_um=base_np.y_um[keep_chs], shank_ids=base_np.shank_ids[keep_chs], name="np1_dropped"
    )
    n_u, n_ch, tw, n_t = 4, probe_drop.n_channels, 31, 28_000
    hw = tw // 2
    t_wf = np.arange(tw) - hw
    wf = -195.0 * np.exp(-0.5 * (t_wf / 2.2) ** 2) + 65.0 * np.exp(-0.5 * ((t_wf - 5.0) / 3.2) ** 2)
    u_pos = np.array([[16.0, 140.0], [48.0, 220.0], [16.0, 420.0], [48.0, 500.0]])
    tmpls = np.zeros((n_u, n_ch, tw))
    for u in range(n_u):
        d = np.hypot(probe_drop.x_um - u_pos[u, 0], probe_drop.y_um - u_pos[u, 1])
        sp = (22.0 / np.sqrt(d ** 2 + 22.0 ** 2)) ** 1.6
        sp[d > 85.0] = 0.0
        tmpls[u] = sp[:, None] * wf[None, :]
    rec = rng.normal(0.0, 10.0, size=(n_ch, n_t))
    for ti in range(400, n_t - 400, 360):
        u = (ti // 360) % n_u
        dz = 35.0 if ti >= 10_000 else 0.0
        d = np.hypot(probe_drop.x_um - u_pos[u, 0], probe_drop.y_um - (u_pos[u, 1] + dz))
        sp = (22.0 / np.sqrt(d ** 2 + 22.0 ** 2)) ** 1.6
        sp[d > 85.0] = 0.0
        rec[:, ti - hw : ti + hw + 1] += sp[:, None] * wf[None, :]

    for lm in ("finny_lut", "asic_on_the_fly"):
        s2d = NonRigidFinnySorter(tmpls, n_bands=2, detect_thresh_uv=70.0, max_drift_um=60.0, lut_mode=lm, probe=probe_drop)
        out_py = s2d.sort_recording(rec, use_native=False)
        assert len(out_py["detected_spikes"]) >= 65
        if has_native_c11() and has_native_c11_2d():
            out_c = s2d.sort_recording(rec, use_native=True)
            assert out_c["backend"] == "c11"
            assert out_c["detected_spikes"] == out_py["detected_spikes"]
            assert float(np.max(np.abs(out_c["drift_trace_um"] - out_py["drift_trace_um"]))) < 1e-3
            assert float(np.mean(out_c["drift_trace_um"][-4000:])) > 25.0

    # Real Dec 2026 CL1 & MaxWell hardware constraint enforcement
    pulses_bad_ch, _ = generate_symplectic_trial_schedule([0, 1], [2], [3], 0.7, 0.5)
    cl1_warn = export_pulses_cl1(pulses_bad_ch, strict_hardware_check=False)
    assert any("restricted CL1" in w for w in cl1_warn[0]["hardware_warnings"])
    with pytest.raises(ValueError, match="CL1 hardware constraint"):
        export_pulses_cl1(pulses_bad_ch, strict_hardware_check=True)
    pulses_cl1_ok, _ = generate_symplectic_trial_schedule(
        [10, 11], [20], [30], 0.7, 0.5, phase_width_us=200.0, interphase_gap_us=40.0
    )
    cl1_strict = export_pulses_cl1(pulses_cl1_ok, strict_hardware_check=True)
    assert len(cl1_strict) == len(pulses_cl1_ok) and cl1_strict[0]["cl_sdk_stim_design_args"][0] == 200
    assert 0 in CL1_RESTRICTED_CHANNELS and CL1_MAX_CHARGE_NC == 3.0

    mx_v = export_pulses_maxwell(pulses_cl1_ok, mode="voltage", strict_hardware_check=True)
    # MaxWell MaxOne/MaxTwo voltage-mode stimulation amplifiers are inverting:
    # cathodic (negative electrode potential) uses DAC > 512, anodic uses DAC < 512.
    assert mx_v[0]["mode"] == "voltage" and 0 <= mx_v[0]["dac_phase2_code"] < 512 < mx_v[0]["dac_phase1_code"] <= 1023
    fs_exp = export_pulses_finalspark(pulses_cl1_ok)
    assert fs_exp[0]["post_upload_wait_s"] == 5.0 and fs_exp[0]["phase_duration_samples"] == 6


# =============================================================================
# 7. Dec 2026 Deep-Audit Regression Tests (Dense 384ch, Overflow, Safety, Scale)
# =============================================================================

def test_dec2026_dense_384ch_neuropixels_sorting_overflow_drain_and_power_norm():
    """Dense 384-ch high-rate probes must sustain >95% recall without mega-window drops, auto-LUT, and drain overflow."""
    rng = np.random.default_rng(42)
    n_ch, n_t, n_u, tw = 384, 15_000, 120, 31
    hw = tw // 2
    t_wf = np.arange(tw) - hw
    base_wf = -180.0 * np.exp(-0.5 * (t_wf / 2.2) ** 2) + 60.0 * np.exp(-0.5 * ((t_wf - 5.0) / 3.2) ** 2)
    probe = ProbeGeometry.neuropixels_1(n_ch)
    tmpls = np.zeros((n_u, n_ch, tw), dtype=np.float64)
    for u in range(n_u):
        c0 = int(round(u * (n_ch - 1) / max(1, n_u - 1)))
        d = np.hypot(probe.x_um - probe.x_um[c0], probe.y_um - probe.y_um[c0])
        sp = (22.0 / np.sqrt(d ** 2 + 22.0 ** 2)) ** 1.8
        sp[d > 75.0] = 0.0
        tmpls[u] = sp[:, None] * base_wf[None, :]
    rec = rng.normal(0.0, 11.0, size=(n_ch, n_t))
    gt_cnt = 0
    for u in range(n_u):
        tc = int(rng.integers(100, 2000))
        while tc < n_t - 100:
            rec[:, tc - hw : tc + hw + 1] += tmpls[u]
            gt_cnt += 1
            tc += int(rng.exponential(30_000.0 / 12.0)) + 90

    # lut_mode="auto" must auto-select asic_on_the_fly for huge 384ch probes and achieve >95% recall across 1 and 4 bands
    for nb in (1, 4):
        nr = NonRigidFinnySorter(tmpls, n_bands=nb, probe=probe, lut_mode="auto", enable_drift=False)
        res = nr.sort_recording(rec)
        recall = len(res["detected_spikes"]) / max(1, gt_cnt)
        assert recall >= 0.95, f"Dense 384ch n_bands={nb} recall dropped to {recall:.3f}"
        assert res["lut_mode"] == "asic_on_the_fly"
        assert "est_power_mw_1024ch_256u_norm_28nm" in res and "extrapolated_units_1024ch" in res

    # Verify NativeSortStream overflow drain never silently drops spikes even when max_spikes=2
    if has_native_c11() and has_native_c11_stream():
        from ephys_ops._native import NativeSortStream
        s_small = ZeroBulkFinnySorter(tmpls[:4, :16, :], lut_mode="finny_lut", enable_drift=False)
        chunk = rng.normal(0.0, 8.0, size=(16, 4000))
        for k in range(18):
            ti = 150 + k * 200
            chunk[:, ti - hw : ti + hw + 1] += tmpls[k % 4, :16, :]
        st = NativeSortStream(s_small._c_sort_params(), asic_mode=False)
        t_out, u_out, _, _, _ = st.process_chunk_finny(
            s_small._lut_W, s_small._lut_dW, s_small._lut_peak_ch, s_small.unit_peak_t, chunk, max_spikes=2
        )
        assert len(t_out) >= 16 and len(t_out) == len(u_out)
        st.close()


def test_dec2026_stage1_auto_sat_common_mode_and_edge_seam():
    """erase_array_pulse(sat_idx=None, spatial_common_mode=True) must actively remove common-mode residuals."""
    rng = np.random.default_rng(123)
    n_ch, n_t = 12, 120
    t_ms = np.arange(n_t) / 30.0
    # Saturated rails (>= 3000 uV) with staggered per-channel recovery + shared post-blank common-mode bump
    arr = rng.normal(0.0, 5.0, size=(n_ch, n_t))
    for ch in range(n_ch):
        s_end = 14 + (ch % 5)
        arr[ch, :s_end] = 3500.0
        dt = np.maximum(0.0, t_ms - t_ms[s_end])
        arr[ch, s_end:] += 900.0 * np.exp(-dt[s_end:] / 0.35)
    # Add a shared non-exponential amplifier recovery transient across all channels after s_cm=22
    arr[:, 22:] += 85.0 * np.exp(-0.5 * ((np.arange(n_t - 22) - 10.0) / 5.0) ** 2)[None, :]
    er = JointWarburgSparseEraser(fs_hz=30_000.0)
    out_no_cm = er.erase_array_pulse(arr, sat_idx=None, spatial_common_mode=False)
    out_cm = er.erase_array_pulse(arr, sat_idx=None, spatial_common_mode=True)
    # Previously sat_idx=None silently skipped spatial_common_mode (diff == 0.0); now it must actively remove common mode
    assert float(np.max(np.abs(out_no_cm - out_cm))) > 10.0
    assert float(np.std(np.mean(out_cm[:, 22:70], axis=0))) < float(np.std(np.mean(out_no_cm[:, 22:70], axis=0)))


def test_dec2026_closed_loop_raw_lfp_cross_chunk_stim_and_exact_binning():
    """ClosedLoopEphysFrontEnd must sort raw DC/LFP streams, erase cross-chunk stim tails, and bin exact bin_ms."""
    rng = np.random.default_rng(7)
    n_ch, n_u, tw = 16, 4, 31
    hw = tw // 2
    t_wf = np.arange(tw) - hw
    base_wf = -175.0 * np.exp(-0.5 * (t_wf / 2.2) ** 2) + 60.0 * np.exp(-0.5 * ((t_wf - 5.0) / 3.5) ** 2)
    tmpls = np.zeros((n_u, n_ch, tw))
    for u, c0 in enumerate((3, 6, 10, 13)):
        tmpls[u] = np.exp(-0.5 * ((np.arange(n_ch) - c0) / 1.2) ** 2)[:, None] * base_wf[None, :]
    n_t = 30_000
    rec = rng.normal(0.0, 10.0, size=(n_ch, n_t))
    gt_n = 0
    for t_s in range(500, n_t - 500, 250):
        u = (t_s // 250) % n_u
        rec[:, t_s - hw : t_s + hw + 1] += tmpls[u]
        gt_n += 1

    fe = ClosedLoopEphysFrontEnd(tmpls, n_depth_bands=2, detect_thresh_uv=75.0, bin_ms=50.0)
    out_dc = fe.run_closed_loop_epoch(rec + 400.0)
    assert len(out_dc["detected_spikes"]) >= int(0.95 * gt_n)
    lfp = 200.0 * np.sin(2.0 * np.pi * 10.0 * np.arange(n_t) / 30_000.0)[None, :]
    out_lfp = fe.run_closed_loop_epoch(rec + lfp)
    assert len(out_lfp["detected_spikes"]) >= int(0.95 * gt_n)

    # Default fallback stimulation electrodes must not include CL1 restricted channels
    used_chs = {p.electrode_id for p in out_dc["scheduled_pulses"]}
    assert used_chs.isdisjoint(CL1_RESTRICTED_CHANNELS)

    # Cross-chunk stimulation artifact tail erasure & exact 50 ms binning across 20 ms chunks
    fe.reset_stream()
    ch0 = rng.normal(0.0, 10.0, size=(n_ch, 600))
    ch1 = rng.normal(0.0, 10.0, size=(n_ch, 600))
    dt_ms = np.arange(100) / 30.0
    art = 1200.0 * np.exp(-dt_ms / 0.5)
    ch0[:, 585:600] += art[:15][None, :]
    ch1[:, 0:85] += art[15:100][None, :]
    r0 = fe.process_chunk(ch0, stim_pulse_starts=[585], window_samples=95, sat_blank_samples=22)
    r1 = fe.process_chunk(ch1)
    assert len(r0["completed_bins"]) == 0 and len(r1["completed_bins"]) == 0
    assert float(np.max(np.abs(r1["cleaned_voltage"][:, 12:85]))) < 65.0
    r2 = fe.process_chunk(rng.normal(0.0, 10.0, size=(n_ch, 600)))
    assert len(r2["completed_bins"]) == 1  # 3 * 20 ms = 60 ms -> 1 completed 50 ms bin!


def test_dec2026_hardware_safety_maxwell_cl1_and_platform_profiles():
    """MaxWell asymmetric DAC balance, multi-DAC collision checks, CL1 interphase check, and ICMS safety profiles."""
    # Asymmetric biphasic pulse: 1.0 uA x 200 us vs 0.5 uA x 400 us -> exact 0 LSB*sample net DAC imbalance
    p_asym = BiphasicPulseSpec(
        time_ms=10.0,
        electrode_id=10,
        amplitude_ua=1.0,
        phase_width_us=200.0,
        anodic_amplitude_ua=0.5,
        anodic_phase_width_us=400.0,
        interphase_gap_us=0.0,
    )
    mx = export_pulses_maxwell([p_asym], mode="voltage", strict_hardware_check=True)
    assert mx[0]["dac_net_charge_imbalance_lsb_samples"] == 0

    # Mock maxlab SDK (package + maxlab.chip + maxlab.system) to verify multi-DAC routing & collision checks
    class _MockSeq:
        def __init__(self):
            self.ops = []
        def append(self, op):
            self.ops.append(op)
    mock_ml = types.ModuleType("maxlab")
    mock_ml.__path__ = []
    mock_ml_chip = types.ModuleType("maxlab.chip")
    mock_ml_chip.DAC = lambda ch, code: ("DAC", ch, code)
    mock_ml_sys = types.ModuleType("maxlab.system")
    mock_ml_sys.DelaySamples = lambda n: ("DELAY", n)
    mock_ml.Sequence = _MockSeq
    mock_ml.chip = mock_ml_chip
    mock_ml.system = mock_ml_sys
    prev_ml = sys.modules.get("maxlab")
    prev_ml_chip = sys.modules.get("maxlab.chip")
    prev_ml_sys = sys.modules.get("maxlab.system")
    sys.modules["maxlab"] = mock_ml
    sys.modules["maxlab.chip"] = mock_ml_chip
    sys.modules["maxlab.system"] = mock_ml_sys
    try:
        p_a = BiphasicPulseSpec(time_ms=5.0, electrode_id=10, amplitude_ua=1.0, phase_width_us=200.0, interphase_gap_us=0.0)
        p_b = BiphasicPulseSpec(time_ms=8.0, electrode_id=11, amplitude_ua=1.0, phase_width_us=200.0, interphase_gap_us=0.0)
        with pytest.raises(ValueError, match="electrode_to_dac"):
            build_maxwell_sequence([p_a, p_b], dac_channel=0)
        seq = build_maxwell_sequence([p_a, p_b], electrode_to_dac={10: 0, 11: 1})
        dac_chs = {op[1] for op in seq.ops if op[0] == "DAC"}
        assert dac_chs == {0, 1}
        p_overlap = BiphasicPulseSpec(time_ms=5.1, electrode_id=10, amplitude_ua=1.0, phase_width_us=200.0, interphase_gap_us=0.0)
        with pytest.raises(ValueError, match="Overlapping pulses"):
            build_maxwell_sequence([p_a, p_overlap], dac_channel=0)
    finally:
        for k_m, prev_m in (("maxlab", prev_ml), ("maxlab.chip", prev_ml_chip), ("maxlab.system", prev_ml_sys)):
            if prev_m is None:
                sys.modules.pop(k_m, None)
            else:
                sys.modules[k_m] = prev_m

    # CL1 build_cl1_stim_designs strict rejection of non-zero interphase gap
    mock_cl = types.ModuleType("cl")
    mock_cl.ChannelSet = lambda ch: ("CH", ch)
    mock_cl.StimDesign = lambda *args: ("SD", args)
    prev_cl = sys.modules.get("cl")
    sys.modules["cl"] = mock_cl
    try:
        p_gap = BiphasicPulseSpec(time_ms=5.0, electrode_id=10, amplitude_ua=1.0, phase_width_us=200.0, interphase_gap_us=40.0)
        with pytest.raises(ValueError, match="interphase_gap_us"):
            build_cl1_stim_designs([p_gap], strict_hardware_check=True)
    finally:
        if prev_cl is None:
            sys.modules.pop("cl", None)
        else:
            sys.modules["cl"] = prev_cl

    # PLATFORM_SAFETY_PROFILES: ICMS research allows 25 uA on macro-electrode while default remains strictly <= 1.5 uA
    assert "icms_research" in PLATFORM_SAFETY_PROFILES
    with pytest.raises(ValueError):
        generate_symplectic_trial_schedule([10], [20], [30], 0.8, 0.5, max_amp_ua=20.0)
    icms_p, icms_s = generate_symplectic_trial_schedule(
        [10], [20], [30], 0.8, 0.5,
        max_amp_ua=20.0,
        electrode_area_cm2=1e-4,
        electrode_material="PtIr",
        platform_profile="icms_research",
    )
    assert len(icms_p) > 0 and icms_s["shannon_safe"] and icms_s["cic_safe"] and abs(icms_s["net_dc_charge_nc"]) <= 1e-9


def test_dec2026_stage3_scale_equivariance_trial_window_and_cold_start_polarity():
    """Stage 3a must be scale-equivariant across V/z-score/uV; Stage 3b respects trial_window; Stage 2 detects positive spikes."""
    rng = np.random.default_rng(19)
    T, m = 450, 6
    Y_z = np.zeros((T, m))
    t_ax = np.arange(T, dtype=np.float64)
    U = np.column_stack([np.sin(2.0 * np.pi * t_ax / 24.0)])
    B_in = rng.normal(0.0, 0.35, size=(m, 1))
    A = np.eye(m) * 0.85 + 0.03 * rng.normal(size=(m, m))
    A = A / max(1.0, float(np.max(np.abs(np.linalg.eigvals(A)))) * 1.08)
    for t in range(1, T):
        Y_z[t] = A @ Y_z[t - 1] + 0.15 * np.tanh(0.5 * Y_z[t - 1]) + (B_in @ U[t - 1]) + rng.normal(0.0, 0.08, size=m)

    r2s = []
    for scale in (1e-4, 1.0, 200.0):
        Y_s = Y_z * scale
        mdl = NonlinearVolterraMoriZwanzig().fit([Y_s[:320]], [U[:320]])
        pred_full = mdl.rollout_multi_step(Y_s[305], U[305:380], warmup_Y=Y_s[305:320])
        pred = pred_full[15:]
        tgt = Y_s[320:380]
        r2 = 1.0 - float(np.sum((tgt - pred) ** 2)) / max(1e-24, float(np.sum((tgt - tgt.mean(axis=0)) ** 2)))
        r2s.append(r2)
    assert min(r2s) > 0.85, f"Expected high driven rollout R^2, got {r2s}"
    assert abs(r2s[0] - r2s[2]) < 1e-10, f"Exact raw-scale equivariance (1e-4 V vs 200 uV) violated: {r2s}"
    assert max(r2s) - min(r2s) < 5e-3, f"Raw vs z-score scale consistency violated: {r2s}"

    # Configurable trial_window in GromovWassersteinOrganoidTransfer
    gw_tw = GromovWassersteinOrganoidTransfer(trial_window=(4, 18))
    assert gw_tw.trial_window == (4, 18)

    # Positive-going spike cold-start template extraction on 2D probe
    n_ch, n_t, tw = 16, 15_000, 31
    hw = tw // 2
    t_wf = np.arange(tw) - hw
    pos_wf = +190.0 * np.exp(-0.5 * (t_wf / 2.2) ** 2) - 55.0 * np.exp(-0.5 * ((t_wf - 5.0) / 3.2) ** 2)
    probe2d = ProbeGeometry.neuropixels_1(n_ch)
    rec_pos = rng.normal(0.0, 10.0, size=(n_ch, n_t))
    d0 = np.hypot(probe2d.x_um - probe2d.x_um[6], probe2d.y_um - probe2d.y_um[6])
    sp0 = np.exp(-0.5 * (d0 / 28.0) ** 2)
    for ti in range(400, n_t - 400, 350):
        rec_pos[:, ti - hw : ti + hw + 1] += sp0[:, None] * pos_wf[None, :]
    t_pos, _ = extract_templates_cold_start(
        rec_pos, max_units=4, min_spikes_per_unit=8, detect_polarity="positive", probe=probe2d
    )
    assert t_pos.shape[0] >= 1 and float(np.max(t_pos[0])) > 100.0
    t_both, _ = extract_templates_cold_start(
        rec_pos, max_units=4, min_spikes_per_unit=8, detect_polarity="both", probe=probe2d
    )
    assert t_both.shape[0] >= 1


def test_dec2026_maxwell_inverting_dac_pad_area_and_pulse_rate():
    """MaxWell inverting DAC polarity, 3-DAC channel check, physical pad area, and pulse-rate/charge-rate safety."""
    assert MAXWELL_DAC_CHANNELS == (0, 1, 2)
    assert PLATFORM_SAFETY_PROFILES["maxwell"]["default_electrode_area_cm2"] == pytest.approx(5.625e-7, rel=1e-6)

    # Profile default physical pad area for MaxWell (7.5x7.5 um = 5.625e-7 cm^2) enforces realistic CIC!
    # 1.0 uA x 200 us = 0.2 nC = 2e-4 uC -> D = 355.6 uC/cm^2 (> Pt 100, < TiN 500)
    with pytest.raises(ValueError, match="CIC"):
        generate_symplectic_trial_schedule(
            [10], [20], [30], 0.8, 0.5,
            max_amp_ua=1.0, phase_width_us=200.0, electrode_material="Pt", platform_profile="maxwell",
        )
    pulses_mx, sum_mx = generate_symplectic_trial_schedule(
        [10], [20], [30], 0.8, 0.5,
        max_amp_ua=1.0, phase_width_us=200.0, electrode_material="TiN", platform_profile="maxwell",
        max_pulse_rate_hz=200.0,
    )
    assert len(pulses_mx) > 0 and sum_mx["electrode_area_cm2"] == pytest.approx(5.625e-7, rel=1e-6)
    assert sum_mx["mean_charge_rate_nc_per_sec"] > 0.0 and sum_mx["max_electrode_pulse_rate_hz"] <= 200.0

    # Strict max_pulse_rate_hz rejection
    with pytest.raises(ValueError, match="pulse rate"):
        generate_symplectic_trial_schedule(
            [10], [20], [30], 0.8, 0.5,
            max_amp_ua=0.5, phase_width_us=100.0, electrode_material="TiN", platform_profile="maxwell",
            max_pulse_rate_hz=1.0,
        )

    # Inverting MaxWell voltage-mode DAC polarity + DAC channel range validation (0..2)
    mx = export_pulses_maxwell(pulses_mx[:1], mode="voltage", strict_hardware_check=True)
    assert mx[0]["dac_phase1_code"] > 512 and mx[0]["dac_phase2_code"] < 512
    assert mx[0]["dac_net_charge_imbalance_lsb_samples"] == 0

    class _MockSeq:
        def __init__(self):
            self.ops = []
        def append(self, op):
            self.ops.append(op)
    mock_ml = types.ModuleType("maxlab")
    mock_ml.__path__ = []
    mock_ml_chip = types.ModuleType("maxlab.chip")
    mock_ml_chip.DAC = lambda ch, code: ("DAC", ch, code)
    mock_ml_sys = types.ModuleType("maxlab.system")
    mock_ml_sys.DelaySamples = lambda n: ("DELAY", n)
    mock_ml.Sequence = _MockSeq
    mock_ml.chip = mock_ml_chip
    mock_ml.system = mock_ml_sys
    prev = {k: sys.modules.get(k) for k in ("maxlab", "maxlab.chip", "maxlab.system")}
    sys.modules["maxlab"], sys.modules["maxlab.chip"], sys.modules["maxlab.system"] = mock_ml, mock_ml_chip, mock_ml_sys
    try:
        with pytest.raises(ValueError, match="MaxWell DAC"):
            build_maxwell_sequence(pulses_mx[:1], dac_channel=3)
    finally:
        for k, v in prev.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_dec2026_spikeinterface_dtype_cm_and_template_bridge():
    """SpikeInterface adapter handles int16 rounding/clipping, full-probe CM invariance, and template extraction."""
    from ephys_ops.integrations import _cast_back_dtype

    # Integer rounding without wraparound
    arr_f = np.array([-40000.0, -1.6, 1.4, 40000.0], dtype=np.float64)
    cast_i16 = _cast_back_dtype(arr_f, np.dtype(np.int16))
    assert cast_i16.dtype == np.int16
    assert cast_i16.tolist() == [-32768, -2, 1, 32767]

    # Full-probe spatial common-mode invariance when requesting a single-channel slice
    rng = np.random.default_rng(77)
    n_t, n_ch = 2000, 12
    data_tc = rng.normal(0.0, 6.0, size=(n_t, n_ch))
    t_ax = np.arange(80, dtype=np.float64)
    cm_art = 600.0 * np.exp(-t_ax / 14.0)
    for c in range(n_ch):
        data_tc[500:580, c] += (1.0 + 0.05 * c) * cm_art

    class _DummyRec:
        def get_sampling_frequency(self):
            return 30_000.0
        def get_num_channels(self):
            return n_ch
        def get_num_samples(self, segment_index=0):
            return n_t
        def get_dtype(self):
            return np.dtype(np.float64)
        def get_traces(self, start_frame=0, end_frame=None, channel_indices=None, segment_index=0, return_scaled=False):
            ef = n_t if end_frame is None else end_frame
            seg = data_tc[start_frame:ef]
            return seg if channel_indices is None else seg[:, channel_indices]

    view = remove_stim_artifacts_spikeinterface(
        _DummyRec(), [500], ms_after=80.0 / 30.0, ms_blank=12.0 / 30.0, spatial_common_mode=True
    )
    full_out = view.get_traces(start_frame=450, end_frame=620)
    sub_out = view.get_traces(start_frame=450, end_frame=620, channel_indices=[3, 7])
    assert float(np.max(np.abs(sub_out - full_out[:, [3, 7]]))) < 1e-10

    # templates_from_spikeinterface bridge + causal filter template matching
    tw = 31
    t_wf = np.arange(tw) - (tw // 2)
    wf = -180.0 * np.exp(-0.5 * (t_wf / 2.2) ** 2) + 55.0 * np.exp(-0.5 * ((t_wf - 5.0) / 3.2) ** 2)
    raw_tmpls_utc = np.zeros((3, tw, 8), dtype=np.float64)  # SpikeInterface (U, T, C)
    for u in range(3):
        raw_tmpls_utc[u, :, 2 * u + 1] = wf

    class _MockExt:
        def get_data(self):
            return raw_tmpls_utc

    class _MockAnalyzer:
        sampling_frequency = 30_000.0
        def get_extension(self, name):
            assert name == "templates"
            return _MockExt()
        def get_probe(self):
            return ProbeGeometry.linear(8, pitch_um=20.0)

    tmpls_out, geom_out, meta_out = templates_from_spikeinterface(_MockAnalyzer(), causal_filter_fs_hz=30_000.0)
    assert tmpls_out.shape == (3, 8, tw) and geom_out.n_channels == 8 and meta_out["causal_filter_matched"] is True
    # Check cosine > 0.99 against a real causally filtered spike in a long signal (peak-centered)
    sig = np.zeros((8, 6000), dtype=np.float64)
    sig[1, 3000 - tw // 2 : 3000 + tw // 2 + 1] = wf
    sig_filt = preprocess_bandpass_car(sig, fs_hz=30_000.0)
    ref_pk = 2995 + int(np.argmax(np.abs(sig_filt[1, 2995:3015])))
    ref_snip = sig_filt[:, ref_pk - tw // 2 : ref_pk + tw // 2 + 1]
    cos = float(np.sum(tmpls_out[0] * ref_snip) / (np.linalg.norm(tmpls_out[0]) * np.linalg.norm(ref_snip)))
    assert cos > 0.99


def test_dec2026_pipeline_multichunk_stim_tail_and_template_filter_match():
    """ClosedLoopEphysFrontEnd carries pending stim erasure across >2 small chunks and matches raw templates."""
    rng = np.random.default_rng(123)
    n_ch, n_t, tw = 8, 9_000, 31
    hw = tw // 2
    t_wf = np.arange(tw) - hw
    wf = -210.0 * np.exp(-0.5 * (t_wf / 2.2) ** 2) + 65.0 * np.exp(-0.5 * ((t_wf - 5.0) / 3.2) ** 2)
    tmpls = np.zeros((2, n_ch, tw), dtype=np.float64)
    for u, c0 in enumerate((2, 5)):
        sp = np.exp(-0.5 * ((np.arange(n_ch) - c0) / 1.1) ** 2)
        tmpls[u] = sp[:, None] * wf[None, :]

    raw = rng.normal(0.0, 8.0, size=(n_ch, n_t))
    gt = []
    for ti in range(1200, n_t - 600, 600):
        u = (ti // 600) % 2
        raw[:, ti - hw : ti + hw + 1] += tmpls[u]
        gt.append((ti, u))

    # Add a 95-sample stim pulse starting at sample 3010; stream in 30-sample (1 ms) chunks (>3 chunks span!)
    p0, w_art = 3010, 95
    t_art = np.arange(w_art, dtype=np.float64)
    raw[:, p0 : p0 + w_art] += 1800.0 * np.exp(-t_art / 18.0)[None, :]

    fe = ClosedLoopEphysFrontEnd(
        tmpls,
        n_depth_bands=1,
        detect_thresh_uv=65.0,
        apply_bandpass_car=True,
        filter_templates_to_match=True,
    )
    fe.reset_stream()
    det_all = []
    max_post_art = 0.0
    for c0 in range(0, n_t, 30):
        chunk = raw[:, c0 : c0 + 30]
        p_local = [p0 - c0] if (c0 <= p0 < c0 + 30) else []
        out = fe.process_chunk(chunk, stim_pulse_starts=p_local, window_samples=w_art, sat_blank_samples=12)
        det_all.extend(out["detected_spikes"])
        # Check cleaned voltage 2 chunks AFTER pulse start (samples 3070..3100, still inside 95-sample tail!)
        if c0 == 3060:
            max_post_art = float(np.max(np.abs(out["cleaned_voltage"])))

    assert max_post_art < 180.0, f"Multi-chunk (>2 chunks) stim tail was not erased! max={max_post_art:.1f} uV"
    tp = sum(1 for tg, ug in gt if any(u == ug and abs(td - tg) <= 15 for td, u in det_all))
    recall = tp / max(1, len(gt))
    assert recall >= 0.85, f"filter_templates_to_match=True recall too low: {recall:.3f} (tp={tp}/{len(gt)})"


def test_dec2026_stage2_per_ch_mad_unmatched_mua_and_multishank_np2():
    """Stage 2 resists noisy broken channels, unmodeled MUA blocking, and tracks opposite multi-shank drift (C11==Py)."""
    rng = np.random.default_rng(314)
    n_ch, n_t, tw = 16, 15_000, 31
    hw = tw // 2
    t_wf = np.arange(tw) - hw
    wf = -190.0 * np.exp(-0.5 * (t_wf / 2.2) ** 2) + 55.0 * np.exp(-0.5 * ((t_wf - 5.0) / 3.2) ** 2)

    tmpls = np.zeros((1, n_ch, tw), dtype=np.float64)
    sp = np.exp(-0.5 * ((np.arange(n_ch) - 11) / 1.0) ** 2)
    tmpls[0] = sp[:, None] * wf[None, :]

    rec = rng.normal(0.0, 8.0, size=(n_ch, n_t))
    # Broken noisy contact on ch=0 (55 uV RMS -> would saturate global threshold or flood detections!)
    rec[0] = rng.normal(0.0, 55.0, size=n_t)
    gt = []
    for ti in range(500, n_t - 500, 500):
        rec[:, ti - hw : ti + hw + 1] += tmpls[0]
        # Inject a BIGGER unmodeled MUA spike on ch=3 just 4 samples earlier (same burst window!)
        rec[3, ti - 4 - hw : ti - 4 + hw + 1] += 2.2 * wf
        gt.append((ti, 0))

    def _pr(gt_list, det_list, tol=12):
        tp_n = sum(1 for tg, ug in gt_list if any(u == ug and abs(td - tg) <= tol for td, u in det_list))
        rec_v = tp_n / max(1, len(gt_list))
        prec_v = tp_n / max(1, len(det_list))
        return rec_v, prec_v

    s_batch = ZeroBulkFinnySorter(tmpls, detect_thresh_uv=55.0, enable_drift=False, enable_peeling=True)
    out_py = s_batch.sort_recording(rec, use_native=False)
    rec_py, prec_py = _pr(gt, out_py["detected_spikes"])
    assert rec_py >= 0.90 and prec_py >= 0.90, f"Per-ch MAD / MUA-skip failed: rec={rec_py:.3f}, prec={prec_py:.3f}"

    if has_native_c11():
        out_c = s_batch.sort_recording(rec, use_native=True)
        assert out_c["detected_spikes"] == out_py["detected_spikes"]

    # Streaming parity under broken contact + MUA
    s_st_py = ZeroBulkFinnySorter(tmpls, detect_thresh_uv=55.0, enable_drift=False, enable_peeling=True)
    s_st_c = ZeroBulkFinnySorter(tmpls, detect_thresh_uv=55.0, enable_drift=False, enable_peeling=True)
    s_st_py.reset_stream()
    s_st_c.reset_stream()
    det_st_py, det_st_c = [], []
    for c0 in range(0, n_t, 3000):
        det_st_py.extend(s_st_py.process_chunk(rec[:, c0 : c0 + 3000], use_native=False)["detected_spikes"])
        det_st_c.extend(s_st_c.process_chunk(rec[:, c0 : c0 + 3000], use_native=True)["detected_spikes"])
    rec_st, _ = _pr(gt, det_st_py)
    assert rec_st >= 0.90
    if has_native_c11_stream():
        assert det_st_c == det_st_py

    # 2-shank Neuropixels 2.0: opposite drift (+30 um shank 0 vs -30 um shank 1)
    y_one = np.arange(16, dtype=np.float64) * 20.0
    probe_2sh = ProbeGeometry(
        x_um=np.concatenate([np.zeros(16), np.full(16, 250.0)]),
        y_um=np.concatenate([y_one, y_one]),
        shank_ids=np.concatenate([np.zeros(16, dtype=np.int32), np.ones(16, dtype=np.int32)]),
        name="np2_2shank",
    )
    masks_2sh = probe_2sh.depth_band_masks(n_bands=1, pad_um=40.0, per_shank=True)
    assert len(masks_2sh) == 2
    assert len(masks_2sh[0][0]) == 16 and len(masks_2sh[1][0]) == 16

    tmpls_2sh = np.zeros((2, 32, tw), dtype=np.float64)
    for sh, y0 in enumerate((140.0, 140.0)):
        sel = probe_2sh.shank_ids == sh
        d = np.abs(probe_2sh.y_um - y0)
        sp_sh = np.where(sel & (d <= 65.0), (20.0 / np.sqrt(d ** 2 + 20.0 ** 2)) ** 1.6, 0.0)
        tmpls_2sh[sh] = sp_sh[:, None] * wf[None, :]
    rec_2sh = rng.normal(0.0, 9.0, size=(32, 24_000))
    for ti in range(400, 23_600, 350):
        dz0 = 30.0 if ti >= 9_000 else 0.0
        dz1 = -30.0 if ti >= 9_000 else 0.0
        for sh, dz in ((0, dz0), (1, dz1)):
            sel = probe_2sh.shank_ids == sh
            d = np.abs(probe_2sh.y_um - (140.0 + dz))
            sp_sh = np.where(sel & (d <= 65.0), (20.0 / np.sqrt(d ** 2 + 20.0 ** 2)) ** 1.6, 0.0)
            rec_2sh[:, ti - hw : ti + hw + 1] += sp_sh[:, None] * wf[None, :]

    nr_2sh = NonRigidFinnySorter(tmpls_2sh, n_bands=1, detect_thresh_uv=65.0, max_drift_um=60.0, probe=probe_2sh)
    assert len(nr_2sh._band_specs) == 2
    res_py = nr_2sh.sort_recording(rec_2sh, use_native=False)
    assert float(np.mean(res_py["band_drifts_um"][0, -4000:])) > 18.0
    assert float(np.mean(res_py["band_drifts_um"][1, -4000:])) < -18.0
    if has_native_c11() and has_native_c11_2d():
        res_c = nr_2sh.sort_recording(rec_2sh, use_native=True)
        assert res_c["detected_spikes"] == res_py["detected_spikes"]


def test_dec2026_stage3a_u_scale_equivariance():
    """Stage 3a must be exactly equivariant to stimulation input U(t) unit scaling (uA vs Amps)."""
    rng = np.random.default_rng(7)
    T, m = 420, 6
    t_ax = np.arange(T, dtype=np.float64)
    U_ua = np.column_stack([50.0 * np.sin(2.0 * np.pi * t_ax / 20.0), 25.0 * np.cos(2.0 * np.pi * t_ax / 31.0)])
    B_in = rng.normal(0.0, 0.012, size=(m, 2))
    A = np.eye(m) * 0.82 + 0.03 * rng.normal(size=(m, m))
    A = A / max(1.0, float(np.max(np.abs(np.linalg.eigvals(A)))) * 1.1)
    Y = np.zeros((T, m), dtype=np.float64)
    for t in range(1, T):
        Y[t] = A @ Y[t - 1] + 0.12 * np.tanh(0.4 * Y[t - 1]) + B_in @ U_ua[t - 1] + rng.normal(0.0, 0.06, size=m)

    m_ua = NonlinearVolterraMoriZwanzig().fit([Y[:300]], [U_ua[:300]])
    m_amp = NonlinearVolterraMoriZwanzig().fit([Y[:300]], [U_ua[:300] * 1e-6])

    p1_ua = m_ua.predict_one_step(Y[300:360], U_ua[300:360])
    p1_amp = m_amp.predict_one_step(Y[300:360], U_ua[300:360] * 1e-6)
    pr_ua = m_ua.rollout_multi_step(Y[285], U_ua[285:360], warmup_Y=Y[285:300])
    pr_amp = m_amp.rollout_multi_step(Y[285], U_ua[285:360] * 1e-6, warmup_Y=Y[285:300])

    assert float(np.max(np.abs(p1_ua - p1_amp))) < 1e-10
    assert float(np.max(np.abs(pr_ua - pr_amp))) < 1e-10
    r2 = 1.0 - float(np.sum((Y[300:360] - pr_amp[15:]) ** 2)) / float(np.sum((Y[300:360] - Y[300:360].mean(0)) ** 2))
    assert r2 > 0.80


def test_dec2026_audit_fixes_maxwell_ptblack_si0103_dc_affine_and_empty_chunks():
    """Regression suite for Dec 28, 2026 deep-audit fixes across all 4 stages."""
    rng = np.random.default_rng(20261228)

    # 1. Stage 4: MaxWell default profile uses electroplated Pt_black (1000 uC/cm^2) and succeeds out of the box
    assert ELECTRODE_MATERIAL_CIC_UC_CM2["Pt_black"] == 1000.0
    assert PLATFORM_SAFETY_PROFILES["maxwell"]["default_material"] == "Pt_black"
    pulses_mx_def, sm_mx_def = generate_symplectic_trial_schedule(
        [10], [20], [30], 0.8, 0.5, platform_profile="maxwell"
    )
    assert len(pulses_mx_def) > 0 and sm_mx_def["cic_safe"] == 1.0 and sm_mx_def["shannon_safe"] == 1.0
    assert sm_mx_def["electrode_area_cm2"] == pytest.approx(5.625e-7, rel=1e-6)

    # 2. Stage 1 / SpikeInterface v0.103+: slice(None) with spatial_common_mode=True + return_in_uV scaling
    n_t, n_ch = 2000, 8
    raw_i16 = rng.normal(0.0, 20.0, size=(n_t, n_ch)).astype(np.int16)
    raw_i16[1022:1078, :] += (3000.0 * np.exp(-np.arange(56)[:, None] / 12.0)).astype(np.int16)

    class _MockSI0103Rec:
        """Mimics SpikeInterface >=0.103 where `return_scaled` was renamed to `return_in_uV`."""
        def get_sampling_frequency(self):
            return 30_000.0
        def get_num_channels(self):
            return n_ch
        def get_num_frames(self, segment_index=0):
            return n_t
        def get_traces(self, segment_index=0, start_frame=0, end_frame=None, channel_indices=None, return_in_uV=False):
            ef = n_t if end_frame is None else end_frame
            seg = raw_i16[start_frame:ef]
            if channel_indices is not None:
                seg = seg[:, channel_indices]
            return seg.astype(np.float64) * 0.195 if return_in_uV else seg

    view_103 = remove_stim_artifacts_spikeinterface(_MockSI0103Rec(), [1000], spatial_common_mode=True)
    # Must accept slice(None) with spatial_common_mode=True (no TypeError on len(slice)) AND scale via return_in_uV!
    tr_slice = view_103.get_traces(start_frame=980, end_frame=1100, channel_indices=slice(None), return_in_uV=True)
    tr_sub = view_103.get_traces(start_frame=980, end_frame=1100, channel_indices=[1, 4], return_in_uV=True)
    assert tr_slice.shape == (120, n_ch) and tr_sub.shape == (120, 2)
    assert float(np.max(np.abs(tr_slice[:, [1, 4]] - tr_sub))) < 1e-10
    assert float(np.std(tr_slice[45:95])) < 20.0

    # 3. Stage 3a: Large DC offset + low-variance dynamics must NOT suffer ridge collapse (affine invariance)
    T_dc, m_dc = 400, 4
    t_dc = np.arange(T_dc, dtype=np.float64)
    Y_zero = np.column_stack([np.sin(2.0 * np.pi * t_dc / 20.0 + i) for i in range(m_dc)]) + rng.normal(0.0, 0.1, (T_dc, m_dc))
    Y_dc = Y_zero + 1000.0
    U_dc = np.zeros((T_dc, 1), dtype=np.float64)
    m_dc_fit = NonlinearVolterraMoriZwanzig().fit([Y_dc[:300]], [U_dc[:300]])
    pred_dc = m_dc_fit.rollout_multi_step(Y_dc[280], U_dc[280:330], warmup_Y=Y_dc[280:300])[20:]
    pred_dc_q15 = m_dc_fit.rollout_multi_step(Y_dc[280], U_dc[280:330], warmup_Y=Y_dc[280:300], quantize_q15=True)[20:]
    tgt_dc = Y_dc[300:330]
    r2_dc = 1.0 - float(np.sum((tgt_dc - pred_dc) ** 2)) / float(np.sum((tgt_dc - tgt_dc.mean(0)) ** 2))
    r2_dc_q15 = 1.0 - float(np.sum((tgt_dc - pred_dc_q15) ** 2)) / float(np.sum((tgt_dc - tgt_dc.mean(0)) ** 2))
    assert r2_dc > 0.85, f"Stage 3a high-DC-offset rollout collapsed: R^2={r2_dc:.4f}"
    assert r2_dc_q15 > 0.85, f"Stage 3a high-DC-offset Q1.15 collapsed: R^2={r2_dc_q15:.4f}"

    # 4. Stage 2 & Pipeline: Zero-length streaming poll chunks + n_bands > n_channels + quad density power bound
    tmpls_sm = np.zeros((2, 8, 31), dtype=np.float64)
    tmpls_sm[0, 2, 15] = -180.0
    tmpls_sm[1, 5, 15] = -180.0
    for use_nat in ([False, True] if has_native_c11() else [False]):
        s_zb = ZeroBulkFinnySorter(tmpls_sm)
        s_zb.reset_stream()
        out0 = s_zb.process_chunk(np.zeros((8, 0), dtype=np.float64), use_native=use_nat)
        assert out0["detected_spikes"] == [] and out0["drift_trace_um"].shape == (0,)
        assert "est_power_mw_1024ch_256u_quad_bound_28nm" in out0

        nr_hi = NonRigidFinnySorter(tmpls_sm, n_bands=16)  # > n_channels=8 clamped cleanly!
        assert nr_hi.n_bands == 8
        nr_hi.reset_stream()
        out_nr0 = nr_hi.process_chunk(np.zeros((8, 0), dtype=np.float64), use_native=use_nat)
        assert out_nr0["detected_spikes"] == [] and out_nr0["drift_field_um"].shape == (8, 0)
        assert "est_power_mw_1024ch_256u_quad_bound_28nm" in out_nr0

    fe_empty = ClosedLoopEphysFrontEnd(tmpls_sm, n_depth_bands=2)
    fe_empty.reset_stream()
    out_fe0 = fe_empty.process_chunk(np.zeros((8, 0), dtype=np.float64))
    assert out_fe0["detected_spikes"] == [] and out_fe0["cleaned_voltage"].shape == (8, 0)


def test_dec2026_pro_standards_stage1_perch_cm_and_fs_scaling():
    """Stage 1 auto-desat C11 OpenMP parity, dead/railed CM resilience, fs-scaled masking, and f64 normal eq note."""
    rng = np.random.default_rng(20261229)

    # 1. Sampling-rate-scaled default mask_half_samples & normal_eq_f64_bytes breakdown
    assert JointWarburgSparseEraser(fs_hz=10_000.0).mask_half_samples == 2
    assert JointWarburgSparseEraser(fs_hz=20_000.0).mask_half_samples == 3
    assert JointWarburgSparseEraser(fs_hz=30_000.0).mask_half_samples == 5
    assert JointWarburgSparseEraser(fs_hz=60_000.0).mask_half_samples == 10
    bd = JointWarburgSparseEraser(fs_hz=30_000.0).memory_breakdown_bytes()
    assert bd["normal_eq_f64_bytes"] == 9 * 9 * 8

    # 2. Staggered auto-desat + 1 railed + 1 dead NaN channel: C11 == Python & healthy CM unaffected
    n_ch, n_t = 12, 120
    t_ms = np.arange(n_t, dtype=np.float64) / 30.0
    traces = rng.normal(0.0, 5.0, size=(n_ch, n_t))
    for c in range(10):
        sat = 14 + (c % 5)
        traces[c, :sat] = 4500.0
        traces[c, sat:] += 850.0 * np.exp(-(t_ms[sat:] - t_ms[sat]) / 0.35)
        # Common-mode Warburg-smooth residual across all healthy contacts (shifted onset)
        traces[c, 22:] += 140.0 * ((t_ms[22:] - t_ms[22] + 0.15) ** (-0.55))
    traces[10, :] = 5000.0  # permanently railed electrode
    traces[11, :] = np.nan  # permanently dead electrode

    er = JointWarburgSparseEraser(fs_hz=30_000.0)
    out_py = er.erase_array_pulse(traces, sat_idx=None, spatial_common_mode=True, use_native=False)
    out_py_healthy = er.erase_array_pulse(traces[:10], sat_idx=None, spatial_common_mode=True, use_native=False)
    out_py_nocm = er.erase_array_pulse(traces, sat_idx=None, spatial_common_mode=False, use_native=False)

    assert np.all(np.isfinite(out_py))
    assert np.all(out_py[10] == 0.0) and np.all(out_py[11] == 0.0)
    assert float(np.max(np.abs(out_py[:10] - out_py_healthy))) < 1e-10
    assert float(np.max(np.abs(out_py[:10] - out_py_nocm[:10]))) > 5.0

    if has_native_c11():
        out_c = er.erase_array_pulse(traces, sat_idx=None, spatial_common_mode=True, use_native=True)
        out_c_healthy = er.erase_array_pulse(traces[:10], sat_idx=None, spatial_common_mode=True, use_native=True)
        assert np.all(np.isfinite(out_c))
        assert float(np.max(np.abs(out_c[:10] - out_c_healthy))) < 1e-4
        assert float(np.max(np.abs(out_c - out_py))) < 5e-2


def test_dec2026_pro_standards_stage2_tiny_chunk_np2_4shank_and_vernier_stability():
    """Stage 2 tiny-chunk (<1 ms) streaming stability, NP2 4-shank factory, and bounded Vernier on unmodeled MUA."""
    rng = np.random.default_rng(20261230)

    # 1. Neuropixels 2.0 4-shank factory geometry
    np2 = ProbeGeometry.neuropixels_2_4shank(n_channels=384, shank_pitch_um=250.0)
    assert np2.n_channels == 384 and np2.n_shanks == 4 and np2.effective_y_pitch_um == pytest.approx(15.0)
    masks = np2.depth_band_masks(n_bands=1, pad_um=60.0, per_shank=True)
    assert len(masks) == 4 and all(len(m[0]) == 96 for m in masks)
    assert len(np.unique(np.concatenate([m[0] for m in masks]))) == 384

    # 2. Tiny-chunk (10 & 30 sample = 0.33 & 1.0 ms) DMA streaming MAD resilience in C11 & Python
    n_ch, n_t, tw = 16, 15_000, 31
    hw = tw // 2
    t_wf = np.arange(tw) - hw
    wf = -140.0 * np.exp(-0.5 * (t_wf / 2.2) ** 2) + 45.0 * np.exp(-0.5 * ((t_wf - 5.0) / 3.2) ** 2)
    tmpls = np.zeros((2, n_ch, tw), dtype=np.float64)
    for u, c0 in enumerate((4, 11)):
        tmpls[u] = np.exp(-0.5 * ((np.arange(n_ch) - c0) / 1.1) ** 2)[:, None] * wf[None, :]
    rec = rng.normal(0.0, 12.0, size=(n_ch, n_t))
    gt = []
    for k, ti in enumerate(range(500, n_t - 500, 500)):
        u = k % 2
        rec[:, ti - hw : ti + hw + 1] += tmpls[u]
        gt.append((ti, u))

    for lut_mode in ("finny_lut", "asic_on_the_fly"):
        for chunk_len in (10, 30):
            s_py = ZeroBulkFinnySorter(tmpls, detect_thresh_uv=55.0, enable_drift=True, lut_mode=lut_mode)
            s_py.reset_stream()
            det_py = []
            for c0 in range(0, n_t, chunk_len):
                det_py.extend(s_py.process_chunk(rec[:, c0 : c0 + chunk_len], use_native=False)["detected_spikes"])
            tp_py = sum(1 for tg, ug in gt if any(u == ug and abs(td - tg) <= 12 for td, u in det_py))
            assert tp_py >= int(0.90 * len(gt)) and len(det_py) <= len(gt) + 2

            if has_native_c11_stream():
                s_c = ZeroBulkFinnySorter(tmpls, detect_thresh_uv=55.0, enable_drift=True, lut_mode=lut_mode)
                s_c.reset_stream()
                det_c = []
                for c0 in range(0, n_t, chunk_len):
                    det_c.extend(s_c.process_chunk(rec[:, c0 : c0 + chunk_len], use_native=True)["detected_spikes"])
                tp_c = sum(1 for tg, ug in gt if any(u == ug and abs(td - tg) <= 12 for td, u in det_c))
                assert tp_c >= int(0.90 * len(gt)) and abs(tp_c - tp_py) <= 2

    # 3. Unmodeled biological MUA must NOT trigger runaway infinite Vernier sweeps
    rec_mua = rng.normal(0.0, 10.0, size=(n_ch, 30_000))
    for ti in range(300, 29_500, 150):  # ~200 unmodeled MUA bursts in 1.0 s!
        ch_m = int(rng.integers(0, n_ch))
        rec_mua[ch_m, ti - hw : ti + hw + 1] += 1.6 * wf
    for use_nat in ([False, True] if has_native_c11() else [False]):
        s_mua = ZeroBulkFinnySorter(tmpls, detect_thresh_uv=55.0, enable_drift=True, lut_mode="asic_on_the_fly")
        res_mua = s_mua.sort_recording(rec_mua, use_native=use_nat)
        # Event-based Vernier streak backoff (2->1->2->8) bounds both refreshes and total MAC power
        assert int(res_mua["finny_refreshes"]) <= 25
        assert float(res_mua["est_total_implant_power_mw_1024ch"]) < 15.0


def test_dec2026_pro_standards_stage3_volt_dc_u_laguerre_and_fgw_default():
    """Stage 3a Volt/small-DC affine invariance, causal u_alphas Laguerre memory, and Stage 3b FGW default."""
    import inspect
    from ephys_ops.organoid import GromovWassersteinOrganoidTransfer

    rng = np.random.default_rng(20261231)

    # 1. Stage 3a: Volt-scale (10 mV DC + 100 uV AC) and tonic-Hz (4 +/- 0.2 Hz) affine invariance
    T, m = 420, 4
    t_ax = np.arange(T, dtype=np.float64)
    Y_base = np.column_stack([np.sin(2.0 * np.pi * t_ax / 20.0 + i) for i in range(m)]) + rng.normal(0.0, 0.08, (T, m))
    U0 = np.zeros((T, 1), dtype=np.float64)
    for Y_scaled in ((Y_base + 100.0) * 1e-4, 4.0 + 0.2 * Y_base):
        mz = NonlinearVolterraMoriZwanzig().fit([Y_scaled[:300]], [U0[:300]])
        pred = mz.rollout_multi_step(Y_scaled[280], U0[280:330], warmup_Y=Y_scaled[280:300])[20:]
        tgt = Y_scaled[300:330]
        r2 = 1.0 - float(np.sum((tgt - pred) ** 2)) / float(np.sum((tgt - tgt.mean(0)) ** 2))
        assert r2 > 0.90, f"Stage 3a Volt/tonic-Hz rollout collapsed: R^2={r2:.4f}"

    # 2. Stage 3a: Causal Laguerre memory on stimulation input U(t) (u_alphas)
    T_u, m_u, d_u = 500, 3, 2
    U_pulses = (rng.random((T_u, d_u)) < 0.12).astype(np.float64) * rng.uniform(0.5, 1.5, size=(T_u, d_u))
    # True system has a slow post-stimulus synaptic response (tau ~ 5 bins) driven purely by past U
    H_u = np.zeros((T_u, d_u), dtype=np.float64)
    for t in range(1, T_u):
        H_u[t] = 0.80 * H_u[t - 1] + U_pulses[t - 1]
    W_true = rng.normal(0.0, 0.9, size=(m_u, d_u))
    Y_u = H_u @ W_true.T + rng.normal(0.0, 0.04, size=(T_u, m_u))

    mz_u = NonlinearVolterraMoriZwanzig(
        alphas=(0.45,),
        u_alphas=(0.55, 0.82),
        ridge_grid=(0.1, 1.0, 10.0, 100.0),
    ).fit([Y_u[:360]], [U_pulses[:360]])
    pred_u = mz_u.rollout_multi_step(Y_u[340], U_pulses[340:440], warmup_Y=Y_u[340:360])[20:]
    tgt_u = Y_u[360:440]
    r2_u = 1.0 - float(np.sum((tgt_u - pred_u) ** 2)) / float(np.sum((tgt_u - tgt_u.mean(0)) ** 2))
    assert r2_u > 0.95, f"Stage 3a u_alphas Laguerre impulse recovery too low: R^2={r2_u:.4f}"

    # Verify exact one-step vs rollout parity with u_alphas active
    p1_u = mz_u.predict_one_step(Y_u[340:440], U_pulses[340:440])
    assert float(np.max(np.abs(p1_u[19] - pred_u[0]))) < 1e-12

    # Exact prefix causality of u_alphas: perturbing future U at t >= 390 cannot change rollout at t < 390
    U_pert = U_pulses[340:440].copy()
    U_pert[50:, :] += 25.0  # t_global >= 390 (index 50 in [340:440])
    pred_u_pert = mz_u.rollout_multi_step(Y_u[340], U_pert, warmup_Y=Y_u[340:360])
    pred_u_full = mz_u.rollout_multi_step(Y_u[340], U_pulses[340:440], warmup_Y=Y_u[340:360])
    assert float(np.max(np.abs(pred_u_full[:51] - pred_u_pert[:51]))) == 0.0

    # Exact U-scale equivariance (uA vs Amps) with u_alphas active
    mz_u_ua = NonlinearVolterraMoriZwanzig(
        alphas=(0.45,),
        u_alphas=(0.55, 0.82),
        ridge_grid=(0.1, 1.0, 10.0, 100.0),
    ).fit([Y_u[:360]], [U_pulses[:360] * 50.0])
    mz_u_amp = NonlinearVolterraMoriZwanzig(
        alphas=(0.45,),
        u_alphas=(0.55, 0.82),
        ridge_grid=(0.1, 1.0, 10.0, 100.0),
    ).fit([Y_u[:360]], [U_pulses[:360] * 50e-6])
    pred_u_ua = mz_u_ua.rollout_multi_step(Y_u[340], U_pulses[340:440] * 50.0, warmup_Y=Y_u[340:360])[20:]
    pred_u_amp = mz_u_amp.rollout_multi_step(Y_u[340], U_pulses[340:440] * 50e-6, warmup_Y=Y_u[340:360])[20:]
    assert float(np.max(np.abs(pred_u_ua - pred_u_amp))) < 1e-10

    # 3. Stage 3b: GromovWassersteinOrganoidTransfer.fit_transport defaults to anchor_method="fgw"
    sig = inspect.signature(GromovWassersteinOrganoidTransfer.fit_transport)
    assert sig.parameters["anchor_method"].default == "fgw"


def test_dec2026_pro_standards_stage4_profiles_stdp_maxwell_current_and_pipeline_norm():
    """Stage 4 profile gap inheritance, configurable STDP delays, MaxWell current mode, and pipeline norm consistency."""
    import sys
    import types
    from ephys_ops.integrations import (
        build_maxwell_sequence,
        export_pulses_cl1,
        export_pulses_finalspark,
        export_pulses_maxwell,
    )

    # 1. CL1 and FinalSpark profiles inherit valid interphase_gap_us and export strictly out of the box
    p_cl1, _ = generate_symplectic_trial_schedule([1, 2], [9, 10], [17, 18], 0.8, 0.6, platform_profile="cortical_labs_cl1")
    assert all(p.interphase_gap_us == 0.0 for p in p_cl1)
    assert len(export_pulses_cl1(p_cl1, strict_hardware_check=True)) == len(p_cl1)

    p_fs, _ = generate_symplectic_trial_schedule([1, 2], [9, 10], [17, 18], 0.8, 0.6, platform_profile="finalspark")
    assert all(abs(p.interphase_gap_us - (1000.0 / 30.0)) < 1e-4 for p in p_fs)
    assert len(export_pulses_finalspark(p_fs, strict_hardware_check=True)) == len(p_fs)

    # 2. Configurable STDP timing delays
    p_stdp, _ = generate_symplectic_trial_schedule(
        [1], [2], [3], 0.9, 0.8,
        ltp_delay_ms=12.0, ltd_lead_ms=10.0, pulse_interval_ms=30.0, electrode_stagger_ms=1.0,
    )
    sens_nudge = [p.time_ms for p in p_stdp if p.phase_role == "sensory" and p.time_ms >= 75.0]
    ltp_post = [p.time_ms for p in p_stdp if p.phase_role == "ccw_target_ltp"]
    ltd_post = [p.time_ms for p in p_stdp if p.phase_role == "cw_wrong_ltd" and p.electrode_id == 3]
    ltd_pre = [p.time_ms for p in p_stdp if p.phase_role == "cw_wrong_ltd" and p.electrode_id == 1]
    assert ltp_post[0] - sens_nudge[0] == pytest.approx(12.0)
    assert ltd_pre[0] - ltd_post[0] == pytest.approx(10.0)
    assert sens_nudge[1] - sens_nudge[0] == pytest.approx(30.0)

    # 3. MaxWell current mode (0.02 uA/LSB) vs voltage mode ohmic approximation flag + build_maxwell_sequence
    p_mx, _ = generate_symplectic_trial_schedule([10], [20], [30], 0.8, 0.5, platform_profile="maxwell")
    mx_cur = export_pulses_maxwell(p_mx, mode="current", dac_lsb_ua=0.02)
    mx_volt = export_pulses_maxwell(p_mx, mode="voltage")
    assert all(r["mode"] == "current" and not r.get("ohmic_voltage_approximation", False) for r in mx_cur)
    assert all(r["dac_net_charge_imbalance_lsb_samples"] == 0 and r["dac_phase1_code"] > 512 for r in mx_cur)
    assert all(r["mode"] == "voltage" and r["ohmic_voltage_approximation"] is True for r in mx_volt)

    class _MockSeq:
        def __init__(self):
            self.ops = []
        def append(self, op):
            self.ops.append(op)

    mock_ml = types.ModuleType("maxlab")
    mock_ml.__path__ = []
    mock_ml_chip = types.ModuleType("maxlab.chip")
    mock_ml_chip.DAC = lambda ch, code: ("DAC", ch, code)
    mock_ml_sys = types.ModuleType("maxlab.system")
    mock_ml_sys.DelaySamples = lambda n: ("DELAY", n)
    mock_ml.Sequence = _MockSeq
    mock_ml.chip = mock_ml_chip
    mock_ml.system = mock_ml_sys
    prev = {k: sys.modules.get(k) for k in ("maxlab", "maxlab.chip", "maxlab.system")}
    sys.modules["maxlab"], sys.modules["maxlab.chip"], sys.modules["maxlab.system"] = mock_ml, mock_ml_chip, mock_ml_sys
    try:
        seq_cur = build_maxwell_sequence(p_mx[:1], dac_channel=0, mode="current")
        assert len(seq_cur.ops) >= 4
    finally:
        for k, v in prev.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    # 4. ClosedLoopEphysFrontEnd: fit_interior_forecaster normalization consistency + 8-ch in-range default stim IDs
    rng = np.random.default_rng(91)
    tmpls = np.zeros((2, 8, 31), dtype=np.float64)
    tmpls[0, 2, 15] = -180.0
    tmpls[1, 5, 15] = -180.0
    fe = ClosedLoopEphysFrontEnd(tmpls, n_depth_bands=1, detect_thresh_uv=60.0)
    raw_rates = [rng.uniform(8.0, 12.0, size=(30, 2)) for _ in range(3)]
    fe.fit_interior_forecaster(raw_rates, normalize=True)
    assert fe._rate_mu is not None and fe._rate_sd is not None
    # Simulate an epoch with 30 x 50 ms bins (>= 24 bins so forecaster executes) on 8-ch probe (no manual stim IDs!)
    rec = rng.normal(0.0, 5.0, size=(8, 45_000))
    for ti in range(400, 44_600, 600):
        rec[:, ti - 15 : ti + 16] += tmpls[(ti // 600) % 2]
    ep = fe.run_closed_loop_epoch(rec, stim_pulse_starts=[])
    assert ep["forecast_z"] is not None
    mean_binned = float(np.mean(ep["binned_rates"]))
    pred_unscaled = float(np.mean(ep["forecast_z"] * fe._rate_sd + fe._rate_mu))
    assert abs(pred_unscaled - mean_binned) < 25.0  # Not 12x double-scaled!
    stim_ids = {p.electrode_id for p in ep["scheduled_pulses"]}
    assert stim_ids.issubset(set(range(8))) and stim_ids.isdisjoint({0, 4, 7})

    # normalize=False must also stay strictly raw-scale without double-scaling
    fe_raw = ClosedLoopEphysFrontEnd(tmpls, n_depth_bands=1, detect_thresh_uv=60.0)
    fe_raw.fit_interior_forecaster(raw_rates, normalize=False)
    assert fe_raw._rate_mu is None and fe_raw._rate_sd is None
    ep_raw = fe_raw.run_closed_loop_epoch(rec, stim_pulse_starts=[])
    assert ep_raw["forecast_z"] is not None
    assert abs(float(np.mean(ep_raw["forecast_z"])) - float(np.mean(ep_raw["binned_rates"]))) < 25.0


def test_dec2026_expert_audit_hardening_all_stages():
    """Verify Dec 28, 2026 expert-audit fixes & operator-first upgrades across Stages 1-4 & integrations."""
    import inspect
    import sys
    import types
    from ephys_ops.integrations import (
        ArtifactErasedRecordingView,
        build_finalspark_stim_params,
        build_maxwell_sequence,
        export_pulses_maxwell,
    )

    rng = np.random.default_rng(20261228)

    # 1. Stage 1 fixed-sat_idx CM invariance under dead channels + NaN zeroing (Python & C11 exact parity!)
    er = JointWarburgSparseEraser(fs_hz=30_000.0)
    t_ms = np.arange(100, dtype=np.float64) / 30.0
    common_res = 28.0 * np.sin(2.0 * np.pi * t_ms / 1.5)
    healthy = (
        900.0 * np.exp(-np.maximum(0.0, t_ms - t_ms[20]) / 0.35)[None, :]
        + common_res[None, :]
        + rng.normal(0.0, 4.0, size=(10, 100))
    )
    arr_bad = np.vstack([healthy, np.full((6, 100), np.nan)])
    arr_bad[0, 50] = np.nan
    for use_nat in (False, True):
        out_bad = er.erase_array_pulse(arr_bad, sat_idx=20, spatial_common_mode=True, use_native=use_nat)
        out_hlth = er.erase_array_pulse(healthy, sat_idx=20, spatial_common_mode=True, use_native=use_nat)
        assert float(out_bad[0, 50]) == 0.0
        assert np.all(out_bad[10:] == 0.0)
        assert float(np.max(np.abs(out_bad[1:10] - out_hlth[1:10]))) < 1.5

    # 2. Stage 1 continuous pulse stitching resilience to NaN in pre/post baseline windows
    cont = rng.normal(0.0, 4.0, size=(4, 400)) + 150.0
    cont[:, 100:178] += 800.0 * np.exp(-np.arange(78) / 12.0)[None, :]
    cont[0, 95] = np.nan
    cont[1, 185] = np.nan
    cln_cont = er.erase_continuous_pulses(cont, [100], window_samples=78, sat_blank_samples=20, preserve_baseline=True)
    assert np.all(np.isfinite(cln_cont[:, 100:178]))
    assert abs(float(np.median(cln_cont[0, 125:175])) - 150.0) < 15.0
    assert abs(float(np.median(cln_cont[1, 125:175])) - 150.0) < 15.0

    # 3. Stage 1 zero-param flat-top auto-desaturation (rail_uv=None) on MaxWell +/-1650 uV & biphasic pulses
    tr_mx = np.zeros(100, dtype=np.float64)
    tr_mx[5:20] = 1650.0
    tr_mx[20:] = 900.0 * np.exp(-np.arange(80) / 12.0) + rng.normal(0.0, 4.0, 80)
    cln_mx, _ = er.erase_single_trace(tr_mx, sat_idx=None, rail_uv=None)
    assert float(np.sqrt(np.mean(cln_mx[22:] ** 2))) < 8.0

    tr_bp = np.zeros(100, dtype=np.float64)
    tr_bp[0:6] = 3000.0
    tr_bp[6:9] = 0.0
    tr_bp[9:19] = -3000.0
    tr_bp[19:] = -750.0 * np.exp(-np.arange(81) / 14.0) + rng.normal(0.0, 4.0, 81)
    cln_bp, _ = er.erase_single_trace(tr_bp, sat_idx=None, rail_uv=3000.0)
    assert float(np.sqrt(np.mean(cln_bp[21:] ** 2))) < 8.0

    # 4. Stage 1 optional linear damped-ringing basis suppresses underdamped 650 Hz hardware filter ringing
    t_r = np.arange(120, dtype=np.float64) / 30.0
    ring = 600.0 * np.exp(-np.maximum(0.0, t_r - t_r[22]) / 0.8) * np.cos(2.0 * np.pi * 650.0 * np.maximum(0.0, t_r - t_r[22]) / 1000.0)
    er_ring = JointWarburgSparseEraser(fs_hz=30_000.0, ringing_freqs_hz=(650.0,), ringing_tau_ms=0.8)
    tr_ring = ring + rng.normal(0.0, 4.0, 120)
    cln_r_pos, _ = er_ring.erase_single_trace(tr_ring, sat_idx=22)
    cln_r_neg, _ = er_ring.erase_single_trace(-tr_ring, sat_idx=22)
    assert float(np.sqrt(np.mean(cln_r_pos[22:] ** 2))) < 10.0
    assert float(np.max(np.abs(cln_r_pos + cln_r_neg))) < 1e-8  # Exact sign-flip equivariance

    # 5. Stage 1 ArtifactErasedRecordingView(return_in_uV=False) scales to uV before erasing and casts back
    class _ScaledInt16Rec:
        def __init__(self, data_i16: np.ndarray, gain: float):
            self._data = data_i16
            self._gain = gain

        def get_sampling_frequency(self) -> float:
            return 30_000.0

        def get_num_channels(self) -> int:
            return int(self._data.shape[1])

        def get_num_frames(self, segment_index: int = 0) -> int:
            return int(self._data.shape[0])

        def get_dtype(self):
            return self._data.dtype

        def has_scaleable_traces(self) -> bool:
            return True

        def get_channel_gains(self) -> np.ndarray:
            return np.full(self._data.shape[1], self._gain, dtype=np.float64)

        def get_channel_offsets(self) -> np.ndarray:
            return np.zeros(self._data.shape[1], dtype=np.float64)

        def get_traces(self, segment_index=0, start_frame=0, end_frame=None, channel_indices=None, return_in_uV=False):
            sl = self._data[start_frame:end_frame]
            if channel_indices is not None:
                sl = sl[:, channel_indices]
            return sl.astype(np.float64) * self._gain if return_in_uV else sl

    raw_uv_t_c = rng.normal(0.0, 4.0, size=(300, 4))
    raw_uv_t_c[100:178, :] += 1000.0 * np.exp(-np.arange(78) / 10.0)[:, None]
    gain = 2.0  # 2 uV / LSB
    rec_i16 = _ScaledInt16Rec(np.round(raw_uv_t_c / gain).astype(np.int16), gain=gain)
    view = ArtifactErasedRecordingView(rec_i16, [[100]], ms_after=2.6, ms_blank=0.7)
    out_raw = view.get_traces(0, 0, 300, return_in_uV=False)
    out_uv = view.get_traces(0, 0, 300, return_in_uV=True)
    assert out_raw.dtype == np.int16
    assert float(np.sqrt(np.mean((out_raw[125:175].astype(np.float64) * gain) ** 2))) < 15.0
    assert float(np.max(np.abs(out_raw[125:175].astype(np.float64) * gain - out_uv[125:175]))) <= gain

    # 6. Stage 2: StreamingBandpassCAR() without n_channels + low-amplitude unit recovery (adaptive _en_floor)
    bp_lazy = StreamingBandpassCAR(fs_hz=30_000.0, apply_car=True)
    y_bp = bp_lazy.process_chunk(rng.normal(0.0, 5.0, size=(8, 300)))
    assert y_bp.shape == (8, 300) and bp_lazy.n_channels == 8

    tw, hw = 31, 15
    t_wf = np.arange(tw) - hw
    wf_small = -18.0 * np.exp(-0.5 * (t_wf / 2.2) ** 2) + 6.0 * np.exp(-0.5 * ((t_wf - 5.0) / 3.0) ** 2)
    tmpls_low = np.zeros((1, 8, tw), dtype=np.float64)
    tmpls_low[0, 3] = wf_small
    rec_low = rng.normal(0.0, 2.0, size=(8, 3000))
    gt_low = [300, 900, 1500, 2100, 2600]
    for ti in gt_low:
        rec_low[:, ti - hw : ti + hw + 1] += tmpls_low[0]
    s_low = ZeroBulkFinnySorter(tmpls_low, detect_thresh_uv=10.0, enable_drift=False)
    r_low_c = s_low.sort_recording(rec_low, use_native=True)
    r_low_py = s_low.sort_recording(rec_low, use_native=False)
    assert len(r_low_c["detected_spikes"]) == len(gt_low)
    assert r_low_c["detected_spikes"] == r_low_py["detected_spikes"]
    assert "macs_per_sec_actual" in r_low_c

    # 7. Stage 2: Parallel multi-band NonRigidFinnySorter C11 == Python exact parity
    np1_64 = ProbeGeometry.neuropixels_1(64)
    tmpls_64 = np.zeros((4, 64, tw), dtype=np.float64)
    for u, c0 in enumerate((10, 22, 40, 54)):
        d = np.hypot(np1_64.x_um - np1_64.x_um[c0], np1_64.y_um - np1_64.y_um[c0])
        sp = (22.0 / np.sqrt(d ** 2 + 22.0 ** 2)) ** 1.8
        sp[d > 70.0] = 0.0
        tmpls_64[u] = sp[:, None] * (-170.0 * np.exp(-0.5 * (t_wf / 2.2) ** 2))[None, :]
    rec_64 = rng.normal(0.0, 8.0, size=(64, 3000))
    for k, ti in enumerate(range(300, 2700, 250)):
        rec_64[:, ti - hw : ti + hw + 1] += tmpls_64[k % 4]
    nr_par = NonRigidFinnySorter(tmpls_64, n_bands=2, probe=np1_64, lut_mode="asic_on_the_fly", enable_drift=True)
    try:
        out_c = nr_par.sort_recording(rec_64, use_native=True)
        out_py = nr_par.sort_recording(rec_64, use_native=False)
        assert out_c["detected_spikes"] == out_py["detected_spikes"]
    finally:
        nr_par.close()

    # 8. Stage 3a: Q1.15 embedded export includes complete scaling & clip metadata
    Y3 = rng.normal(0.0, 1.0, size=(200, 4))
    U3 = np.zeros((200, 1), dtype=np.float64)
    mz3 = NonlinearVolterraMoriZwanzig().fit([Y3], [U3])
    q15 = mz3.quantize_weights_q15()
    for req_key in ("y_offset", "y_scale", "u_scale", "clip_lo_work", "clip_hi_work", "alphas", "u_alphas", "nonlin_scale", "pole_mode"):
        assert req_key in q15, f"Missing Q1.15 metadata key {req_key}"

    # 9. Stage 4 & Integrations: BiphasicPulseSpec time_ms validation, MaxWell 1000 mV ceiling, build_finalspark_stim_params
    with pytest.raises(ValueError, match="time_ms"):
        BiphasicPulseSpec(time_ms=float("nan"), electrode_id=1, amplitude_ua=1.0, phase_width_us=200.0)
    with pytest.raises(ValueError, match="time_ms"):
        BiphasicPulseSpec(time_ms=-5.0, electrode_id=1, amplitude_ua=1.0, phase_width_us=200.0)

    p_hi = [BiphasicPulseSpec(time_ms=10.0, electrode_id=1, amplitude_ua=1.5, phase_width_us=200.0, interphase_gap_us=0.0, phase_role="sensory")]
    warn_rec = export_pulses_maxwell(p_hi, mode="voltage", electrode_impedance_kohm=800.0, max_voltage_mv=1000.0, strict_hardware_check=False)
    assert any("1000 mV" in w for w in warn_rec[0]["hardware_warnings"])
    with pytest.raises(ValueError, match="1000 mV"):
        export_pulses_maxwell(p_hi, mode="voltage", electrode_impedance_kohm=800.0, max_voltage_mv=1000.0, strict_hardware_check=True)
    assert len(export_pulses_maxwell(p_hi, mode="voltage", electrode_impedance_kohm=500.0, max_voltage_mv=1000.0, strict_hardware_check=True)) == 1
    assert inspect.signature(build_maxwell_sequence).parameters["mode"].default == "current"

    # Mock neuroplatformv2 for build_finalspark_stim_params
    class _MockStimParam:
        def __init__(self, **kw):
            self.kw = kw

    mock_np2 = types.ModuleType("neuroplatformv2")
    mock_np2.StimParam = _MockStimParam
    prev_np2 = sys.modules.get("neuroplatformv2")
    sys.modules["neuroplatformv2"] = mock_np2
    try:
        p_fs, _ = generate_symplectic_trial_schedule([1], [9], [17], 0.8, 0.5, platform_profile="finalspark")
        sp_objs = build_finalspark_stim_params(p_fs[:2], strict_hardware_check=True)
        assert len(sp_objs) == 2 and all(isinstance(t_ms, float) and isinstance(o, _MockStimParam) for t_ms, o in sp_objs)
    finally:
        if prev_np2 is None:
            sys.modules.pop("neuroplatformv2", None)
        else:
            sys.modules["neuroplatformv2"] = prev_np2

    # 10. Pipeline: ClosedLoopEphysFrontEnd.process_chunk preserves heterogeneous per-pulse sat_blank_samples & rail_uv
    fe_het = ClosedLoopEphysFrontEnd(tmpls_low, n_depth_bands=1, detect_thresh_uv=10.0, apply_bandpass_car=False)
    fe_het.reset_stream()
    ch1 = rng.normal(0.0, 2.0, size=(8, 60))
    ch2 = rng.normal(0.0, 2.0, size=(8, 60))
    ch1[:, 40:] += 900.0 * np.exp(-np.arange(20) / 10.0)[None, :]
    ch2[:, :58] += 900.0 * np.exp(-np.arange(20, 78) / 10.0)[None, :]
    _ = fe_het.process_chunk(ch1, stim_pulse_starts=[40], window_samples=78, sat_blank_samples=15, rail_uv=None)
    assert len(fe_het._stream_pending_pulses) == 1 and fe_het._stream_pending_pulses[0][2] == 15
    o2 = fe_het.process_chunk(ch2, stim_pulse_starts=[], window_samples=78, sat_blank_samples=22, rail_uv=3000.0)
    assert np.all(np.isfinite(o2["cleaned_voltage"]))


def test_dec2026_comprehensive_audit_regressions() -> None:
    """Lock down all Tier 1 & Tier 2 fixes discovered during the Dec 2026 full-codebase audit."""
    import sys
    import types
    from ephys_ops import (
        BiphasicPulseSpec,
        ClosedLoopEphysFrontEnd,
        JointWarburgSparseEraser,
        NonlinearVolterraMoriZwanzig,
        NonRigidFinnySorter,
        ProbeGeometry,
        ZeroBulkFinnySorter,
        build_finalspark_stim_params,
        entropic_gromov_wasserstein,
        export_pulses_finalspark,
        export_pulses_pulsepal,
        match_templates_to_causal_filter,
        templates_from_spikeinterface,
    )
    from ephys_ops.artifact import _detect_desaturation_idx

    rng = np.random.default_rng(20261230)

    # 1. Stage 1: erase_array_pulse(sat_idx=None, rail_uv=3000) handles delayed & biphasic saturation rails
    er = JointWarburgSparseEraser(fs_hz=30_000.0)
    t_arr = np.arange(90, dtype=np.float64)
    biphasic = rng.normal(0.0, 4.0, size=(6, 90))
    biphasic[:, 4:10] = -3200.0
    biphasic[:, 10:12] = 0.0  # interphase zero crossing
    biphasic[:, 12:18] = 3200.0
    biphasic[:, 18:] += 1200.0 * np.exp(-(t_arr[18:] - 18.0) / 14.0)[None, :]
    out_bip_c = er.erase_array_pulse(biphasic, sat_idx=None, rail_uv=3000.0, spatial_common_mode=False, use_native=True)
    out_bip_py = er.erase_array_pulse(biphasic, sat_idx=None, rail_uv=3000.0, spatial_common_mode=False, use_native=False)
    assert float(np.sqrt(np.mean(out_bip_c[:, 22:] ** 2))) < 15.0
    assert float(np.max(np.abs(out_bip_c[:, :18]))) == 0.0
    assert float(np.max(np.abs(out_bip_c - out_bip_py))) < 1e-3

    # 2. Stage 1: zero-param flat-top rail_uv=None must NOT false-trigger on quantized 280 uV spikes
    q_lsb = 2.34375  # Neuropixels 1.0 int16 LSB
    quiet_tr = rng.normal(0.0, 6.0, size=100)
    quiet_tr += 45.0 * np.exp(-np.arange(100) / 18.0)
    tw_s = np.arange(31) - 15
    quiet_tr[35:66] += -280.0 * np.exp(-0.5 * (tw_s / 2.0) ** 2)
    quiet_tr[49:51] = quiet_tr[50]  # 2-sample repeated quantized trough
    quiet_q = np.round(quiet_tr / q_lsb) * q_lsb
    assert _detect_desaturation_idx(quiet_q, rail_uv=None, margin=2) == 0

    # 3. Stage 1: perch common-mode excludes partially-NaN channels + ringing_freqs_hz memory_bytes
    tr_nan_cm = np.zeros((8, 78), dtype=np.float64)
    for ch in range(4):
        tr_nan_cm[ch, :20] = 3500.0
        tr_nan_cm[ch, 20:] = 800.0 * np.exp(-np.arange(58) / 14.0) + 25.0 * np.sin(0.18 * np.arange(58))
    tr_nan_cm[4:, :20] = 3500.0
    tr_nan_cm[4:, 20:25] = 0.0
    tr_nan_cm[4:, 25:] = np.nan
    cm_8_c = er.erase_array_pulse(tr_nan_cm, sat_idx=None, rail_uv=3000.0, spatial_common_mode=True, use_native=True)
    cm_4_c = er.erase_array_pulse(tr_nan_cm[:4], sat_idx=None, rail_uv=3000.0, spatial_common_mode=True, use_native=True)
    cm_8_py = er.erase_array_pulse(tr_nan_cm, sat_idx=None, rail_uv=3000.0, spatial_common_mode=True, use_native=False)
    assert float(np.max(np.abs(cm_8_c[:4] - cm_4_c))) < 1e-4
    assert float(np.max(np.abs(cm_8_c[:4] - cm_8_py[:4]))) < 1e-3

    er_ring = JointWarburgSparseEraser(fs_hz=30_000.0, ringing_freqs_hz=(1200.0,))
    assert er_ring.memory_bytes() > er.memory_bytes()
    assert er_ring.memory_breakdown_bytes()["n_basis_modes"] == er.n_modes + 2

    # 4. Stage 2: ZeroBulkFinnySorter.close() + context manager + adaptive default detect_thresh_uv
    tw, hw = 31, 15
    t_wf = np.arange(tw) - hw
    wf50 = -50.0 * np.exp(-0.5 * (t_wf / 2.2) ** 2) + 16.0 * np.exp(-0.5 * ((t_wf - 5.0) / 3.0) ** 2)
    tmpls_50 = np.zeros((1, 8, tw), dtype=np.float64)
    tmpls_50[0, 3] = wf50
    rec_50 = rng.normal(0.0, 5.0, size=(8, 4000))
    gt_50 = [400, 1000, 1600, 2200, 2800, 3400]
    for ti in gt_50:
        rec_50[:, ti - hw : ti + hw + 1] += tmpls_50[0]
    with ZeroBulkFinnySorter(tmpls_50, enable_drift=False) as zb:
        assert zb.detect_thresh_uv < 30.0
        r50 = zb.sort_recording(rec_50)
        assert len(r50["detected_spikes"]) == len(gt_50)
        assert "total_streaming_sram_kb_1024ch" in r50
        assert r50["total_streaming_sram_kb_1024ch"] > r50["sram_kb_1024ch"]

    # 5. Stage 2: ProbeGeometry staggered NP1 effective_y_pitch_um == 20.0 + from_probeinterface device_channel_indices
    np1 = ProbeGeometry.neuropixels_1(32)
    assert np1.effective_y_pitch_um == pytest.approx(20.0)
    assert np1.column_y_pitch_um == pytest.approx(40.0)

    class _MockDF:
        def __init__(self, cols):
            self._cols = cols
            self.columns = list(cols.keys())

        def __getitem__(self, k):
            return np.asarray(self._cols[k])

    class _MockProbeGroup:
        def to_dataframe(self):
            return _MockDF({
                "x": [0.0, 0.0, 0.0, 250.0, 250.0],
                "y": [0.0, 20.0, 40.0, 0.0, 20.0],
                "probe_index": [0, 0, 0, 1, 1],
                "shank_ids": ["0", "0", "0", "0", "0"],
                "device_channel_indices": [-1, 2, 0, 3, 1],  # unwired contact 0 + permuted ADC indices!
            })

    pg = ProbeGeometry.from_probeinterface(_MockProbeGroup())
    assert pg.n_channels == 4
    assert pg.n_shanks == 2
    assert np.allclose(pg.y_um, [40.0, 20.0, 20.0, 0.0])
    assert pg.shank_ids.tolist() == [0, 1, 0, 1]

    # Multi-probe templates_from_spikeinterface falls back to get_channel_locations() cleanly
    class _MultiProbeAnalyzer:
        unit_ids = [0]

        def get_extension(self, name):
            class _Ext:
                def get_data(self):
                    return np.zeros((1, 31, 4), dtype=np.float64)
            return _Ext() if name == "templates" else None

        def get_probe(self):
            raise ValueError("More than one probe attached")

        def get_channel_locations(self):
            return np.array([[0.0, 0.0], [0.0, 20.0], [250.0, 0.0], [250.0, 20.0]])

        def get_property(self, key):
            return np.array([0, 0, 1, 1]) if key == "group" else None

    _, mp_geom, _ = templates_from_spikeinterface(_MultiProbeAnalyzer())
    assert mp_geom is not None and mp_geom.n_channels == 4 and mp_geom.n_shanks == 2

    # 6. Stage 2: source_filtered=True all-pass preserves template energy without double-filtering
    tmpls_ap = match_templates_to_causal_filter(tmpls_50, fs_hz=30_000.0, source_filtered=True)
    e_raw = float(np.sum(tmpls_50 ** 2))
    e_ap = float(np.sum(tmpls_ap ** 2))
    assert 0.85 * e_raw <= e_ap <= 1.05 * e_raw

    # 7. Stage 2: <1 ms tiny-chunk DMA streaming does NOT inflate MACs on unmatched MUA
    rec_mua = np.zeros((8, 1200), dtype=np.float64)
    for ti in range(150, 1050, 120):
        rec_mua[3, ti - hw : ti + hw + 1] += 200.0 * np.exp(-0.5 * (t_wf / 2.0) ** 2)
    with ZeroBulkFinnySorter(tmpls_50, detect_thresh_uv=25.0, enable_drift=False) as s_big, \
         ZeroBulkFinnySorter(tmpls_50, detect_thresh_uv=25.0, enable_drift=False) as s_tiny:
        s_big.reset_stream()
        s_tiny.reset_stream()
        r_big = s_big.process_chunk(rec_mua, use_native=True)
        macs_tiny = 0
        for off in range(0, 1200, 10):
            r_t = s_tiny.process_chunk(rec_mua[:, off : off + 10], use_native=True)
            macs_tiny += s_tiny.total_macs
        assert s_big.total_macs > 0
        assert macs_tiny <= int(1.15 * s_big.total_macs)
        # Also verify Python == C11 on tiny chunks!
        s_tiny.reset_stream()
        s_py = ZeroBulkFinnySorter(tmpls_50, detect_thresh_uv=25.0, enable_drift=False)
        s_py.reset_stream()
        sp_c, sp_p = [], []
        for off in range(0, 1200, 10):
            sp_c.extend(s_tiny.process_chunk(rec_50[:, off : off + 10], use_native=True)["detected_spikes"])
            sp_p.extend(s_py.process_chunk(rec_50[:, off : off + 10], use_native=False)["detected_spikes"])
        assert sp_c == sp_p

    # 8. Pipeline: ClosedLoopEphysFrontEnd cross-chunk Stage 1 artifact seam discontinuity eliminated
    raw_seam = rng.normal(0.0, 3.0, size=(8, 200))
    raw_seam[:, 50:72] = 3200.0
    raw_seam[:, 72:128] += 950.0 * np.exp(-np.arange(56) / 14.0)[None, :]
    with ClosedLoopEphysFrontEnd(tmpls_50, n_depth_bands=1, apply_bandpass_car=False) as fe_s:
        fe_s.reset_stream()
        o1 = fe_s.process_chunk(raw_seam[:, :100], stim_pulse_starts=[50], window_samples=78, sat_blank_samples=22)
        o2 = fe_s.process_chunk(raw_seam[:, 100:], stim_pulse_starts=[], window_samples=78, sat_blank_samples=22)
        seam_jump = float(np.max(np.abs(o2["cleaned_voltage"][:, 0] - o1["cleaned_voltage"][:, -1])))
        assert seam_jump < 15.0, f"Cross-chunk artifact seam jumped by {seam_jump:.2f} uV"

    # 9. Stage 3a: Exact zero-dead-zone scale equivariance across [0.001, 0.5, 1.0, 2.5, 4.9, 1000.0]
    t_s3 = np.linspace(0.0, 6.0 * np.pi, 260)
    Y_s3 = np.column_stack([np.sin(t_s3), np.cos(t_s3), 0.5 * np.sin(2.0 * t_s3)]) + rng.normal(0.0, 0.03, (260, 3))
    U_s3 = np.zeros((260, 1))
    rollouts = []
    for sc in (0.001, 0.5, 1.0, 2.5, 4.9, 1000.0):
        mz_sc = NonlinearVolterraMoriZwanzig(scale_ridge=True).fit([Y_s3[:200] * sc], [U_s3[:200]])
        pr = mz_sc.rollout_multi_step(Y_s3[200] * sc, np.zeros((35, 1)), warmup_Y=Y_s3[200:220] * sc)[20:] / sc
        rollouts.append(pr)
    for pr in rollouts[1:]:
        assert float(np.max(np.abs(pr - rollouts[0]))) < 1e-9

    # 10. Stage 3b: Exact FGW factor-of-2 gradient parity between NumPy and PyTorch CPU
    Da = np.abs(np.subtract.outer(np.linspace(0, 1, 8), np.linspace(0, 1, 8)))
    Db = np.abs(np.subtract.outer(np.linspace(0, 1, 8), np.linspace(0, 1, 8)))
    Ac = np.abs(np.subtract.outer(np.arange(8), np.arange(8))).astype(np.float64) / 8.0
    T_np, l_np = entropic_gromov_wasserstein(Da, Db, eps=0.05, n_outer=20, n_restarts=4, seed=7, anchor_cost=Ac, anchor_weight=0.5)
    from ephys_ops.gpu_gw import entropic_gromov_wasserstein_gpu
    T_pt, l_pt = entropic_gromov_wasserstein_gpu(Da, Db, eps=0.05, n_outer=20, n_restarts=4, seed=7, anchor_cost=Ac, anchor_weight=0.5, device="cpu", use_native_cuda=False)
    assert abs(l_np - l_pt) < 1e-6 and float(np.max(np.abs(T_np - T_pt))) < 1e-5

    # 11. Stage 4 / Integrations: FinalSpark DC quantization + Pydantic neuroplatformv2.utils.schemas + PulsePal voltage/ch
    p_asym = [BiphasicPulseSpec(
        time_ms=10.0, electrode_id=1, amplitude_ua=1.0, phase_width_us=150.0,
        anodic_amplitude_ua=0.5, anodic_phase_width_us=300.0, interphase_gap_us=33.33,
    )]
    fs_warn = export_pulses_finalspark(p_asym, strict_hardware_check=False)
    assert abs(float(fs_warn[0]["quantized_net_dc_nc"])) > 0.01
    assert any("charge balance" in w for w in fs_warn[0]["hardware_warnings"])
    with pytest.raises(ValueError, match="charge balance"):
        export_pulses_finalspark(p_asym, strict_hardware_check=True)

    # Mock modern neuroplatformv2.utils.schemas Pydantic-style StimParam (requires kwargs!)
    class _PydanticStimParam:
        model_fields = {
            "index": None, "enable": None, "trigger_key": None, "stim_shape": None, "polarity": None,
            "phase_amplitude1": None, "phase_duration1": None, "phase_amplitude2": None, "phase_duration2": None,
            "nb_pulse": None, "interphase_delay": None,
        }
        def __init__(self, *, index, enable, trigger_key, stim_shape, polarity,
                     phase_amplitude1, phase_duration1, phase_amplitude2, phase_duration2, nb_pulse=1, interphase_delay=0.0):
            self.index = index
            self.trigger_key = trigger_key
            self.stim_shape = stim_shape
            self.polarity = polarity

    mod_root = types.ModuleType("neuroplatformv2")
    mod_utils = types.ModuleType("neuroplatformv2.utils")
    mod_schemas = types.ModuleType("neuroplatformv2.utils.schemas")
    mod_enums = types.ModuleType("neuroplatformv2.utils.enumerations")
    mod_schemas.StimParam = _PydanticStimParam
    mod_enums.StimPolarity = types.SimpleNamespace(NegativeFirst="NegativeFirst")
    mod_enums.StimShape = types.SimpleNamespace(Biphasic="Biphasic", BiphasicWithInterphaseDelay="BiphasicWithInterphaseDelay")
    saved_mods = {k: sys.modules.get(k) for k in ("neuroplatformv2", "neuroplatformv2.utils", "neuroplatformv2.utils.schemas", "neuroplatformv2.utils.enumerations")}
    sys.modules.update({
        "neuroplatformv2": mod_root,
        "neuroplatformv2.utils": mod_utils,
        "neuroplatformv2.utils.schemas": mod_schemas,
        "neuroplatformv2.utils.enumerations": mod_enums,
    })
    try:
        p_ok = [BiphasicPulseSpec(time_ms=10.0, electrode_id=2, amplitude_ua=1.0, phase_width_us=200.0, interphase_gap_us=33.33)]
        built_fs = build_finalspark_stim_params(p_ok, strict_hardware_check=True)
        assert len(built_fs) == 1 and isinstance(built_fs[0][1], _PydanticStimParam)
        assert built_fs[0][1].trigger_key == 0 and built_fs[0][1].stim_shape == "BiphasicWithInterphaseDelay"
    finally:
        for k, v in saved_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    # PulsePal channel 1..4 validation + isolator voltage conversion
    p_pp_bad = [BiphasicPulseSpec(time_ms=5.0, electrode_id=17, amplitude_ua=1.0, phase_width_us=200.0)]
    pp_warn = export_pulses_pulsepal(p_pp_bad, strict_hardware_check=False)
    assert any("1, 2, 3, 4" in w for w in pp_warn[0]["hardware_warnings"])
    with pytest.raises(ValueError, match="PulsePal"):
        export_pulses_pulsepal(p_pp_bad, strict_hardware_check=True)
    pp_ok = export_pulses_pulsepal(p_pp_bad, channel_map={17: 2}, isolator_gain_ua_per_volt=10.0, strict_hardware_check=True)
    assert pp_ok[0]["output_channel"] == 2 and pp_ok[0]["Phase1Voltage"] == pytest.approx(-0.1) and pp_ok[0]["Phase2Voltage"] == pytest.approx(0.1)





