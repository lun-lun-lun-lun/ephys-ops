"""Unit & chronic-stability tests for Layer 2 `AutonomousOnlineUnitManager` (#4)."""

from __future__ import annotations

import numpy as np

from ephys_ops import AutonomousOnlineUnitManager


def _make_spike_wave(tw: int = 31, amp: float = -180.0, width: float = 2.1, pos_amp: float = 55.0) -> np.ndarray:
    hw = tw // 2
    t = np.arange(tw, dtype=np.float64) - hw
    return amp * np.exp(-0.5 * (t / width) ** 2) + pos_amp * np.exp(-0.5 * ((t - 5.0) / 3.0) ** 2)


def test_autonomous_strict_causality_and_context_manager():
    """Mutating future chunks MUST NOT alter spike detections emitted for earlier chunks."""
    rng = np.random.default_rng(101)
    fs, n_ch, tw = 30_000.0, 12, 31
    hw = tw // 2
    wf = _make_spike_wave(tw)
    tmpl = np.exp(-0.5 * ((np.arange(n_ch) - 5.0) / 1.1) ** 2)[:, None] * wf[None, :]
    chunks_a = [rng.normal(0.0, 10.0, size=(n_ch, 15_000)) for _ in range(4)]
    for ci in range(4):
        for t0 in range(600, 14_000, 1500):
            chunks_a[ci][:, t0 - hw : t0 + hw + 1] += tmpl
    chunks_b = [c.copy() for c in chunks_a]
    chunks_b[3] += rng.normal(0.0, 80.0, size=(n_ch, 15_000))

    with AutonomousOnlineUnitManager(fs_hz=fs, template_samples=tw, birth_min_spikes=5) as m_a:
        out_a = [m_a.process_chunk(c) for c in chunks_a]
    with AutonomousOnlineUnitManager(fs_hz=fs, template_samples=tw, birth_min_spikes=5) as m_b:
        out_b = [m_b.process_chunk(c) for c in chunks_b]

    for ci in range(3):
        assert out_a[ci] == out_b[ci], f"Causality violated on chunk {ci}"
    assert m_a.sorter is None and m_b.sorter is None


def test_autonomous_lifecycle_birth_retire_and_chronic_anchor_guard():
    """Verify bootstrap + birth + retire + catastrophic-drift anchor guard + bounded unit count."""
    rng = np.random.default_rng(202)
    fs, n_ch, tw = 30_000.0, 16, 31
    hw = tw // 2
    wf = _make_spike_wave(tw)
    t_u0 = np.exp(-0.5 * ((np.arange(n_ch) - 3.0) / 1.1) ** 2)[:, None] * wf[None, :]
    t_u1 = np.exp(-0.5 * ((np.arange(n_ch) - 11.0) / 1.1) ** 2)[:, None] * wf[None, :]

    with AutonomousOnlineUnitManager(
        fs_hz=fs,
        template_samples=tw,
        adapt_alpha=0.15,
        min_anchor_corr=0.65,
        birth_min_spikes=5,
        birth_buffer_chunks=2,
        birth_min_consecutive_chunks=2,
        retire_after_silent_chunks=3,
        enable_split=False,
        max_units=8,
    ) as mgr:
        # Phase 1 (4 chunks): only unit 0 fires
        for _ in range(4):
            c = rng.normal(0.0, 10.0, size=(n_ch, 15_000))
            for t0 in range(500, 14_000, 1400):
                c[:, t0 - hw : t0 + hw + 1] += t_u0
            dets = mgr.process_chunk(c)
            assert len(dets) >= 8

        # Phase 2 (5 chunks): unit 0 dies, unit 1 is born!
        for _ in range(5):
            c = rng.normal(0.0, 10.0, size=(n_ch, 15_000))
            for t0 in range(500, 14_000, 1400):
                c[:, t0 - hw : t0 + hw + 1] += t_u1
            mgr.process_chunk(c)

        events = {e["event"] for e in mgr.lifecycle_events}
        assert {"bootstrap", "birth", "retire"}.issubset(events), f"Missing lifecycle events: {events}"
        assert len(mgr.unit_global_ids) <= 8

        # Phase 3 (chronic stability, 25 noisy chunks with mild waveform drift): template stays anchored!
        anchor_before = mgr.anchor_templates[0].copy()
        wf_drifted = _make_spike_wave(tw, amp=-210.0, width=2.8, pos_amp=80.0)
        t_u1_drift = np.exp(-0.5 * ((np.arange(n_ch) - 11.0) / 1.1) ** 2)[:, None] * wf_drifted[None, :]
        for _ in range(25):
            c = rng.normal(0.0, 12.0, size=(n_ch, 15_000))
            for t0 in range(500, 14_000, 1500):
                c[:, t0 - hw : t0 + hw + 1] += t_u1_drift
            mgr.process_chunk(c)
            assert np.all(np.isfinite(mgr.templates))
            corr_anc = mgr._corr(mgr.templates[0], anchor_before)
            assert corr_anc >= 0.65, f"Catastrophic template drift detected: corr={corr_anc:.3f}"


def test_autonomous_shift_aware_rejects_temporal_and_subchannel_jump_duplicate():
    """A ±1 sample misaligned jump copy of an existing unit must NOT trigger a ghost birth."""
    tw, n_ch = 31, 16
    wf = _make_spike_wave(tw)
    base = np.exp(-0.5 * ((np.arange(n_ch) - 8.0) / 1.15) ** 2)[:, None] * wf[None, :]
    # Sub-channel 0.8-ch shifted + 1-sample delayed copy
    wf_d = np.roll(wf, 1)
    shifted = np.exp(-0.5 * ((np.arange(n_ch) - 8.8) / 1.15) ** 2)[:, None] * wf_d[None, :]
    # Distant genuine newborn on ch 2
    newborn = np.exp(-0.5 * ((np.arange(n_ch) - 2.0) / 1.15) ** 2)[:, None] * wf[None, :]

    mgr = AutonomousOnlineUnitManager(template_samples=tw)
    c_dup = mgr._max_shift_aware_corr(shifted, base[None, :, :], max_ch_shift=2, max_time_shift=2)
    c_new = mgr._max_shift_aware_corr(newborn, base[None, :, :], max_ch_shift=2, max_time_shift=2)
    assert c_dup >= 0.90, f"Expected misaligned duplicate corr >= 0.90, got {c_dup:.3f}"
    assert c_new < 0.25, f"Expected genuine newborn corr < 0.25, got {c_new:.3f}"
