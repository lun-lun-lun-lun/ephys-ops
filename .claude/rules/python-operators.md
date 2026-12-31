---
paths:
  - "ephys_ops/**"
---
# Python Package Rules (`ephys_ops/`)

- Respect layer boundaries (`ARCHITECTURE.md`): core stage operators (`artifact.py`, `sorting.py`, `organoid.py`, `gpu_gw.py`, `plasticity.py`) must never import `pipeline`, `integrations`, `cli`, or `scripts`.
- Keep core runtime dependencies strictly to `numpy` and `scipy`; lazy-import `torch`, `spikeinterface`, and `probeinterface`.
- Keep synthetic simulators, baselines, and evaluators in `ephys_ops/benchmarks/` rather than adding them to core operator modules.
- Preserve explicit `(n_channels, n_samples)` convention in Stages 1-2 and transpose cleanly at SpikeInterface boundaries (`(n_frames, n_channels)`).
- Run `pytest -v tests/test_architecture_and_contracts.py` after any structural or constant change.
