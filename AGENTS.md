# `ephys-ops` — Agent Operating Guide (`AGENTS.md`)

> Progressive-disclosure Table of Contents for AI coding agents (OpenAI Codex, Claude Code, Gemini CLI, Antigravity). Keep this file concise (~100 lines); deep details live in `ARCHITECTURE.md` and `docs/`.

## Quick Navigation
- **Architecture & dependency rules:** [ARCHITECTURE.md](ARCHITECTURE.md)
- **Mathematical, causality & safety invariants:** [docs/INVARIANTS.md](docs/INVARIANTS.md)
- **Exact test, ASan & benchmark commands:** [docs/TESTING.md](docs/TESTING.md)
- **Real-data validation protocols & caveats:** [docs/BENCHMARKS.md](docs/BENCHMARKS.md)
- **Real-time rig & wetware integration recipes:** [docs/REALTIME_RIGS.md](docs/REALTIME_RIGS.md)

## Exact Verification Commands (Run Before Reporting Done)
- **Full pytest suite (fast + invariants + architecture contracts):**
  `pytest -v tests/`
- **Single test file:**
  `pytest -v tests/test_architecture_and_contracts.py`
- **Build C11 Release shared library:**
  `cmake -S csrc -B csrc/build -DCMAKE_BUILD_TYPE=Release && cmake --build csrc/build --config Release`
- **Build & run C11 ASan/UBSan fuzzer:**
  `cmake -S csrc -B csrc/build_asan -DCMAKE_BUILD_TYPE=Release -DEPHYS_OPS_ENABLE_ASAN=ON -DEPHYS_OPS_BUILD_TESTS=ON && cmake --build csrc/build_asan --config Release --target test_c11_asan`
- **CLI smoke check:**
  `ephys-ops info && ephys-ops quickcheck`

## Module Map & Layer Direction (Enforced by `tests/test_architecture_and_contracts.py`)
1. **Primitives (`probe.py`, `_native.py`):** Zero internal imports.
2. **Core Operators (`artifact.py`, `sorting.py`, `organoid.py`, `gpu_gw.py`, `plasticity.py`):** Must NEVER import `pipeline`, `integrations`, `cli`, or `scripts`.
3. **Orchestration & Ecosystem (`pipeline.py`, `integrations.py`):** Compose core operators; zero mandatory third-party deps beyond `numpy` + `scipy` (lazy-import `torch`, `spikeinterface`, `probeinterface`).
4. **CLI & Benchmarks (`cli.py`, `benchmarks/`):** Leaf layer; simulators/baselines live in `ephys_ops/benchmarks/` (re-exported by stage modules for backward compatibility).
5. **Native Kernels (`csrc/`):** Strict C11 (`-Wall -Wextra` / `/W4` zero warnings) + optional CUDA (`ephys_gw_cuda.cu`).

## Hard Invariants & Anti-Patterns (Never Violate)
- **Zero-warning C11 & ASan parity:** Any change to `csrc/ephys_artifact.c` or `csrc/ephys_sort.c` must preserve bit-exact/machine-precision parity with Python and pass `test_c11_asan` with 0 warnings and 0 ASan errors.
- **No silent hardcoded scale clips:** Stage 3a `NonlinearVolterraMoriZwanzig` uses data-adaptive bounds learned in `fit()`—never reintroduce hardcoded `[-8, 12]` clipping.
- **No future leakage in streaming:** `process_chunk()` in Stage 2 must remain strictly causal (`O(C * chunk_len)` memory, causal running MAD, persistent drift/refractory/tail).
- **Single source of truth for power & safety constants:** `PJ_PER_MAC_28NM` (`10.0`), `HARD_MAX_AMP_UA` (`1.5`), `HARD_MAX_SHANNON_K` (`1.5`), `HARD_MAX_CHARGE_PER_PHASE_NC` (`4.0`), and `ELECTRODE_MATERIAL_CIC_UC_CM2`. Never contradict these in `README.md` or docstrings (`tests/test_architecture_and_contracts.py` checks `README.md` automatically!).
- **Honest baselines & claims:** Never label `baseline_ema_template_online` as full manifold-shrinkage SMARTA+, never report drift-disabled metrics as drift-enabled, and never hide raw baselines on hybrid/CPE checks.
- **No unapproved dependencies:** Core runtime depends strictly on `numpy>=1.24` and `scipy>=1.11`.
