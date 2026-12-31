# `ephys-ops` — Gemini CLI Instructions (`GEMINI.md`)

@AGENTS.md
@ARCHITECTURE.md

## Gemini Agent Operating Rules
- **Context hygiene:** Rely on `.geminiignore` to skip `csrc/build/`, binary demos (`demos/*.mp4`, `*.gif`, `*.png`), and datasets; read only the target module and its paired tests.
- **On test or build failure:** Read the complete traceback or compiler diagnostic, isolate the single failing test (`pytest -v tests/<file>.py -k <test_name>`), and apply a minimal localized fix rather than rewriting whole files.
- **Explicit types & contracts:** Preserve `from __future__ import annotations`, full Python type hints, explicit array shape comments `(n_channels, n_samples)` vs SpikeInterface `(n_frames, n_channels)`, and C11 fixed-width integer types (`int32_t`, `int64_t`).
- **Doc & claim consistency:** Whenever a power, SRAM, latency, or safety constant changes, update `README.md` and confirm `pytest -v tests/test_architecture_and_contracts.py` passes.
