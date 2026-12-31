# `ephys-ops` — Claude Code Instructions (`CLAUDE.md`)

See [AGENTS.md](AGENTS.md) for the canonical repository map, exact verification commands, and hard invariants. Domain-specific rules are scoped in `.claude/rules/`.

## Working Loop for Non-Trivial Changes
1. **Read before editing:** Inspect `ARCHITECTURE.md` and the relevant module's tests before proposing edits.
2. **Keep modules focused:** Core operators live in `ephys_ops/{artifact,sorting,organoid,plasticity}.py`; synthetic simulators, baselines, and evaluators live in `ephys_ops/benchmarks/`. Never bloat core operator files with new synthetic testbeds.
3. **Verify deterministically:** Run the narrowest relevant `pytest` target first, then `pytest -v tests/` (which runs physics invariants, causality proofs, C11/Python parity, and architecture/doc-drift checks). If `csrc/` changed, rebuild Release + ASan and run `test_c11_asan`.
4. **Evidence over confidence:** Report exact command exit status and metrics from executed runs; never claim a CUDA kernel or real-data metric is verified without running it.

## Gotchas
- On Windows MSVC, `test_c11_asan.exe` requires the MSVC `bin/Hostx64/x64` directory (containing `clang_rt.asan_dynamic-x86_64.dll`) on `PATH`.
- `ephys_ops/_native.py` caches the loaded DLL handle in module globals; tests toggling native vs. pure-Python fallback must call `reset_native_cache()`.
- `scripts/validate_*.py` require local public datasets (`--data-dir` or `EPHYS_OPS_DATA_DIR`) and skip PyTorch GRU baselines automatically if `torch` is not installed.
