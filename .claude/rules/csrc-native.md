---
paths:
  - "csrc/**"
---
# Native C11 & CUDA Rules (`csrc/`)

- Compile with zero warnings under MSVC `/W4` and GCC/Clang `-Wall -Wextra -Werror`.
- Never introduce unbounded `O(n_samples)` allocations into stateful streaming entry points (`EphysSortStream`).
- Sanitize every non-finite (`NaN`/`±Inf`) input sample cleanly before arithmetic or noise estimation.
- After any edit to `csrc/ephys_artifact.c` or `csrc/ephys_sort.c`:
  1. Rebuild Release shared library (`csrc/build`).
  2. Rebuild and run `test_c11_asan` under AddressSanitizer (+UBSan on Linux).
  3. Verify `pytest -v tests/` passes with `has_native_c11() == True` and exact C11↔Python parity.
- In `csrc/ephys_gw_cuda.cu`, keep every CUDA/cuBLAS call wrapped in `EPHYS_CUDA_CHECK` / `EPHYS_CUBLAS_CHECK` with leak-free `goto cleanup`, and keep Sinkhorn row/col reductions coalesced across warp lanes.
