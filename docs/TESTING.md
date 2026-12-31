# Testing, Building & Verification Guide (`docs/TESTING.md`)

## Fast Python Verification
```bash
# Full suite (unit, physics invariants, causality, C11 parity, streaming, 2D probe, architecture contracts)
pytest -v tests/

# Target a single suite
pytest -v tests/test_architecture_and_contracts.py
pytest -v tests/test_math_and_causality.py
pytest -v tests/test_ephys_ops.py

# CLI smoke verification
ephys-ops info
ephys-ops quickcheck
```

## Native C11 Release & AddressSanitizer / UBSan Builds
```bash
# Release shared library (0 warnings under MSVC /W4 or GCC/Clang -Wall -Wextra)
cmake -S csrc -B csrc/build -DCMAKE_BUILD_TYPE=Release
cmake --build csrc/build --config Release

# ASan (+UBSan on Linux) native fuzzer (covers Stage 1, Stage 2 batch, Stage 2 ASIC, Stage 2 streaming)
cmake -S csrc -B csrc/build_asan -DCMAKE_BUILD_TYPE=Release -DEPHYS_OPS_ENABLE_ASAN=ON -DEPHYS_OPS_BUILD_TESTS=ON
cmake --build csrc/build_asan --config Release --target test_c11_asan
```

### Windows Note for MSVC ASan Runtime DLL
Ensure the MSVC `bin/Hostx64/x64` folder containing `clang_rt.asan_dynamic-x86_64.dll` is on `PATH` before executing `./csrc/build_asan/Release/test_c11_asan.exe`.

## Optional Staging into `ephys_ops/_libs/` for Wheel / Non-Editable Installs
```bash
python scripts/build_native.py
pip install .
```
