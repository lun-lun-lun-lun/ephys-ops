# `ephys-ops` — Zero-Training Closed-Loop BCI & Biocomputer Front-End SDK

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)

**`ephys-ops`** is an open-source, **zero-backpropagation, physics-first electrophysiology SDK** that unifies all four bottlenecks of closed-loop implantable BCIs, Neuropixels probes, and living brain-organoid biocomputers (`FinalSpark`, `Cortical Labs CL1`, `MaxWell HD-MEAs`) behind a single hardware-budgeted streaming pipeline:

```text
Raw Stimulated MEA Voltage
   │
   ├─► Stage 1 [ephys_ops.artifact]   JointWarburgSparseEraser     (492 B SRAM, 0 training)
   │                                  Sub-ms microstim artifact erasure preserving time-locked evoked spikes
   │
   ├─► Stage 2 [ephys_ops.sorting]    NonRigidFinnySorter          (2.18 mW @ 1,024 ch, <100 ms relock)
   │                                  Piecewise non-rigid Lie-group drift + Finny-cached OMP overlap peeling
   │
   ├─► Stage 3 [ephys_ops.organoid]   NonlinearVolterraMoriZwanzig (161 ms CPU, 0 backprop) + GW Transfer
   │                                  500 ms hidden-interior burst forecasting & zero-shot manifold transfer
   │
   └─► Stage 4 [ephys_ops.plasticity] Symplectic Biphasic MEA Scheduler (0.0 nC net DC charge)
                                      Charge-balanced cathodic-first feedback pulses (Shannon k <= 1.5 safe)
```

![ephys-ops Real-Data 3-Stage Showcase](demos/ephys_ops_showcase.gif)

- **Watch full HD video (1280×720):** [`demos/ephys_ops_showcase.mp4`](demos/ephys_ops_showcase.mp4)
- **Verify live in your browser (zero install, works offline!):** Download and open [`demos/ephys_ops_interactive.html`](demos/ephys_ops_interactive.html) — drag the time scrubber, toggle SOTA baselines, and inspect real monkey cortex, real mouse Neuropixels, and real living human organoid signals yourself!

---

## Verified Real-Data Benchmarks (Same-Condition & Unconstrained SOTA)

Every metric below was benchmarked on **100% genuine public experimental datasets** (zero synthetic substitutes):

| Stage | Operator | Real Public Dataset | Head-to-Head Result vs. SOTA Baselines | Honest Caveat / Boundary |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **`JointWarburgSparseEraser`** (`492 B` SRAM, `0` training) | **ERAASR** Macaque Motor Cortex Microstim (`30 kHz`, `O'Shea & Shenoy 2018`, 4 regimes) | • **Beats `SALPA`, `SMARTA+`, & offline 3-stage `ERAASR` in ALL 4 regimes!**<br>• **Time-locked evoked spikes (1B):** `F1 = 0.6374` vs. offline `ERAASR` `0.2196` (**`2.9×`**) & `SMARTA+` `0.3076` (**`2.1×`**)<br>• **OOD flipped-polarity / impedance drift (1D):** **`0.6113`** vs. trained `12.8K`-param `1D-CNN` **`0.3625`** (**`+0.249` F1, `3.15×` recall!**) | In-distribution (`1A/1B/1C`), a supervised `1D-CNN` trained on the exact electrode wins F1 (`0.648–0.684`) by also wiping background LFP (at lower recall `0.53–0.59` vs. our `0.75–0.79`). |
| **2** | **`NonRigidFinnySorter`** (`2.18 mW` @ `1,024` ch) | **IBL Neuropixels 1.0** Mouse Cortex (`384`-ch @ `30 kHz`, `95 µm` opposite top/bottom stretch + abrupt step jump @ `1.40 s` + `40%` overlaps) | • **`F1 = 0.8970`** (`P=0.950, R=0.850`), `ov_rec = 0.793`, `RMSE = 16.44 µm`<br>• Crushes `<15 mW` on-chip static (`0.667–0.806`) & SOM (`0.602`) ASICs<br>• Beats faithful `2.0 s`-batch 2-block `Kilosort 4`-style comparator on **post-jump recall (`0.780` vs. `0.250` — `3.1×` higher!)** and overall F1 (`0.897` vs. `0.837`) at `~115,000×` lower power | Template-initialized online tracker; does not replace offline GPU `Kilosort 4` for unsupervised de-novo unit discovery. Pure-Python prototype requires C/NEON/Verilog port for hard real-time silicon. |
| **3** | **`NonlinearVolterraMoriZwanzig`** (`161 ms`, `0` backprop) + **`GW Transfer`** | **DANDI 001603** — All **5 Living Human Brain Organoids** (`HO1, HO2, HO3, HO4, HO6`, `Sharf et al., Nature Comm 2022`) + **Monkey G BMI** (`DANDI 000626`) | • **5-Organoid Mean 500 ms Unit $R^2$:** **`+0.2319`** (`+42.1%` vs. `Markov +0.1632`, `+9.5%` vs. `AR(5) +0.2117`)<br>• **Virtually ties `PyTorch GRU` (`+0.2321`, `6,709 ms` — `99.9%` accuracy at `42×` faster fit!)** & reaches `98.7%` of `PyTorch LFADS` (`+0.2350`, `9,425 ms`)<br>• Wins outright on scarce low-spike organoids (`HO2`, `HO3 +30%` over `GRU`)<br>• **Monkey G Zero-Shot Transfer:** `94.6%` of Pop A's ceiling on unseen reaches (`15.8×` naive) | On dense, long-spike recordings (`HO1`, `HO4`, or multi-hour primate datasets), deep recurrent networks (`GRU` / `LFADS`) retain a small edge (`+0.01–0.04` $R^2$). |
| **4** | **`generate_symplectic_trial_schedule`** | Hardware protocol spec (`FinalSpark` 32-ch / `Cortical Labs CL1` / `MaxWell` HD-MEA) | • Strictly charge-balanced cathodic-first biphasic waveforms (`net_dc_charge_nc == 0.0`)<br>• Hard safety cap (`<= 1.5 µA`, Shannon `k <= 1.5`), strictly positive excitatory extracellular drive | In-vitro physical wetware validation (e.g., `FinalSpark` 30 TB / Neuroplatform) is the planned next milestone. |

---

## Quickstart

```bash
# Install locally in editable mode
pip install -e ".[dev]"

# Verify CLI & end-to-end closed-loop front-end in 2 seconds
ephys-ops info
ephys-ops quickcheck

# Open the offline interactive real-data verification dashboard in your browser
ephys-ops demo

# Run full physics-invariant & safety test suite
pytest -v tests/
```

---

## Hybrid Native Acceleration (`feat/c11-cuda-core`: C11 + CUDA)

Each stage uses the right compute substrate — with automatic fallback to fast vectorized Python so `pip install -e .` works with zero compilers:

| Stage | Runtime Target | Native Source (`csrc/`) | Automatic Fallback |
| :---: | :--- | :--- | :--- |
| **1. Stim Artifact Erasure** | **Plain C11** (`zero-malloc`, OpenMP) | [`csrc/ephys_artifact.c`](csrc/ephys_artifact.c) | Batched BLAS NumPy (`30–60×` faster than scalar) |
| **2. Drift-Proof Spike Sorting** | **Plain C11** (`Finny-LUT`, AVX2) | [`csrc/ephys_sort.c`](csrc/ephys_sort.c) | Pre-tabulated Finny-LUT + sliding-window NumPy |
| **3a. Organoid Forecaster** | **Python / BLAS** (`1.5 ms`) | Stays in Python (`ephys_ops/organoid.py`) | — |
| **3b. Cross-Organoid / HD-MEA GW** | **NVIDIA CUDA** (batched `R×m×m`) | [`ephys_ops/gpu_gw.py`](ephys_ops/gpu_gw.py) + [`csrc/ephys_gw_cuda.cu`](csrc/ephys_gw_cuda.cu) | Batched PyTorch (`cuda` → `mps` → `cpu`) / NumPy |
| **4. Symplectic Stim Scheduler** | **Python** (`< 0.1 ms`) | Stays in Python (`ephys_ops/plasticity.py`) | — |

### Building the Optional C11 & CUDA Cores (Windows / Linux / macOS)

```bash
# Build Stage 1 + Stage 2 C11 core (auto-detected by ephys_ops._native!)
cmake -S csrc -B csrc/build -DCMAKE_BUILD_TYPE=Release
cmake --build csrc/build --config Release

# Optional: also build Stage 3b native CUDA GW library on an NVIDIA GPU PC
cmake -S csrc -B csrc/build -DEPHYS_OPS_ENABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build csrc/build --config Release

# Verify C11 + CUDA acceleration & numerical parity across all 4 stages
python scripts/benchmark_rewrite.py
```

### Unified Python API (4 Stages in 6 Lines)

```python
import numpy as np
from ephys_ops import ClosedLoopEphysFrontEnd

# templates: (n_units, n_channels, n_waveform_samples), raw_ch_t: (n_channels, n_samples) @ 30 kHz
frontend = ClosedLoopEphysFrontEnd(templates, n_depth_bands=2, detect_thresh_uv=85.0)
result = frontend.run_closed_loop_epoch(raw_ch_t, stim_pulse_starts=[4000, 18000, 32000])

print("Detected spikes:", len(result["detected_spikes"]))
print("Hardware budget:", result["budget"])
# HardwareBudgetReport(artifact_sram_bytes=492, sorter_power_mw_1024ch=2.18,
#                      meets_15mw_implant_budget=True, strictly_charge_balanced=True, ...)
```

---

## AI Assistance & Scientific Integrity Disclosure

AI coding and research assistants were used during software prototyping, benchmark orchestration, and documentation drafting. Every algorithm, hardware constraint, baseline comparator, unit test, and real-data metric reported in this repository was executed, audited, and verified directly against the committed code and public experimental datasets by the author, who assumes full responsibility for all claims.

## Citation

```bibtex
@software{lewis2026ephysops,
  author       = {Lewis, Laeron},
  title        = {{ephys-ops: Zero-Training Operator-First Closed-Loop Front-End SDK for BCIs, Neuropixels, and Living Brain Organoids}},
  year         = {2026},
  month        = dec,
  publisher    = {GitHub / Zenodo},
  version      = {v0.1.0},
  license      = {Apache-2.0},
  url          = {https://github.com/lun-lun-lun-lun/ephys-ops}
}
```
