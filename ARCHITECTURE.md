# `ephys-ops` Architecture (`ARCHITECTURE.md`)

## Layered Dependency Topology

Strict one-way dependency flow (enforced automatically by `tests/test_architecture_and_contracts.py`):

```text
Layer 0 (Primitives)      : ephys_ops.probe, ephys_ops._native
                                │
Layer 1 (Core Operators)  : ephys_ops.artifact   (Stage 1)
                            ephys_ops.sorting    (Stage 2)
                            ephys_ops.organoid   (Stage 3a/3b)
                            ephys_ops.gpu_gw     (Stage 3b GPU/CPU batched GW)
                            ephys_ops.plasticity (Stage 4 electrochemistry & STDP)
                                │
Layer 2 (Composition)     : ephys_ops.pipeline      (ClosedLoopEphysFrontEnd)
                            ephys_ops.integrations  (SpikeInterface & MEA exporters)
                                │
Layer 3 (Leaves)          : ephys_ops.cli
                            ephys_ops.benchmarks.*  (simulators, baselines, evaluators)
                            scripts/*               (reproducible validation & demos)
```

## Array Orientation & Units Contract

| Interface | Shape Convention | Units |
| :--- | :--- | :--- |
| Core Stages 1 & 2 (`artifact.py`, `sorting.py`, `pipeline.py`, `csrc/`) | `(n_channels, n_samples)` C-contiguous | Microvolts (`uV`), timestamps in sample indices |
| Stage 3 (`organoid.py`) | `(n_time_bins, n_units)` | Firing rates / z-scored rates / LFP; adaptive clipping |
| Stage 3b Transport (`entropic_gromov_wasserstein`) | `D_a: (m_a, m_a)`, `D_b: (m_b, m_b)` -> `T: (m_a, m_b)` | Doubly-stochastic coupling (`sum = 1.0`) |
| Stage 4 (`plasticity.py`) | `List[BiphasicPulseSpec]` | `time_ms` (ms), `amplitude_ua` (uA), `phase_width_us` (us), `charge` (nC), `CIC` (uC/cm²) |
| SpikeInterface Adapter (`integrations.py`) | `(n_frames, n_channels)` (transposed internally) | Matches `spikeinterface.BaseRecording` convention |

## Native Acceleration Boundary (`csrc/` ↔ `ephys_ops/_native.py`)

- **C11 (`csrc/ephys_artifact.c`, `csrc/ephys_sort.c`):** Pure C11 + optional OpenMP (`-Wall -Wextra` / `/W4` clean). Loaded via `ctypes` from `EPHYS_OPS_NATIVE_LIB`, `ephys_ops/_libs/`, or `csrc/build[/Release]`.
  - Stage 1: Single-channel on-the-fly recurrence (`EPHYS_STACK_MAX_L` configurable, default 512) + OpenMP multi-channel array erasure (`ephys_artifact_erase_array_f32` & per-channel auto-desaturation `ephys_artifact_erase_array_perch_f32` with dead/railed-channel-resilient Warburg common-mode removal and `fs`-scaled curvature/mask width).
  - Stage 2: Batch (`ephys_sort_band[_asic|_ex]_f32`) AND stateful true-streaming (`EphysSortStream` with `O(C * chunk_len)` memory, `int64_t` sample timestamps, 128-sample per-channel causal MAD ring buffer for `<1 ms` DMA frames, event-based Vernier streak backoff `2->1->2->8`, persistent drift/refractory/vernier, peel-back ghost-free boundary tail).
  - 2D / staggered / non-uniform probes (`EphysProbeLayout2D`, incl. `ProbeGeometry.neuropixels_1` and `neuropixels_2_4shank`): Accelerated directly in native C11 (`ephys_sort_band_ex_f32`, `ephys_sort_stream_create_ex`) with exact column-wise depth binary-search interpolation (handles Neuropixels 1.0/2.0 staggered columns, 2D MEAs, and dropped/dead contacts with zero cross-column smearing).
- **CUDA (`csrc/ephys_gw_cuda.cu`):** Optional Stage 3b cuBLAS SGEMM + coalesced block-per-row shared-memory Sinkhorn (`-DEPHYS_OPS_ENABLE_CUDA=ON`). Status: static code audited; hardware `nvcc` benchmark pending on an NVIDIA GPU host.
