# `ephys-ops` v0.2.0 — Zero-Training Closed-Loop BCI & Biocomputer Front-End SDK

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)

### What's New in `v0.2.0` (December 30, 2026 Clinical & Wetware Release)
- **Sub-Millisecond Strictly Causal Warburg RLS (`StreamingWarburgRLSEraser` + C11 `ephys_artifact_erase_rls_f32`):** Cuts post-desaturation algorithmic latency from `2.6–15 ms` (block window fill) down to **`0.33 ms` (`10` samples @ 30 kHz)** followed by `1`-sample (`33 µs`) causal Huber-gated RLS updates (`880 B`/ch state, zero heap allocation in C11).
- **Stronger SOTA Stage 1 Comparators (`baseline_smarta_plus_online`, `baseline_eraasr_upsampled_3stage`):** Adds k-NN local pulse manifold PCA with Gavish–Donoho optimal singular-value shrinkage and `10×` sub-sample aligned 3-stage offline ERAASR-PCR + 250 Hz HPF for rigorous apples-to-apples benchmarking.
- **Chronic Adaptive Template Tracking & Unit-Health Telemetry (`adapt_templates_ema`, `unit_health_report`):** Opt-in slow-EMA waveform shape adaptation on isolated high-correlation spikes plus early-vs-late rate-decay / silent-unit chronic telemetry.
- **Clean Modular Unbundling:** Moves cross-population Gromov–Wasserstein transport into `ephys_ops.experimental` (retaining 100% backward-compatible top-level re-exports), removes dead `self.transfer` from `ClosedLoopEphysFrontEnd`, and adds modular install extras (`pip install -e ".[artifact]"`, `".[sort]"`, `".[wetware]"`).

**`ephys-ops`** is an open-source, **zero-backpropagation, physics-first electrophysiology SDK** unifying four core operators of closed-loop implantable BCIs, 1D/2D Neuropixels probes, and living brain-organoid biocomputers (`FinalSpark`, `Cortical Labs CL1`, `MaxWell HD-MEAs`) behind a single stateful streaming pipeline — accelerated by ASan-verified C11/OpenMP (`EphysSortStream`, `O(C · chunk_len)` memory, zero-LUT ASIC mode) and automatic pure-Python fallback:

```text
Raw Stimulated MEA / Neuropixels Voltage (1D linear or 2D staggered ProbeGeometry)
   │
   ├─► Stage 1 [ephys_ops.artifact]   JointWarburgSparseEraser     (492 B state + 648 B f64 normal eq + 1.2-2.6 KB f32 MCU scratch, 0 training)
   │                                  Biphasic/delayed-safe auto-desat C11 OpenMP, NaN-resilient CM, fs-scaled mask, optional ringing basis
   │
   ├─► Stage 2 [ephys_ops.sorting]    NonRigidFinnySorter          (Stateful process_chunk() C11 stream, 1D/2D/NP2 4-shank ProbeGeometry)
   │                                  Finny-LUT (6.19 mW IBL / 5.45 mW Boyden32c) & Zero-LUT ASIC (511.5 KB tmpl / 778.5 KB full SRAM, 9.52-10.53 mW)
   │                                  128-samp causal MAD ring + single-scan <1 ms DMA partition + Vernier backoff + OMP peeling + causal BP/CAR
   │
   ├─► Stage 3 [ephys_ops.organoid]   NonlinearVolterraMoriZwanzig (~95 ms true QR-SVD, 0 backprop, 7.0 KB int64-acc Q1.15, zero-dead-zone V/uV/Hz & u_alphas)
   │                                  + GromovWassersteinOrganoidTransfer (default anchor_method="fgw", exact 2x Fréchet gradient + CUDA Sinkhorn)
   │
   └─► Stage 4 [ephys_ops.plasticity] Symplectic Biphasic MEA Scheduler (0.0 nC DC, <=1.5 uA, <=4.0 nC/phase, Shannon k<=1.5, configurable STDP)
                                      Cogan/Merrill material CIC (Pt/PtIr/Au/TiN/Pt_black/SIROF/PEDOT_PSS) + profile interphase-gap inheritance
                                      + SpikeInterface BasePreprocessor (v0.101-0.106+ return_in_uV) & template bridge + CL1 / FinalSpark / MaxWell / PulsePal
```

![ephys-ops Real-Data 3-Stage Showcase](demos/ephys_ops_showcase.gif)

- **Watch full HD video (1280×720):** [`demos/ephys_ops_showcase.mp4`](demos/ephys_ops_showcase.mp4)
- **Verify live in your browser (zero install, works offline):** Download and open [`demos/ephys_ops_interactive.html`](demos/ephys_ops_interactive.html) — drag the time scrubber, toggle baselines, and inspect live-computed real monkey cortex, real mouse Neuropixels, and real living human organoid signals offline.

---

## Verified Real-Data Benchmarks (Reproducible via Committed Scripts)

Every metric below was executed directly by [`scripts/validate_real_datasets.py`](scripts/validate_real_datasets.py) and [`scripts/validate_extended_real_datasets.py`](scripts/validate_extended_real_datasets.py) against **genuine public experimental datasets** with compiled C11/OpenMP active (and parity verified against pure Python). Full methodology and baseline caveats are documented in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

| Stage | Operator | Real Public Dataset(s) | Live-Verified Head-to-Head Result | Honest Caveat / Boundary |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **`JointWarburgSparseEraser`** (`492 B` persistent state + `648 B` `f64` normal eq + `1.2–2.6 KB` `f32` MCU scratch, `0` training, C11 OpenMP) | • **ERAASR** Macaque Motor Cortex (`30 kHz`, O'Shea & Shenoy 2018): **4 hybrid regimes** + **1,600 unmodified non-hybrid pulses** | • **Hybrid 4 regimes:** Beats `SALPA` (`0.5 ms` window), `EMA-Gain` (online single-channel template), & offline 2-stage `ERAASR-PCR` in **all 4 regimes** (fixed `4.5σ` F1: 1A `0.8042`, **1B evoked `0.7233` = `8.4×` ERAASR `0.0859`**, 1C `0.8180`, 1D OOD `0.7366`; C11 vs. Py `≤ 8.3×10⁻⁵ µV`)<br>• **Unmodified non-hybrid ERAASR (0 injected spikes):** Lowest raw single-channel MUA `< 1.5 ms` threshold-crossing violation rate (**`29.56%`** vs. `SALPA 33.83%`, `ERAASR-PCR 38.08%`, `EMA-Gain 52.95%`) & highest spontaneous waveform cosine (**`0.5711`** vs. `EMA-Gain 0.5064`, `ERAASR-PCR 0.3946`, `SALPA 0.3623`); post-stim/spont MAD ratio `2.16×` (vs. `SALPA 1.85×`, `ERAASR-PCR 2.10×`, `EMA-Gain 3.60×`)<br>• **Fractional CPE (`t⁻⁰·⁶² cos`) non-inverse-crime test:** suppresses `2.7 mV` CPE tail to `13.82 µV` RMS (post-sort `F1: 0.9596 → 0.9972`) | `492 B` is persistent per-channel state; `1.2–2.6 KB` is `f32` MCU scratch (`L=56..128`), while `cond(AᵀA+R) ~ 1.34×10⁶` requires accumulating the tiny `(K×K)` normal matrix in `f64` (`648 B` for 8 modes, `normal_eq_f64_bytes`) or Givens QR on MCUs; default desktop C11 reserves `20.5 KB` stack (`-DEPHYS_STACK_MAX_L` configurable). Algorithmic window-fill latency is `2.6–15 ms` (`L/fs`). Offline `ERAASR` baseline is 2-stage PCR (optional 3-stage `eraasr_offline_3stage_pcr_hp250` applies a 250 Hz HPF on short `1.87 ms` snippets), `SALPA` uses a narrow `0.5 ms` half-window on 56-sample snippets, and `EMA-Gain` is a single-channel EMA baseline (not full manifold-shrinkage `SMARTA+`). |
| **2** | **`NonRigidFinnySorter`** (`finny_lut`: `6.19 mW` IBL / `5.45 mW` Boyden32c; **`asic_on_the_fly` Zero-LUT**: **`511.5 KB` sparse `int16` template SRAM / `778.5 KB` full streaming SRAM, `0.0 MB` LUT**, `9.52–10.53 mW` total) + stateful `process_chunk()` (`<1 ms` DMA-safe) + 2D/NP2 4-shank `ProbeGeometry` + `templates_from_spikeinterface` | • **IBL Neuropixels 1.0** (`384`-ch @ `30 kHz`, `95 µm` opposite stretch + jump + `35%` overlaps)<br>• **DANDI 000618 SpikeForest Paired Patch-Clamp GT** (`Boyden32c` 32-ch probe + `m26-cell1` 4-ch tetrode — **0 injected spikes!**) | • **IBL CubicSpline / Non-Inverse-Crime Lanczos-3:** `finny_lut` **`F1 = 0.9277 / 0.9284`** (`post_jump = 0.8333 / 0.8409` = **`2.5×`** 2s-batch comparator `0.3333`, `ov_rec = 0.8374 / 0.8408`, `6.19 mW` total, **`39×` RT**); **Zero-LUT ASIC C11** **`F1 = 0.9300 / 0.9271`** (`post_jump = 0.8333 / 0.8030`, `ov_rec = 0.8443`, **`511.5 KB` template / `778.5 KB` full streaming SRAM est., `0 MB` LUT**, `10.53 / 10.31 mW`, **`34×` RT**)<br>• **True Non-Hybrid 32-ch Patch-Clamp (`Boyden32c`, `894` held-out real spikes, strictly causal BP+CAR):** **`enable_drift=False`: `F1 = 0.7241`** (`P = 0.7201`, `R = 0.7282`, `FP` cut `3.1×` vs. `4.5σ` threshold `0.5852`, `3.88 mW`, **`155–164×` RT**); **`enable_drift=True`: `F1 = 0.7202` (`finny_lut`, `5.45 mW`, `89.2×` RT) / `0.7146` (`asic_on_the_fly`, `9.52 mW` sub-10 mW, `66.1×` RT)**<br>• **Hard 4-ch Tetrode (`m26-cell1`, low SNR `5.32`, dense CA1):** `F1 = 0.0698` (`1.5×` vs. threshold `0.0457`, `2.3×` fewer FPs) | Template-initialized online tracker (use `templates_from_spikeinterface()` or `extract_templates_cold_start()`; offline GPU `Kilosort 4` / `DARTsort` / `RT-Sort` / `SpikeInterface` remain superior for dense de-novo discovery). Power models 28 nm MAC + local SRAM access (**`10 pJ/MAC`**, incl. Catmull-Rom spline & active-support patch-energy MACs) + `3 µW/ch` AFE/ADC; IBL 64-ch bank has 8 units (`128` extrapolated @ 1024 ch), so raw (`6.19 mW` / `10.53 mW`), linear `256u`-normalized, and quadratic density-bound (`est_power_mw_1024ch_256u_quad_bound_28nm`) figures are all reported. Static leakage, bandpass/CAR, spike comparator, and RF telemetry require post-layout RTL synthesis. `511.5 KB` is the analytical sparse `int16` template SRAM (`total_streaming_sram_kb_1024ch = 778.5 KB` adds the `256 KB` causal MAD ring + `11 KB` Vernier snapshots); host C11/Python uses dense `f32` arrays. |
| **3a** | **`NonlinearVolterraMoriZwanzig`** (`~95 ms` true QR-SVD CPU, `0` backprop, **`7.0 KB` `int64`-acc `Q1.15`**, adaptive bounds, zero-dead-zone `V/µV/Hz` affine & `U` scale-equivariant, optional `u_alphas` stim memory, vectorized `lfilter`) | • **DANDI 001603** All **5 Living Human Brain Organoids** (`HO1..HO6`, Sharf et al. 2022)<br>• **DANDI 000458** Allen Institute **Real Electrically Stimulated Cortex** (`U(t) ∈ {20, 50, 100 µA}`, `354` trials) | • **5-Organoid Mean 500 ms Unit $R^2$:** **`+0.2322`** (**true `int64`-acc `Q1.15` = `+0.2322`, `0.0000` loss in `6.99 KB`**) vs. Markov `+0.1632` and rollout-trained early-stopped `PyTorch GRU(48)` **`+0.2321`** (`3,722 ms`)<br>• **Real Stimulated Cortex (`U ≠ 0`, 280 ms rollout):** **`+0.0546`** (`Q1.15 = +0.0546`, `4.66 KB`) vs. `U = 0` blind ablation **`-0.0542`** (**`+0.1088` causal stim lift**) | Builds on Mori–Zwanzig projection, multi-timescale exponential (order-0 Laguerre) memory kernels (`alphas` on `Y`, optional `u_alphas` on `U`) + mean-field/diagonal 2nd-order Volterra features (Marmarelis 1993), and NG-RC (Gauthier et al. 2021). Uses condition-preserving thin QR+SVD (`_svd_ridge_factors`, never squaring `cond(X)`), scaling `O(T P^2 + P^3)` (ideal for `m ≤ ~60` organoid/MEA units). On denser organoids (`HO1, HO4, HO6`), `PyTorch GRU` retains a modest edge (`+0.015–0.034` $R^2$); on smooth continuous surface EEG (`DANDI 000458`), simple linear `Markov (U ≠ 0)` (`+0.0891`) slightly edges nonlinear `Volterra-MZ` (`+0.0546`). Q1.15 quantizes readout weights and `int16×int16→int64` MACs (Python rollout keeps state/activation in `float64`). |
| **3b** | **`GromovWassersteinOrganoidTransfer`** (default `anchor_method="fgw"`, exact `2×` Fréchet gradient, optional `"spectral_procrustes"`) | • **DANDI 000688** Miller Lab Monkey Chewie **TRUE Cross-Day Utah Array** (**Day 0 → +19, +29, +62 days apart!** `71 → 41/52` units, 0 simultaneous neurons)<br>• **DANDI 000626** Monkey G<br>• **DANDI 001603** Cross-Organoid (`HO1..HO6`, `0` anchors) | • **True Cross-Day Unseen Lower-Half Reaches (`DANDI 000688`):** `true_fgw` vs. `PCA-Procrustes (4D / 8D / 10D)` & `Naive`:<br>&nbsp;&nbsp;– Day +19: **`fgw 0.4480`** (`acc 0.2703`, beating all PCA acc!) vs. `4D 0.3254`, **`8D 0.4485`**, **`10D 0.4993`**<br>&nbsp;&nbsp;– Day +29: `fgw 0.4594` vs. `4D 0.4509`, **`8D 0.6540`**, **`10D 0.5780`**<br>&nbsp;&nbsp;– **Day +62 (2 months):** **`fgw 0.2579`** vs. `4D 0.1460`, `8D 0.1987`, `10D 0.1228`, `Naive -0.0462`<br>• **Monkey G (`000626`):** `fgw` reaches **`98.0%`** of ceiling (`16.4×` naive)<br>• **Unsupervised Cross-Organoid (`0` anchors):** hub-centrality rank `Spearman ρ = +0.869 – +0.985` across `HO1→HO3→HO4→HO6` (vs. chance `-0.02 ± 0.23`; degree-centrality no-GW baseline `0.823–0.994`, GW lift `+0.047 / -0.009 / +0.059`) | Transparent sweep shows higher-rank `PCA-Procrustes (8D/10D)` outperforms `true_fgw` on continuous velocity cosine at Day +19/+29, whereas `true_fgw` degrades more gracefully at Day +62; discrete 8-way unseen classification improves at Day +19 (`0.27`) but lags at Day +29/+62 (`0.12–0.14` vs `0.12–0.45` PCA) due to anchor-barycenter shrinkage. Cross-organoid hub transport primarily tests unsupervised graph-centrality preservation (not multi-dimensional functional task transfer). For chronic clinical iBCIs, neural-manifold methods (`NoMAD`, `POYO/POSSM`, `TCLA`) remain the primary SOTA; `true_fgw` is best positioned for zero-training, anchor-sparse, or unsupervised graph/organoid transfer. |
| **4** | **`generate_symplectic_trial_schedule`** & **`BiphasicPulseSpec`** | • Hardware protocol spec (`FinalSpark` / `CL1` / `MaxWell` / `PulsePal`)<br>• **Independent Biophysical Pre-Wetware Testbed** (`N=120` Izhikevich E/I + per-synapse 1.0–3.5 ms conduction delays + Bi & Poo STDP + 3D volume conduction, 5 seeds) | • **Hard-enforced electrochemical safety in code:** `≤ 1.5 µA`, `≤ 4.0 nC/phase` (McCreery), Shannon `k ≤ 1.5`, Cogan/Merrill **material CIC** (`Pt`, `PtIr`, `Au`, `TiN`, `Pt_black`, `SIROF`, `PEDOT_PSS`) with per-platform physical pad areas & auto `interphase_gap_us` (`CL1 0 µs`, `FinalSpark 33.33 µs`, `MaxWell 5.625×10⁻⁷ cm²` `Pt_black`), **ohmic voltage compliance** (`I · Z ≤ V_max`), optional **`max_pulse_rate_hz`** cap + charge-rate telemetry, `net_dc_charge_nc == 0.0`, configurable STDP phase-locking (default `+8 ms` LTP / `-8 ms` LTD)<br>• **Independent 5-seed biophysical pre-wetware check (noise-matched controls):** Symplectic closed loop (driven by Stage 3a `Volterra-MZ` forecast) shifts target preference **`+0.0557 ± 0.0282`** vs. energy-matched random-timing sham **`-0.0324 ± 0.0379`**, no-stim **`-0.0303 ± 0.0396`**, & pure anti-STDP **`-0.0205 ± 0.0477`** | Biophysical validation is **independent pre-wetware simulation**, NOT physical living wetware. Physical in-vitro closed-loop validation on live organoid hardware (`FinalSpark` / `CL1` / `MaxWell`) remains the next experimental milestone. |

### Extended `v0.2.0` Offline Pilot & SOTA Verification (Dec 31, 2026)

Reproducible via committed scripts in `scripts/` (full caveats in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)):

- **Stage 1 vs. `SMARTA+` & `10×` Upsampled 3-Stage `ERAASR` ([`scripts/upgrade1_stage1_rls_and_eraasr.py`](scripts/upgrade1_stage1_rls_and_eraasr.py)):** On **1,600 unmodified real ERAASR pulses** (0 injected spikes), `JointWarburgSparseEraser` (`1.87 ms` alg., `0.189 ms` compute) achieves **`23.65%`** `< 1.5 ms` ISI violations and **`0.5685`** spontaneous waveform cosine, and `StreamingWarburgRLSEraser` (**`0.333 ms` latency**, `0.533 ms` compute) achieves **`24.94%`** / **`0.5315`** — outperforming `SMARTA+` (`27.64%` / `0.4996` / `3.57 ms`), `10×` upsampled 3-stage offline `ERAASR` (`29.78%` / `0.3894` / `32.49 ms`), and `SALPA` (`31.30%` / `0.3674`). On a 25 kHz CL1-style fractional CPE tail (`t⁻⁰·⁶² cos`) + `1.4 ms` evoked spike, the dual-path hybrid (`0.48 ms` RLS reflex → Joint) reaches **`F1 = 0.9984`** (`1.0` recall, `0.8723` waveform cosine, `0.013` FP/pulse vs. `3 ms` blanking `F1 = 0.0`).
- **Cross-Culture Transfer on 11 Living Cortical Cultures (`DANDI 001611`) & Cross-Day Monkey Chewie (`DANDI 000688`) ([`scripts/polish2_fgw_gain_cal_32d.py`](scripts/polish2_fgw_gain_cal_32d.py), [`scripts/upgrade2_hard_tasks.py`](scripts/upgrade2_hard_tasks.py), [`scripts/upgrade2_reviewer_proof.py`](scripts/upgrade2_reviewer_proof.py)):** Zero-leakage few-shot tests show a sharp task-structure split — on **32-D continuous regression** (`DANDI 001611`, 1-scalar calibration), `fgw_gcal` beats `sup_gcal` on **`10/10` independent dishes (`p = 0.002`)** at `k=1` (`R² = 0.320` vs `0.160`) and `k=2` (`0.343` vs `0.274`), and `hyb_gcal` wins **`10/10` (`p = 0.002`)** at `k=1, 2, 4` and **`8/10` (`p = 0.0098`)** at `k=8`. On **unseen lower-half reach velocity** (`DANDI 000688`), `fgw` reaches `0.9225` (Day +29) and **`0.8384`** (Day +62) vs. `PCA-Procrustes 10D` (`0.7665` / `0.4967`). *Honest negative result:* on **4-class discrete** `DANDI 001611` classification, `hyb_fgw_sup` beats `PCA-16D` (`9–10/10` dishes) and time-bin/permutation controls, but does **not** significantly beat `sup_ridge` (`p = 0.13–0.98`).
- **Zero-Config Autonomous Online Sorting (`ephys_ops.AutonomousOnlineUnitManager`, [`ephys_ops/autonomous.py`](ephys_ops/autonomous.py) + [`scripts/upgrade4_autonomous_sorter_rigor.py`](scripts/upgrade4_autonomous_sorter_rigor.py)):** Promoted to a first-class Layer 2 API with a catastrophic-drift anchor guard, jump-safe birth confirmation, same-channel ghost rejection, and CI tests ([`tests/test_autonomous.py`](tests/test_autonomous.py)). Without offline Kilosort or GT templates, achieves **`F1 = 0.6874`** (`P = 0.7366`, `R = 0.6443`, **`0` oversplits**, `0.38%` ISI<1.5ms, **`13.73×` RT CPU**) on real `DANDI 000618 Boyden32c`; **`0.8114` Hungarian mean F1** (matching static cold-start `0.8114`, **`0` oversplits**) on drifting IBL Neuropixels 1.0 (`95 µm` stretch + jump); **`F1 = 0.9530`** (`P = 1.0`, `R = 0.9103`, **`0` oversplits**) on synthetic late-born `unit3`; and **`F1 = 0.6479`** (`P = 0.92`, `R = 0.50`, `0.0%` ISI viol, **`all8 = 0.7577`**, **`8/8` units, `0` oversplits**) on a real mid-stream newborn appearing at `t = 2.0 s` on drifting IBL. On a **58.1-min (`104.5M`-sample) continuous chronic stress test** ([`scripts/stress_test_chronic_autonomous.py`](scripts/stress_test_chronic_autonomous.py)), RSS stays flat (**`+0.43 MB`** Pass 2→9, `0` NaNs, `int64` verified past `19.89 h`) while tracking the same unit (`id=13`) from `F1 = 0.6874` → **`0.6976`** (`FP: 206 → 174`, `ISI: 0.38% → 0.13%` vs. `4.5σ` threshold `0.6003` / `687` FPs). **Verified on Kaggle Tesla T4 GPU** ([`scripts/kaggle_gpu_sota_benchmark.py`](scripts/kaggle_gpu_sota_benchmark.py)): beats offline **`Kilosort 4.1.7`** with drift ON (`0.6874` vs. `0.6131` @ `9/8` & `0.3757` @ `7/6`, **`0.38%` vs. `1.22–7.13%` ISI**), while `KS4` drift OFF (`nblocks=0`, `9/8`) edges it offline (`0.7396` vs. `0.7241` static / `0.6874` online, `1.38%` ISI, `~147 MB` mid-run VRAM). *(Upstream `braingeneers/braindance` `rt_sort.py` currently fails to import on `spikeinterface 0.106.2`.)*
- **`cl-sdk` Free-Tier Pilot ([`scripts/pilot_cl1_closed_loop.py`](scripts/pilot_cl1_closed_loop.py)):** Verifies all 4 preregistered arms live through `cl-sdk` (`p50 = 0.75–0.79 ms`, `p95 = 4.87 ms` vs. `10 ms` tick budget, `0.0 nC` quantized DC, `0` warnings). Live wetware plasticity remains pending paid Cortical Cloud / FinalSpark access.

---

## Ecosystem Integrations & Stateful Real-Time Streaming

`ephys-ops` keeps its core runtime dependencies strictly to **`numpy` + `scipy`**, while offering zero-mandatory-dependency adapters for standard lab toolchains:

- **Stateful Real-Time Chunk Streaming (`O(C · chunk_len)` memory, `int64` timestamps, `<1 ms` DMA-frame safe):** Both `ClosedLoopEphysFrontEnd` (with built-in `dc_init=True` causal `StreamingBandpassCAR`, `filter_templates_to_match=True` with optional `source_filtered_templates=True` all-pass phase matching, template-calibrated default `detect_thresh_uv=None`, consistent `fit_interior_forecaster(..., normalize=True)` scaling, in-range CL1-safe default stimulation electrodes, multi-chunk Stage 1 artifact-seam carry with spike-invariant raised-cosine seam clamping, `with` context-manager cleanup, and exact `bin_ms` rate accumulation) and `NonRigidFinnySorter` / `ZeroBulkFinnySorter` (`lut_mode="auto" | "finny_lut" | "asic_on_the_fly"`) expose `reset_stream()`, `close()`, and `process_chunk(chunk_ch_t)` backed by the persistent C11 `EphysSortStream` handle (`ephys_sort_stream_chunk[_asic]_i64_f32` + `ephys_sort_stream_drain_overflow_i64`), carrying drift state, refractory timestamps, vernier history with event-based streak backoff (`2→1→2→8` bursts), 128-sample per-channel causal MAD rings + single-scan `<1 ms` DMA partitioning & cross-chunk MUA flank suppression, peel-back ghost-free boundary tails, bounded 6 ms dense-burst splitting, and intra-/cross-chunk cross-band collision deduplication (no 19.88-hour 32-bit overflow on chronic 24/7 streams). See [`docs/REALTIME_RIGS.md`](docs/REALTIME_RIGS.md) for copy-paste SpikeGLX TCP, Open Ephys ZMQ/LSL, SpikeInterface, and wetware rig recipes.
- **2D / Staggered / Multi-Shank Probe Geometry in C11 & `ProbeInterface`:** [`ephys_ops/probe.py`](ephys_ops/probe.py) provides `ProbeGeometry` (`linear`, `neuropixels_1` with `20 µm` physical row spacing / `40 µm` per-column spacing, `neuropixels_2_4shank`, `grid_mea`, `from_probeinterface` honoring `device_channel_indices` & multi-probe `ProbeGroup` `probe_index`, `to_probeinterface`, per-shank `depth_band_masks(..., per_shank=True)`) accelerated directly in native C11 (`EphysProbeLayout2D`, `ephys_sort_band_ex_f32`, `ephys_sort_stream_create_ex`) with true non-uniform `C¹` Catmull-Rom column-wise depth interpolation (handles dropped/dead contacts and multi-shank Neuropixels 2.0 independent drift with zero cross-column smearing), `k≤12` dense-probe neighbor capping + active-support template correlation, and 2D/multi-polarity (`negative`/`positive`/`both`) cold-start template extraction.
- **Stateful & Batch Causal Bandpass + CAR:** `preprocess_bandpass_car(raw_ch_t, fs_hz=30_000.0)`, `match_templates_to_causal_filter(..., source_filtered=False|True)`, and `StreamingBandpassCAR(..., dc_init=True)` provide zero-lookahead `sosfilt` bandpass + median CAR with exact `zi` filter-state continuity across chunks (zero boundary ringing), pure all-pass phase matching for pre-filtered offline templates, and opposite-polarity primary-lobe OMP fallback for causal Butterworth overshoot spikes.
- **Picklable, µV-Scaled `SpikeInterface` Preprocessor & Kilosort4/Analyzer Template Bridge:** `remove_stim_artifacts_spikeinterface(recording, stim_pulse_starts)` returns a top-level picklable `spikeinterface.preprocessing.BasePreprocessor` when `spikeinterface` is installed (or a duck-typed `ArtifactErasedRecordingView` otherwise), applying channel gains/offsets in physical µV, rounding/clipping integer dtypes safely without wraparound, fetching full-probe channels when `spatial_common_mode=True`, dynamically expanding fetch padding for chunk-straddling pulses, and clamping overlapping high-rate ICMS trains (`IPI < window_samples`). `templates_from_spikeinterface()` bridges offline `SortingAnalyzer` / `WaveformExtractor` / Kilosort4 templates + `ProbeInterface` / multi-probe `ProbeGroup` / `get_channel_locations()` geometry directly into `NonRigidFinnySorter` / `ClosedLoopEphysFrontEnd`.
- **Hardware Stimulation Exporters, Safety Profiles & Native SDK Builders:** `PLATFORM_SAFETY_PROFILES` (`organoid_mea`, `cortical_labs_cl1`, `finalspark`, `maxwell` with `5.625×10⁻⁷ cm²` physical pad area, `icms_research`) auto-inherit compliant `interphase_gap_us`, pad areas, and electrode materials out of the box, paired with `export_pulses_cl1` (25 kHz, 3.0 nC cap, 20 µs grid, `0 µs` gap, post-quantization DC check, restricted ref channels `{0,4,7,56,63}` + strict `build_cl1_stim_designs`), `export_pulses_finalspark` + `build_finalspark_stim_params` (30 kHz Intan RHS `33.33 µs` sample grid, post-quantization DC balance check, 16-key static Intan `trigger_key` allocation, 5 s upload-settle metadata, and modern `neuroplatformv2.utils.schemas.StimParam` Pydantic construction), `export_pulses_maxwell` (20 kHz, supporting constant-current `mode="current"` @ `0.02 µA/LSB` and inverting `mode="voltage"` with `max_voltage_mv=1000.0` safety ceiling and `ohmic_voltage_approximation: True`, 32-unit cap + 3-DAC `{0,1,2}` collision-checked & zero-gap deduplicated `build_maxwell_sequence`), and `export_pulses_pulsepal` (4-channel `{1..4}` validation and `±10 V` external-isolator `Phase1Voltage`/`Phase2Voltage` conversion).

---

## Formal Memory Safety, Causality & Architectural Verification

Every C11 kernel, Python operator, and documentation claim is guarded by automated verification:

- **MSVC `/W4 /fsanitize=address /DEBUG` & Linux GCC/Clang `-fsanitize=address,undefined -Werror`:** Native C11 fuzzer ([`csrc/test_c11_asan.c`](csrc/test_c11_asan.c)) verified with **0 compiler warnings and 0 ASan memory/UB errors** across stack/heap transitions (`L = 1..1024`), `NaN`/`±Inf`/subnormals, dead channels, `max_spikes = 0/1/2/3` overflow bounds, batch sorters, and the stateful `EphysSortStream` C11 streaming API (both `finny_lut` and `asic_on_the_fly`).
- **Automated Test & Architecture Contract Suite ([`tests/`](tests/)):** Covers physics/algebraic invariants ([`tests/test_math_and_causality.py`](tests/test_math_and_causality.py)), end-to-end & C11/Python parity ([`tests/test_ephys_ops.py`](tests/test_ephys_ops.py)), and architectural layer boundary sensors, doc-constant parity (`10 pJ/MAC`), streaming continuity, 2D Neuropixels geometry, CIC/voltage compliance, and SpikeInterface/hardware exporters ([`tests/test_architecture_and_contracts.py`](tests/test_architecture_and_contracts.py)).
- **Cross-OS CI Matrix ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)):** Automates Windows MSVC (Release + ASan with MSVC ASan runtime DLL discovery), Linux GCC/Clang (Release + ASan/UBSan), macOS builds, real `SpikeInterface` + `ProbeInterface` integration roundtrips (`slice(None)` CM + `return_in_uV` + `to_dict`), native wheel packaging smoke tests, and compiler-free pure-Python fallback testing on Python 3.10 & 3.12.

---

## AI-Ready Codebase Architecture

This repository is structured for high-signal collaboration with both human researchers and AI coding agents (Anthropic, OpenAI, and Google best practices):

- **Entry-Point Maps:** [`AGENTS.md`](AGENTS.md) (concise universal entrypoint), [`CLAUDE.md`](CLAUDE.md) + path-scoped [`.claude/rules/`](.claude/rules/), and [`GEMINI.md`](GEMINI.md) + [`.geminiignore`](.geminiignore).
- **System & Invariant Specs:** [`ARCHITECTURE.md`](ARCHITECTURE.md) (strict one-way Layer 0 → 1 → 2 → 3 dependency graph, enforced by AST tests), [`docs/INVARIANTS.md`](docs/INVARIANTS.md), [`docs/TESTING.md`](docs/TESTING.md), [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md), and [`docs/REALTIME_RIGS.md`](docs/REALTIME_RIGS.md).
- **Clean Separation:** Core lean operators live in `ephys_ops/*.py`, while synthetic generators, baselines, and evaluators are isolated in [`ephys_ops/benchmarks/`](ephys_ops/benchmarks/) (with backward-compatible re-exports).

---

## Quickstart & Reproducing Every Benchmark

```bash
# Install locally in editable mode (core runtime deps: numpy + scipy only)
pip install -e ".[dev]"

# Optional extras for validation scripts or SpikeInterface/ProbeInterface adapters:
# pip install -e ".[dev,validation,integrations]"

# Verify CLI & end-to-end closed-loop front-end in 2 seconds
ephys-ops info
ephys-ops quickcheck

# Open the offline interactive real-data verification dashboard in your browser
ephys-ops demo

# Run full physics-invariant, causality, C11/Python parity, streaming, safety & architecture test suite
pytest -v tests/
```

```bash
# Core 4-dataset real validation (ERAASR 4 regimes, IBL CubicSpline + Lanczos-3 Finny & Zero-LUT ASIC, 5x DANDI 001603 organoids, DANDI 000626)
python scripts/validate_real_datasets.py --data-dir /path/to/frontier_real

# Extended real validation (unmodified ERAASR, DANDI 000618 paired patch-clamp Boyden32c & m26-cell1, DANDI 000458 stim U!=0, DANDI 000688 cross-day Day 0->+62 with 4D/8D/10D PCA sweep, cross-organoid)
python scripts/validate_extended_real_datasets.py --data-dir /path/to/frontier_real

# Independent multi-physics biophysical pre-wetware closed-loop vs. energy-matched sham & anti-STDP failure mode
python scripts/validate_biophysical_closed_loop.py --seeds 5 --trials 30

# Regenerate hero PNG, HD MP4, GIF, and offline interactive HTML5 dashboard from live runs
python scripts/build_real_data_demos.py --data-dir /path/to/frontier_real
```

---

## Hybrid Native Acceleration (C11/OpenMP + CUDA)

Each stage uses the right compute substrate — with automatic fallback to vectorized Python so `pip install -e .` works with zero compilers:

| Stage | Runtime Target | Native Source (`csrc/`) | Live Measured Performance (Windows x64 MSVC `/W4` `/openmp`) | Automatic Fallback |
| :---: | :--- | :--- | :--- | :--- |
| **1. Stim Artifact Erasure** | **Plain C11** (on-the-fly recurrence, `fs`-scaled curvature, OpenMP, ASan-clean, portable by default) | [`csrc/ephys_artifact.c`](csrc/ephys_artifact.c) | `0.77 ms` (64 ch) · `4.41 ms` (384 ch) · `10.68 ms` (1,024 ch) | Batched BLAS NumPy (`≤ 8.3×10⁻⁵ µV` parity) |
| **2. Drift-Proof Spike Sorting** | **Plain C11** (1D/2D/multi-shank Batch `_ex` + `int64` overflow-free Stateful `EphysSortStream`, parallel multi-band dispatch, incremental peak cache, 128-samp causal MAD ring + single-scan `<1 ms` DMA partition, `Finny-LUT` & **Zero-LUT ASIC**, ASan-clean) | [`csrc/ephys_sort.c`](csrc/ephys_sort.c) | 1D 64-ch: Finny-LUT **`39–43×` RT** (`5.46–6.19 mW`), Zero-LUT ASIC **`34–38×` RT** (`8.86–10.53 mW`, **`511.5 KB` tmpl / `778.5 KB` full SRAM est., `0 MB` LUT**)<br>32-ch Real Patch-Clamp (`Boyden32c`, drift-enabled): Finny-LUT **`5.45 mW`** (`89.2×` RT) · Zero-LUT ASIC **`9.52 mW`** (`66.1×` RT)<br>2D Staggered **384-ch Neuropixels 1.0 (256 units @ 12 Hz, 50 ms streaming chunks, CPU-only Zero-LUT ASIC)**: **`99.5%` recall @ `2.09–2.33×` RT (`drift=True`, max chunk `37.8 ms`) / `3.01–3.72×` RT (`drift=False`, max chunk `16.2 ms`)** | Bit-exact Python parity (spikes, drift & MAC power) |
| **3a. Organoid / Stim Forecaster** | **Python / BLAS** (vectorized `lfilter` Laguerre, condition-preserving thin QR+SVD, zero-dead-zone `Y` & `U` scale-equivariant, `int64`-acc Q1.15) | Stays in Python ([`ephys_ops/organoid.py`](ephys_ops/organoid.py)) | `~95 ms` mean fit (`72 ms` HO3) · `0.82 ms` 500 ms rollout · `7.0 KB` Q1.15 (`0.0000` loss) · exact `V / µV / z-score` & `A / µA` equivariance | — |
| **3b. Cross-Day / Cross-Organoid GW** | **NVIDIA CUDA** (true batched multi-restart `cublasSgemmStridedBatched` + 2D-grid shared-memory Sinkhorn, exact `2×` Fréchet gradient, `90-virtual` PTX forward-compat) | [`ephys_ops/gpu_gw.py`](ephys_ops/gpu_gw.py) + [`csrc/ephys_gw_cuda.cu`](csrc/ephys_gw_cuda.cu) | `2.6–5.2×` batched CPU PyTorch speedup (`float64` exact parity); CUDA auto-loaded if built (`nvcc` verification pending on NVIDIA GPU) | Batched PyTorch (`cuda` → `mps` → `cpu`) / NumPy |
| **4. Symplectic Stim Scheduler** | **Python** (hard safety-enforced: Shannon + McCreery + Cogan CIC + voltage compliance) | Stays in Python ([`ephys_ops/plasticity.py`](ephys_ops/plasticity.py)) | `~0.33 ms` per trial schedule | — |

### Building the Optional C11, ASan & CUDA Cores (Windows / Linux / macOS)

```bash
# Build Stage 1 + Stage 2 C11/OpenMP core and optionally stage shared library for wheel packaging
python scripts/build_native.py --stage-wheel

# Or invoke CMake directly (0 warnings under MSVC /W4 or GCC/Clang -Wall -Wextra)
cmake -S csrc -B csrc/build -DCMAKE_BUILD_TYPE=Release
cmake --build csrc/build --config Release

# Optional: build & run native C11 AddressSanitizer (+UBSan on Linux) fuzzer
cmake -S csrc -B csrc/build_asan -DCMAKE_BUILD_TYPE=Release -DEPHYS_OPS_ENABLE_ASAN=ON -DEPHYS_OPS_BUILD_TESTS=ON
cmake --build csrc/build_asan --config Release --target test_c11_asan

# Optional: also build Stage 3b native CUDA GW library on an NVIDIA GPU PC
cmake -S csrc -B csrc/build -DEPHYS_OPS_ENABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build csrc/build --config Release

# Verify C11 + Zero-LUT ASIC + parity across all 4 stages
python scripts/benchmark_rewrite.py
```

### Unified Python API (Batch & Stateful Streaming)

```python
import numpy as np
from ephys_ops import ClosedLoopEphysFrontEnd, ProbeGeometry

# 2D staggered Neuropixels geometry (or omit for 1D linear)
geom = ProbeGeometry.neuropixels_1(n_channels=32)

# templates: (n_units, n_channels, n_waveform_samples), raw_ch_t: (n_channels, n_samples) @ 30 kHz
frontend = ClosedLoopEphysFrontEnd(
    templates,
    probe=geom,
    n_depth_bands=2,
    detect_thresh_uv=85.0,
    lut_mode="asic_on_the_fly",
    electrode_material="TiN",
)

# Batch epoch mode
result = frontend.run_closed_loop_epoch(raw_ch_t, stim_pulse_starts=[4000, 18000, 32000])
print("Detected spikes:", len(result["detected_spikes"]))
print("Hardware budget:", result["budget"])

# Or true O(C * chunk_len) stateful real-time streaming mode
frontend.reset_stream()
for chunk in np.array_split(raw_ch_t, 10, axis=1):
    step = frontend.process_chunk(chunk)
```

---

## Upcoming Ecosystem Integrations (Q1 2027 Roadmap)

1. **Live `0-BP` Continual Decoder Plug-In ([`ephys-decode v0.2.0`](https://github.com/lun-lun-lun-lun/ephys-decode)):** Wire the FALCON EvalAI-verified, `< 1 mW`, `40×` real-time, drift-resistant `0-BP` neural decoder (`M2 #12 / 28`, `H1 #19 / 31`, `M1 #21 / 29`) directly downstream of `ClosedLoopEphysFrontEnd.process_chunk()` for end-to-end closed-loop spike extraction → continual decoding without GPU backpropagation.
2. **Dedicated `Thunderhead` `-Adaptive` `0-BP` Repo Cartridge ([`Thunderhead`](https://github.com/lun-lun-lun-lun/Thunderhead)):** Maintain a hot-swappable `ephys_ops.pt` rank-16 plastic cartridge via `AdaptiveCartridgeRuntime` (`scripts/run_adaptive_cartridge_cli.py`, `0.00 MB` resting GPU slow mirrors, bit-exact `0.00 pp` forgetting) so a local `W4` `Qwen3.5-2B/4B` assistant stays continuously synced to `ephys-ops` APIs and C11/RTL hardware logs.

---

## AI Assistance & Scientific Integrity Disclosure

AI coding and research assistants were used during software prototyping, benchmark orchestration, adversarial auditing, and documentation drafting. Every algorithm, hardware constraint, baseline comparator, C11/ASan harness, unit test, biophysical control, and real-data metric reported in this repository was executed, audited, and verified directly against the committed code and public experimental datasets by the author, who assumes full responsibility for all claims.

## Citation

```bibtex
@software{lewis2026ephysops,
  author       = {Lewis, Laeron},
  title        = {{ephys-ops: Zero-Training Operator-First Closed-Loop Front-End SDK for BCIs, Neuropixels, and Living Brain Organoids}},
  year         = {2026},
  month        = dec,
  publisher    = {GitHub / Zenodo},
  version      = {v0.2.2},
  license      = {Apache-2.0},
  url          = {https://github.com/lun-lun-lun-lun/ephys-ops}
}
```
