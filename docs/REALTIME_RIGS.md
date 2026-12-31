# Real-Time Rig & Wetware Platform Integration Guide (`docs/REALTIME_RIGS.md`)

Production-ready integration patterns for connecting `ephys-ops` to late-2026 electrophysiology
acquisition rigs, SpikeInterface `v0.103–v0.106` pipelines, and commercial MEA / biocomputing hardware.

> **Array Orientation Contract:** Core `ephys-ops` operators (`artifact.py`, `sorting.py`, `pipeline.py`)
> expect C-contiguous **`(n_channels, n_samples)`** in microvolts (`uV`), whereas SpikeInterface,
> SpikeGLX, and Open Ephys stream **`(n_frames, n_channels)`**. Always transpose (`.T`) and scale raw
> `int16` ADC counts to `uV` before calling `process_chunk()`.

---

## 1. Offline Calibration (SpikeInterface `v0.103+` / Kilosort 4) → Real-Time Closed-Loop

Use Kilosort 4 or DARTsort offline via SpikeInterface to extract clean initial templates, then hand
them directly to `ClosedLoopEphysFrontEnd` with causal filter matching so zero-phase offline templates
match the causal real-time Butterworth stream (`cos > 0.99`):

```python
import spikeinterface.full as si
from ephys_ops import (
    ClosedLoopEphysFrontEnd,
    remove_stim_artifacts_spikeinterface,
    templates_from_spikeinterface,
)

# 1. Drop-in SpikeInterface BasePreprocessor for stimulation artifact removal
#    (handles chunk boundaries, return_in_uV / return_scaled, flat-top auto-desat, and dead-ch-resilient CM)
rec_clean = remove_stim_artifacts_spikeinterface(
    recording,
    stim_triggers,
    ms_after=2.6,
    ms_blank=None,              # per-channel auto-desaturation (OpenMP C11)
    rail_uv=None,               # zero-param flat-top ADC rail auto-detection (or set explicit rail in uV)
    spatial_common_mode=True,
    preserve_baseline=True,
)

# 2. Extract Kilosort 4 templates + ProbeGeometry and match to causal 300-6000 Hz IIR
#    (handles device_channel_indices, multi-probe ProbeGroups, NP 1.0 staggered, and NP 2.0 4-shank;
#     pass source_filtered=True if templates came from an already-bandpassed recording for pure all-pass phase matching!)
tmpls_uct, probe_geom, meta = templates_from_spikeinterface(
    sorting_analyzer,
    template_samples=31,
    causal_filter_fs_hz=30_000.0,
    source_filtered=True,
)

# 3. Initialize strictly causal real-time closed-loop front-end
frontend = ClosedLoopEphysFrontEnd(
    tmpls_uct,
    fs_hz=30_000.0,
    probe=probe_geom,           # automatic per-shank & 2D column-wise C11 drift tracking
    n_depth_bands=4,
    lut_mode="asic_on_the_fly", # 511.5 KB sparse int16 SRAM est. @ 1024 ch (or "finny_lut" on host CPU)
    apply_bandpass_car=True,
    filter_templates_to_match=False,  # already causal-matched above!
)
frontend.reset_stream()
```

For standard Neuropixels layouts without `probeinterface`:

```python
from ephys_ops import ProbeGeometry

np1 = ProbeGeometry.neuropixels_1(n_channels=384)                         # 4-col staggered, 20 um y-pitch
np2 = ProbeGeometry.neuropixels_2_4shank(n_channels=384, shank_pitch_um=250.0)  # 4 shanks x 96 ch, 15 um y-pitch
```

---

## 2. SpikeGLX Real-Time Streaming (TCP `HelloSGLX` / `FetchLatest`)

`ephys-ops` streaming maintains a causal 128-sample per-channel MAD ring buffer, so it operates stably
across both standard `10–50 ms` network packets AND ultra-low-latency `0.33–1.0 ms` (`10–30` sample)
DMA frames:

```python
import numpy as np

# Inside your SpikeGLX TCP polling loop (after connecting via sglx.c_sglx_connect):
#   raw_tc: int16 array of shape (n_frames, n_channels)
#   uv_per_bit: Imec gain (e.g., 2.34375 uV/bit @ AP gain 500 on NP 1.0)
raw_uv_ct = np.ascontiguousarray(raw_tc.T, dtype=np.float64) * uv_per_bit

step = frontend.process_chunk(
    raw_uv_ct,
    stim_pulse_starts=local_trig_offsets,  # sample offsets within this chunk
    sat_blank_samples=None,                # per-channel auto-desaturation
    rail_uv=None,                          # auto-detect hardware flat-top ADC rail (or explicit uV)
    max_amp_ua=1.2,
)
spikes_global = step["detected_spikes"]    # List[(int64_global_sample, unit_id)]
drift_um_ch_t = step["drift_field_um"]     # (n_channels, n_frames)
pulses = step["scheduled_pulses"]          # electrochemistry-verified BiphasicPulseSpec list
```

---

## 3. Open Ephys GUI / ONIX / Bonsai-rx (ZMQ / LSL)

```python
from ephys_ops import NonRigidFinnySorter, StreamingBandpassCAR, export_pulses_pulsepal

filt = StreamingBandpassCAR(fs_hz=30_000.0, low_hz=300.0, high_hz=6000.0, apply_car=True, dc_init=True)
sorter = NonRigidFinnySorter(tmpls_uct, fs_hz=30_000.0, probe=probe_geom, n_bands=4)
sorter.reset_stream()

# On each incoming ZMQ / LSL packet `packet_uv_ct` of shape (n_channels, n_chunk):
clean_bp = filt.process_chunk(packet_uv_ct)
out = sorter.process_chunk(clean_bp, use_native=True)

# Export scheduled feedback pulses for PulsePal v1/v2 (4-channel +/-10 V driving an external current isolator):
pulsepal_cmds = export_pulses_pulsepal(
    pulses,
    channel_map={1: 1, 9: 2, 17: 3},  # map logical MEA electrodes -> PulsePal channels {1..4}
    isolator_gain_ua_per_volt=10.0,   # e.g., 10 uA/V on A-M Systems 2200 / Digitimer DS4
    strict_hardware_check=True,
)
```

---

## 4. Commercial Wetware & HD-MEA Platform Exporters (December 2026 Specs)

All profiles automatically enforce Shannon `k <= 1.5`, McCreery `<= 4.0 nC/phase`, Cogan/Merrill material
CIC (`uC/cm^2`), net DC `< 1e-9 nC`, and platform-specific timing/pad defaults out of the box:

### Cortical Labs CL1 (`cl-sdk`, 25 kHz)
- Inherits `interphase_gap_us = 0.0` (exact 4-arg `cl.StimDesign`), `20 us` pulse-width grid, `<= 3.0 nC`,
  and rejects restricted reference/control channels `{0, 4, 7, 56, 63}`.

```python
from ephys_ops import generate_symplectic_trial_schedule, export_pulses_cl1, build_cl1_stim_designs

pulses, summary = generate_symplectic_trial_schedule(
    sensory_electrodes=[1, 2], target_pole_electrodes=[9, 10], wrong_pole_electrodes=[17, 18],
    error_mag=0.7, wrong_prob=0.5, max_amp_ua=1.2,
    platform_profile="cortical_labs_cl1",
)
cl1_payloads = export_pulses_cl1(pulses, strict_hardware_check=True)
# When `cl-sdk` is installed on CL1 host:
# stim_designs = build_cl1_stim_designs(pulses, strict_hardware_check=True)
```

### FinalSpark Neuroplatform (`neuroplatformv2` / Intan RHS, 30 kHz)
- Inherits `interphase_gap_us = 33.333333 us` (1 exact 30 kHz sample), validates `<= 4.0 nC` and
  post-quantization DC balance, assigns static Intan `trigger_key` slots (`0..15`), constructs
  modern Pydantic `neuroplatformv2.utils.schemas.StimParam` objects, and flags the mandatory 5 s
  Intan RHS post-upload settle time (`FINALSPARK_POST_UPLOAD_WAIT_S` — fast `<1 s` closed-loop
  trials must pre-quantize waveforms into `<= 16` static trigger keys rather than re-uploading online).

```python
from ephys_ops import export_pulses_finalspark, build_finalspark_stim_params

pulses, _ = generate_symplectic_trial_schedule(
    [1, 2], [9, 10], [17, 18], 0.7, 0.5, max_amp_ua=1.2,
    platform_profile="finalspark",
)
fs_payloads = export_pulses_finalspark(pulses, strict_hardware_check=True)
# When `neuroplatformv2` is installed:
# stim_params = build_finalspark_stim_params(pulses, strict_hardware_check=True)
```

### MaxWell Biosystems MaxOne / MaxTwo (`maxlab`, 20 kHz, `50 us/sample`)
- Inherits `Pt_black` (`1000 uC/cm^2`) and physical `7.5 x 7.5 um` (`5.625e-7 cm^2`) pad area.
- **Mode selection:** `mode="current"` (`dac_lsb_ua=0.02`, default for `export_pulses_maxwell` and
  `build_maxwell_sequence`) provides exact constant-current charge control when stimulation units
  are configured in current mode with matching LSB calibration; for standard MaxLab Live setups
  initialized with `StimulationUnit(...).set_voltage_mode()`, pass `mode="voltage"` and query
  `dac_lsb_mv=maxlab.util.query_DAC_lsb_mV()` (`~2.93 mV/LSB`), which uses a first-order ohmic
  `V = I * Z` approximation (annotated with `ohmic_voltage_approximation: True`), enforces
  `max_voltage_mv=1000.0` (`600.0` for MaxOne+), and emits inverting DAC codes (`512 + offset`
  cathodic, `512 - offset` anodic).

```python
from ephys_ops import export_pulses_maxwell, build_maxwell_sequence

pulses, _ = generate_symplectic_trial_schedule(
    [10, 11], [20, 21], [30, 31], 0.7, 0.5, max_amp_ua=1.2,
    platform_profile="maxwell",
)
mx_cur = export_pulses_maxwell(pulses, mode="current", dac_lsb_ua=0.02, strict_hardware_check=True)
# Multi-DAC routing across MaxWell DACs {0, 1, 2} with collision detection (requires `maxlab`):
# seq = build_maxwell_sequence(pulses, mode="current", electrode_to_dac={10:0, 11:0, 20:1, 21:1, 30:2, 31:2})
```

---

## 5. Closed-Loop Forecaster Normalization & Stimulation Impulse Memory (`Stage 3a`)

- **Stimulation Laguerre memory (`u_alphas`):** Pass `u_alphas=(0.55, 0.85)` to `NonlinearVolterraMoriZwanzig`
  when modeling evoked post-stimulus synaptic dynamics driven by sparse stimulation pulses `U(t)`.
- **Forecaster rate scaling:** `ClosedLoopEphysFrontEnd.fit_interior_forecaster(rate_trials, normalize=True)`
  automatically stores `_rate_mu`/`_rate_sd` and applies consistent z-scoring inside `process_chunk()` and
  `run_closed_loop_epoch()` (pass `normalize=False` to train and predict directly in raw Hz/counts).
- **STDP timing tuning:** Override `ltp_delay_ms`, `ltd_lead_ms`, `pulse_interval_ms`, and
  `electrode_stagger_ms` in `generate_symplectic_trial_schedule()` to match measured organoid conduction
  latencies (defaults: `+8 / -8 ms` @ `40 Hz`).

---

## 6. Embedded MCU / ASIC Porting Checklist

| Stage | Embedded Constraint | `ephys-ops` Support |
| :--- | :--- | :--- |
| **Stage 1** | `cond(A^T A + R) ~ 1.34e6` on short 56-sample (`1.87 ms`) windows | Accumulate `(n_modes+1)^2` normal matrix in `float64` (`648 B` for 8 modes, see `memory_breakdown_bytes()["normal_eq_f64_bytes"]`) or Givens QR; configure `EPHYS_STACK_MAX_L` for stack sizing (`492 B` persistent state). Pass `ringing_freqs_hz=(...)` when hardware filters exhibit underdamped ringing. |
| **Stage 2** | Implant SRAM budget `< 1 MB` @ 1,024 ch | Use `lut_mode="asic_on_the_fly"` (`511.5 KB` sparse `int16` template SRAM; `778.5 KB` total streaming SRAM incl. `256 KB` causal MAD ring + `11 KB` Vernier snapshots @ 1,024 ch, 256 u, `tw=31`) with on-the-fly Catmull-Rom interpolation (`ephys_sort_stream_chunk_asic_i64_f32`). |
| **Stage 3a** | Integer-only DSP / ARM Cortex-M | Export via `quantize_weights_q15()` (`int16 x int16 -> int64` CMSIS-DSP `q63_t` accumulate; `< 1e-4` relative error up to `d_f = 2048`; includes `y_offset`, `y_scale`, `u_scale`, `clip_lo_work`, `clip_hi_work`, `alphas`, `u_alphas`, `nonlin_scale`, `pole_mode`). |
