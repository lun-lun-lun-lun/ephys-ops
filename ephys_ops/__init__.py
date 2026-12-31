"""ephys-ops: Zero-Training Operator-First Closed-Loop BCI & Biocomputer Front-End SDK.

Unifies four zero-backprop, physics-first electrophysiology operators behind a single
hardware-budgeted streaming API:

  1. `ephys_ops.artifact`: Single-pulse closed-loop stimulation artifact erasure
     (`JointWarburgSparseEraser`, `BiphasicWarburgEraser`, `WarburgBernsteinEraser`).
  2. `ephys_ops.sorting`: 1D/2D drift-proof overlapping-spike sorting (batch & stateful streaming)
     (`NonRigidFinnySorter`, `ZeroBulkFinnySorter`, `preprocess_bandpass_car`, `extract_templates_cold_start`).
  3. `ephys_ops.organoid`: 3D living-organoid hidden-interior forecasting & cross-population transfer
     (`NonlinearVolterraMoriZwanzig`, `MoriZwanzigBoundaryOperator`, `GromovWassersteinOrganoidTransfer`).
  4. `ephys_ops.plasticity`: Safety-enforced charge-balanced biphasic symplectic MEA scheduler
     (`BiphasicPulseSpec`, `generate_symplectic_trial_schedule`, `compute_shannon_k`,
     `compute_charge_density_uc_cm2`, `ELECTRODE_MATERIAL_CIC_UC_CM2`).
  5. `ephys_ops.probe` & `ephys_ops.integrations`: 1D/2D `ProbeGeometry` (`ProbeInterface` interop),
     SpikeInterface artifact preprocessor, and CL1 / FinalSpark / MaxWell / PulsePal pulse exporters.
"""

from ._native import has_native_c11, has_native_c11_2d, has_native_c11_stream, has_native_cuda
from .artifact import (
    BiphasicWarburgEraser,
    JointWarburgSparseEraser,
    StimArtifactConfig,
    StreamingWarburgRLSEraser,
    WarburgBernsteinEraser,
    baseline_ema_template_online,
    baseline_eraasr_full_3stage,
    baseline_eraasr_upsampled_3stage,
    baseline_highpass_butter,
    baseline_salpa,
    baseline_smarta_online,
    baseline_smarta_plus_online,
)
from .autonomous import AutonomousOnlineUnitManager
from .gpu_gw import (
    detect_gw_device,
    entropic_gromov_wasserstein_gpu,
    sinkhorn_ot_gpu,
)
from .integrations import (
    CL1_MAX_AMP_UA,
    CL1_MAX_CHARGE_NC,
    CL1_RESTRICTED_CHANNELS,
    MAXWELL_DAC_CHANNELS,
    ArtifactErasedRecordingView,
    build_cl1_stim_designs,
    build_finalspark_stim_params,
    build_maxwell_sequence,
    export_pulses_cl1,
    export_pulses_finalspark,
    export_pulses_maxwell,
    export_pulses_pulsepal,
    remove_stim_artifacts_spikeinterface,
    templates_from_spikeinterface,
)
from .organoid import (
    GromovWassersteinOrganoidTransfer,
    MoriZwanzigBoundaryOperator,
    NonlinearVolterraMoriZwanzig,
    OrganoidSimConfig,
    entropic_gromov_wasserstein,
)
from .pipeline import ClosedLoopEphysFrontEnd, HardwareBudgetReport
from .plasticity import (
    DEFAULT_ELECTRODE_AREA_CM2,
    ELECTRODE_MATERIAL_CIC_UC_CM2,
    HARD_MAX_AMP_UA,
    HARD_MAX_CHARGE_PER_PHASE_NC,
    HARD_MAX_SHANNON_K,
    PLATFORM_SAFETY_PROFILES,
    BiphasicPulseSpec,
    compute_charge_density_uc_cm2,
    compute_shannon_k,
    generate_symplectic_trial_schedule,
)
from .probe import ProbeGeometry
from .sorting import (
    AFE_ADC_UW_PER_CH,
    PJ_PER_MAC_28NM,
    NonRigidFinnySorter,
    ProbeSimConfig,
    StreamingBandpassCAR,
    ZeroBulkFinnySorter,
    adapt_templates_ema,
    evaluate_spike_sorting,
    extract_templates_cold_start,
    match_templates_to_causal_filter,
    preprocess_bandpass_car,
    unit_health_report,
)

__version__ = "0.2.2"

__all__ = [
    "__version__",
    "has_native_c11",
    "has_native_c11_stream",
    "has_native_c11_2d",
    "has_native_cuda",
    "detect_gw_device",
    "entropic_gromov_wasserstein_gpu",
    "sinkhorn_ot_gpu",
    "ProbeGeometry",
    "BiphasicWarburgEraser",
    "JointWarburgSparseEraser",
    "StreamingWarburgRLSEraser",
    "StimArtifactConfig",
    "WarburgBernsteinEraser",
    "baseline_ema_template_online",
    "baseline_eraasr_full_3stage",
    "baseline_eraasr_upsampled_3stage",
    "baseline_highpass_butter",
    "baseline_salpa",
    "baseline_smarta_online",
    "baseline_smarta_plus_online",
    "PJ_PER_MAC_28NM",
    "AFE_ADC_UW_PER_CH",
    "NonRigidFinnySorter",
    "ProbeSimConfig",
    "StreamingBandpassCAR",
    "ZeroBulkFinnySorter",
    "adapt_templates_ema",
    "evaluate_spike_sorting",
    "extract_templates_cold_start",
    "match_templates_to_causal_filter",
    "preprocess_bandpass_car",
    "unit_health_report",
    "MoriZwanzigBoundaryOperator",
    "NonlinearVolterraMoriZwanzig",
    "GromovWassersteinOrganoidTransfer",
    "OrganoidSimConfig",
    "entropic_gromov_wasserstein",
    "DEFAULT_ELECTRODE_AREA_CM2",
    "ELECTRODE_MATERIAL_CIC_UC_CM2",
    "HARD_MAX_AMP_UA",
    "HARD_MAX_CHARGE_PER_PHASE_NC",
    "HARD_MAX_SHANNON_K",
    "PLATFORM_SAFETY_PROFILES",
    "BiphasicPulseSpec",
    "compute_charge_density_uc_cm2",
    "compute_shannon_k",
    "generate_symplectic_trial_schedule",
    "AutonomousOnlineUnitManager",
    "ClosedLoopEphysFrontEnd",
    "HardwareBudgetReport",
    "CL1_MAX_AMP_UA",
    "CL1_MAX_CHARGE_NC",
    "CL1_RESTRICTED_CHANNELS",
    "MAXWELL_DAC_CHANNELS",
    "ArtifactErasedRecordingView",
    "build_cl1_stim_designs",
    "build_finalspark_stim_params",
    "build_maxwell_sequence",
    "remove_stim_artifacts_spikeinterface",
    "templates_from_spikeinterface",
    "export_pulses_cl1",
    "export_pulses_finalspark",
    "export_pulses_maxwell",
    "export_pulses_pulsepal",
]
