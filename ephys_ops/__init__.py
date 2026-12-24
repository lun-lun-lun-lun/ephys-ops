"""ephys-ops: Zero-Training Operator-First Closed-Loop BCI & Biocomputer Front-End SDK.

Unifies four zero-backprop, physics-first electrophysiology operators behind a single
hardware-budgeted streaming API:

  1. `ephys_ops.artifact`: Sub-millisecond closed-loop stimulation artifact erasure
     (`JointWarburgSparseEraser`, `BiphasicWarburgEraser`, `WarburgBernsteinEraser`,
     `492 B` SRAM, zero training).
  2. `ephys_ops.sorting`: `<15 mW` non-rigid drift-proof overlapping-spike sorting
     (`NonRigidFinnySorter`, `ZeroBulkFinnySorter`, `2.18 mW` @ `1,024` ch).
  3. `ephys_ops.organoid`: 3D living-organoid hidden-interior forecasting & zero-shot
     cross-population transfer (`NonlinearVolterraMoriZwanzig`, `MoriZwanzigBoundaryOperator`,
     `GromovWassersteinOrganoidTransfer`).
  4. `ephys_ops.plasticity`: Charge-balanced biphasic symplectic MEA stimulation scheduler
     (`BiphasicPulseSpec`, `generate_symplectic_trial_schedule`).
  5. `ephys_ops.pipeline`: Unified `ClosedLoopEphysFrontEnd` chaining Stages 1 -> 2 -> 3 -> 4
     with automatic SRAM, power (`mW` @ `1,024` ch), and charge-balance safety telemetry.
"""

from ._native import has_native_c11
from .artifact import (
    BiphasicWarburgEraser,
    JointWarburgSparseEraser,
    StimArtifactConfig,
    WarburgBernsteinEraser,
    baseline_eraasr_full_3stage,
    baseline_highpass_butter,
    baseline_salpa,
    baseline_smarta_online,
)
from .gpu_gw import (
    detect_gw_device,
    entropic_gromov_wasserstein_gpu,
    sinkhorn_ot_gpu,
)
from .organoid import (
    GromovWassersteinOrganoidTransfer,
    MoriZwanzigBoundaryOperator,
    NonlinearVolterraMoriZwanzig,
    OrganoidSimConfig,
    entropic_gromov_wasserstein,
)
from .pipeline import ClosedLoopEphysFrontEnd, HardwareBudgetReport
from .plasticity import BiphasicPulseSpec, generate_symplectic_trial_schedule
from .sorting import (
    NonRigidFinnySorter,
    ProbeSimConfig,
    ZeroBulkFinnySorter,
    evaluate_spike_sorting,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "has_native_c11",
    "detect_gw_device",
    "entropic_gromov_wasserstein_gpu",
    "sinkhorn_ot_gpu",
    "BiphasicWarburgEraser",
    "JointWarburgSparseEraser",
    "StimArtifactConfig",
    "WarburgBernsteinEraser",
    "baseline_eraasr_full_3stage",
    "baseline_highpass_butter",
    "baseline_salpa",
    "baseline_smarta_online",
    "NonRigidFinnySorter",
    "ProbeSimConfig",
    "ZeroBulkFinnySorter",
    "evaluate_spike_sorting",
    "MoriZwanzigBoundaryOperator",
    "NonlinearVolterraMoriZwanzig",
    "GromovWassersteinOrganoidTransfer",
    "OrganoidSimConfig",
    "entropic_gromov_wasserstein",
    "BiphasicPulseSpec",
    "generate_symplectic_trial_schedule",
    "ClosedLoopEphysFrontEnd",
    "HardwareBudgetReport",
]
