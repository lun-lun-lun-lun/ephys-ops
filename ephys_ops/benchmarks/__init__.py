"""Benchmark simulators, baselines, and evaluators (`ephys_ops.benchmarks`).

Kept strictly separate from core production operators (`artifact`, `sorting`, `organoid`,
`plasticity`, `pipeline`) so AI coding agents and library users can inspect core algorithms
without wading through synthetic testbed code. All historical top-level re-exports in
`ephys_ops.artifact`, `ephys_ops.sorting`, and `ephys_ops.organoid` remain intact.
"""

from .artifact_sim import (
    StimArtifactConfig,
    baseline_ema_template_online,
    baseline_eraasr_full_3stage,
    baseline_eraasr_pca,
    baseline_highpass_butter,
    baseline_median_template,
    baseline_salpa,
    baseline_smarta_online,
    detect_spikes_mad,
    evaluate_artifact_removal,
    generate_pink_noise,
    make_biphasic_spike,
    run_stim_artifact_benchmark,
    simulate_closed_loop_stim_dataset,
)
from .organoid_sim import (
    OrganoidSimConfig,
    _create_3d_organoid,
    _r2_score,
    run_organoid_mz_gw_benchmark,
    simulate_organoid_rollout,
)
from .sorting_sim import (
    ProbeSimConfig,
    evaluate_spike_sorting,
    run_finny_sort_benchmark,
    simulate_drifting_overlapping_probe,
)

__all__ = [
    "StimArtifactConfig",
    "make_biphasic_spike",
    "generate_pink_noise",
    "simulate_closed_loop_stim_dataset",
    "baseline_highpass_butter",
    "baseline_salpa",
    "baseline_median_template",
    "baseline_eraasr_pca",
    "baseline_ema_template_online",
    "baseline_smarta_online",
    "baseline_eraasr_full_3stage",
    "detect_spikes_mad",
    "evaluate_artifact_removal",
    "run_stim_artifact_benchmark",
    "ProbeSimConfig",
    "simulate_drifting_overlapping_probe",
    "evaluate_spike_sorting",
    "run_finny_sort_benchmark",
    "OrganoidSimConfig",
    "simulate_organoid_rollout",
    "run_organoid_mz_gw_benchmark",
]
