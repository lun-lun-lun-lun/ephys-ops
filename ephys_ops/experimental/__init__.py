"""Experimental Cross-Population / Cross-Organoid Optimal Transport (`ephys_ops.experimental`).

Hosts `GromovWassersteinOrganoidTransfer`, `entropic_gromov_wasserstein`, and GPU Sinkhorn
utilities cleanly separated from the core clinical BCI / wetware closed-loop front-end.
All symbols remain re-exported from `ephys_ops.organoid` and `ephys_ops` for 100% backward compatibility.
"""

from ..gpu_gw import detect_gw_device, entropic_gromov_wasserstein_gpu, sinkhorn_ot_gpu
from ..organoid import GromovWassersteinOrganoidTransfer, entropic_gromov_wasserstein

__all__ = [
    "GromovWassersteinOrganoidTransfer",
    "entropic_gromov_wasserstein",
    "detect_gw_device",
    "entropic_gromov_wasserstein_gpu",
    "sinkhorn_ot_gpu",
]
