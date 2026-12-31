"""Stage 3b GPU Backend: Native CUDA + Batched PyTorch (CUDA / Apple Metal MPS) Entropic GW.

Accelerates cross-organoid & chronic high-density multi-electrode array (500-4,096 ch MaxWell /
Neuropixels cross-day) manifold alignment:
  1. If compiled `ephys_ops_cuda.{dll,so,dylib}` is present and `device in ("auto", "cuda")`,
     dispatches directly to native `csrc/ephys_gw_cuda.cu` (zero PyTorch dependency).
  2. Otherwise runs batched PyTorch across all `n_restarts` in parallel on `cuda` -> `mps` -> `cpu`
     (using `float32` on GPU/MPS and `float64` on CPU for exact parity with NumPy).
  3. If PyTorch is not installed, falls back cleanly to pure-NumPy `entropic_gromov_wasserstein`.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ._native import has_native_cuda, native_gw_solve_cuda_f32

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def detect_gw_device(preferred: str = "auto") -> str:
    """Select best accelerator for Stage 3b GW transfer: `cuda` -> `mps` -> `cpu`."""
    pref = preferred.lower().strip()
    if pref == "cpu":
        return "cpu"
    if pref == "cuda":
        if has_native_cuda() or (torch is not None and torch.cuda.is_available()):
            return "cuda"
        return "cpu"
    if pref in ("mps", "metal"):
        has_mps = bool(torch is not None and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        return "mps" if has_mps else "cpu"
    if has_native_cuda() or (torch is not None and torch.cuda.is_available()):
        return "cuda"
    if torch is not None and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _sinkhorn_log_batched(
    cost: "torch.Tensor",
    log_p: "torch.Tensor",
    log_q: "torch.Tensor",
    eps: float,
    n_iters: int = 60,
) -> "torch.Tensor":
    """Batched log-domain Sinkhorn on shape `(R, m_a, m_b)` with zero host syncs."""
    K = -cost / max(1e-6, float(eps))
    R, m_a, m_b = K.shape
    u = torch.zeros((R, m_a), device=K.device, dtype=K.dtype)
    v = torch.zeros((R, m_b), device=K.device, dtype=K.dtype)
    lp = log_p.unsqueeze(0)
    lq = log_q.unsqueeze(0)
    for _ in range(n_iters):
        u = lp - torch.logsumexp(K + v.unsqueeze(1), dim=2)
        v = lq - torch.logsumexp(K + u.unsqueeze(2), dim=1)
    return torch.exp(K + u.unsqueeze(2) + v.unsqueeze(1))


@torch.no_grad() if torch is not None else (lambda f: f)
def entropic_gromov_wasserstein_gpu(
    D_a: np.ndarray,
    D_b: np.ndarray,
    eps: float = 0.025,
    n_outer: int = 45,
    n_restarts: int = 16,
    seed: int = 0,
    anchor_cost: Optional[np.ndarray] = None,
    anchor_weight: float = 0.0,
    device: str = "auto",
    n_sinkhorn: int = 120,
    use_native_cuda: bool = True,
) -> Tuple[np.ndarray, float]:
    """Solve Fused Entropic Gromov-Wasserstein (FGW) in parallel across restarts on CUDA / MPS / CPU."""
    pref = device.lower().strip()
    if use_native_cuda and pref in ("auto", "cuda") and has_native_cuda():
        c_res = native_gw_solve_cuda_f32(
            D_a,
            D_b,
            eps=eps,
            n_outer=n_outer,
            n_sinkhorn=n_sinkhorn,
            n_restarts=n_restarts,
            seed=seed,
            anchor_cost=anchor_cost,
            anchor_weight=anchor_weight,
        )
        if c_res is not None:
            return c_res

    if torch is None:
        from .organoid import entropic_gromov_wasserstein

        return entropic_gromov_wasserstein(
            D_a, D_b, eps=eps, n_outer=n_outer, n_restarts=n_restarts,
            seed=seed, anchor_cost=anchor_cost, anchor_weight=anchor_weight,
        )

    dev_str = detect_gw_device(device)
    if dev_str == "cuda" and not torch.cuda.is_available():
        dev_str = "cpu"
    dev = torch.device(dev_str)
    # float32 on GPU/MPS (TensorCores / Metal native); exact float64 on CPU for NumPy parity!
    dtype = torch.float32 if dev_str in ("cuda", "mps") else torch.float64
    np_dtype = np.float32 if dtype == torch.float32 else np.float64

    m_a, m_b = int(D_a.shape[0]), int(D_b.shape[0])
    R = max(1, int(n_restarts))

    Da_t = torch.tensor(np.ascontiguousarray(D_a, dtype=np_dtype), device=dev, dtype=dtype)
    Db_t = torch.tensor(np.ascontiguousarray(D_b, dtype=np_dtype), device=dev, dtype=dtype)
    p = torch.full((m_a,), 1.0 / float(m_a), device=dev, dtype=dtype)
    q = torch.full((m_b,), 1.0 / float(m_b), device=dev, dtype=dtype)
    log_p = torch.log(p)
    log_q = torch.log(q)

    const_c = ((Da_t * Da_t) @ p).unsqueeze(1) + ((Db_t * Db_t) @ q).unsqueeze(0)
    const_c_b = const_c.unsqueeze(0)

    has_anc = anchor_cost is not None and anchor_weight > 0.0
    anc_b: Optional[torch.Tensor] = None
    if has_anc:
        anc_t = torch.tensor(np.ascontiguousarray(anchor_cost, dtype=np_dtype), device=dev, dtype=dtype)
        anc_b = anc_t.unsqueeze(0)

    rng = np.random.default_rng(seed)
    init_costs = rng.uniform(0.0, 1.0, size=(R, m_a, m_b)).astype(np_dtype)
    init_c_t = torch.tensor(init_costs, device=dev, dtype=dtype)
    if has_anc and anc_b is not None:
        init_c_t = 0.25 * init_c_t + anc_b
    T = _sinkhorn_log_batched(init_c_t, log_p, log_q, eps=0.12, n_iters=30)

    if has_anc and anc_b is not None:
        T[0] = _sinkhorn_log_batched(anc_b, log_p, log_q, eps=0.08, n_iters=40)[0]
    if R >= 2:
        T[1] = torch.outer(p, q)
    elif not has_anc:
        T[0] = torch.outer(p, q)

    Db_T = Db_t.T
    for _ in range(n_outer):
        # Exact Fréchet gradient of GW(T) + anchor_weight * <A, T> (matches NumPy & CUDA)
        M = 2.0 * (const_c_b - 2.0 * torch.matmul(torch.matmul(Da_t, T), Db_T))
        if has_anc and anc_b is not None:
            M = M + float(anchor_weight) * anc_b
        T_new = _sinkhorn_log_batched(M, log_p, log_q, eps=eps, n_iters=n_sinkhorn)
        T = 0.65 * T_new + 0.35 * T

    L_final = const_c_b - 2.0 * torch.matmul(torch.matmul(Da_t, T), Db_T)
    losses = torch.sum(L_final * T, dim=(1, 2))
    if has_anc and anc_b is not None:
        losses = losses + float(anchor_weight) * torch.sum(anc_b * T, dim=(1, 2))

    best_r = int(torch.argmin(losses).item())
    best_T = T[best_r].cpu().numpy().astype(np.float64)
    best_loss = float(losses[best_r].item())
    return best_T, best_loss


@torch.no_grad() if torch is not None else (lambda f: f)
def sinkhorn_ot_gpu(
    cost: np.ndarray,
    eps: float = 0.025,
    n_iters: int = 100,
    device: str = "auto",
) -> Tuple[np.ndarray, float]:
    """GPU-accelerated Entropic Optimal Transport for Spectral-GW aligned embeddings."""
    if torch is None:
        from .organoid import _sinkhorn_log

        m_a, m_b = cost.shape
        p = np.full(m_a, 1.0 / m_a, dtype=np.float64)
        q = np.full(m_b, 1.0 / m_b, dtype=np.float64)
        T = _sinkhorn_log(cost, p, q, eps=eps, n_iters=n_iters)
        return T, float(np.sum(cost * T))

    dev_str = detect_gw_device(device)
    if dev_str == "cuda" and not torch.cuda.is_available():
        dev_str = "cpu"
    dev = torch.device(dev_str)
    dtype = torch.float32 if dev_str in ("cuda", "mps") else torch.float64
    np_dtype = np.float32 if dtype == torch.float32 else np.float64

    m_a, m_b = int(cost.shape[0]), int(cost.shape[1])
    c_t = torch.tensor(np.ascontiguousarray(cost, dtype=np_dtype), device=dev, dtype=dtype).unsqueeze(0)
    log_p = torch.full((m_a,), -float(np.log(m_a)), device=dev, dtype=dtype)
    log_q = torch.full((m_b,), -float(np.log(m_b)), device=dev, dtype=dtype)
    T_t = _sinkhorn_log_batched(c_t, log_p, log_q, eps=eps, n_iters=n_iters)[0]
    loss = float(torch.sum(c_t[0] * T_t).item())
    return T_t.cpu().numpy().astype(np.float64), loss
