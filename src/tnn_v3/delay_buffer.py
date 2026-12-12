"""
Differentiable 3D Distance-Dependent Conduction Delay Ring Buffer (TNN v3)
==========================================================================
Implements Section 2.1 of Project TNN v3:
  - Fixed-shape ring buffer E(t) in (B, L_buf, N, d_h) (zero extra params,
    100% torch.cuda.CUDAGraph compatible).
  - Bounded finite conduction speed c_0 in (0.55, 2.20) modulated by sender
    3D cell volume (myelination of 8-cell hubs).
  - Exact 2-tap linear temporal interpolation for active receiver slice (B, k, N),
    O(1) in L_buf, preserving direct spatial-timing gradients dL / dp_i.
  - Lightweight scalar wavefront arrival preview O(N^2) scalars for true
    arrival-triggered O(k) active-set selection.
"""
from typing import Tuple

import torch
import torch.nn.functional as F


def pairwise_dist(p_rec: torch.Tensor, p_all: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Smooth differentiable Euclidean distance d_{ij} of shape (B, k, N)."""
    diff = p_rec.unsqueeze(2) - p_all.unsqueeze(1)
    return torch.sqrt(diff.pow(2).sum(dim=-1) + eps)


def conduction_speed(
    raw_speed: torch.Tensor,
    myelin_gain: torch.Tensor,
    r_all: torch.Tensor,
) -> torch.Tensor:
    """Bounded finite conduction speed c_j(t) per sender element, shape (B, N)."""
    c0 = 0.55 + 1.65 * torch.sigmoid(raw_speed)
    vol = r_all[..., 0] * r_all[..., 1] * r_all[..., 2]
    myelin = 1.0 + 0.30 * torch.tanh(myelin_gain) * torch.tanh((vol - 1.0) / 7.0)
    return (c0 * myelin).clamp(min=0.35)


def compute_delays(
    p_rec: torch.Tensor,
    p_all: torch.Tensor,
    r_all: torch.Tensor,
    raw_speed: torch.Tensor,
    myelin_gain: torch.Tensor,
    l_buf: int,
    enable_delay: bool = True,
    scramble_delay: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute pairwise Euclidean distance d_ij and continuous conduction delay
    delta_ij in [0, l_buf - 1.001], shape (B, k, N).
    """
    d_ij = pairwise_dist(p_rec, p_all)
    if not enable_delay:
        return d_ij, torch.zeros_like(d_ij)
    c_j = conduction_speed(raw_speed, myelin_gain, r_all)
    delta = (d_ij / c_j.unsqueeze(1)).clamp(0.0, float(l_buf) - 1.001)
    delta = torch.nan_to_num(delta, nan=0.0, posinf=float(l_buf) - 1.001, neginf=0.0)
    if scramble_delay:
        # Exp 19 causal ablation: destroy pairwise geometry-timing alignment while
        # preserving mean delay magnitude.
        delta = delta.mean(dim=(1, 2), keepdim=True).detach().expand_as(delta)
    return d_ij, delta


def preview_arrival_energy(
    energy_ring: torch.Tensor,
    p_all: torch.Tensor,
    r_all: torch.Tensor,
    adj: torch.Tensor,
    raw_speed: torch.Tensor,
    myelin_gain: torch.Tensor,
    arange_n: torch.Tensor,
    enable_delay: bool = True,
    scramble_delay: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Lightweight scalar wavefront preview O(N^2) scalars -> arriving wave energy (B, N)
    and full pairwise delay matrix delta_full (B, N, N).
    """
    B, l_buf, N = energy_ring.shape
    _, delta_full = compute_delays(
        p_all, p_all, r_all, raw_speed, myelin_gain, l_buf,
        enable_delay=enable_delay, scramble_delay=scramble_delay,
    )
    tau0 = delta_full.floor().long().clamp(0, l_buf - 2)
    alpha = delta_full - tau0.to(energy_ring.dtype)

    e_flat = energy_ring.reshape(B, l_buf * N)
    flat0 = (tau0 * N + arange_n).reshape(B, N * N)
    e0 = torch.gather(e_flat, 1, flat0).view(B, N, N)
    e1 = torch.gather(e_flat, 1, flat0 + N).view(B, N, N)

    deg = adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
    adj_norm = adj / deg.sqrt()
    arr_e = (adj_norm * ((1.0 - alpha) * e0 + alpha * e1)).sum(dim=-1)
    return arr_e, delta_full


def read_delayed_waves(
    ring: torch.Tensor,
    adj_rows_norm: torch.Tensor,
    delta: torch.Tensor,
    arange_n: torch.Tensor,
    chunk_k: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact 2-tap linear-interpolated readout from fixed-shape ring buffer (B, L_buf, N, d_h)
    for active receiver rows (B, k, N).

    Splits arrived waves into:
      - arr_near (B, k, d_h): short-delay arrivals (delta < 1.5 microsteps)
      - arr_far  (B, k, d_h): long-delay in-flight waves (delta >= 1.5 microsteps)

    Uses static integer chunking over k so memory stays bounded even at N=512 while
    remaining 100% compatible with torch.cuda.CUDAGraph.
    """
    B, l_buf, N, d_h = ring.shape
    k = delta.shape[1]
    tau0 = delta.floor().long().clamp(0, l_buf - 2)
    alpha = delta - tau0.to(ring.dtype)
    ring_flat = ring.reshape(B, l_buf * N, d_h)

    if k <= chunk_k:
        flat0 = (tau0 * N + arange_n).reshape(B, k * N)
        m0 = torch.gather(ring_flat, 1, flat0.unsqueeze(-1).expand(-1, -1, d_h)).view(B, k, N, d_h)
        m1 = torch.gather(ring_flat, 1, (flat0 + N).unsqueeze(-1).expand(-1, -1, d_h)).view(B, k, N, d_h)
        interp = (1.0 - alpha).unsqueeze(-1) * m0 + alpha.unsqueeze(-1) * m1
        near_m = (delta < 1.5).to(ring.dtype)
        arr_near = ((adj_rows_norm * near_m).unsqueeze(-1) * interp).sum(dim=2)
        arr_far = ((adj_rows_norm * (1.0 - near_m)).unsqueeze(-1) * interp).sum(dim=2)
        return arr_near, arr_far

    nears, fars = [], []
    for s in range(0, k, chunk_k):
        e = min(k, s + chunk_k)
        kc = e - s
        t0_c = tau0[:, s:e, :]
        al_c = alpha[:, s:e, :]
        dl_c = delta[:, s:e, :]
        ar_c = adj_rows_norm[:, s:e, :]
        flat0 = (t0_c * N + arange_n).reshape(B, kc * N)
        m0 = torch.gather(ring_flat, 1, flat0.unsqueeze(-1).expand(-1, -1, d_h)).view(B, kc, N, d_h)
        m1 = torch.gather(ring_flat, 1, (flat0 + N).unsqueeze(-1).expand(-1, -1, d_h)).view(B, kc, N, d_h)
        interp = (1.0 - al_c).unsqueeze(-1) * m0 + al_c.unsqueeze(-1) * m1
        near_m = (dl_c < 1.5).to(ring.dtype)
        nears.append(((ar_c * near_m).unsqueeze(-1) * interp).sum(dim=2))
        fars.append(((ar_c * (1.0 - near_m)).unsqueeze(-1) * interp).sum(dim=2))
    return torch.cat(nears, dim=1), torch.cat(fars, dim=1)
