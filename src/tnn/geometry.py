"""
3D Virtual Geometry, Anisotropic 1/4/8-Cell Templates, and Multi-Scale Adjacency
================================================================================
Implements Section 2.1 and 2.2 of the Project TNN specification:
  1. 3D coordinates p_i(t) in [-L, L]^3 with smooth tanh boundary constraint.
  2. Five standard 3D cell morphology templates:
       T0: (1, 1, 1) -> 1-cell point element      (Volume = 1)
       T1: (2, 2, 1) -> 4-cell XY planar element  (Volume = 4)
       T2: (2, 1, 2) -> 4-cell XZ planar element  (Volume = 4)
       T3: (1, 2, 2) -> 4-cell YZ planar element  (Volume = 4)
       T4: (2, 2, 2) -> 8-cell 3D hub element     (Volume = 8)
     Selected via Gumbel-Softmax / Straight-Through Estimator (STE) + bounded
     continuous fine adjustment delta_r_i.
  3. Multi-scale virtual adjacency combining short-range Gaussian kernel and
     long-range Cauchy power-law tail (alpha ~ 0.05) to eliminate dead gradients.
  4. Volume-dependent short-range repulsion potential preventing 1-point collapse.
"""
from typing import Tuple
import torch
import torch.nn.functional as F

# 5 canonical 3D cell templates: 1x 1-cell, 3x 4-cell planes, 1x 8-cell hub
CELL_TEMPLATES_LIST = [
    [1.0, 1.0, 1.0],  # 0: 1-cell point
    [2.0, 2.0, 1.0],  # 1: 4-cell XY plane
    [2.0, 1.0, 2.0],  # 2: 4-cell XZ plane
    [1.0, 2.0, 2.0],  # 3: 4-cell YZ plane
    [2.0, 2.0, 2.0],  # 4: 8-cell 3D hub
]

CELL_TEMPLATES = torch.tensor(CELL_TEMPLATES_LIST, dtype=torch.float32)  # (5, 3)
CELL_VOLUMES = torch.tensor([1.0, 4.0, 4.0, 4.0, 8.0], dtype=torch.float32)  # (5,)
_TEMPLATES_CACHE = {}
_EYE_CACHE = {}


def _get_templates(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    t = _TEMPLATES_CACHE.get(key)
    if t is None:
        t = torch.tensor(CELL_TEMPLATES_LIST, device=device, dtype=dtype)
        _TEMPLATES_CACHE[key] = t
    return t


def _get_offdiag_mask(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (n, device, dtype)
    m = _EYE_CACHE.get(key)
    if m is None:
        m = (1.0 - torch.eye(n, device=device, dtype=dtype)).unsqueeze(0)
        _EYE_CACHE[key] = m
    return m


def constrain_positions(raw_p: torch.Tensor, box_limit: float = 4.0) -> torch.Tensor:
    """Smoothly constrain 3D coordinates into [-L, L]^3 via scaled tanh."""
    return box_limit * torch.tanh(raw_p / box_limit)


def select_cell_morphology(
    morph_logits: torch.Tensor,
    delta_r_raw: torch.Tensor,
    tau: float = 0.8,
    training: bool = True,
    fixed_1cell: bool = False,
    fine_scale: float = 0.18,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute anisotropic 3D cell radii r_i(t) in R_+^3 from template logits & fine offset.

    Args:
        morph_logits: (..., 5) logits over the 5 templates.
        delta_r_raw:  (..., 3) continuous fine-tuning raw parameter.
        tau:          Gumbel-Softmax / softmax temperature.
        training:     Use Gumbel-Softmax STE if True; deterministic argmax STE if False.
        fixed_1cell:  Ablation A2 flag: lock all elements to 1-cell (1, 1, 1).
        fine_scale:   Max fractional continuous deformation around template (+/-18%).

    Returns:
        r:          (..., 3) effective anisotropic radii > 0.
        weights_st: (..., 5) hard one-hot template selection (with STE gradients).
        probs:      (..., 5) soft template probabilities for entropy/differentiation logging.
    """
    templates = _get_templates(morph_logits.device, morph_logits.dtype)
    probs = F.softmax(morph_logits / max(tau, 1e-3), dim=-1)

    if fixed_1cell:
        weights_st = torch.zeros_like(morph_logits)
        weights_st[..., 0] = 1.0
        r_base = torch.ones_like(delta_r_raw)
        return r_base, weights_st, weights_st

    if training:
        weights_st = F.gumbel_softmax(morph_logits, tau=max(tau, 0.2), hard=True, dim=-1)
    else:
        idx = torch.argmax(morph_logits, dim=-1)
        hard = F.one_hot(idx, num_classes=5).to(morph_logits.dtype)
        weights_st = hard + (probs - probs.detach())

    # Base template radii: (..., 5) @ (5, 3) -> (..., 3)
    r_template = torch.matmul(weights_st, templates)
    # Bounded multiplicative fine adjustment keeps r strictly positive and near 1/4/8 geometry
    r = r_template * (1.0 + fine_scale * torch.tanh(delta_r_raw))
    return r, weights_st, probs


def compute_anisotropic_dist_sq(
    p_a: torch.Tensor,
    r_a: torch.Tensor,
    p_b: torch.Tensor,
    r_b: torch.Tensor,
    eps: float = 1e-4,
    length_scale: float = 0.85,
) -> torch.Tensor:
    """
    Compute pairwise anisotropic normalized squared distance D_{ij}^2:
        D_{ij}^2 = sum_{c in {x,y,z}} (p_{c,i} - p_{c,j})^2 / ((r_{c,i}^2 + r_{c,j}^2)*s^2 + eps)

    Supports shapes:
        p_a: (B, K, 3), r_a: (B, K, 3)
        p_b: (B, N, 3), r_b: (B, N, 3)
    Returns:
        dist_sq: (B, K, N)
    """
    # (B, K, 1, 3) - (B, 1, N, 3) -> (B, K, N, 3)
    dp_sq = (p_a.unsqueeze(2) - p_b.unsqueeze(1)).pow(2)
    s2 = length_scale * length_scale
    denom = ((r_a.pow(2).unsqueeze(2) + r_b.pow(2).unsqueeze(1)) * s2) + eps
    return (dp_sq / denom).sum(dim=-1)


def compute_virtual_adjacency(
    p_a: torch.Tensor,
    r_a: torch.Tensor,
    p_b: torch.Tensor,
    r_b: torch.Tensor,
    alpha: float = 0.05,
    eps: float = 1e-4,
    length_scale: float = 0.85,
) -> torch.Tensor:
    """
    Multi-scale virtual adjacency combining short-range Gaussian + long-range Cauchy tail:
        A_{ij} = (1 - alpha) * exp(-D_{ij}^2 / 2) + alpha / (1 + D_{ij}^2)
    """
    d_sq = compute_anisotropic_dist_sq(p_a, r_a, p_b, r_b, eps=eps, length_scale=length_scale)
    gauss = torch.exp(-0.5 * d_sq)
    cauchy = 1.0 / (1.0 + d_sq)
    return (1.0 - alpha) * gauss + alpha * cauchy


def compute_repulsion_energy(
    p: torch.Tensor,
    r: torch.Tensor,
    active_mask: torch.Tensor = None,
    repulsion_scale: float = 0.65,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Volume-dependent short-range repulsion potential & pairwise repulsive gradient force
    to prevent 1-point coordinate collapse:
        V_i = r_{x,i} * r_{y,i} * r_{z,i}
        U_{ij} = ((V_i * V_j)^(1/3) / 4.0) * exp(-||p_i - p_j||^2 / (2 * sigma_{ij}^2))
    Returns:
        energy: scalar mean repulsion loss across batch.
        forces: (B, N, 3) outward repulsive push vector on each element.
    """
    bsz, n_elem, _ = p.shape
    # Detach r so repulsion pushes 3D positions apart without forcing all elements to shrink to 1-cell!
    r_det = r.detach()
    vol = r_det[..., 0] * r_det[..., 1] * r_det[..., 2]  # (B, N)
    eff_rad = vol.clamp(min=1e-3).pow(1.0 / 3.0)  # (B, N)

    diff = p.unsqueeze(2) - p.unsqueeze(1)  # (B, N, N, 3)
    raw_d2 = diff.pow(2).sum(dim=-1)  # (B, N, N)

    sigma = repulsion_scale * 0.5 * (eff_rad.unsqueeze(2) + eff_rad.unsqueeze(1))  # (B, N, N)
    sigma2 = sigma.pow(2).clamp(min=1e-3)

    vol_factor = (eff_rad.unsqueeze(2) * eff_rad.unsqueeze(1)) / 2.0  # (B, N, N)
    kernel = vol_factor * torch.exp(-0.5 * raw_d2 / sigma2)

    # Zero out self-interaction diagonal using cached GPU mask (no CPU->GPU copy)
    kernel = kernel * _get_offdiag_mask(n_elem, p.device, p.dtype)

    if active_mask is not None:
        pair_mask = active_mask.unsqueeze(2) * active_mask.unsqueeze(1)
        kernel = kernel * pair_mask

    # Repulsive force on i from all j: sum_j kernel_{ij} * (p_i - p_j) / sigma_{ij}^2
    forces = ((kernel / sigma2).unsqueeze(-1) * diff).sum(dim=2)  # (B, N, 3)
    denom = max(1, n_elem * (n_elem - 1))
    energy = kernel.sum(dim=(1, 2)).mean() / denom
    return energy, forces
