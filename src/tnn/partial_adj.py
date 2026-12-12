"""
True Indexed Partial Adjacency Update (O(kN) Slice Update)
==========================================================
Implements Section 2.3 of the Project TNN specification:
  - STRICT PROHIBITION of fake masking (recomputing N x N and multiplying by 0).
  - Caches base adjacency A(0) in (B, N, N).
  - At step t, extracts ONLY the top-k active mobile indices I_t (k = round(rho * N_M))
    via torch.topk.
  - Updates coordinates p and radii r ONLY for those k active elements.
  - Computes pairwise virtual adjacency ONLY for shape (B, k, N) against all N
    elements, and scatter-updates ONLY those k rows and k columns in O(B * k * N).
"""
from typing import Tuple
import torch
from .geometry import compute_virtual_adjacency, _get_offdiag_mask


def init_full_adjacency(
    p: torch.Tensor,
    r: torch.Tensor,
    alpha: float = 0.05,
    length_scale: float = 0.85,
    alive_mask: torch.Tensor = None,
) -> torch.Tensor:
    """
    Compute initial base adjacency A(0) of shape (B, N, N) with zero diagonal.
    Called ONCE at t=0 (and cached across subsequent steps).
    """
    bsz, n_elem, _ = p.shape
    adj = compute_virtual_adjacency(p, r, p, r, alpha=alpha, length_scale=length_scale)
    adj = adj * _get_offdiag_mask(n_elem, p.device, p.dtype)
    if alive_mask is not None:
        pair_mask = alive_mask.unsqueeze(2) * alive_mask.unsqueeze(1)
        adj = adj * pair_mask
    return adj


def partial_update_adjacency(
    adj_prev: torch.Tensor,
    p_all: torch.Tensor,
    r_all: torch.Tensor,
    active_global_idx: torch.Tensor,
    alpha: float = 0.05,
    length_scale: float = 0.85,
    alive_mask: torch.Tensor = None,
) -> torch.Tensor:
    """
    True O(kN) indexed differential update of virtual adjacency matrix.

    Args:
        adj_prev:          (B, N, N) cached adjacency from previous step.
        p_all:             (B, N, 3) coordinates with active_global_idx ALREADY updated.
        r_all:             (B, N, 3) cell sizes with active_global_idx ALREADY updated.
        active_global_idx: (B, k) int64 indices of updated elements (k << N).
        alpha:             Long-range Cauchy tail weight.
        length_scale:      Spatial interaction scale.
        alive_mask:        Optional (B, N) float mask (0 for lesioned elements in Phase 5).

    Returns:
        adj_new:           (B, N, N) updated symmetric adjacency (autograd-differentiable).
    """
    bsz, n_elem, _ = p_all.shape
    k = active_global_idx.shape[1]
    if k == 0:
        return adj_prev

    # Gather ONLY the k updated elements: (B, k, 3)
    idx_3d = active_global_idx.unsqueeze(-1).expand(-1, -1, 3)
    p_act = torch.gather(p_all, dim=1, index=idx_3d)  # (B, k, 3)
    r_act = torch.gather(r_all, dim=1, index=idx_3d)  # (B, k, 3)

    # Compute ONLY (B, k, N) virtual adjacency rows (O(kN) arithmetic & memory!)
    updated_rows = compute_virtual_adjacency(
        p_act, r_act, p_all, r_all, alpha=alpha, length_scale=length_scale
    )  # (B, k, N)

    # Zero out self-connections where column j == active_global_idx[b, m]
    self_col_idx = active_global_idx.unsqueeze(-1)  # (B, k, 1)
    updated_rows = updated_rows.scatter(
        2, self_col_idx, torch.zeros_like(self_col_idx, dtype=updated_rows.dtype)
    )

    if alive_mask is not None:
        act_alive = torch.gather(alive_mask, dim=1, index=active_global_idx)  # (B, k)
        updated_rows = updated_rows * act_alive.unsqueeze(2) * alive_mask.unsqueeze(1)

    # Out-of-place autograd-safe scatter into k rows and k columns of adj_prev
    row_idx = active_global_idx.unsqueeze(-1).expand(-1, -1, n_elem)  # (B, k, N)
    adj_mid = adj_prev.scatter(1, row_idx, updated_rows)

    col_idx = active_global_idx.unsqueeze(1).expand(-1, n_elem, -1)  # (B, N, k)
    adj_new = adj_mid.scatter(2, col_idx, updated_rows.transpose(1, 2))
    return adj_new


def select_topk_mobile_indices(
    salience_scores: torch.Tensor,
    n_stable: int,
    rho: float,
    alive_mobile_mask: torch.Tensor = None,
    n_alive_mobile: int = None,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    Select top-k active mobile indices via torch.topk (zero CPU-GPU sync).
    """
    n_mobile = salience_scores.shape[1]
    if rho <= 0.0 or n_mobile == 0:
        empty = torch.empty((salience_scores.shape[0], 0), dtype=torch.long, device=salience_scores.device)
        return empty, empty, 0

    k = max(1, min(n_mobile, int(round(rho * n_mobile))))
    scores = salience_scores
    if alive_mobile_mask is not None:
        # Push lesioned elements to -1e9 so surviving mobile elements get the top-k update budget!
        scores = scores.masked_fill(alive_mobile_mask <= 0.5, -1e9)
        if n_alive_mobile is not None and n_alive_mobile > 0:
            k = min(k, n_alive_mobile)

    if k >= n_mobile and alive_mobile_mask is None:
        local_idx = torch.arange(n_mobile, device=salience_scores.device).unsqueeze(0).expand(salience_scores.shape[0], -1)
    else:
        _, local_idx = torch.topk(scores, k=k, dim=-1, sorted=False)

    global_idx = local_idx + n_stable
    return local_idx, global_idx, k
