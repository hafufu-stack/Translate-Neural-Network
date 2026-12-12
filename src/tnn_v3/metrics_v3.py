"""
Honest analytical MACs, parameter accounting, and CUDA timing for TNN v3.
"""
from typing import Dict, Optional

import torch.nn as nn

from .models_v3 import PolychronousTNNModel


def count_params_v3(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def control_overhead_v3(model: PolychronousTNNModel) -> Dict[str, float]:
    total = count_params_v3(model)
    ctrl = model.cell.control_param_count()
    return {
        "params": total,
        "control_params": ctrl,
        "control_overhead_pct": 100.0 * ctrl / max(1, total),
    }


def estimate_v3_macs(
    model: PolychronousTNNModel,
    seq_len: Optional[int] = None,
    rho_act: Optional[float] = None,
    rho_geom: Optional[float] = None,
    K: Optional[int] = None,
    delta_t: Optional[int] = None,
) -> Dict[str, float]:
    """
    Honest analytical MACs per sample for PolychronousTNNModel.
    Counts every executed GEMM, exact 2-tap delay ring interpolation (2*k*N*d_h),
    scalar energy-ring preview (2*N*N), polychronous coincidence/order ops,
    low-rank control ops, and O(k_geom * N) geometry updates.
    Unlike v2, reflex microsteps truly gather (B, k, d_h) so state GEMMs scale
    proportionally to k instead of N.
    """
    N, dh = model.N, model.d_h
    rc, ro = model.cell.rank_ctrl, model.cell.rank_ord
    T = model.n_steps if seq_len is None else seq_len
    use_K = model.K if K is None else K
    use_ra = model.default_rho_act if rho_act is None else rho_act
    use_rg = model.default_rho_geom if rho_geom is None else rho_geom
    dt = max(1, model.default_delta_t if delta_t is None else delta_t)

    k_ref = max(1, min(N, int(round(use_ra * N))))
    k_geom_full = max(1, min(N, int(round(use_rg * N))))

    in_steps = T if seq_len is not None else 1
    in_macs = in_steps * (model.d_in * 2 * dh + 2 * N * dh)

    def micro_state_macs(k: int) -> float:
        # fused_h_proj (k, dh -> dh+12), axis_timing (k, 3 -> dh+2), gru_h+gru_d (k, dh -> 6*dh)
        proj = k * (dh * (dh + 12) + 3 * (dh + 2) + 6 * dh * dh)
        # polychronous coincidence (k, dh -> dh) + skew-symmetric order (2*2*k*dh*ro + 2*k*dh)
        poly = k * (dh * dh + 4 * dh * ro + 4 * dh)
        # low-rank control on active k: w_td/w_bu (2*k*N*rc), td_up/bu_up/td_expect, td_down/bu_down on k
        ctrl = 2 * k * N * rc + 2 * k * rc * (dh + 8) + k * rc * dh + 2 * k * dh * rc
        # exact 2-tap delay ring readout on (k, N, dh) + scalar preview (2*N*N)
        delay = 2 * k * N * dh + 2 * N * N
        return float(proj + poly + ctrl + delay)

    def geom_macs(kg: int) -> float:
        return float(kg * (11 + 15) + 21.0 * kg * N)

    state_macs = 0.0
    coord_macs = 12.0 * N * N   # initial full adjacency
    sidx = 0
    for _ in range(T):
        for tau in range(use_K):
            is_ref = (tau < use_K - 1)
            k_cur = k_ref if is_ref else N
            state_macs += micro_state_macs(k_cur)
            if (sidx % dt) == 0:
                kg = k_ref if is_ref else k_geom_full
                coord_macs += geom_macs(kg)
            sidx += 1

    readout = T * (N * (dh + 3) + 3 * dh * model.ro_hidden + model.ro_hidden * model.d_out)
    static_total = in_macs + state_macs + readout
    return {
        "static_macs": float(static_total),
        "partial_coord_macs": float(coord_macs),
        "total_macs": float(static_total + coord_macs),
        "total_flops": float(2.0 * (static_total + coord_macs)),
        "active_elem_updates": int(T * ((use_K - 1) * k_ref + N)),
    }
