"""
Metrics for TNN v2: params, control overhead, analytical MACs, latency.
"""
import time
from typing import Callable, Dict, Optional

import torch
import torch.nn as nn

from .models_v2 import ContinuumTNNModel


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def control_overhead(model: ContinuumTNNModel) -> Dict[str, float]:
    total = count_params(model)
    ctrl = model.cell.control_param_count()
    return {"params": total, "control_params": ctrl, "control_overhead_pct": 100.0 * ctrl / max(1, total)}


def estimate_v2_macs(model: ContinuumTNNModel, seq_len: Optional[int] = None, rho: Optional[float] = None,
                     K: Optional[int] = None, delta_t: Optional[int] = None) -> Dict[str, float]:
    """Analytical MACs per sample.  NOTE (honest accounting): in reflex microsteps the geometry
    update is a true O(k_fast N) slice, but the state GEMMs / message passing still run on all N
    elements (the state update is only masked), so they are counted in full."""
    N, dh, rc = model.N, model.d_h, model.cell.rank_ctrl
    T = model.n_steps if seq_len is None else seq_len
    use_rho = model.default_rho if rho is None else rho
    use_K = model.K if K is None else K
    dt = max(1, model.default_delta_t if delta_t is None else delta_t)

    in_steps = T if seq_len is not None else 1
    if getattr(model, "stream_coupled", False):
        in_macs = in_steps * (model.d_in * dh + N * dh)
    else:
        in_macs = in_steps * (model.n_chunks * model.chunk_dim * dh + N * model.n_chunks * dh
                              + model.d_in * (model.global_ctx_in.out_features) + model.global_ctx_in.out_features * dh + N * dh)
    cell_state = (N * dh * (2 * dh + 12) + N * 3 * (dh + 2) + N * dh * 6 * dh
                  + N * N * dh + N * dh)
    field = (2 * N * dh * rc + 2 * N * N * rc + 2 * N * rc * (dh + 8) + N * rc * dh)
    per_micro_static = cell_state + field
    k_full = max(1, min(N, int(round(use_rho * N))))
    k_fast = max(1, min(N, int(round(0.35 * N))))

    def geom(k):
        return k * ((dh + 0) * 0 + 11 + 5 * 3) + 18.0 * k * N

    n_micro_total = T * use_K
    n_full = T
    n_reflex = T * (use_K - 1)
    geom_full = sum(geom(k_full) for s in range(n_full) if (s % dt) == 0)
    geom_reflex = n_reflex * geom(k_fast)
    init_adj = 12.0 * N * N
    readout = N * (dh + 3) + 4 * dh * dh + 2 * dh * model.d_out
    static = in_macs + n_micro_total * per_micro_static + T * readout
    coord = init_adj + geom_full + geom_reflex
    return {"static_macs": float(static), "partial_coord_macs": float(coord),
            "total_macs": float(static + coord), "total_flops": float(2 * (static + coord))}


@torch.no_grad()
def benchmark_callable_ms(fn: Callable, x: torch.Tensor, n_warmup: int = 8, n_iters: int = 40) -> float:
    for _ in range(n_warmup):
        _ = fn(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        _ = fn(x)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / n_iters
