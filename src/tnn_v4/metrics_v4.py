"""Parameter counting, analytical MACs, width matching and GPU timing for TNN-IV experiments."""
import gc
import math
import time
from typing import Callable, Dict, Optional, Sequence

import torch
import torch.nn as nn

from .myelinated_cell import MyelinCore


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def match_width(make_fn: Callable[[int], nn.Module], widths: Sequence[int], target: int):
    """Return (model, width, n_params) whose parameter count is closest to target."""
    best = None
    for w in widths:
        m = make_fn(w)
        n = count_params(m)
        err = abs(n - target)
        if best is None or err < best[0]:
            best = (err, m, w, n)
    _, m, w, n = best
    return m, w, n


# ------------------------------------------------------------------ analytic MACs
def core_step_macs(core: MyelinCore, include_encode: bool = True) -> float:
    N, dh, dr = core.N, core.dh, core.d_r
    m = 0.0
    if include_encode:
        m += core.d_in * 2 * dh + 2 * N * dh
    if core.coupling == "myelinated":
        m += 2 * N * dh * dr + N * N * dr
    else:
        m += 8 * N * N
    if core.delay and core.has_geom:
        m += 4 * N * N * dh + 6 * N * N
    else:
        m += N * N * dh
    m += 9 * N * dh * dh             # gated state update (h, ext, far projections)
    m += N * dh * dh                 # emission
    if core.pos_mode == "dynamic" and core.delay:
        m += N * dh * 8
    return float(m)


def core_readout_macs(core: MyelinCore, d_out: int) -> float:
    ro = core.ro_head[0].out_features if core.with_readout else 0
    return float(core.N * core.dh + 2 * core.dh * ro + ro * d_out)


def tnn_model_macs(model, T: int, per_step_readout: bool = False) -> float:
    core = model.core
    n_out = T if per_step_readout else 1
    return T * core_step_macs(core) + n_out * core_readout_macs(core, model.d_out)


def gru_macs(d_in: int, H: int, d_out: int, T: int, loops: int = 1, per_step_readout: bool = False) -> float:
    per = d_in * H + loops * 6 * H * H
    return float(T * per + (T if per_step_readout else 1) * H * d_out)


def mlp_macs(model) -> float:
    return float(sum(p.numel() for n, p in model.named_parameters() if p.dim() == 2))


def transformer_macs(model, tokens: int, per_step_readout: bool = False) -> float:
    dm, L = model.dm, model.L
    per_tok_loop = 3 * dm * dm + dm * dm + 2 * (model.ff1.out_features * dm) + 2 * tokens * dm
    out = model.out
    d_out = out.out_features if hasattr(out, "out_features") else out[-1].out_features
    return float(tokens * L * per_tok_loop + dm * d_out)


def hybrid_macs(model, T: int, wake_rate: Optional[float] = None, per_step_readout: bool = False) -> float:
    He, d_in, d_out = model.He, model.d_in, model.d_out
    m = gru_macs(d_in, He, d_out, T, per_step_readout=per_step_readout)
    if model.kind == "dual":
        m += T * (d_in * model.Hs + 6 * model.Hs * model.Hs + model.Hs * He)
    else:
        core = model.core
        rate = 1.0 if (model.kind == "tx" or wake_rate is None) else wake_rate
        m += T * (rate * core_step_macs(core) + (1 - rate) * (d_in * core.dh + core.N * core.dh))
        m += T * (2 * core.dh * He + (He + 2 * core.dh))
    return float(m)


# ------------------------------------------------------------------ timing
def time_ms(fn: Callable, x: torch.Tensor, n_warmup: int = 5, n_iters: int = 20) -> float:
    with torch.no_grad():
        for _ in range(n_warmup):
            fn(x)
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(n_iters):
            fn(x)
        e.record()
        torch.cuda.synchronize()
    return float(s.elapsed_time(e) / n_iters)


def free_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
