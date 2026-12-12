"""
Transparent Parameter, Theoretical Effective MACs/FLOPs, and Wall-Clock Profiler
================================================================================
Implements Section 3 & Phase 0 of the Project TNN specification:
  Records for EVERY model:
    1. Exact trainable parameter count.
    2. Theoretical effective MACs / FLOPs per sample inference, broken down into:
         - static_macs (sensory, message passing, state updates, readout)
         - partial_coord_macs (salience, top-k S->M command, O(kN) virtual adjacency
           slice update reflecting rho and delta_t, and sparse M=>S backflow)
    3. Measured Wall-Clock inference latency (ms / batch) on CUDA GPU (or CPU fallback).
"""
from typing import Dict, Optional
import math
import time
import torch
import torch.nn as nn

from .models import TNNModel, StaticMLP, StaticGRU, MiniTransformer


def count_trainable_parameters(model: nn.Module) -> int:
    """Exact count of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def estimate_model_macs(
    model: nn.Module,
    seq_len: Optional[int] = None,
    rho: Optional[float] = None,
    delta_t: Optional[int] = None,
    surprise_rate: float = 0.15,
) -> Dict[str, float]:
    """
    Compute exact analytical effective MACs (Multiply-Accumulate operations) per sample.
    FLOPs = 2 * MACs.
    """
    if isinstance(model, StaticMLP):
        d_in, h, d_out = model.d_in, model.hidden_dim, model.d_out
        n_blk = len(model.blocks)
        step_macs = d_in * h + n_blk * (h * h) + h * d_out
        mult = 1 if seq_len is None else seq_len
        static_macs = float(step_macs * mult)
        return {
            "static_macs": static_macs,
            "partial_coord_macs": 0.0,
            "total_macs": static_macs,
            "total_flops": 2.0 * static_macs,
        }

    if isinstance(model, StaticGRU):
        d_in, h, d_out = model.d_in, model.hidden_dim, model.d_out
        steps = model.n_steps if seq_len is None else seq_len
        in_macs = (d_in * h) * (steps if seq_len is not None else 1)
        # Each GRUCell has 3 gates x (h*h + h*h) = 6 * h^2 MACs per step
        gru_macs = steps * model.n_layers * (6 * h * h)
        out_macs = h * d_out
        static_macs = float(in_macs + gru_macs + out_macs)
        return {
            "static_macs": static_macs,
            "partial_coord_macs": 0.0,
            "total_macs": static_macs,
            "total_flops": 2.0 * static_macs,
        }

    if isinstance(model, MiniTransformer):
        dm, nl = model.d_model, model.n_layers
        L = model.n_slots if seq_len is None else seq_len
        in_macs = L * (model.slot_in * dm) if seq_len is None else L * (model.d_in * dm)
        # Per layer: QKV (3*L*dm^2) + QK^T & AV (2*L^2*dm) + O (L*dm^2) + FFN (4*L*dm^2)
        layer_macs = L * (8 * dm * dm) + 2 * (L * L * dm)
        out_macs = dm * model.d_out
        static_macs = float(in_macs + nl * layer_macs + out_macs)
        return {
            "static_macs": static_macs,
            "partial_coord_macs": 0.0,
            "total_macs": static_macs,
            "total_flops": 2.0 * static_macs,
        }

    if isinstance(model, TNNModel):
        cell = model.cell
        N = model.n_total
        ns = cell.n_stable
        nm = cell.n_mobile
        dh = model.d_h
        T = model.n_steps if seq_len is None else seq_len
        use_rho = model.default_rho if rho is None else rho
        use_dt = max(1, model.default_delta_t if delta_t is None else delta_t)
        k = max(1, min(nm, int(round(use_rho * nm)))) if nm > 0 else 0

        # 1. Static / State-Evolution MACs
        in_steps = T if seq_len is not None else 1
        in_macs = in_steps * (
            model.n_chunks * model.chunk_dim * dh
            + N * model.n_chunks * dh
            + model.d_in * model.d_ctx
            + model.d_ctx * dh
            + N * dh
        )

        # Base adjacency A(0) computed ONCE at t=0: ~12 ops per pair (3D anisotropic dist + kernel)
        init_adj_macs = 12.0 * N * N

        # Per step message passing, bilinear docking & state transition across N elements:
        per_step_state_macs = N * (7 * dh + 8 * dh * dh) + (N * N * dh)
        readout_macs = N * (dh + 3) + (4 * dh * dh) + (2 * dh * model.d_out)
        static_macs = float(in_macs + per_step_state_macs * T + readout_macs)

        # 2. Partial Coordinate, Morphing, S->M Command & O(kN) Adjacency Update MACs
        n_geom_updates = sum(1 for t in range(T) if (t % use_dt) == 0)

        # S -> M command runs on k active mobile elements per step (if enabled)
        if (not cell.homogeneous) and cell.enable_topdown and ns > 0 and k > 0:
            s_pool_macs = dh * dh
            cmd_per_step = s_pool_macs + k * (2 * dh * (8 + dh)) + (dh * dh)
        else:
            cmd_per_step = 0.0

        # Salience scoring on N_M mobile elements (only when geom update or topdown runs)
        salience_steps = T if (cmd_per_step > 0) else n_geom_updates
        salience_macs = salience_steps * nm * (dh + 1)

        # Geometry motion + O(kN) partial adjacency + O(kN) active repulsion (ONLY on n_geom_updates steps!)
        if k > 0:
            motion_per_upd = k * ((2 * dh + 4) * 11 + 5 * 3)
            partial_adj_per_upd = 18.0 * k * N if cell.enable_translation or (not cell.fixed_1cell) else 0.0
        else:
            motion_per_upd = 0.0
            partial_adj_per_upd = 0.0

        # M => S Surprise Backflow (runs ONLY when surprise gate g(t) > 0, rate = surprise_rate)
        if (not cell.homogeneous) and cell.enable_surprise and ns > 0:
            eff_rate = surprise_rate
            backflow_state_macs = T * eff_rate * ns * (2 * dh * (dh + 8))
            backflow_adj_macs = n_geom_updates * eff_rate * (12.0 * ns * N)
        else:
            backflow_state_macs = 0.0
            backflow_adj_macs = 0.0

        partial_coord_macs = float(
            init_adj_macs
            + salience_macs
            + T * cmd_per_step
            + n_geom_updates * (motion_per_upd + partial_adj_per_upd)
            + backflow_state_macs
            + backflow_adj_macs
        )
        total_macs = static_macs + partial_coord_macs
        return {
            "static_macs": static_macs,
            "partial_coord_macs": partial_coord_macs,
            "total_macs": total_macs,
            "total_flops": 2.0 * total_macs,
            "k_active": float(k),
            "n_geom_updates": float(n_geom_updates),
        }

    raise ValueError(f"Unsupported model class for MACs estimation: {type(model)}")


@torch.no_grad()
def benchmark_latency_ms(
    model: nn.Module,
    sample_input: torch.Tensor,
    n_warmup: int = 8,
    n_iters: int = 30,
    forward_kwargs: Optional[dict] = None,
) -> Dict[str, float]:
    """Measure real Wall-Clock inference time (ms/batch and ms/sample) with CUDA sync."""
    was_training = model.training
    model.eval()
    kwargs = {} if forward_kwargs is None else forward_kwargs
    use_cuda = sample_input.is_cuda

    for _ in range(n_warmup):
        _ = model(sample_input, **kwargs)
    if use_cuda:
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(n_iters):
        _ = model(sample_input, **kwargs)
    if use_cuda:
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, n_iters)

    if was_training:
        model.train()

    bsz = sample_input.shape[0]
    return {
        "ms_per_batch": float(elapsed_ms),
        "ms_per_sample": float(elapsed_ms / max(1, bsz)),
        "batch_size": int(bsz),
    }


def profile_model(
    model: nn.Module,
    sample_input: torch.Tensor,
    rho: Optional[float] = None,
    delta_t: Optional[int] = None,
    surprise_rate: float = 0.15,
) -> Dict[str, float]:
    """Unified profiler returning params, theoretical MACs/FLOPs breakdown, and latency."""
    params = count_trainable_parameters(model)
    seq_len = sample_input.shape[1] if sample_input.dim() == 3 else None
    macs_info = estimate_model_macs(
        model, seq_len=seq_len, rho=rho, delta_t=delta_t, surprise_rate=surprise_rate
    )
    fwd_kwargs = {}
    if isinstance(model, TNNModel):
        if rho is not None:
            fwd_kwargs["rho"] = rho
        if delta_t is not None:
            fwd_kwargs["delta_t"] = delta_t
    lat_info = benchmark_latency_ms(model, sample_input, forward_kwargs=fwd_kwargs)
    return {
        "params": int(params),
        **macs_info,
        **lat_info,
    }
