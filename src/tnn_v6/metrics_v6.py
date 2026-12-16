"""
Analytical MACs, parameter counting, and GPU CUDA-Event timing for TNN-V & TNN-VI.
Accurately accounts for ALL 8 architectures in Exp 29, including predicated active MACs
and dense executed MACs for M8_Hybrid_Rev9_VI_Predicated.
"""
import gc
from typing import Callable, Dict, Optional, Union

import torch
import torch.nn as nn

from src.tnn_v5.stochastic_core import StochasticMyelinCore, StochasticTNNModel
from .hybrids_v6 import HybridV6Model
from .isomac_baselines import (
    M1_Pure_Static_GRU,
    M2_MultiTap_Delay_GRU_Ctrl,
    M3_IsoMAC_Dilated_TCN,
    M4_IsoMAC_Causal_Transformer,
)
from .wave_core import WaveMyelinCore, WaveTNNModel


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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


def _head_macs(head: nn.Module) -> float:
    if isinstance(head, nn.Linear):
        return float(head.in_features * head.out_features)
    total = 0.0
    for mod in head.modules():
        if isinstance(mod, nn.Linear):
            total += float(mod.in_features * mod.out_features)
    return total


def core_step_macs_v6(core: Union[StochasticMyelinCore, WaveMyelinCore], include_encode: bool = True) -> float:
    N, dh, dr = core.N, core.dh, core.d_r
    m = 0.0
    if include_encode:
        m += core.d_in * 2 * dh + 2 * N * dh
    # Coupling Wq_Wk + q @ k^T
    m += 2 * N * dh * dr + N * N * dr

    if isinstance(core, WaveMyelinCore):
        if core.pos_mode == "fixed_multitap":
            # 4 taps x bmm(A, mk) + optional wave modulation
            m += 4 * N * N * dh
            if core.wave_mode:
                m += 4 * N * N * core.B_freq
        else:
            # 2-tap interpolation + wave / near-far contraction
            m += 4 * N * N * dh + 6 * N * N
            if core.wave_mode:
                m += 2 * N * N * core.B_freq
            if core.pos_mode == "dynamic":
                m += N * dh * (core.spatial_dim + 5)
                # steric repulsion pairwise diff
                m += N * N * core.spatial_dim
            elif core.pos_mode == "free_nxn":
                m += N * dh * 8 + N * N * 4
    else:
        # StochasticMyelinCore
        m += 4 * N * N * dh + 6 * N * N
        if core.pos_mode == "dynamic":
            m += N * dh * 8

    # Gated state update (gru_h + gru_ef) + msg_proj
    m += 9 * N * dh * dh
    m += N * dh * dh
    return float(m)


def core_readout_macs_v6(core: Union[StochasticMyelinCore, WaveMyelinCore]) -> float:
    ro_m = _head_macs(core.ro_head) if core.with_readout else 0.0
    return float(core.N * core.dh + ro_m)


def model_macs(
    model: nn.Module,
    T: int,
    per_step_readout: bool = True,
    wake_rate: Optional[float] = None,
) -> float:
    """Returns analytical MACs per sequence of length T for any v5/v6 model."""
    n_out = T if per_step_readout else 1

    if isinstance(model, (StochasticTNNModel, WaveTNNModel)):
        return float(T * core_step_macs_v6(model.core) + n_out * core_readout_macs_v6(model.core))

    if isinstance(model, M1_Pure_Static_GRU):
        per = model.d_in * model.H + 6 * model.H * model.H
        return float(T * per + n_out * _head_macs(model.out))

    if isinstance(model, M2_MultiTap_Delay_GRU_Ctrl):
        n_taps = len(model.taps)
        per = model.d_in * model.H + n_taps * model.H * model.H + 6 * model.H * model.H
        return float(T * per + n_out * _head_macs(model.out))

    if isinstance(model, M3_IsoMAC_Dilated_TCN):
        C = model.C
        # in_proj + n_repeats * sum_blocks(kernel=3 conv_d + kernel=1 pw) + out_head
        per_tok_in = model.d_in * C
        per_tok_blk = 3 * C * C + C * C
        total_blocks = len(model.blocks) * model.n_repeats
        return float(T * (per_tok_in + total_blocks * per_tok_blk) + n_out * _head_macs(model.out))

    if isinstance(model, M4_IsoMAC_Causal_Transformer):
        dm, L = model.dm, model.L
        # qkv (3*dm^2) + o (dm^2) + ff1 + ff2 + attention (2 * T * dm)
        ff_w = model.ff1.out_features
        per_tok_loop = 4 * dm * dm + 2 * ff_w * dm + 2 * T * dm
        return float(T * (model.d_in * dm + L * per_tok_loop) + n_out * _head_macs(model.out))

    if isinstance(model, HybridV6Model):
        He = model.He
        core = model.core
        m_exo = T * (model.d_in * He + 6 * He * He) + n_out * _head_macs(model.out)
        # Dual exo logits evaluated each step in rev9_vi
        if model.kind == "rev9_vi":
            m_exo += T * _head_macs(model.out)
        if wake_rate is None:
            if model.kind == "rev9_vi" and model.last_wake is not None:
                rate = float(model.last_wake.mean().item())
            else:
                rate = 1.0
        else:
            rate = float(wake_rate)
        step_full = core_step_macs_v6(core)
        step_sleep = float(core.d_in * 2 * core.dh + 2 * core.N * core.dh)
        m_core = T * (rate * step_full + (1.0 - rate) * step_sleep)
        m_fuse = T * (core.N * core.dh + 2 * core.dh * He + (He + 2 * core.dh))
        return float(m_exo + m_core + m_fuse)

    raise TypeError(f"Unsupported model type for model_macs: {type(model)}")


def rev9_macs_breakdown(model: HybridV6Model, T: int, per_step_readout: bool = True) -> Dict[str, float]:
    """Reports both predicated active MACs and dense executed MACs for M8_Hybrid_Rev9_VI_Predicated."""
    wake = float(model.last_wake.mean().item()) if model.last_wake is not None else 1.0
    return {
        "wake_rate": wake,
        "active_macs": model_macs(model, T, per_step_readout=per_step_readout, wake_rate=wake),
        "dense_macs": model_macs(model, T, per_step_readout=per_step_readout, wake_rate=1.0),
    }
