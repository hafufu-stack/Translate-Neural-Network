"""
Analytical MACs, parameter counting, and GPU CUDA-Event latency/VRAM benchmarking for TNN-VII & TNN-LLM.
"""
from typing import Any, Callable, Dict, Optional

import torch
import torch.nn as nn

from src.tnn_v6.isomac_baselines import (
    M1_Pure_Static_GRU,
    M2_MultiTap_Delay_GRU_Ctrl,
    M3_IsoMAC_Dilated_TCN,
    M4_IsoMAC_Causal_Transformer,
)
from .llm_models import (
    LM1_Pure_GRU_LM,
    LM2_MultiTap_Delay_GRU_LM,
    LM3_IsoMAC_Causal_GPT_RoPE,
    LM4_Windowed_GPT_RoPE,
    LM5_Pure_TNN_VII_LM,
    LM6_ExoCortex_WindowGPT_TNN_VII_LM,
    core_step_macs_v7,
)
from .spinor_chaos_core import TNNV7Core, TNNV7Model


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def time_ms(fn: Callable, *args, n_warmup: int = 5, n_iters: int = 20, **kwargs) -> float:
    with torch.no_grad():
        for _ in range(n_warmup):
            fn(*args, **kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(n_iters):
                fn(*args, **kwargs)
            e.record()
            torch.cuda.synchronize()
            return float(s.elapsed_time(e) / n_iters)
    import time
    t0 = time.perf_counter()
    for _ in range(n_iters):
        fn(*args, **kwargs)
    return float((time.perf_counter() - t0) * 1000.0 / n_iters)


def measure_peak_vram_mb(fn: Callable, *args, **kwargs) -> float:
    if not torch.cuda.is_available():
        fn(*args, **kwargs)
        return 0.0
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        fn(*args, **kwargs)
    torch.cuda.synchronize()
    return float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))


def _head_macs(head: nn.Module) -> float:
    if isinstance(head, nn.Linear):
        return float(head.in_features * head.out_features)
    total = 0.0
    for mod in head.modules():
        if isinstance(mod, nn.Linear):
            total += float(mod.in_features * mod.out_features)
    return total


class HybridV7SequenceModel(nn.Module):
    """~68% GRU + ~32% TNN-VII (L_buf=32) Hybrid Sequence Classifier for Exp 33B (R6)."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        He: int,
        core_cfg: Dict[str, Any],
        out_hidden: int = 0,
        quant_mode: str = "fp32",
    ):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.He = He
        self.quant_mode = quant_mode
        self.in_e = nn.Linear(d_in, He)
        self.gru_e = nn.GRUCell(He, He)
        self.norm_e = nn.LayerNorm(He)
        self.out = (
            nn.Linear(He, d_out)
            if out_hidden <= 0
            else nn.Sequential(nn.Linear(He, out_hidden), nn.SiLU(), nn.Linear(out_hidden, d_out))
        )
        self.core = TNNV7Core(d_in=d_in, d_out=d_out, with_readout=False, **core_cfg)
        self.u_proj = nn.Linear(2 * self.core.dh, He)
        self.gate = nn.Linear(He + 2 * self.core.dh, 1)

    def set_epoch(self, ep: int, total_epochs: int) -> None:
        self.core.set_epoch(ep, total_epochs)

    def sub_share(self) -> float:
        tot = count_params(self)
        sub = sum(
            p.numel()
            for n, p in self.named_parameters()
            if p.requires_grad and n.startswith(("core.", "u_proj.", "gate."))
        )
        return float(sub) / float(max(1, tot))

    def forward(
        self,
        x: torch.Tensor,
        return_sequence: bool = False,
        lesion_frac: float = 0.0,
        lesion_step: int = 32,
        lesion_seed: int = 999,
        quant_mode: Optional[str] = None,
        **_,
    ) -> torch.Tensor:
        from src.tnn_v5.stochastic_core import apply_lesion, make_alive_mask
        import torch.nn.functional as F

        B, T, _ = x.shape
        qm = self.quant_mode if quant_mode is None else quant_mode
        he = torch.zeros(B, self.He, device=x.device, dtype=x.dtype)
        mask_e = None
        e_all = F.silu(self.in_e(x))
        f_es = []
        for t in range(T):
            if lesion_frac > 0.0 and mask_e is None and t >= lesion_step:
                mask_e = make_alive_mask(B, self.He, lesion_frac, lesion_seed, x.device, x.dtype)
                he = he * mask_e
            he = self.gru_e(e_all[:, t], he)
            if mask_e is not None:
                he = he * mask_e
            f_es.append(self.norm_e(he))
        f_e_seq = torch.stack(f_es, dim=1)

        ext_all = self.core.encode(x)
        ctx_all = self.core.encode_ctx(x)
        feat_seq, _, _, _ = self.core.run_sequence(
            ext_all,
            ctx_all=ctx_all,
            is_seq=True,
            T=T,
            lesion_frac=lesion_frac,
            lesion_step=lesion_step,
            lesion_seed=lesion_seed + 2,
            reconfig_on=True,
            quant_mode=qm,
            mode="features",
        )
        gl = torch.sigmoid(self.gate(torch.cat([f_e_seq, feat_seq], dim=-1)))
        fused = f_e_seq + gl * self.u_proj(feat_seq)
        if return_sequence:
            return self.out(fused)
        return self.out(fused[:, -1])


def model_macs_v7(model: nn.Module, T: int, per_step_readout: bool = True) -> float:
    n_out = T if per_step_readout else 1
    if isinstance(model, (LM1_Pure_GRU_LM, LM2_MultiTap_Delay_GRU_LM, LM3_IsoMAC_Causal_GPT_RoPE,
                          LM4_Windowed_GPT_RoPE, LM5_Pure_TNN_VII_LM, LM6_ExoCortex_WindowGPT_TNN_VII_LM)):
        return float(T * model.analytical_macs_per_token(seq_len=T))
    if isinstance(model, TNNV7Model):
        ro_m = _head_macs(model.core.ro_head) + model.core.N * model.core.dh
        return float(T * core_step_macs_v7(model.core) + n_out * ro_m)
    if isinstance(model, HybridV7SequenceModel):
        He = model.He
        m_exo = T * (model.d_in * He + 6 * He * He) + n_out * _head_macs(model.out)
        m_core = T * core_step_macs_v7(model.core)
        m_fuse = T * (model.core.N * model.core.dh + 2 * model.core.dh * He + He + 2 * model.core.dh)
        return float(m_exo + m_core + m_fuse)
    if isinstance(model, M1_Pure_Static_GRU):
        return float(T * (model.d_in * model.H + 6 * model.H * model.H) + n_out * _head_macs(model.out))
    if isinstance(model, M2_MultiTap_Delay_GRU_Ctrl):
        return float(T * (model.d_in * model.H + len(model.taps) * model.H * model.H + 6 * model.H * model.H) + n_out * _head_macs(model.out))
    if isinstance(model, M3_IsoMAC_Dilated_TCN):
        C = model.C
        return float(T * (model.d_in * C + len(model.blocks) * model.n_repeats * 4 * C * C) + n_out * _head_macs(model.out))
    if isinstance(model, M4_IsoMAC_Causal_Transformer):
        dm, L = model.dm, model.L
        ff_w = model.ff1.out_features
        return float(T * (model.d_in * dm + L * (4 * dm * dm + 2 * ff_w * dm + 2 * T * dm)) + n_out * _head_macs(model.out))
    raise TypeError(f"Unsupported model type: {type(model)}")
