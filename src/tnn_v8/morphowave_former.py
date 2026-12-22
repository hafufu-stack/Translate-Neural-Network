"""
Experiment 40 Flagship Model: MorphoWave-Former (TNN-VIII A+B+C Integration)
Compares four ~160K (+/- 1.0%) parameter architectures:
  1. MW1_Standard_RoPE_Transformer : Pre-LN RoPE + SwiGLU Causal Transformer
  2. MW2_Differential_Transformer  : Differential Attention + SwiGLU Transformer
  3. MW3_Switch_MoE_Transformer    : RoPE Attention + Switch Top-2 MoE (E=8, Aux Loss)
  4. MW4_MorphoWave_Former         : Unified A+B+C Flagship:
                                     (A) WaveFormer 4-band 3D Delay-Phase Interference Attention
                                     (B) Lightweight TNN-Guard O(1) Anti-Phase Phasor State Sidecar
                                         with lesion-invariant wake gating
                                     (C) Aux-Loss-Free 3D Spatial MoE FFN (E=8, Top-2) with
                                         inference-time 3D self-healing on expert crash

Supports simultaneous compound hardware fault injection:
  - Attention head drop (1/4 heads)
  - 25% expert / FFN crash (2/8 experts)
  - SRAM weight bit-flip (SEU with hardware clamp)
  - Hidden-unit stuck-at-zero
"""
import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .spatial_moe import (
    LinearTopKMoELayer,
    Spatial3DMoELayer,
    compute_load_balance_stats,
    make_expert_crash_mask,
)
from .stats_v8 import assert_param_budget, count_params, orthogonal_unit_init
from .tnn_guard import _make_unit_mask, apply_sram_weight_bitflip, restore_weights
from .waveformer import (
    DifferentialAttention,
    O1AntiPhasePhasorMemory,
    RMSNorm,
    StandardRoPEAttention,
    SwiGLU,
    WaveFormerDelayPhaseAttention,
    build_rope_cache,
)


class MorphoWaveModel(nn.Module):
    def __init__(
        self,
        variant: str,
        vocab_size: int,
        d_model: int = 64,
        n_layers: int = 3,
        n_heads: int = 4,
        d_ff_or_exp: int = 24,
        n_experts: int = 8,
        d_sidecar_state: int = 8,
    ):
        super().__init__()
        self.variant = variant
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff_or_exp = d_ff_or_exp
        self.n_experts = n_experts

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList()

        for li in range(n_layers):
            if variant == "MW1_Standard_RoPE_Transformer":
                attn: nn.Module = StandardRoPEAttention(d_model, n_heads)
                ffn: nn.Module = SwiGLU(d_model, d_ff_or_exp)
            elif variant == "MW2_Differential_Transformer":
                attn = DifferentialAttention(d_model, n_heads, layer_idx=li)
                ffn = SwiGLU(d_model, d_ff_or_exp)
            elif variant == "MW3_Switch_MoE_Transformer":
                attn = StandardRoPEAttention(d_model, n_heads)
                ffn = LinearTopKMoELayer(d_model, n_experts=n_experts, d_exp=d_ff_or_exp, top_k=2, aux_weight=0.05)
            elif variant == "MW4_MorphoWave_Former":
                attn = WaveFormerDelayPhaseAttention(d_model, n_heads, n_bands=4, window=None)
                ffn = Spatial3DMoELayer(d_model, n_experts=n_experts, d_exp=d_ff_or_exp, top_k=2, enable_t1000_dynamics=True)
            else:
                raise ValueError(f"Unknown Exp 40 variant: {variant}")
            self.layers.append(nn.ModuleDict({
                "ln1": RMSNorm(d_model),
                "attn": attn,
                "ln2": RMSNorm(d_model),
                "ffn": ffn,
            }))

        # Component B: Lightweight Fault-Tolerant TNN-Guard O(1) Phasor Sidecar (MW4 only)
        if variant == "MW4_MorphoWave_Former":
            self.sidecar_ln = RMSNorm(d_model)
            self.sidecar = O1AntiPhasePhasorMemory(d_model, n_heads=n_heads, d_state=d_sidecar_state, chunk_size=32)
            self.sidecar_gate = nn.Linear(d_model + 1, d_model)
        else:
            self.sidecar = None

        self.ln_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        orthogonal_unit_init(self)
        if variant == "MW4_MorphoWave_Former":
            corners = torch.tensor(
                [[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
                dtype=torch.float32,
            ) * 0.85
            with torch.no_grad():
                for blk in self.layers:
                    blk["ffn"].expert_pos.copy_(corners)
                self.sidecar_gate.bias.fill_(-0.2)
            self.sidecar.reset_gate_biases()
        self.head.weight = self.tok_emb.weight

    def step_steric_repulsion(self) -> None:
        if self.variant == "MW4_MorphoWave_Former":
            for blk in self.layers:
                blk["ffn"].apply_steric_equilibrium_step()

    def get_load_balance_metrics(self) -> Dict[str, float]:
        if self.variant not in ("MW3_Switch_MoE_Transformer", "MW4_MorphoWave_Former"):
            return {"norm_entropy": 1.0, "gini": 0.0, "dead_expert_pct": 0.0}
        vals = [compute_load_balance_stats(blk["ffn"].last_usage) for blk in self.layers if blk["ffn"].last_usage is not None]
        if not vals:
            return {"norm_entropy": 0.0, "gini": 1.0, "dead_expert_pct": 100.0}
        return {k: float(sum(v[k] for v in vals) / len(vals)) for k in ("norm_entropy", "gini", "dead_expert_pct")}

    def forward(
        self,
        x: torch.Tensor,
        head_drop_frac: float = 0.0,
        expert_crash_frac: float = 0.0,
        hidden_stuck_frac: float = 0.0,
        fault_seed: int = 0,
        return_aux: bool = False,
    ):
        B, T = x.shape
        hd = self.d_model // self.n_heads
        cos, sin = build_rope_cache(T, hd, x.device)
        cos_h, sin_h = build_rope_cache(T, hd // 2, x.device)

        emb = self.tok_emb(x)
        # Parallel lightweight O(1) TNN-Guard sidecar processes clean token stream (fault-resilient residual)
        side_h = self.sidecar(self.sidecar_ln(emb)) if self.sidecar is not None else None

        h = emb
        total_aux = h.new_zeros(())
        t_fault = T // 4

        for li, blk in enumerate(self.layers):
            hmask = None
            if head_drop_frac > 0.0:
                g = torch.Generator(device="cpu").manual_seed(int(fault_seed + li * 17))
                n_drop = max(1, int(round(self.n_heads * float(head_drop_frac))))
                n_drop = min(self.n_heads - 1, n_drop)
                perm = torch.randperm(self.n_heads, generator=g)[:n_drop]
                hmask = torch.ones((self.n_heads,), device=x.device)
                hmask[perm] = 0.0

            h_in = blk["ln1"](h)
            if self.variant == "MW2_Differential_Transformer":
                a_out = blk["attn"](h_in, cos_h, sin_h, head_mask=hmask)
            else:
                a_out = blk["attn"](h_in, cos, sin, head_mask=hmask)
            h = h + a_out

            h_n2 = blk["ln2"](h)
            if self.variant in ("MW3_Switch_MoE_Transformer", "MW4_MorphoWave_Former"):
                emask = (
                    make_expert_crash_mask(self.n_experts, expert_crash_frac, x.device, fault_seed + li * 31)
                    if expert_crash_frac > 0.0
                    else None
                )
                ff_out, aux = blk["ffn"](h_n2, expert_alive_mask=emask)
                total_aux = total_aux + aux
            else:
                ff_out = blk["ffn"](h_n2)
                if expert_crash_frac > 0.0:
                    g = torch.Generator(device="cpu").manual_seed(int(fault_seed + li * 31))
                    n_kill = max(1, int(round(self.d_model * float(expert_crash_frac))))
                    perm = torch.randperm(self.d_model, generator=g)[:n_kill]
                    dm = torch.ones((self.d_model,), device=x.device)
                    dm[perm] = 0.0
                    ff_out = ff_out * dm.view(1, 1, -1)
            h = h + ff_out

            if hidden_stuck_frac > 0.0:
                umask = _make_unit_mask(B, self.d_model, hidden_stuck_frac, x.device, fault_seed + li * 53)
                t_mask = (torch.arange(T, device=x.device) >= t_fault).view(1, T, 1)
                h = torch.where(t_mask, h * umask.unsqueeze(1), h)

        if side_h is not None:
            # Non-oracle intrinsic trunk health estimator (computed purely from activations):
            #   - zero_frac detects stuck-at-zero units directly from h;
            #   - energy_dev detects head-drop / expert-crash / SRAM perturbations via RMS deviation vs emb.
            # Zero oracle fault-rate scalars ever enter sidecar_gate; active during training & inference.
            zero_frac = (h.detach().abs() < 1e-6).float().mean(dim=-1, keepdim=True)
            h_lrms = torch.log(h.detach().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            e_lrms = torch.log(emb.detach().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            energy_dev = (h_lrms - e_lrms).abs().clamp(0.0, 4.0) * 0.25
            intrinsic_def = (zero_frac + energy_dev).clamp(0.0, 1.0)
            gate = torch.sigmoid(self.sidecar_gate(torch.cat([h, intrinsic_def], dim=-1)))
            h = h + gate * side_h

        logits = self.head(self.ln_f(h))
        if return_aux:
            return logits, total_aux
        return logits


def build_morphowave_matched(
    variant: str,
    vocab_size: int,
    target_params: int = 160000,
    n_layers: int = 3,
    n_heads: int = 4,
    n_experts: int = 8,
) -> Tuple[MorphoWaveModel, int, float]:
    best_m = None
    best_err = 1e9
    best_n = 0
    if variant in ("MW1_Standard_RoPE_Transformer", "MW2_Differential_Transformer"):
        for dm in [64, 48]:
            for dff in range(64, 340, 2):
                m = MorphoWaveModel(variant, vocab_size=vocab_size, d_model=dm, n_layers=n_layers, n_heads=n_heads, d_ff_or_exp=dff, n_experts=n_experts)
                n = count_params(m)
                err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
            if best_m is not None and best_err <= 0.6:
                break
    else:
        d_sc = 8 if variant == "MW4_MorphoWave_Former" else 0
        for dm in [64, 48]:
            for de in range(8, 48):
                m = MorphoWaveModel(
                    variant, vocab_size=vocab_size, d_model=dm, n_layers=n_layers,
                    n_heads=n_heads, d_ff_or_exp=de, n_experts=n_experts, d_sidecar_state=d_sc,
                )
                n = count_params(m)
                err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
            if best_m is not None and best_err <= 0.85:
                break
    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name=variant)
    return best_m, best_n, best_err
