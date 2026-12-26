"""
Experiment 53 Core: V6 Peer-Review Settlement A (~128K +/- 1.0%, all bit-exact CUDA Graph):
  (53A) Conv {OFF, ON} x LR {1e-3, 3e-3} Factorial on Online MQAR-Overwrite (T=128, 50 epochs)
        + Hard Out-of-Window Task A2 (T=256, all writes > W=32) Fair O(1) vs O(1) vs O(T) Showdown:
          - R1_RoPE_Plain                   : Standard RoPE, NO ShortConv (O(T))
          - R2_RoPE_ShortConv               : RoPE + CausalShortConv(k=3) (O(T)) -- tests Sonnet JAX finding!
          - R3_WaveFormer_Plain             : WaveFormer 4-band delay-phase, NO ShortConv (O(T))
          - R4_WaveFormer_ShortConv         : WaveFormer 4-band + CausalShortConv(k=3) (O(T))
          - R5_Real_GatedDeltaNet_O1_SC     : W=32 + 32x32 WY Real Gated DeltaNet + ShortConv (58.88 KB O(1))
          - R6_WinRoPE_W32_ShortConv_O1     : Fair O(1) control: W=32 Windowed RoPE + ShortConv (49.50 KB O(1))
  (53B) Full-Window WaveFormer T=1024 Noisy NIAH Degradation Mechanism Isolation:
          - D1_RoPE_Ref                     : Standard RoPE softmax (sum_j W_ij = 1, convex)
          - D2_WF_PostMult_Legacy           : Legacy A_ij * [(1-gamma) + gamma * cos(phi)] (sum != 1)
          - D3_WF_L1Norm_PostMod            : L1-normalized post-mod W_ij / (sum_j |W_ij| + eps)
          - D4_WF_LogitPhaseBias            : In-softmax logit bias softmax(q.k/sqrt(d) + beta * cos(phi))
                                              (strictly convex sum_j W_ij = 1!)
"""
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn_v8.stats_v8 import assert_param_budget, count_params, orthogonal_unit_init
from src.tnn_v8.waveformer import (
    RMSNorm,
    SwiGLU,
    WaveFormerDelayPhaseAttention,
    apply_rope,
    build_rope_cache,
)
from src.tnn_v9.waveformer_v9 import CausalShortConv, WaveFormerAntiSaddleAttention
from src.tnn_v10.exp43a_models import O1RealGatedDeltaMemory

MODELS_53A_FACTORIAL = [
    "R1_RoPE_Plain",
    "R2_RoPE_ShortConv",
    "R3_WaveFormer_Plain",
    "R4_WaveFormer_ShortConv",
    "R5_Real_GatedDeltaNet_O1_SC",
]

MODELS_53A_OOW = [
    "R6_WinRoPE_W32_ShortConv_O1",
    "R5_Real_GatedDeltaNet_O1_SC",
    "R2_RoPE_ShortConv",
]

MODELS_53B = [
    "D1_RoPE_Ref",
    "D2_WF_PostMult_Legacy",
    "D3_WF_L1Norm_PostMod",
    "D4_WF_LogitPhaseBias",
]


class RoPEAttention53(nn.Module):
    """Standard or Windowed RoPE Attention with optional CausalShortConv(k=3) before Q,K."""

    def __init__(self, d_model: int, n_heads: int, use_short_conv: bool = False, window: Optional[int] = None):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window = window
        self.short_conv = CausalShortConv(d_model, kernel_size=3) if use_short_conv else None
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, Hd = self.n_heads, self.head_dim
        xqk = self.short_conv(x) if self.short_conv is not None else x
        q = apply_rope(self.q_proj(xqk).view(B, T, H, Hd).transpose(1, 2), cos, sin)
        k = apply_rope(self.k_proj(xqk).view(B, T, H, Hd).transpose(1, 2), cos, sin)
        v = self.v_proj(x).view(B, T, H, Hd).transpose(1, 2)
        att = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(Hd))
        idx = torch.arange(T, device=x.device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        if self.window is not None:
            valid = (diff >= 0) & (diff < int(self.window))
        else:
            valid = diff >= 0
        att = F.softmax(att.masked_fill(~valid.view(1, 1, T, T), -1e9), dim=-1)
        y = torch.matmul(att, v).transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(y)


class WaveFormerModulationProbeAttention(nn.Module):
    """
    Exp 53B controlled mechanism probe for full-window WaveFormer at T=1024:
      - mode="post_mult_legacy" : W_{h,b,ij} = A_{h,ij} * [(1-gamma) + gamma * cos(phi)] (sum != 1)
      - mode="l1_norm_postmod"  : W_{h,b,ij} = raw_W / (sum_j |raw_W| + 1e-6)
      - mode="logit_phase_bias" : W_{h,b,ij} = softmax_j(q.k/sqrt(d) + beta * cos(phi)) (strictly convex sum=1!)
    """

    def __init__(self, d_model: int, n_heads: int, n_bands: int = 4, mod_mode: str = "post_mult_legacy"):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_bands = n_bands
        self.band_dim = self.head_dim // n_bands
        self.mod_mode = mod_mode

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.geom_proj = nn.Linear(d_model, n_heads * (3 + n_bands), bias=True)
        self.head_anchor = nn.Parameter(torch.randn(1, n_heads, 1, 3) * 0.4)
        self.omega = nn.Parameter(torch.linspace(0.3, 2.0, n_bands).view(1, 1, n_bands, 1, 1).expand(1, n_heads, n_bands, 1, 1).clone())
        self.log_c = nn.Parameter(torch.zeros(1, n_heads, 1, 1))
        self.log_alpha = nn.Parameter(torch.full((1, n_heads, 1, 1), -0.5))
        self.gamma_logit = nn.Parameter(torch.zeros(1, n_heads, n_bands, 1, 1))
        self.beta_logit = nn.Parameter(torch.full((1, n_heads, n_bands, 1, 1), 0.5))
        self.subln = RMSNorm(self.head_dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, Hd, Bf, Bd = self.n_heads, self.head_dim, self.n_bands, self.band_dim
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = apply_rope(q.view(B, T, H, Hd).transpose(1, 2), cos, sin)
        k = apply_rope(k.view(B, T, H, Hd).transpose(1, 2), cos, sin)
        v_b = v.view(B, T, H, Bf, Bd).permute(0, 2, 3, 1, 4)  # (B, H, Bf, T, Bd)

        geom = self.geom_proj(x).view(B, T, H, 3 + Bf).permute(0, 2, 1, 3)  # (B, H, T, 3+Bf)
        p = 2.5 * torch.tanh(self.head_anchor + geom[..., :3])  # (B, H, T, 3)
        th = math.pi * torch.tanh(geom[..., 3:]).permute(0, 1, 3, 2)  # (B, H, Bf, T)

        diff = p.unsqueeze(3) - p.unsqueeze(2)
        dist = torch.sqrt(diff.pow(2).sum(dim=-1) + 1e-5)  # (B, H, T, T)
        idx = torch.arange(T, device=x.device)
        lag = (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp(min=0).float()
        c_spd = F.softplus(self.log_c) + 0.35
        alpha = F.softplus(self.log_alpha)
        delta = dist / c_spd + alpha * torch.log1p(lag).view(1, 1, T, T)  # (B, H, T, T)

        phi = self.omega * delta.unsqueeze(2) + th.unsqueeze(-1) - th.unsqueeze(-2)  # (B, H, Bf, T, T)
        interf = torch.cos(phi)

        raw_scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(Hd))  # (B, H, T, T)
        causal_mask = torch.triu(torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)

        if self.mod_mode == "logit_phase_bias":
            beta = F.softplus(self.beta_logit)  # positive learnable logit bias scale
            scores_b = raw_scores.unsqueeze(2) + beta * interf  # (B, H, Bf, T, T)
            scores_b = scores_b.masked_fill(causal_mask.view(1, 1, 1, T, T), -1e9)
            w_eff = F.softmax(scores_b, dim=-1)  # strictly convex, sum_j = 1!
        else:
            att = F.softmax(raw_scores.masked_fill(causal_mask.view(1, 1, T, T), -1e9), dim=-1)
            gam = torch.sigmoid(self.gamma_logit)
            w_eff = att.unsqueeze(2) * ((1.0 - gam) + gam * interf)
            if self.mod_mode == "l1_norm_postmod":
                denom = w_eff.abs().sum(dim=-1, keepdim=True).clamp(min=1e-5)
                w_eff = w_eff / denom

        out_b = torch.matmul(w_eff, v_b)  # (B, H, Bf, T, Bd)
        out_h = self.subln(out_b.permute(0, 3, 1, 2, 4).reshape(B, T, H, Hd)).reshape(B, T, D)
        return self.o_proj(out_h)


class Exp53LM(nn.Module):
    """Unified parameter-matched ~128K LM supporting all Exp 53A and Exp 53B variants."""

    def __init__(
        self,
        variant: str,
        vocab_size: int = 64,
        d_model: int = 64,
        n_layers: int = 3,
        n_heads: int = 4,
        d_ff: int = 128,
        d_state: int = 10,
        max_seq: int = 1088,
    ):
        super().__init__()
        self.variant = variant
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_state = d_state
        self.tok_emb = nn.Embedding(vocab_size, d_model)

        blocks = []
        for _ in range(n_layers):
            if variant in ("R1_RoPE_Plain", "D1_RoPE_Ref"):
                attn = RoPEAttention53(d_model, n_heads, use_short_conv=False, window=None)
                mem = None
            elif variant == "R2_RoPE_ShortConv":
                attn = RoPEAttention53(d_model, n_heads, use_short_conv=True, window=None)
                mem = None
            elif variant == "R6_WinRoPE_W32_ShortConv_O1":
                attn = RoPEAttention53(d_model, n_heads, use_short_conv=True, window=32)
                mem = None
            elif variant == "R3_WaveFormer_Plain":
                attn = WaveFormerDelayPhaseAttention(d_model, n_heads, n_bands=4, window=None)
                mem = None
            elif variant == "R4_WaveFormer_ShortConv":
                attn = WaveFormerAntiSaddleAttention(d_model, n_heads, n_bands=4, window=None, own_short_conv=True)
                mem = None
            elif variant == "R5_Real_GatedDeltaNet_O1_SC":
                attn = RoPEAttention53(d_model, n_heads, use_short_conv=True, window=32)
                mem = O1RealGatedDeltaMemory(d_model, n_heads=n_heads, d_state=d_state, chunk_size=32)
            elif variant == "D2_WF_PostMult_Legacy":
                attn = WaveFormerModulationProbeAttention(d_model, n_heads, n_bands=4, mod_mode="post_mult_legacy")
                mem = None
            elif variant == "D3_WF_L1Norm_PostMod":
                attn = WaveFormerModulationProbeAttention(d_model, n_heads, n_bands=4, mod_mode="l1_norm_postmod")
                mem = None
            elif variant == "D4_WF_LogitPhaseBias":
                attn = WaveFormerModulationProbeAttention(d_model, n_heads, n_bands=4, mod_mode="logit_phase_bias")
                mem = None
            else:
                raise ValueError(f"Unknown Exp53 variant: {variant}")

            blk = nn.ModuleDict({"n1": RMSNorm(d_model), "attn": attn, "n2": RMSNorm(d_model), "ffn": SwiGLU(d_model, d_ff)})
            if mem is not None:
                blk["mem"] = mem
            blocks.append(blk)

        self.blocks = nn.ModuleList(blocks)
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        cos, sin = build_rope_cache(max_seq, d_model // n_heads, torch.device("cpu"))
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)
        orthogonal_unit_init(self)
        for blk in self.blocks:
            if isinstance(blk["attn"], WaveFormerAntiSaddleAttention):
                blk["attn"].reset_antisaddle_params()
            if "mem" in blk:
                blk["mem"].reset_gate_biases()

    def state_memory_kb(self, seq_len: int = 1024) -> float:
        L, D, H = self.n_layers, self.d_model, self.n_heads
        if self.variant == "R6_WinRoPE_W32_ShortConv_O1":
            # Strictly O(1): W=32 KV + 2-tok ShortConv per layer
            return round(L * (2 * 32 * D + 2 * D) * 4 / 1024.0, 3)
        if self.variant == "R5_Real_GatedDeltaNet_O1_SC":
            # Strictly O(1): W=32 KV + 2-tok ShortConv + Real 2*Ds*Ds*H matrix per layer = 58.875 KB
            return round(L * (2 * 32 * D + 2 * D + 2 * H * self.d_state * self.d_state) * 4 / 1024.0, 3)
        if self.variant in ("R3_WaveFormer_Plain", "R4_WaveFormer_ShortConv", "D2_WF_PostMult_Legacy", "D3_WF_L1Norm_PostMod", "D4_WF_LogitPhaseBias"):
            sc = 2 * D if self.variant == "R4_WaveFormer_ShortConv" else 0
            return round(L * (seq_len * (2 * D + H * 7) + sc) * 4 / 1024.0, 3)
        sc = 2 * D if self.variant == "R2_RoPE_ShortConv" else 0
        return round(L * (2 * seq_len * D + sc) * 4 / 1024.0, 3)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        T = idx.shape[1]
        x = self.tok_emb(idx)
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        for blk in self.blocks:
            h = blk["n1"](x)
            if "mem" in blk:
                h_sc = blk["attn"].short_conv(h)
                x = x + blk["attn"](h, cos, sin) + blk["mem"](h, x_qk=h_sc)
            else:
                x = x + blk["attn"](h, cos, sin)
            x = x + blk["ffn"](blk["n2"](x))
        return self.lm_head(self.norm_f(x))


def build_exp53_model(variant: str, vocab_size: int = 64, target_params: int = 128000) -> Tuple[Exp53LM, int, float]:
    best_m, best_err, best_n = None, 1e9, 0
    for dff in range(32, 220, 2):
        m = Exp53LM(variant=variant, vocab_size=vocab_size, d_model=64, n_layers=3, n_heads=4, d_ff=dff)
        n = count_params(m)
        err = abs(n - target_params) / float(target_params) * 100.0
        if err < best_err:
            best_err, best_m, best_n = err, m, n
    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name=f"Exp53/{variant}")
    return best_m, best_n, best_err
