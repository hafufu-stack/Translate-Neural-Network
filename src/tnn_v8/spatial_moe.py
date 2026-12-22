"""
Experiment 39 Core Architectures: Spatial MoE (TNN-VIII)
  1. SM1_Dense_SwiGLU_Transformer : Active-MAC-matched dense Pre-LN RoPE + SwiGLU Transformer
  2. SM2_Standard_MoE_NoAuxLoss   : Linear Top-2 MoE (E=8) with aux_loss=0 (exposes expert collapse)
  3. SM3_Switch_MoE_WithAuxLoss   : Standard Switch-style Top-2 MoE (E=8) with load-balancing aux loss
  4. SM4_Static3D_MoE             : 3D Euclidean distance Top-2 MoE (E=8), static coords (mask-only on crash)
  5. SM5_Spatial_MoE_T1000        : Aux-loss-free 3D steric-repulsion load balancing + inference-time
                                    3D drift & volume-conserving self-healing under 25%/50% expert crash

All MoE layers use static-shape batched einsum execution over E=8 experts so they are 100%
bit-exact CUDA Graph compatible on Windows RTX 5080 without Triton.
"""
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .stats_v8 import assert_param_budget, count_params, orthogonal_unit_init
from .waveformer import RMSNorm, StandardRoPEAttention, SwiGLU, build_rope_cache


def compute_load_balance_stats(usage_probs: torch.Tensor) -> Dict[str, float]:
    """
    usage_probs: 1D tensor of shape (E,) summing to ~1.0 (mean routing fraction per expert).
    Returns normalized entropy H/ln(E), Gini coefficient, dead-expert rate (<1% share), and max/min share.
    """
    p = usage_probs.detach().float().clamp(min=0.0)
    p = p / p.sum().clamp(min=1e-12)
    E = p.numel()
    entropy = -(p * (p + 1e-12).log()).sum().item()
    norm_entropy = float(entropy / max(1e-6, math.log(E)))

    # Gini coefficient in [0, 1) (0 = perfectly balanced, (E-1)/E = single-expert collapse)
    diff_sum = (p.unsqueeze(0) - p.unsqueeze(1)).abs().sum().item()
    gini = float(diff_sum / max(1e-12, 2.0 * E * E * p.mean().item()))
    dead_rate = float((p < 0.01).float().mean().item() * 100.0)
    return {
        "norm_entropy": norm_entropy,
        "gini": gini,
        "dead_expert_pct": dead_rate,
        "min_share": float(p.min().item()),
        "max_share": float(p.max().item()),
    }


def make_expert_crash_mask(n_experts: int, crash_frac: float, device: torch.device, seed: int) -> torch.Tensor:
    if crash_frac <= 0.0:
        return torch.ones((n_experts,), device=device)
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    n_kill = max(1, int(round(n_experts * float(crash_frac))))
    n_kill = min(n_experts - 2, n_kill)  # Keep >= 2 alive for Top-2 routing
    perm = torch.randperm(n_experts, generator=g)
    m = torch.ones((n_experts,), dtype=torch.float32)
    m[perm[:n_kill]] = 0.0
    return m.to(device)


class BatchedSwiGLUExperts(nn.Module):
    """Static-shape batched E-expert SwiGLU (100% CUDA Graph safe)."""

    def __init__(self, n_experts: int, d_model: int, d_exp: int):
        super().__init__()
        self.n_experts = n_experts
        self.d_model = d_model
        self.d_exp = d_exp
        self.w_gu = nn.Parameter(torch.empty(n_experts, d_model, 2 * d_exp))
        self.w_dn = nn.Parameter(torch.empty(n_experts, d_exp, d_model))
        for e in range(n_experts):
            nn.init.orthogonal_(self.w_gu[e])
            nn.init.orthogonal_(self.w_dn[e])

    def forward(self, x: torch.Tensor, gate_weights: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D), gate_weights: (B, T, E) (sparse Top-2 weights, zero elsewhere)
        gu = torch.einsum("btd,edh->bteh", x, self.w_gu)
        g, u = gu.chunk(2, dim=-1)
        act = F.silu(g) * u
        exp_out = torch.einsum("bteh,ehd->bted", act, self.w_dn)
        return (exp_out * gate_weights.unsqueeze(-1)).sum(dim=2)


class LinearTopKMoELayer(nn.Module):
    """Standard Linear Router Top-2 MoE (SM2 without aux loss, SM3 with Switch aux loss)."""

    def __init__(self, d_model: int, n_experts: int = 8, d_exp: int = 24, top_k: int = 2, aux_weight: float = 0.0):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.aux_weight = float(aux_weight)
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = BatchedSwiGLUExperts(n_experts, d_model, d_exp)
        self.last_usage: Optional[torch.Tensor] = None

    def forward(
        self,
        x: torch.Tensor,
        expert_alive_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.router(x)  # (B, T, E)
        if expert_alive_mask is not None:
            logits = logits.masked_fill(expert_alive_mask.view(1, 1, -1) < 0.5, -1e9)
        probs = F.softmax(logits, dim=-1)
        top_vals, top_idx = torch.topk(probs, k=self.top_k, dim=-1)
        top_vals = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        gate_w = torch.zeros_like(probs).scatter_(-1, top_idx, top_vals)

        # Track usage fractions for load-balancing audit & Switch aux loss
        frac_tokens = (gate_w > 0).float().mean(dim=(0, 1))
        mean_prob = probs.mean(dim=(0, 1))
        self.last_usage = frac_tokens.detach()

        if self.aux_weight > 0.0:
            aux_loss = self.aux_weight * float(self.n_experts) * (frac_tokens * mean_prob).sum()
        else:
            aux_loss = x.new_zeros(())
        return self.experts(x, gate_w), aux_loss


class Spatial3DMoELayer(nn.Module):
    """
    3D Spatial MoE Layer:
      - SM4_Static3D_MoE     : Static 3D expert positions (no steric repulsion balancing, mask-only on crash)
      - SM5_Spatial_MoE_T1000: Aux-loss-free 3D steric-repulsion load balancing during training AND
                               inference-time 3D drift + volume-conserving radius expansion when experts crash!
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int = 8,
        d_exp: int = 24,
        top_k: int = 2,
        enable_t1000_dynamics: bool = True,
    ):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.enable_t1000_dynamics = enable_t1000_dynamics

        self.q_pos_proj = nn.Linear(d_model, 3, bias=True)
        # Initialize 8 experts on corners of a 3D cube (radius ~1.2)
        corners = torch.tensor(
            [[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
            dtype=torch.float32,
        )
        if n_experts == 8:
            init_p = corners * 0.85
        else:
            init_p = torch.randn(n_experts, 3) * 0.9
        self.expert_pos = nn.Parameter(init_p)
        self.log_radius = nn.Parameter(torch.zeros(n_experts))
        self.experts = BatchedSwiGLUExperts(n_experts, d_model, d_exp)
        self.last_usage: Optional[torch.Tensor] = None
        self.register_buffer("_last_q_centroid", torch.zeros(n_experts, 3), persistent=False)
        self.register_buffer("_last_has_q", torch.zeros(n_experts, 1), persistent=False)

    @torch.no_grad()
    def apply_steric_equilibrium_step(self, eta_rep: float = 0.045, eta_att: float = 0.035) -> None:
        """
        Called right after optimizer.step() during training for SM5 (aux_loss = 0.0!).
        Pure geometric 3D steric repulsion pushes experts apart onto a balanced manifold,
        while gentle token-centroid gravity pulls underused experts toward populated regions.
        """
        if not self.enable_t1000_dynamics:
            return
        p = self.expert_pos.data  # (E, 3)
        diff = p.unsqueeze(1) - p.unsqueeze(0)  # (E, E, 3)
        dist2 = diff.pow(2).sum(dim=-1, keepdim=True) + 0.08
        eye = torch.eye(self.n_experts, device=p.device, dtype=torch.bool).unsqueeze(-1)
        rep = (diff / (dist2 * torch.sqrt(dist2))).masked_fill(eye, 0.0).sum(dim=1)
        att = (self._last_q_centroid - p) * self._last_has_q
        # Soft centering keeps cloud inside [-2, 2]^3
        p_new = (p + eta_rep * rep + eta_att * att - 0.02 * p).clamp(-2.0, 2.0)
        p.copy_(p_new)

    def _heal_positions_for_crash(
        self,
        q_pos: torch.Tensor,
        pos: torch.Tensor,
        rad: torch.Tensor,
        alive: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        T-1000 zero-retraining inference self-healing (pure static-shape tensor ops, CUDA Graph safe):
        When experts crash (alive < 1), surviving experts drift in 3D toward orphaned tokens
        under steric repulsion and expand 3D capture radii conserving total covered volume.
        """
        # q_pos: (B, T, 3), pos: (E, 3), rad: (E,), alive: (E,)
        n_alive = alive.sum().clamp(min=1.0)
        crash_active = (n_alive < float(self.n_experts) - 0.5).float()

        # Volume-conserving 3D radius expansion: (E / E_alive)^(1/3)
        vol_scale = (float(self.n_experts) / n_alive).pow(1.0 / 3.0)
        rad_healed = rad * (1.0 + crash_active * (vol_scale - 1.0))

        # Identify tokens orphaned by dead experts (closest original expert is dead)
        q_flat = q_pos.reshape(-1, 3)  # (M, 3)
        d2_orig = (q_flat.unsqueeze(1) - pos.unsqueeze(0)).pow(2).sum(dim=-1)  # (M, E)
        orig_nearest = d2_orig.argmin(dim=-1)  # (M,)
        is_orphaned = (1.0 - alive[orig_nearest]).unsqueeze(-1)  # (M, 1)

        p_cur = pos
        alive_col = alive.unsqueeze(-1)
        alive_pair = (alive.unsqueeze(1) * alive.unsqueeze(0)).unsqueeze(-1)
        eye = torch.eye(self.n_experts, device=pos.device, dtype=torch.bool).unsqueeze(-1)

        # 3 fast deterministic micro-drift steps (static loop -> CUDA Graph exact)
        for _ in range(3):
            d2_cur = (q_flat.unsqueeze(1) - p_cur.unsqueeze(0)).pow(2).sum(dim=-1)  # (M, E)
            # Soft assignment of orphaned tokens to surviving experts
            w_orph = F.softmax(-d2_cur, dim=-1) * alive.unsqueeze(0) * is_orphaned  # (M, E)
            w_sum = w_orph.sum(dim=0, keepdim=True).transpose(0, 1).clamp(min=1e-5)  # (E, 1)
            orph_centroid = torch.matmul(w_orph.transpose(0, 1), q_flat) / w_sum     # (E, 3)
            has_orph = (w_orph.sum(dim=0) > 1e-4).float().unsqueeze(-1)

            diff = p_cur.unsqueeze(1) - p_cur.unsqueeze(0)
            dist2 = diff.pow(2).sum(dim=-1, keepdim=True) + 0.12
            rep = ((diff / (dist2 * torch.sqrt(dist2))) * alive_pair).masked_fill(eye, 0.0).sum(dim=1)
            step = 0.35 * (orph_centroid - p_cur) * has_orph + 0.05 * rep
            p_cur = (p_cur + crash_active * alive_col * step).clamp(-2.0, 2.0)

        return p_cur, rad_healed

    def forward(
        self,
        x: torch.Tensor,
        expert_alive_mask: Optional[torch.Tensor] = None,
        heal_on_crash: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q_pos = 2.0 * torch.tanh(self.q_pos_proj(x))  # (B, T, 3)
        pos = self.expert_pos.clamp(-2.0, 2.0)        # (E, 3)
        rad = F.softplus(self.log_radius) + 0.45      # (E,)

        do_heal = self.enable_t1000_dynamics if heal_on_crash is None else bool(heal_on_crash)
        if expert_alive_mask is not None and do_heal:
            pos_eff, rad_eff = self._heal_positions_for_crash(q_pos, pos, rad, expert_alive_mask)
        else:
            pos_eff, rad_eff = pos, rad

        # Negative scaled squared 3D Euclidean distance routing score
        diff = q_pos.unsqueeze(2) - pos_eff.view(1, 1, self.n_experts, 3)  # (B, T, E, 3)
        d2 = diff.pow(2).sum(dim=-1)  # (B, T, E)
        logits = -d2 / (2.0 * rad_eff.pow(2).view(1, 1, self.n_experts))

        if expert_alive_mask is not None:
            logits = logits.masked_fill(expert_alive_mask.view(1, 1, -1) < 0.5, -1e9)

        probs = F.softmax(logits, dim=-1)
        top_vals, top_idx = torch.topk(probs, k=self.top_k, dim=-1)
        top_vals = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        gate_w = torch.zeros_like(probs).scatter_(-1, top_idx, top_vals)

        # Record token centroids for post-step steric equilibrium (training only, zero gradient cost)
        if self.training and self.enable_t1000_dynamics:
            with torch.no_grad():
                qf = q_pos.detach().reshape(-1, 3)
                gf = gate_w.detach().reshape(-1, self.n_experts)
                # Pull experts gently toward global query cloud weighted by inverse crowding
                inv_crowd = (1.0 / (gf.mean(dim=0, keepdim=True) + 0.05))
                w_bal = F.softmax(logits.detach().reshape(-1, self.n_experts), dim=-1) * inv_crowd
                w_sum = w_bal.sum(dim=0).unsqueeze(-1).clamp(min=1e-5)
                self._last_q_centroid.copy_(torch.matmul(w_bal.transpose(0, 1), qf) / w_sum)
                self._last_has_q.copy_((w_bal.sum(dim=0) > 1e-4).float().unsqueeze(-1))

        self.last_usage = (gate_w > 0).float().mean(dim=(0, 1)).detach()
        # Strictly ZERO auxiliary loss for Spatial MoE!
        aux_loss = x.new_zeros(())
        return self.experts(x, gate_w), aux_loss


class SpatialMoETransformer(nn.Module):
    """Unified Transformer supporting SM1..SM5 for Experiment 39."""

    def __init__(
        self,
        variant: str,
        vocab_size: int = 256,
        d_model: int = 64,
        n_layers: int = 3,
        n_heads: int = 4,
        d_ff_or_exp: int = 32,
        n_experts: int = 8,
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
        for _ in range(n_layers):
            if variant == "SM1_Dense_SwiGLU_Transformer":
                ffn: nn.Module = SwiGLU(d_model, d_ff_or_exp)
            elif variant == "SM2_Standard_MoE_NoAuxLoss":
                ffn = LinearTopKMoELayer(d_model, n_experts=n_experts, d_exp=d_ff_or_exp, top_k=2, aux_weight=0.0)
            elif variant == "SM3_Switch_MoE_WithAuxLoss":
                ffn = LinearTopKMoELayer(d_model, n_experts=n_experts, d_exp=d_ff_or_exp, top_k=2, aux_weight=0.05)
            elif variant == "SM4_Static3D_MoE":
                ffn = Spatial3DMoELayer(d_model, n_experts=n_experts, d_exp=d_ff_or_exp, top_k=2, enable_t1000_dynamics=False)
            elif variant == "SM5_Spatial_MoE_T1000":
                ffn = Spatial3DMoELayer(d_model, n_experts=n_experts, d_exp=d_ff_or_exp, top_k=2, enable_t1000_dynamics=True)
            else:
                raise ValueError(f"Unknown Exp 39 variant: {variant}")
            self.layers.append(nn.ModuleDict({
                "ln1": RMSNorm(d_model),
                "attn": StandardRoPEAttention(d_model, n_heads),
                "ln2": RMSNorm(d_model),
                "ffn": ffn,
            }))
        self.ln_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        orthogonal_unit_init(self)
        # Re-initialize SM4/SM5 3D expert cube corners cleanly after orthogonal init
        if variant in ("SM4_Static3D_MoE", "SM5_Spatial_MoE_T1000"):
            corners = torch.tensor(
                [[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
                dtype=torch.float32,
            ) * 0.85
            with torch.no_grad():
                for blk in self.layers:
                    blk["ffn"].expert_pos.copy_(corners)
        self.head.weight = self.tok_emb.weight

    def step_steric_repulsion(self) -> None:
        if self.variant == "SM5_Spatial_MoE_T1000":
            for blk in self.layers:
                blk["ffn"].apply_steric_equilibrium_step()

    def get_load_balance_metrics(self) -> Dict[str, float]:
        if self.variant == "SM1_Dense_SwiGLU_Transformer":
            return {"norm_entropy": 1.0, "gini": 0.0, "dead_expert_pct": 0.0, "min_share": 1.0, "max_share": 1.0}
        stats_list = []
        for blk in self.layers:
            u = blk["ffn"].last_usage
            if u is not None:
                stats_list.append(compute_load_balance_stats(u))
        if not stats_list:
            return {"norm_entropy": 0.0, "gini": 1.0, "dead_expert_pct": 100.0, "min_share": 0.0, "max_share": 1.0}
        return {k: float(sum(s[k] for s in stats_list) / len(stats_list)) for k in stats_list[0]}

    def active_macs(self, seq_len: int) -> int:
        D, L = self.d_model, self.n_layers
        attn = L * (seq_len * 4 * D * D + seq_len * seq_len * 2 * D)
        if self.variant == "SM1_Dense_SwiGLU_Transformer":
            ffn = L * seq_len * 3 * D * self.d_ff_or_exp
        else:
            # Active Top-2 experts out of E=8
            ffn = L * seq_len * 2 * 3 * D * self.d_ff_or_exp
        return int(attn + ffn + seq_len * D * self.vocab_size)

    def forward(
        self,
        x: torch.Tensor,
        crash_frac: float = 0.0,
        crash_seed: int = 0,
        return_aux: bool = False,
        heal_on_crash: Optional[bool] = None,
    ):
        B, T = x.shape
        hd = self.d_model // self.n_heads
        cos, sin = build_rope_cache(T, hd, x.device)
        h = self.tok_emb(x)
        total_aux = h.new_zeros(())

        for li, blk in enumerate(self.layers):
            h = h + blk["attn"](blk["ln1"](h), cos, sin)
            h_norm = blk["ln2"](h)
            if self.variant == "SM1_Dense_SwiGLU_Transformer":
                ff_out = blk["ffn"](h_norm)
                if crash_frac > 0.0:
                    # Simulate crashing an equivalent fraction of dense FFN output channels
                    g = torch.Generator(device="cpu").manual_seed(int(crash_seed + li * 31))
                    n_kill = max(1, int(round(self.d_model * float(crash_frac))))
                    perm = torch.randperm(self.d_model, generator=g)[:n_kill]
                    dm = torch.ones((self.d_model,), device=x.device)
                    dm[perm] = 0.0
                    ff_out = ff_out * dm.view(1, 1, -1)
            else:
                emask = make_expert_crash_mask(self.n_experts, crash_frac, x.device, crash_seed + li * 31) if crash_frac > 0.0 else None
                if isinstance(blk["ffn"], Spatial3DMoELayer):
                    ff_out, aux = blk["ffn"](h_norm, expert_alive_mask=emask, heal_on_crash=heal_on_crash)
                else:
                    ff_out, aux = blk["ffn"](h_norm, expert_alive_mask=emask)
                total_aux = total_aux + aux
            h = h + ff_out

        logits = self.head(self.ln_f(h))
        if return_aux:
            return logits, total_aux
        return logits


def build_spatial_moe_matched(
    variant: str,
    vocab_size: int = 256,
    target_params: int = 144000,
    n_layers: int = 3,
    n_heads: int = 4,
    n_experts: int = 8,
) -> Tuple[SpatialMoETransformer, int, float]:
    """
    Matches all MoE variants (SM2..SM5) to target_params (~144K +/- 1.0%) with E=8 experts,
    and matches SM1_Dense_SwiGLU_Transformer on total params (~144K +/- 1.0%, with active MACs
    reported explicitly alongside total params).
    """
    best_m = None
    best_err = 1e9
    best_n = 0
    if variant == "SM1_Dense_SwiGLU_Transformer":
        for dm in [64, 48]:
            for dff in range(32, 320, 2):
                m = SpatialMoETransformer(variant, vocab_size=vocab_size, d_model=dm, n_layers=n_layers, n_heads=n_heads, d_ff_or_exp=dff, n_experts=n_experts)
                n = count_params(m)
                err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
            if best_m is not None and best_err <= 0.6:
                break
    else:
        for dm in [64, 48]:
            for de in range(8, 48):
                m = SpatialMoETransformer(variant, vocab_size=vocab_size, d_model=dm, n_layers=n_layers, n_heads=n_heads, d_ff_or_exp=de, n_experts=n_experts)
                n = count_params(m)
                err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
            if best_m is not None and best_err <= 0.85:
                break
    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name=variant)
    return best_m, best_n, best_err
