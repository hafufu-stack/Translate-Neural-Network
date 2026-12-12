"""
TNN Model Wrapper & Iso-Parameter Baseline Architectures (MLP, GRU, Transformer)
================================================================================
Provides unified interfaces for:
  - TNNModel (supports static vector inputs unrolled over T thinking steps AND
    sequential stream inputs, step-by-step readout for lesion recovery & rule shift,
    and all Phase 4 ablation switches).
  - StaticMLP (adjustable width & depth, supports inference-time unit lesion).
  - StaticGRU (adjustable hidden size & layers, unrolled over T steps or stream).
  - MiniTransformer (slot/sequence attention + FFN, adjustable d_model & layers).
"""
from typing import Dict, Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .tnn_cell import TNNCell
from .geometry import compute_repulsion_energy


class TNNModel(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_out: int,
        n_stable: int = 8,
        n_mobile: int = 24,
        d_h: int = 24,
        n_steps: int = 6,
        rho: float = 0.5,
        delta_t: int = 1,
        box_limit: float = 3.5,
        alpha_cauchy: float = 0.05,
        surprise_z: float = 1.05,
        # Ablation flags
        enable_translation: bool = True,
        fixed_1cell: bool = False,
        homogeneous: bool = False,
        enable_topdown: bool = True,
        enable_surprise: bool = True,
    ):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.n_stable = n_stable
        self.n_mobile = n_mobile
        self.n_total = n_stable + n_mobile
        self.d_h = d_h
        self.n_steps = n_steps
        self.default_rho = rho
        self.default_delta_t = delta_t

        # Localized Chunked Sensory Receptor + Global Context Stream:
        # Partitions d_in into local feature tokens distributed across 3D elements
        # while feeding global context summary primarily to Stable Backbone S.
        self.n_chunks = 6 if (d_in == 36) else min(8, max(2, d_in // 2))
        self.chunk_dim = math.ceil(d_in / self.n_chunks)
        self.padded_in = self.n_chunks * self.chunk_dim

        self.chunk_encoder = nn.Linear(self.chunk_dim, d_h)
        init_aff = torch.full((self.n_total, self.n_chunks), -1.8)
        for i in range(self.n_total):
            init_aff[i, i % self.n_chunks] = 2.4
        self.elem_chunk_logits = nn.Parameter(init_aff)

        d_ctx = max(4, min(12, d_h // 2))
        self.d_ctx = d_ctx
        self.global_ctx_in = nn.Linear(d_in, d_ctx)
        self.global_ctx_out = nn.Linear(d_ctx, d_h)
        ctx_gate_init = torch.full((self.n_total, 1), 0.25)
        if (not homogeneous) and n_stable > 0:
            ctx_gate_init[:n_stable, 0] = 1.15
        self.elem_ctx_gain = nn.Parameter(ctx_gate_init)

        self.cell = TNNCell(
            n_stable=n_stable,
            n_mobile=n_mobile,
            d_h=d_h,
            box_limit=box_limit,
            alpha_cauchy=alpha_cauchy,
            surprise_z=surprise_z,
            enable_translation=enable_translation,
            fixed_1cell=fixed_1cell,
            homogeneous=homogeneous,
            enable_topdown=enable_topdown,
            enable_surprise=enable_surprise,
        )

        # Attention-pooled spatiotemporal readout over surviving elements (allows dynamic healing!)
        self.readout_score = nn.Linear(d_h + 3, 1)  # attends using element state + 3D morphology r_i
        self.readout_head = nn.Sequential(
            nn.Linear(2 * d_h, 2 * d_h),
            nn.GELU(),
            nn.Linear(2 * d_h, d_out),
        )

    def _encode_sensory_drive(self, x_vec: torch.Tensor) -> torch.Tensor:
        """Project (B, d_in) into localized per-element sensory drives (B, N, d_h)."""
        bsz = x_vec.shape[0]
        if x_vec.shape[1] < self.padded_in:
            xp = F.pad(x_vec, (0, self.padded_in - x_vec.shape[1]))
        else:
            xp = x_vec[:, :self.padded_in]
        chunks = xp.view(bsz, self.n_chunks, self.chunk_dim)  # (B, C, chunk_dim)
        chunk_feat = self.chunk_encoder(chunks)  # (B, C, d_h)

        aff = F.softmax(self.elem_chunk_logits, dim=-1)  # (N, C)
        local_drive = torch.einsum("nc,bcd->bnd", aff, chunk_feat)

        g_ctx = self.global_ctx_out(F.gelu(self.global_ctx_in(x_vec))).unsqueeze(1)  # (B, 1, d_h)
        return local_drive + self.elem_ctx_gain.unsqueeze(0) * g_ctx

    def _pool_and_readout(
        self,
        h: torch.Tensor,
        r: torch.Tensor,
        alive_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Readout pooling Stable Backbone summary + attention-weighted all-element summary."""
        ns = self.cell.n_stable
        hr = torch.cat([h, r], dim=-1)  # (B, N, d_h + 3)
        attn_logits = self.readout_score(hr).squeeze(-1)  # (B, N)
        if alive_mask is not None:
            attn_logits = attn_logits.masked_fill(alive_mask <= 0.5, -1e9)
        attn_w = F.softmax(attn_logits, dim=-1).unsqueeze(-1)
        pooled_all = (h * attn_w).sum(dim=1)  # (B, d_h)

        if ns > 0:
            pooled_s = h[:, :ns, :].mean(dim=1)
        else:
            if alive_mask is not None:
                denom = alive_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
                pooled_s = (h * alive_mask.unsqueeze(-1)).sum(dim=1) / denom
            else:
                pooled_s = h.mean(dim=1)

        return self.readout_head(torch.cat([pooled_s, pooled_all], dim=-1))

    def forward(
        self,
        x: torch.Tensor,
        rho: Optional[float] = None,
        delta_t: Optional[int] = None,
        n_steps: Optional[int] = None,
        tau_morph: float = 0.75,
        lesion_frac: float = 0.0,
        lesion_step: int = 1,
        lesion_seed: Optional[int] = None,
        return_Sequence: bool = False,
        return_diagnostics: bool = False,
        return_aux_loss: bool = False,
    ):
        """
        Forward execution of TNN.

        Args:
            x:                  (B, d_in) static input OR (B, T, d_in) stream input.
            rho:                Active mobile update fraction override.
            delta_t:            Geometry update interval override.
            n_steps:            Number of recurrent thinking steps (if x is 2D).
            tau_morph:          Morphology Gumbel-Softmax temperature.
            lesion_frac:        Fraction in [0, 1) of mobile elements M destroyed at lesion_step.
            lesion_step:        Step index at which mobile lesion occurs.
            lesion_seed:        Optional deterministic RNG seed for lesion mask.
            return_Sequence:    If True, return logits for every step (B, T, d_out).
            return_diagnostics: If True, return (logits, diag_dict).
        """
        use_rho = self.default_rho if rho is None else rho
        use_dt = self.default_delta_t if delta_t is None else delta_t

        is_seq = (x.dim() == 3)
        bsz = x.shape[0]
        steps = x.shape[1] if is_seq else (self.n_steps if n_steps is None else n_steps)

        state = self.cell.init_state(bsz, x.device, tau_morph=tau_morph, alive_mask=None)

        # Precompute static sensory drive if input is 2D
        if not is_seq:
            static_drive = self._encode_sensory_drive(x)

        alive_mask = None
        n_alive_mobile = None
        lesion_applied = False

        step_logits = []
        pos_traj = [state["p"].detach()] if return_diagnostics else None
        rad_traj = [state["r"].detach()] if return_diagnostics else None
        prob_traj = [state["morph_probs"].detach()] if return_diagnostics else None
        gate_fires = []
        surprises = []
        pred_losses = []
        pulse_rates = []
        s_geom_updates = []

        for t in range(steps):
            # Apply inference-time mobile element destruction if requested (Phase 5)
            if lesion_frac > 0.0 and (not lesion_applied) and t >= lesion_step:
                lesion_applied = True
                alive_mask = torch.ones(bsz, self.n_total, device=x.device, dtype=x.dtype)
                nm = self.n_mobile
                ns_orig = self.n_stable
                n_kill = int(round(lesion_frac * nm))
                if n_kill > 0:
                    n_alive_mobile = max(1, nm - n_kill)
                    gen = torch.Generator(device="cpu")
                    gen.manual_seed(999 if lesion_seed is None else lesion_seed)
                    perm = torch.randperm(nm, generator=gen)[:n_kill].to(x.device)
                    alive_mask[:, ns_orig + perm] = 0.0
                    # Immediately sever destroyed nodes from cached adjacency and states
                    pair_alive = alive_mask.unsqueeze(2) * alive_mask.unsqueeze(1)
                    state["adj"] = state["adj"] * pair_alive
                    state["h"] = state["h"] * alive_mask.unsqueeze(-1)
                    state["v"] = state["v"] * alive_mask

            if is_seq:
                drive_t = self._encode_sensory_drive(x[:, t, :])
                # After t=0 episode initialization, external stream arrives on front-line Mobile M;
                # Stable Backbone S remains protected internal memory updated via M => S surprise backflow!
                if t >= 1 and (not self.cell.homogeneous) and self.cell.n_stable > 0:
                    s_mask = torch.ones(1, self.n_total, 1, device=x.device, dtype=x.dtype)
                    s_mask[:, :self.cell.n_stable, :] = 0.0
                    drive_t = drive_t * s_mask
            else:
                drive_t = static_drive * (1.0 if t == 0 else 0.55)

            state, s_diag = self.cell.step(
                state,
                drive_t,
                step_idx=t,
                rho=use_rho,
                delta_t=use_dt,
                tau_morph=tau_morph,
                alive_mask=alive_mask,
                n_alive_mobile=n_alive_mobile,
            )

            if return_Sequence or (t == steps - 1):
                logits_t = self._pool_and_readout(state["h"], state["r"], alive_mask=alive_mask)
                step_logits.append(logits_t)

            gate_fires.append(s_diag["gate_fired"])
            surprises.append(s_diag["surprise"])
            pred_losses.append(s_diag["pred_aux_loss"])
            pulse_rates.append(s_diag["pulse_rate"])
            s_geom_updates.append(s_diag["s_geom_updated"])

            if return_diagnostics:
                pos_traj.append(state["p"].detach())
                rad_traj.append(state["r"].detach())
                prob_traj.append(state["morph_probs"].detach())

        out = torch.stack(step_logits, dim=1) if return_Sequence else step_logits[-1]

        if return_aux_loss and (not return_diagnostics):
            rep_energy, _ = compute_repulsion_energy(state["p"], state["r"], active_mask=alive_mask)
            pred_loss_mean = torch.stack(pred_losses).mean()
            mean_m_prob = state["morph_probs"][:, self.cell.n_stable:, :].mean(dim=(0, 1)).clamp(min=1e-6)
            pop_ent = -(mean_m_prob * mean_m_prob.log()).sum() if state["morph_probs"].shape[1] > self.cell.n_stable else 0.0
            aux = rep_energy + 1.5 * pred_loss_mean - 0.10 * pop_ent
            return out, aux

        if not return_diagnostics:
            return out

        rep_energy, _ = compute_repulsion_energy(state["p"], state["r"], active_mask=alive_mask)
        pred_loss_mean = torch.stack(pred_losses).mean()
        gate_stack = torch.stack(gate_fires, dim=1)  # (B, T)
        surp_stack = torch.stack(surprises, dim=1)   # (B, T)

        diag = {
            "repulsion_loss": rep_energy + 1.5 * pred_loss_mean,
            "raw_repulsion_energy": rep_energy,
            "pred_aux_loss": pred_loss_mean,
            "gate_fire_rate_t": gate_stack.mean(),
            "gate_fire_rate": float(gate_stack.detach().mean().item()),
            "gate_per_step": gate_stack.detach(),
            "surprise_per_step": surp_stack.detach(),
            "pulse_rate": float(torch.stack(pulse_rates).detach().mean().item()),
            "s_geom_update_frac": float(torch.stack(s_geom_updates).detach().mean().item()),
            "final_p": state["p"].detach(),
            "final_r": state["r"].detach(),
            "final_morph_probs": state["morph_probs"],
            "final_morph_weights": state["morph_weights"].detach(),
            "final_adj": state["adj"].detach(),
            "pos_traj": torch.stack(pos_traj, dim=1),    # (B, T+1, N, 3)
            "rad_traj": torch.stack(rad_traj, dim=1),    # (B, T+1, N, 3)
            "prob_traj": torch.stack(prob_traj, dim=1),  # (B, T+1, N, 5)
            "alive_mask": alive_mask,
        }
        return out, diag


# ======================================================================
# STATIC BASELINE ARCHITECTURES (MLP, GRU, Mini-Transformer)
# ======================================================================

class StaticMLP(nn.Module):
    """Fixed-topology Multi-Layer Perceptron with LayerNorm, GELU, and lesion support."""
    def __init__(self, d_in: int, d_out: int, hidden_dim: int = 64, n_layers: int = 3):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers

        self.in_proj = nn.Linear(d_in, hidden_dim)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
            )
            for _ in range(max(1, n_layers - 1))
        ])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, d_out)

    def _forward_vec(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = F.gelu(self.in_proj(x))
        if mask is not None:
            h = h * mask
        for blk in self.blocks:
            h = h + blk(h)
            if mask is not None:
                h = h * mask
        return self.out_proj(self.out_norm(h))

    def forward(
        self,
        x: torch.Tensor,
        lesion_frac: float = 0.0,
        lesion_seed: Optional[int] = None,
        return_Sequence: bool = False,
        n_steps: int = 6,
    ) -> torch.Tensor:
        mask = None
        if lesion_frac > 0.0:
            mask = torch.ones(1, self.hidden_dim, device=x.device, dtype=x.dtype)
            n_kill = int(round(lesion_frac * self.hidden_dim))
            if n_kill > 0:
                gen = torch.Generator(device="cpu")
                gen.manual_seed(999 if lesion_seed is None else lesion_seed)
                perm = torch.randperm(self.hidden_dim, generator=gen)[:n_kill].to(x.device)
                mask[:, perm] = 0.0

        if x.dim() == 3:
            # Causal running cumulative mean + current token for stream tasks
            outs = []
            running = torch.zeros_like(x[:, 0, :])
            for t in range(x.shape[1]):
                running = 0.6 * running + 0.4 * x[:, t, :]
                outs.append(self._forward_vec(0.5 * x[:, t, :] + 0.5 * running, mask=mask))
            res = torch.stack(outs, dim=1)
            return res if return_Sequence else res[:, -1, :]

        if return_Sequence:
            # Static MLP cannot self-heal across steps t=1..T: output stays flat after lesion
            out0 = self._forward_vec(x, mask=None)
            out_les = self._forward_vec(x, mask=mask)
            seq = [out0] + [out_les for _ in range(max(1, n_steps - 1))]
            return torch.stack(seq, dim=1)

        return self._forward_vec(x, mask=mask)


class StaticGRU(nn.Module):
    """Fixed-topology Recurrent GRU baseline."""
    def __init__(self, d_in: int, d_out: int, hidden_dim: int = 48, n_layers: int = 1, n_steps: int = 6):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.n_steps = n_steps

        self.in_proj = nn.Linear(d_in, hidden_dim)
        self.cells = nn.ModuleList([nn.GRUCell(hidden_dim, hidden_dim) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, d_out)

    def forward(
        self,
        x: torch.Tensor,
        lesion_frac: float = 0.0,
        lesion_step: int = 1,
        lesion_seed: Optional[int] = None,
        return_Sequence: bool = False,
        n_steps: Optional[int] = None,
    ) -> torch.Tensor:
        is_seq = (x.dim() == 3)
        bsz = x.shape[0]
        steps = x.shape[1] if is_seq else (self.n_steps if n_steps is None else n_steps)

        hs = [torch.zeros(bsz, self.hidden_dim, device=x.device, dtype=x.dtype) for _ in range(self.n_layers)]
        mask = None
        if lesion_frac > 0.0:
            mask = torch.ones(1, self.hidden_dim, device=x.device, dtype=x.dtype)
            n_kill = int(round(lesion_frac * self.hidden_dim))
            if n_kill > 0:
                gen = torch.Generator(device="cpu")
                gen.manual_seed(999 if lesion_seed is None else lesion_seed)
                perm = torch.randperm(self.hidden_dim, generator=gen)[:n_kill].to(x.device)
                mask[:, perm] = 0.0

        outs = []
        if not is_seq:
            inp_base = F.gelu(self.in_proj(x))

        for t in range(steps):
            inp = F.gelu(self.in_proj(x[:, t, :])) if is_seq else inp_base * (1.0 if t == 0 else 0.55)
            cur = inp
            for l_idx, cell in enumerate(self.cells):
                h_new = cell(cur, hs[l_idx])
                if mask is not None and t >= lesion_step:
                    h_new = h_new * mask
                hs[l_idx] = h_new
                cur = h_new
            if return_Sequence or (t == steps - 1):
                outs.append(self.out_proj(self.norm(cur)))

        return torch.stack(outs, dim=1) if return_Sequence else outs[-1]


class MiniTransformer(nn.Module):
    """Compact Multi-Head Self-Attention + FFN baseline over tokenized feature slots."""
    def __init__(
        self,
        d_in: int,
        d_out: int,
        d_model: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        n_slots: int = 9,
        use_seq_mode: bool = False,
    ):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.d_model = d_model
        self.n_heads = max(1, min(n_heads, d_model))
        while d_model % self.n_heads != 0 and self.n_heads > 1:
            self.n_heads -= 1
        self.n_layers = n_layers
        self.n_slots = n_slots
        self.use_seq_mode = use_seq_mode

        # Tokenize static vector into n_slots tokens
        slot_in = math.ceil(d_in / n_slots)
        self.slot_in = slot_in
        self.padded_in = slot_in * n_slots
        self.token_proj = None if use_seq_mode else nn.Linear(slot_in, d_model)
        self.seq_token_proj = nn.Linear(d_in, d_model) if use_seq_mode else None
        max_pos = 32 if use_seq_mode else n_slots
        self.pos_embed = nn.Parameter(torch.randn(1, max_pos, d_model) * 0.05)

        self.qkv_projs = nn.ModuleList([nn.Linear(d_model, 3 * d_model) for _ in range(n_layers)])
        self.o_projs = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(n_layers)])
        self.ffns = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, 2 * d_model),
                nn.GELU(),
                nn.Linear(2 * d_model, d_model),
            )
            for _ in range(n_layers)
        ])
        self.norms1 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.norms2 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_out)

    def _run_tokens(self, tok: torch.Tensor, causal: bool = False, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        bsz, seq_len, dm = tok.shape
        hd = dm // self.n_heads
        h = tok + self.pos_embed[:, :seq_len, :]
        if mask is not None:
            h = h * mask

        causal_mask = None
        if causal:
            causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=tok.device, dtype=torch.bool), diagonal=1)

        for l_idx in range(self.n_layers):
            hn = self.norms1[l_idx](h)
            qkv = self.qkv_projs[l_idx](hn).view(bsz, seq_len, 3, self.n_heads, hd)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(hd)
            if causal_mask is not None:
                scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), -1e9)
            attn = F.softmax(scores, dim=-1)
            ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, dm)
            h = h + self.o_projs[l_idx](ctx)
            if mask is not None:
                h = h * mask
            h = h + self.ffns[l_idx](self.norms2[l_idx](h))
            if mask is not None:
                h = h * mask
        return self.out_norm(h)

    def forward(
        self,
        x: torch.Tensor,
        lesion_frac: float = 0.0,
        lesion_seed: Optional[int] = None,
        return_Sequence: bool = False,
        n_steps: int = 6,
    ) -> torch.Tensor:
        mask = None
        if lesion_frac > 0.0:
            mask = torch.ones(1, 1, self.d_model, device=x.device, dtype=x.dtype)
            n_kill = int(round(lesion_frac * self.d_model))
            if n_kill > 0:
                gen = torch.Generator(device="cpu")
                gen.manual_seed(999 if lesion_seed is None else lesion_seed)
                perm = torch.randperm(self.d_model, generator=gen)[:n_kill].to(x.device)
                mask[:, :, perm] = 0.0

        if x.dim() == 3:
            tok = self.seq_token_proj(x)
            h = self._run_tokens(tok, causal=True, mask=mask)
            logits = self.out_proj(h)
            return logits if return_Sequence else logits[:, -1, :]

        bsz = x.shape[0]
        if x.shape[1] < self.padded_in:
            x_pad = F.pad(x, (0, self.padded_in - x.shape[1]))
        else:
            x_pad = x[:, :self.padded_in]
        slots = x_pad.view(bsz, self.n_slots, self.slot_in)
        tok = self.token_proj(slots)

        if return_Sequence:
            out0 = self.out_proj(self._run_tokens(tok, causal=False, mask=None).mean(dim=1))
            out_les = self.out_proj(self._run_tokens(tok, causal=False, mask=mask).mean(dim=1))
            return torch.stack([out0] + [out_les for _ in range(max(1, n_steps - 1))], dim=1)

        h = self._run_tokens(tok, causal=False, mask=mask)
        return self.out_proj(h.mean(dim=1))
