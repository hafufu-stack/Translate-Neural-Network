"""
TNN v2 model wrapper (ContinuumTNNModel) and CUDA Graph wrapper.
"""
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn.geometry import compute_repulsion_energy
from .continuum_cell import ContinuumTNNCell


class ContinuumTNNModel(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_out: int,
        n_elements: int = 22,
        d_h: int = 21,
        rank_ctrl: int = 3,
        n_steps: int = 5,
        K_microsteps: int = 1,
        rho: float = 0.5,
        delta_t: int = 1,
        static_geometry: bool = False,
        stream_coupled: bool = False,
    ):
        super().__init__()
        self.stream_coupled = stream_coupled
        self.d_in, self.d_out = d_in, d_out
        self.N = n_elements
        self.d_h = d_h
        self.n_steps = n_steps
        self.K = K_microsteps
        self.default_rho = rho
        self.default_delta_t = delta_t
        self.static_geometry = static_geometry
        N = n_elements

        self.cell = ContinuumTNNCell(N, d_h, rank_ctrl=rank_ctrl)

        if stream_coupled:
            # opt-in diagnostic front-end: modality-aware full-vector projection, no peripheral choke
            self.full_in_proj = nn.Linear(d_in, d_h)
            self.elem_in_gate = nn.Parameter(torch.ones(N, d_h))
            self.n_chunks, self.chunk_dim, self.padded_in = 1, d_in, d_in
            self.readout_score = nn.Linear(d_h + 3, 1)
            self.readout_head = nn.Sequential(
                nn.Linear(2 * d_h, 2 * d_h), nn.GELU(), nn.Linear(2 * d_h, d_out))
            return

        # ---- sensory front-end (chunked receptive fields + global context)
        if d_in == 36:
            self.n_chunks = 6
        elif d_in == 16:
            self.n_chunks = 4
        else:
            self.n_chunks = min(8, max(2, d_in // 2))
        self.chunk_dim = math.ceil(d_in / self.n_chunks)
        self.padded_in = self.n_chunks * self.chunk_dim
        self.chunk_encoder = nn.Linear(self.chunk_dim, d_h)
        init_aff = torch.full((N, self.n_chunks), -1.8)
        for i in range(N):
            init_aff[i, i % self.n_chunks] = 2.4
        self.elem_chunk_logits = nn.Parameter(init_aff)
        d_ctx = max(4, min(12, d_h // 2))
        self.global_ctx_in = nn.Linear(d_in, d_ctx)
        self.global_ctx_out = nn.Linear(d_ctx, d_h)
        m0 = self.cell.mass().detach()
        self.elem_ctx_gain = nn.Parameter((0.25 + 0.9 * m0).unsqueeze(-1))

        # ---- readout
        self.readout_score = nn.Linear(d_h + 3, 1)
        self.readout_head = nn.Sequential(
            nn.Linear(2 * d_h, 2 * d_h), nn.GELU(), nn.Linear(2 * d_h, d_out))

    # ------------------------------------------------------------------
    def encode(self, x_vec: torch.Tensor) -> torch.Tensor:
        if self.stream_coupled:
            return F.gelu(self.full_in_proj(x_vec)).unsqueeze(1) * self.elem_in_gate.unsqueeze(0)
        B = x_vec.shape[0]
        if x_vec.shape[1] < self.padded_in:
            xp = F.pad(x_vec, (0, self.padded_in - x_vec.shape[1]))
        else:
            xp = x_vec[:, :self.padded_in]
        chunk_feat = self.chunk_encoder(xp.view(B, self.n_chunks, self.chunk_dim))
        aff = F.softmax(self.elem_chunk_logits, dim=-1)
        local = torch.einsum("nc,bcd->bnd", aff, chunk_feat)
        g = self.global_ctx_out(F.gelu(self.global_ctx_in(x_vec))).unsqueeze(1)
        return local + self.elem_ctx_gain.unsqueeze(0) * g

    def readout(self, h, r, alive_mask=None):
        m = self.cell.mass().view(1, -1)
        wm = m if alive_mask is None else m * alive_mask
        core = (h * wm.unsqueeze(-1)).sum(dim=1) / wm.sum(dim=1, keepdim=True).clamp(min=1e-3)
        logits = self.readout_score(torch.cat([h, r], dim=-1)).squeeze(-1)
        if alive_mask is not None:
            logits = logits.masked_fill(alive_mask <= 0.5, -1e9)
        attn = F.softmax(logits, dim=-1).unsqueeze(-1)
        pooled = (h * attn).sum(dim=1)
        return self.readout_head(torch.cat([core, pooled], dim=-1))

    # ------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        rho: Optional[float] = None,
        delta_t: Optional[int] = None,
        n_steps: Optional[int] = None,
        K: Optional[int] = None,
        tau_morph: float = 0.75,
        freeze_geometry: bool = False,
        lesion_frac: float = 0.0,
        lesion_step: int = 1,
        lesion_seed: Optional[int] = None,
        return_Sequence: bool = False,
        return_aux_loss: bool = False,
        return_diagnostics: bool = False,
    ):
        use_rho = self.default_rho if rho is None else rho
        use_dt = self.default_delta_t if delta_t is None else delta_t
        use_K = self.K if K is None else K
        freeze = freeze_geometry or self.static_geometry
        is_seq = (x.dim() == 3)
        B = x.shape[0]
        N = self.N
        T = x.shape[1] if is_seq else (self.n_steps if n_steps is None else n_steps)

        state = self.cell.init_state(B, tau_morph=tau_morph)
        m = self.cell.mass()
        if not is_seq:
            static_drive = self.encode(x)
        periph = (1.0 - 0.85 * m).view(1, N, 1)

        alive_mask = None
        step_logits, pred_losses = [], []
        n_core = N // 4
        tier_lo = (m < 0.33).to(x.dtype).detach()
        tier_hi = (m >= 0.67).to(x.dtype).detach()
        tier_mid = 1.0 - tier_lo - tier_hi
        tiers = [tier_lo, tier_mid, tier_hi]
        tier_fire, tier_dh = [], []
        pos_traj = [state["p"].detach()] if return_diagnostics else None
        rad_traj = [state["r"].detach()] if return_diagnostics else None
        all_fire = []
        lesion_done = False
        sidx = 0

        for t in range(T):
            if lesion_frac > 0.0 and (not lesion_done) and t >= lesion_step:
                lesion_done = True
                alive_mask = torch.ones(B, N, device=x.device, dtype=x.dtype)
                pool = N - n_core
                n_kill = int(round(lesion_frac * pool))
                if n_kill > 0:
                    gen = torch.Generator(device="cpu")
                    gen.manual_seed(999 if lesion_seed is None else lesion_seed)
                    perm = torch.randperm(pool, generator=gen)[:n_kill].to(x.device)
                    alive_mask[:, n_core + perm] = 0.0
                    pair = alive_mask.unsqueeze(2) * alive_mask.unsqueeze(1)
                    state["adj"] = state["adj"] * pair
                    state["h"] = state["h"] * alive_mask.unsqueeze(-1)
                    state["v"] = state["v"] * alive_mask

            if is_seq:
                drive = self.encode(x[:, t, :])
                if t >= 1 and (not self.stream_coupled):
                    drive = drive * periph
            else:
                drive = static_drive * (1.0 if t == 0 else 0.55)

            latched_recv = None
            for tau in range(use_K):
                if self.stream_coupled:
                    state, dg = self.cell.step(
                        state, drive, step_idx=sidx, reflex_only=(tau < use_K - 1),
                        freeze_geometry=freeze, alive_mask=alive_mask, rho=use_rho,
                        delta_t=use_dt, tau_morph=tau_morph,
                        latched_recv=latched_recv, strict_reflex_freeze=True)
                    latched_recv = dg["recv"] if latched_recv is None else torch.maximum(latched_recv, dg["recv"])
                else:
                    d_t = drive if tau == 0 else drive * 0.5
                    state, dg = self.cell.step(
                        state, d_t, step_idx=sidx, reflex_only=(tau < use_K - 1),
                        freeze_geometry=freeze, alive_mask=alive_mask, rho=use_rho,
                        delta_t=use_dt, tau_morph=tau_morph)
                sidx += 1
                pred_losses.append(dg["pred_aux"])
                if return_diagnostics:
                    tier_fire.append(torch.stack([(dg["hard_fire"] * tm).sum() / (tm.sum() * B).clamp(min=1.0)
                                                  for tm in tiers]))
                    tier_dh.append(torch.stack([(dg["dh"] * tm).sum() / (tm.sum() * B).clamp(min=1.0)
                                                for tm in tiers]))
                    all_fire.append(dg["hard_fire"].mean())
            if return_Sequence or t == T - 1:
                step_logits.append(self.readout(state["h"], state["r"], alive_mask))
            if return_diagnostics:
                pos_traj.append(state["p"].detach())
                rad_traj.append(state["r"].detach())

        out = torch.stack(step_logits, dim=1) if return_Sequence else step_logits[-1]

        if return_aux_loss:
            rep, _ = compute_repulsion_energy(state["p"], state["r"], active_mask=alive_mask)
            pred = torch.stack(pred_losses).mean()
            mprob = state["morph_probs"].mean(dim=(0, 1)).clamp(min=1e-6)
            pop_ent = -(mprob * mprob.log()).sum()
            aux = rep + 1.5 * pred + 2.0 * self.cell.mass_regularization_loss() - 0.10 * pop_ent
            return out, aux
        if not return_diagnostics:
            return out

        diag = {
            "tier_fire": torch.stack(tier_fire).detach().view(T, use_K, 3),
            "tier_dh": torch.stack(tier_dh).detach().view(T, use_K, 3),
            "gate_fire_rate": float(torch.stack(all_fire).mean().item()),
            "mass": m.detach(),
            "final_p": state["p"].detach(), "final_r": state["r"].detach(),
            "final_adj": state["adj"].detach(), "final_probs": state["morph_probs"].detach(),
            "pos_traj": torch.stack(pos_traj, dim=1), "rad_traj": torch.stack(rad_traj, dim=1),
            "alive_mask": alive_mask,
        }
        return out, diag


class CUDAGraphTNNWrapper:
    """Captures a fixed-shape eval forward pass into a CUDA graph and replays it."""

    def __init__(self, model: nn.Module, example_x: torch.Tensor, **fwd_kwargs):
        self.model = model.eval()
        self.static_x = example_x.clone()
        self.kwargs = fwd_kwargs
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.no_grad():
            with torch.cuda.stream(s):
                for _ in range(3):
                    _ = self.model(self.static_x, **self.kwargs)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.no_grad():
            with torch.cuda.graph(self.graph):
                self.static_out = self.model(self.static_x, **self.kwargs)

    def __call__(self, x: torch.Tensor, **_ignored) -> torch.Tensor:
        self.static_x.copy_(x)
        self.graph.replay()
        return self.static_out
