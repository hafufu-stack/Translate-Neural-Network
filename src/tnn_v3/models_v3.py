"""
TNN v3 Model Wrapper (PolychronousTNNModel) and CUDA Graph Wrapper.
"""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn.geometry import compute_repulsion_energy
from .polychronous_cell import PolychronousTNNCell


class PolychronousTNNModel(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_out: int,
        n_elements: int = 20,
        d_h: int = 21,
        rank_ctrl: int = 3,
        rank_ord: int = 4,
        l_buf: int = 12,
        n_steps: int = 12,
        K_microsteps: int = 4,
        rho_act: float = 0.45,
        rho_geom: float = 0.5,
        delta_t: int = 1,
        ro_hidden: int = 14,
        static_geometry: bool = False,
        enable_delay: bool = True,
        enable_coincidence: bool = True,
    ):
        super().__init__()
        self.d_in, self.d_out = d_in, d_out
        self.N = n_elements
        self.d_h = d_h
        self.n_steps = n_steps
        self.K = K_microsteps
        self.default_rho_act = rho_act
        self.default_rho_geom = rho_geom
        self.default_delta_t = delta_t
        self.ro_hidden = ro_hidden
        self.static_geometry = static_geometry
        self.default_enable_delay = enable_delay
        self.default_enable_coincidence = enable_coincidence

        self.cell = PolychronousTNNCell(
            n_elements, d_h, rank_ctrl=rank_ctrl, rank_ord=rank_ord,
            l_buf=l_buf, rho_act=rho_act,
        )

        # ---- Multi-channel element-specialized sensory encoder (nonlinear + linear paths)
        self.in_proj = nn.Linear(d_in, 2 * d_h)
        mix_init = torch.randn(n_elements, 2, d_h) * 0.25
        mix_init[:, 0, :] += 0.85
        self.elem_in_mix = nn.Parameter(mix_init)

        # ---- Compact Pre-LN multi-tier readout (core + attention + fast coincidence trace)
        self.readout_score = nn.Linear(d_h + 3, 1)
        self.readout_norm = nn.LayerNorm(3 * d_h)
        self.readout_head = nn.Sequential(
            nn.Linear(3 * d_h, ro_hidden),
            nn.GELU(),
            nn.Linear(ro_hidden, d_out),
        )

    def encode(self, x_vec: torch.Tensor) -> torch.Tensor:
        p = self.in_proj(x_vec)                                         # (B, 2*d_h)
        fa, fb = p.chunk(2, dim=-1)
        fa = F.gelu(fa)
        # (B, 1, d_h) * (1, N, d_h)
        return (fa.unsqueeze(1) * self.elem_in_mix[:, 0, :].unsqueeze(0)
                + fb.unsqueeze(1) * self.elem_in_mix[:, 1, :].unsqueeze(0))

    def readout(self, h: torch.Tensor, u_fast: torch.Tensor, r: torch.Tensor,
                alive_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        m = self.cell.mass().view(1, -1)
        wm = m if alive_mask is None else m * alive_mask
        core = (h * wm.unsqueeze(-1)).sum(dim=1) / wm.sum(dim=1, keepdim=True).clamp(min=1e-3)

        logits = self.readout_score(torch.cat([h, r], dim=-1)).squeeze(-1)
        if alive_mask is not None:
            logits = logits.masked_fill(alive_mask <= 0.5, -1e9)
        attn = F.softmax(logits, dim=-1).unsqueeze(-1)
        pooled = (h * attn).sum(dim=1)
        fast_pool = (u_fast * attn).sum(dim=1)
        feat = self.readout_norm(torch.cat([core, pooled, fast_pool], dim=-1))
        return self.readout_head(feat)

    def forward(
        self,
        x: torch.Tensor,
        rho_act: Optional[float] = None,
        rho_geom: Optional[float] = None,
        delta_t: Optional[int] = None,
        n_steps: Optional[int] = None,
        K: Optional[int] = None,
        tau_morph: float = 0.75,
        freeze_geometry: bool = False,
        enable_delay: Optional[bool] = None,
        enable_coincidence: Optional[bool] = None,
        scramble_delay: bool = False,
        lesion_frac: float = 0.0,
        lesion_step: int = 1,
        lesion_seed: Optional[int] = None,
        return_Sequence: bool = False,
        return_aux_loss: bool = False,
        return_diagnostics: bool = False,
    ):
        use_rho_act = self.default_rho_act if rho_act is None else rho_act
        use_rho_geom = self.default_rho_geom if rho_geom is None else rho_geom
        use_dt = self.default_delta_t if delta_t is None else delta_t
        use_K = self.K if K is None else K
        use_delay = self.default_enable_delay if enable_delay is None else enable_delay
        use_coinc = self.default_enable_coincidence if enable_coincidence is None else enable_coincidence
        freeze = freeze_geometry or self.static_geometry

        is_seq = (x.dim() == 3)
        B = x.shape[0]
        N = self.N
        T = x.shape[1] if is_seq else (self.n_steps if n_steps is None else n_steps)

        state = self.cell.init_state(B, tau_morph=tau_morph)
        m = self.cell.mass()
        # Outer fingertip/spinal sensory shell receptivity (core awaits delayed wavefronts when K > 1)
        rad_profile = torch.sigmoid(5.0 * (0.58 - m)).view(1, N, 1)
        if not is_seq:
            static_drive = self.encode(x)

        alive_mask = None
        step_logits, pred_losses = [], []
        n_core = N // 4
        tier_lo = (m < 0.33).to(x.dtype).detach()
        tier_hi = (m >= 0.67).to(x.dtype).detach()
        tier_mid = 1.0 - tier_lo - tier_hi
        tiers = [tier_lo, tier_mid, tier_hi]
        tier_fire, tier_wave, tier_dh = [], [], []
        pos_micro, rad_micro, fire_micro, wave_micro = [], [], [], []
        all_fire, all_delay = [], []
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
                    state["u_fast"] = state["u_fast"] * alive_mask.unsqueeze(-1)
                    state["u_slow"] = state["u_slow"] * alive_mask.unsqueeze(-1)
                    state["v"] = state["v"] * alive_mask
                    state["last_msg"] = state["last_msg"] * alive_mask.unsqueeze(-1)
                    state["ring"] = state["ring"] * alive_mask.view(B, 1, N, 1)
                    state["energy_ring"] = state["energy_ring"] * alive_mask.view(B, 1, N)

            drive = self.encode(x[:, t, :]) if is_seq else static_drive * (1.0 if t == 0 else 0.55)
            latched_recv = None
            for tau in range(use_K):
                is_reflex = (tau < use_K - 1)
                if is_seq and use_K > 1:
                    if tau == 0:
                        d_t = drive * rad_profile
                    elif is_reflex:
                        d_t = 0.35 * drive * rad_profile
                    else:
                        d_t = 0.45 * drive * rad_profile
                else:
                    d_t = drive

                state, dg = self.cell.step(
                    state, d_t, step_idx=sidx, active_only=is_reflex,
                    freeze_geometry=freeze, enable_delay=use_delay,
                    enable_coincidence=use_coinc, scramble_delay=scramble_delay,
                    alive_mask=alive_mask, rho_geom=use_rho_geom, rho_act=use_rho_act,
                    delta_t=use_dt, tau_morph=tau_morph, latched_recv=latched_recv,
                )
                latched_recv = dg["recv"] if latched_recv is None else torch.maximum(latched_recv, dg["recv"])
                sidx += 1
                pred_losses.append(dg["pred_aux"])
                if return_diagnostics:
                    tier_fire.append(torch.stack([
                        (dg["hard_fire"] * tm).sum() / (tm.sum() * B).clamp(min=1.0) for tm in tiers
                    ]))
                    tier_wave.append(torch.stack([
                        (dg["arr_energy"] * tm).sum() / (tm.sum() * B).clamp(min=1.0) for tm in tiers
                    ]))
                    tier_dh.append(torch.stack([
                        (dg["dh"] * tm).sum() / (tm.sum() * B).clamp(min=1.0) for tm in tiers
                    ]))
                    all_fire.append(dg["hard_fire"].mean())
                    all_delay.append(dg["mean_delay"])
                    pos_micro.append(state["p"][0].detach())
                    rad_micro.append(state["r"][0].detach())
                    fire_micro.append(dg["hard_fire"][0].detach())
                    wave_micro.append(dg["arr_energy"][0].detach())

            if return_Sequence or t == T - 1:
                step_logits.append(self.readout(state["h"], state["u_fast"], state["r"], alive_mask))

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
            "tier_wave": torch.stack(tier_wave).detach().view(T, use_K, 3),
            "tier_dh": torch.stack(tier_dh).detach().view(T, use_K, 3),
            "gate_fire_rate": float(torch.stack(all_fire).mean().item()),
            "mean_delay": float(torch.stack(all_delay).mean().item()),
            "mass": m.detach(),
            "final_p": state["p"].detach(),
            "final_r": state["r"].detach(),
            "final_adj": state["adj"].detach(),
            "final_delta": dg["delta_act"].detach(),
            "final_dist": dg["dist_act"].detach(),
            "pos_micro": torch.stack(pos_micro, dim=0).view(T, use_K, N, 3),
            "rad_micro": torch.stack(rad_micro, dim=0).view(T, use_K, N, 3),
            "fire_micro": torch.stack(fire_micro, dim=0).view(T, use_K, N),
            "wave_micro": torch.stack(wave_micro, dim=0).view(T, use_K, N),
            "alive_mask": alive_mask,
        }
        return out, diag


class CUDAGraphV3Wrapper:
    """Captures fixed-shape eval forward pass (2D or 3D) of PolychronousTNNModel."""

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
