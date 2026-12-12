"""
TNN v2: Embodied Continuum Cell
===============================
All elements share ONE cell code (shared weights).  Role differentiation
(cerebral core <-> spinal hubs <-> piano-finger tips) emerges from a continuous
inertia spectrum m_i in (0, 1):
  - mobility of 3D translation  ~ (1 - m_i)
  - state plasticity (time-constant) ~ (1 - m_i), unlocked by upward surprise
  - 1/4/8-cell morphology prior interpolated by m_i
Control between levels is done through a low-rank, mass-asymmetric field
coupling over the virtual 3D adjacency (no dedicated S/M control networks).

CUDA-Graph safety: no .item(), no host-side branching on tensor values, no
CPU->GPU tensor creation inside step() (cached buffers only).
"""
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn.geometry import constrain_positions, select_cell_morphology
from src.tnn.partial_adj import init_full_adjacency, partial_update_adjacency


def _gat3(t: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather rows of (B, N, C) tensor with (B, k) indices -> (B, k, C)."""
    return torch.gather(t, 1, idx.unsqueeze(-1).expand(-1, -1, t.shape[-1]))


class ContinuumTNNCell(nn.Module):
    def __init__(
        self,
        n_elements: int,
        d_h: int,
        rank_ctrl: int = 3,
        box_limit: float = 3.5,
        alpha_cauchy: float = 0.05,
        length_scale: float = 0.90,
        surprise_beta: float = 4.0,
        target_rate: float = 0.15,
    ):
        super().__init__()
        N = n_elements
        self.N = N
        self.d_h = d_h
        self.rank_ctrl = rank_ctrl
        self.box_limit = box_limit
        self.alpha_cauchy = alpha_cauchy
        self.length_scale = length_scale
        self.surprise_beta = surprise_beta
        self.target_rate = target_rate

        # ---- continuous inertia spectrum: index 0 = heaviest core, N-1 = lightest finger tip
        raw_mass = torch.linspace(2.4, -2.4, N)
        self.raw_mass = nn.Parameter(raw_mass)
        m0 = torch.sigmoid(raw_mass)

        # ---- initial 3D positions: heavy anchors inside, light elements on the outer shell
        init_p = torch.zeros(N, 3)
        for i in range(N):
            phi = math.acos(1.0 - 2.0 * (i + 0.5) / N)
            th = math.pi * (1.0 + 5.0 ** 0.5) * i
            rad = 0.85 + 1.35 * (1.0 - float(m0[i]))
            init_p[i, 0] = rad * math.sin(phi) * math.cos(th)
            init_p[i, 1] = rad * math.sin(phi) * math.sin(th)
            init_p[i, 2] = rad * math.cos(phi)
        self.init_raw_p = nn.Parameter(init_p)
        self.init_delta_r = nn.Parameter(torch.zeros(N, 3))

        # ---- mass-coupled 1/4/8-cell morphology prior
        self.init_morph_logits = nn.Parameter(torch.zeros(N, 5))
        self.mass_morph_bias = nn.Parameter(torch.tensor([
            [0.90, 0.15, 0.15, 0.15, -0.55],   # light finger prior
            [-0.95, 0.45, 0.45, 0.45, 0.95],   # heavy hub prior
        ]))
        self.homeostatic_morph_gain = nn.Parameter(torch.tensor([-0.65, 0.35, 0.35, 0.35, 0.90]))
        self.target_field_density = nn.Parameter(torch.tensor(0.0))

        # ---- ONE shared cell (fused projections)
        self.elem_embed = nn.Parameter(torch.randn(N, d_h) * 0.15)
        self.fused_h_proj = nn.Linear(d_h, 2 * d_h + 12)       # msg_base, bil_key, motion(11), salience(1)
        self.axis_timing_proj = nn.Linear(3, d_h + 2)          # shape_subspace, timing_inc, timing_thr
        self.gru_h = nn.Linear(d_h, 3 * d_h)
        self.gru_d = nn.Linear(d_h, 3 * d_h, bias=False)
        self.norm_h = nn.LayerNorm(d_h)

        # ---- low-rank mass-asymmetric field coupling (control overhead)
        self.td_down = nn.Linear(d_h, rank_ctrl, bias=False)
        self.td_up = nn.Linear(rank_ctrl, d_h + 8, bias=False)
        self.td_expect = nn.Linear(rank_ctrl, d_h)
        self.bu_down = nn.Linear(d_h, rank_ctrl, bias=False)
        self.bu_up = nn.Linear(rank_ctrl, d_h + 8, bias=False)

        # ---- cached GPU buffers / running statistics
        self.register_buffer("offdiag_mask", 1.0 - torch.eye(N).unsqueeze(0))
        self.register_buffer("arange_n", torch.arange(N).unsqueeze(0))
        self.register_buffer("running_intact_density", torch.tensor(4.5))
        self.register_buffer("running_surprise_mean", torch.tensor(0.5))
        self.register_buffer("running_surprise_std", torch.tensor(0.2))
        self.register_buffer("running_surprise_theta", torch.tensor(0.68))
        self._surp_init = False
        self._dens_init = False

    # ------------------------------------------------------------------
    def mass(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_mass)

    def mass_regularization_loss(self) -> torch.Tensor:
        m = self.mass()
        return F.relu(0.050 - m.var(unbiased=False)) + 0.25 * (m.mean() - 0.48).pow(2)

    def morph_prior(self) -> torch.Tensor:
        m = self.mass().unsqueeze(-1)
        return (1.0 - m) * self.mass_morph_bias[0] + m * self.mass_morph_bias[1] + self.init_morph_logits

    def control_param_count(self) -> int:
        mods = [self.td_down, self.td_up, self.td_expect, self.bu_down, self.bu_up]
        return sum(p.numel() for mod in mods for p in mod.parameters())

    # ------------------------------------------------------------------
    def init_state(self, batch_size: int, tau_morph: float = 0.8,
                   alive_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        B, N = batch_size, self.N
        raw_p0 = self.init_raw_p.unsqueeze(0).expand(B, -1, -1).contiguous()
        p0 = constrain_positions(raw_p0, box_limit=self.box_limit)
        ml0 = self.morph_prior().unsqueeze(0).expand(B, -1, -1).contiguous()
        dr0 = self.init_delta_r.unsqueeze(0).expand(B, -1, -1).contiguous()
        r0, w0, pr0 = select_cell_morphology(ml0, dr0, tau=tau_morph, training=self.training)
        adj0 = init_full_adjacency(p0, r0, alpha=self.alpha_cauchy, length_scale=self.length_scale,
                                   alive_mask=alive_mask)
        h0 = self.elem_embed.unsqueeze(0).expand(B, -1, -1).contiguous()
        dev = h0.device
        return {
            "raw_p": raw_p0, "p": p0, "morph_logits": ml0, "delta_r": dr0, "r": r0,
            "morph_probs": pr0, "adj": adj0, "h": h0,
            "v": torch.zeros(B, N, device=dev, dtype=h0.dtype),
            "kin": torch.zeros(B, N, device=dev, dtype=h0.dtype),
        }

    # ------------------------------------------------------------------
    def compute_surprise_gate(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Homeostatic per-element STE gate: g = I[s>theta] * sigmoid(beta (s - theta))."""
        s_det = s.detach()
        if self.training:
            with torch.no_grad():
                b_mean = s_det.mean()
                b_std = s_det.std(unbiased=False).clamp(min=1e-3)
                if not self._surp_init:
                    self.running_surprise_mean.copy_(b_mean)
                    self.running_surprise_std.copy_(b_std)
                    self.running_surprise_theta.copy_(b_mean + 1.0 * b_std)
                    self._surp_init = True
                else:
                    self.running_surprise_mean.mul_(0.94).add_(0.06 * b_mean)
                    self.running_surprise_std.mul_(0.94).add_(0.06 * b_std)
                    cur_rate = (s_det > self.running_surprise_theta).to(s.dtype).mean()
                    self.running_surprise_theta.add_(
                        0.12 * (cur_rate - self.target_rate) * self.running_surprise_std)
        theta = self.running_surprise_theta.detach().clone()
        g_soft = torch.sigmoid(self.surprise_beta * (s - theta))
        hard = (s > theta).to(s.dtype)
        g_fwd = hard * g_soft
        g_ste = g_fwd + (g_soft - g_soft.detach()) if self.training else g_fwd
        return g_ste, hard

    # ------------------------------------------------------------------
    def step(
        self,
        state: Dict[str, torch.Tensor],
        ext_drive: torch.Tensor,
        step_idx: int = 0,
        reflex_only: bool = False,
        freeze_geometry: bool = False,
        alive_mask: Optional[torch.Tensor] = None,
        rho: float = 0.5,
        delta_t: int = 1,
        tau_morph: float = 0.8,
        latched_recv: Optional[torch.Tensor] = None,
        strict_reflex_freeze: bool = False,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        raw_p, p, ml, dr, r = state["raw_p"], state["p"], state["morph_logits"], state["delta_r"], state["r"]
        probs, adj, h, v, kin = state["morph_probs"], state["adj"], state["h"], state["v"], state["kin"]
        B, N, dh = h.shape
        m = self.mass()                       # (N,)
        mB = m.view(1, N)

        h_in = h + ext_drive
        if alive_mask is not None:
            h_in = h_in * alive_mask.unsqueeze(-1)

        # ---------- fused per-element projection (ONE GEMM)
        fp = self.fused_h_proj(h_in)
        msg_base, bil_key, motion_raw, sal_raw = torch.split(fp, [dh, dh, 11, 1], dim=-1)

        # ---------- local field density & coverage deficit
        field_density = adj.sum(dim=-1)       # (B, N)
        if self.training and alive_mask is None:
            with torch.no_grad():
                d_mean = field_density.detach().mean()
                if not self._dens_init:
                    self.running_intact_density.copy_(d_mean)
                    self._dens_init = True
                else:
                    self.running_intact_density.mul_(0.95).add_(0.05 * d_mean)
        ref_dens = 0.85 * self.running_intact_density.detach().clone() + 0.10 * torch.tanh(self.target_field_density)
        deficit = 0.35 * F.softplus(2.5 * (ref_dens - field_density))   # (B, N)

        # ---------- mass-asymmetric low-rank field coupling
        m_j = m.view(1, 1, N)
        m_i = m.view(1, N, 1)
        w_td = F.relu(m_j - m_i) * adj                        # heavier j -> lighter i
        w_td = w_td / w_td.sum(dim=-1, keepdim=True).clamp(min=0.5)
        z_td = torch.bmm(w_td, self.td_down(h_in))            # (B, N, rank)
        td_cmd = self.td_up(z_td)
        td_state, td_pos, td_morph = torch.split(td_cmd, [dh, 3, 5], dim=-1)
        expected_h = self.td_expect(z_td.detach())
        pred_aux = (h_in.detach() - expected_h).pow(2).mean()
        surprise = (h_in - expected_h.detach()).norm(dim=-1) / math.sqrt(dh) + 0.30 * kin
        g_ste, hard_fire = self.compute_surprise_gate(surprise)
        if alive_mask is not None:
            g_ste = g_ste * alive_mask
            hard_fire = hard_fire * alive_mask
        w_bu_raw = F.relu(m_i - m_j) * adj * g_ste.unsqueeze(1)   # lighter sender j (gated) -> heavier i
        recv = torch.tanh(w_bu_raw.sum(dim=-1))                   # (B, N)
        w_bu = w_bu_raw / (w_bu_raw.sum(dim=-1, keepdim=True) + 0.5)
        bu_cmd = self.bu_up(torch.bmm(w_bu, self.bu_down(h_in)))
        bu_state, bu_pos, bu_morph = torch.split(bu_cmd, [dh, 3, 5], dim=-1)

        # ---------- geometry update on top-k active elements (true O(kN))
        kin_new = torch.zeros_like(kin)
        do_geom = (not freeze_geometry) and (step_idx % max(1, delta_t) == 0)
        if do_geom:
            if reflex_only:
                k = max(1, min(N, int(round(0.35 * N))))
                wsel = (1.0 - mB) * (mB < 0.65).to(h.dtype)
            else:
                k = max(1, min(N, int(round(rho * N))))
                wsel = (1.0 - 0.65 * mB)
            score = wsel * (1.5 + torch.tanh(sal_raw.squeeze(-1))) + 0.35 * deficit + 0.6 * recv
            if alive_mask is not None:
                score = score.masked_fill(alive_mask <= 0.5, -1e9)
            _, idx = torch.topk(score, k=k, dim=-1, sorted=False)       # (B, k)

            p_act = _gat3(p, idx)
            raw_act = _gat3(raw_p, idx)
            ml_act = _gat3(ml, idx)
            dr_act = _gat3(dr, idx)
            def_act = torch.gather(deficit, 1, idx).unsqueeze(-1)
            rec_act = torch.gather(recv, 1, idx)
            m_act = torch.gather(mB.expand(B, N), 1, idx)
            mot = _gat3(motion_raw, idx)
            dp_local, dm_local, ddr_local = mot[..., :3], mot[..., 3:8], mot[..., 8:11]
            u_pos = _gat3(td_pos, idx) + _gat3(bu_pos, idx)
            u_morph = _gat3(td_morph, idx) + _gat3(bu_morph, idx)
            prior_act = _gat3(self.morph_prior().unsqueeze(0).expand(B, -1, -1), idx)

            w_m = m.view(1, N, 1)
            center = (p * w_m).sum(dim=1, keepdim=True) / w_m.sum(dim=1, keepdim=True)
            to_center = center - p_act
            diff_act = p_act.unsqueeze(2) - p.unsqueeze(1)                # (B, k, N, 3)
            d2_act = diff_act.pow(2).sum(dim=-1).clamp(min=1e-4)
            rep_push = (torch.exp(-d2_act / 0.45).unsqueeze(-1) * diff_act).sum(dim=2)

            mobility = ((1.0 - m_act) * 0.72 + 0.25 * rec_act).unsqueeze(-1)
            step_dp = mobility * (0.9 * torch.tanh(dp_local + 1.4 * u_pos) + 0.14 * rep_push) \
                + 0.28 * def_act * torch.tanh(to_center)
            raw_new = 0.88 * raw_act + step_dp
            p_new = constrain_positions(raw_new, box_limit=self.box_limit)
            kin_act = (p_new - p_act).norm(dim=-1)
            kin_new = kin_new.scatter(1, idx, kin_act)

            homeo = (def_act * 1.6) * self.homeostatic_morph_gain.view(1, 1, 5)
            ml_new = 0.72 * ml_act + 0.28 * prior_act + 0.55 * (dm_local + u_morph) + homeo
            dr_new = 0.85 * dr_act + 0.25 * ddr_local
            r_new, _, pr_new = select_cell_morphology(ml_new, dr_new, tau=tau_morph, training=self.training)

            idx3 = idx.unsqueeze(-1).expand(-1, -1, 3)
            idx5 = idx.unsqueeze(-1).expand(-1, -1, 5)
            raw_p = raw_p.scatter(1, idx3, raw_new)
            p = p.scatter(1, idx3, p_new)
            ml = ml.scatter(1, idx5, ml_new)
            dr = dr.scatter(1, idx3, dr_new)
            r = r.scatter(1, idx3, r_new)
            probs = probs.scatter(1, idx5, pr_new)
            adj = partial_update_adjacency(adj, p, r, idx, alpha=self.alpha_cauchy,
                                           length_scale=self.length_scale, alive_mask=alive_mask)

        # ---------- SNN-like timing pulse + anisotropic bilinear message passing
        r_norm = r / r.norm(dim=-1, keepdim=True).clamp(min=1e-4)
        at = self.axis_timing_proj(r_norm)
        shape_sub = torch.sigmoid(at[..., :dh])
        t_inc = at[..., dh]
        t_thr = at[..., dh + 1]
        v_cand = 0.72 * v + t_inc + 0.15 * field_density
        v_th = 0.65 + 0.25 * torch.sigmoid(t_thr)
        pulse_soft = torch.sigmoid(4.0 * (v_cand - v_th))
        pulse_hard = (v_cand > v_th).to(h.dtype)
        pulse = pulse_hard + (pulse_soft - pulse_soft.detach()) if self.training else pulse_hard
        v_next = v_cand * (1.0 - 0.65 * pulse)

        msg = msg_base * shape_sub * (1.0 + 0.60 * pulse.unsqueeze(-1))
        if alive_mask is not None:
            msg = msg * alive_mask.unsqueeze(-1)
        deg = adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
        spatial_lin = torch.bmm(adj / deg.sqrt(), msg)
        spatial_msg = spatial_lin + (bil_key * shape_sub) * spatial_lin

        total_drive = spatial_msg + ext_drive + td_state + bu_state

        # ---------- inertia-modulated fused GRU
        z_h, r_h, n_h = self.gru_h(h).chunk(3, dim=-1)
        z_d, r_d, n_d = self.gru_d(total_drive).chunk(3, dim=-1)
        z_gate = torch.sigmoid(z_h + z_d)
        r_gate = torch.sigmoid(r_h + r_d)
        cand = torch.tanh(n_d + r_gate * n_h)
        if strict_reflex_freeze:
            # opt-in diagnostic path (Exp 14 V2K4C): surprise latched across micro-steps,
            # frozen heavy elements skip the update entirely during reflex micro-steps.
            eff_recv = recv if (latched_recv is None or reflex_only) else torch.maximum(recv, latched_recv)
            plasticity = ((1.0 - mB) * 0.86 + 0.06 + 1.65 * mB * eff_recv).clamp(0.04, 1.0)
            z_eff = plasticity.unsqueeze(-1) * z_gate
            if reflex_only:
                fast_mask = ((mB < 0.65) | (recv > 0.15)).to(h.dtype)
                z_eff = z_eff * fast_mask.unsqueeze(-1)
                h_normed = self.norm_h((1.0 - z_eff) * h + z_eff * cand)
                h_next = torch.where(fast_mask.unsqueeze(-1) > 0.5, h_normed, h)
            else:
                h_next = self.norm_h((1.0 - z_eff) * h + z_eff * cand)
        else:
            plasticity = ((1.0 - mB) * 0.86 + 0.06 + 0.78 * mB * recv).clamp(0.04, 1.0)   # (B, N)
            z_eff = plasticity.unsqueeze(-1) * z_gate
            if reflex_only:
                fast_mask = ((mB < 0.65) | (recv > 0.15)).to(h.dtype)
                z_eff = z_eff * fast_mask.unsqueeze(-1)
            h_next = self.norm_h((1.0 - z_eff) * h + z_eff * cand)
        if alive_mask is not None:
            h_next = h_next * alive_mask.unsqueeze(-1)
            v_next = v_next * alive_mask

        new_state = {
            "raw_p": raw_p, "p": p, "morph_logits": ml, "delta_r": dr, "r": r,
            "morph_probs": probs, "adj": adj, "h": h_next, "v": v_next, "kin": kin_new,
        }
        diag = {
            "surprise": surprise.detach(),
            "hard_fire": hard_fire.detach(),
            "recv": recv.detach(),
            "dh": (h_next - h).detach().norm(dim=-1),
            "pred_aux": pred_aux,
            "pulse_rate": pulse_hard.mean().detach(),
        }
        return new_state, diag
