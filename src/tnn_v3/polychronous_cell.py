"""
TNN v3: Polychronous Delay-Coupled Continuum Cell
=================================================
Combines:
  1. Single shared cell code + continuous inertia spectrum m_i in (0, 1) with
     concentric 3D radial layout (cerebral core inside -> spinal hubs -> outer fingertip shell).
  2. Differentiable 3D distance-dependent conduction delay ring buffer E(t) in
     (B, L_buf, N, d_h) with exact 2-tap temporal interpolation.
  3. SNN dual-timescale synaptic traces (u_fast, u_slow), phase-timing STE pulse,
     simultaneous arrival coincidence resonance, and exact skew-symmetric order detection.
  4. True O(k) active-set gather/compute/scatter execution during reflex microsteps
     (all cell GEMMs, delay readout, and control bottlenecks run on (B, k, d_h) only).
  5. Bounded convex gated state recurrence (Pre-LN on outgoing messages, no recurrent
     LayerNorm eroding persistent memory across multi-microstep streams).
"""
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn.geometry import constrain_positions, select_cell_morphology
from src.tnn.partial_adj import init_full_adjacency, partial_update_adjacency
from .delay_buffer import compute_delays, preview_arrival_energy, read_delayed_waves


def _gat3(t: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    return torch.gather(t, 1, idx.unsqueeze(-1).expand(-1, -1, t.shape[-1]))


class PolychronousTNNCell(nn.Module):
    def __init__(
        self,
        n_elements: int,
        d_h: int,
        rank_ctrl: int = 3,
        rank_ord: int = 4,
        l_buf: int = 12,
        rho_act: float = 0.45,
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
        self.rank_ord = rank_ord
        self.l_buf = l_buf
        self.rho_act = rho_act
        self.box_limit = box_limit
        self.alpha_cauchy = alpha_cauchy
        self.length_scale = length_scale
        self.surprise_beta = surprise_beta
        self.target_rate = target_rate

        # ---- continuous inertia spectrum: index 0 = heavy cerebral core, N-1 = light fingertip
        raw_mass = torch.linspace(2.4, -2.4, N)
        self.raw_mass = nn.Parameter(raw_mass)
        m0 = torch.sigmoid(raw_mass)

        # ---- concentric 3D radial shell geometry:
        # core (m~0.92) at R~0.53, spinal hubs (m~0.50) at R~1.48, fingertips (m~0.08) at R~2.42
        init_p = torch.zeros(N, 3)
        for i in range(N):
            phi = math.acos(1.0 - 2.0 * (i + 0.5) / N)
            th = math.pi * (1.0 + 5.0 ** 0.5) * i
            rad = 0.35 + 2.25 * (1.0 - float(m0[i]))
            init_p[i, 0] = rad * math.sin(phi) * math.cos(th)
            init_p[i, 1] = rad * math.sin(phi) * math.sin(th)
            init_p[i, 2] = rad * math.cos(phi)
        self.init_raw_p = nn.Parameter(init_p)
        self.init_delta_r = nn.Parameter(torch.zeros(N, 3))

        # ---- 1/4/8-cell morphology prior + bounded finite conduction speed
        self.init_morph_logits = nn.Parameter(torch.zeros(N, 5))
        self.mass_morph_bias = nn.Parameter(torch.tensor([
            [0.90, 0.15, 0.15, 0.15, -0.55],   # light fingertip prior
            [-0.95, 0.45, 0.45, 0.45, 0.95],   # heavy hub prior
        ]))
        self.homeostatic_morph_gain = nn.Parameter(torch.tensor([-0.65, 0.35, 0.35, 0.35, 0.90]))
        self.target_field_density = nn.Parameter(torch.tensor(0.0))
        self.raw_speed = nn.Parameter(torch.tensor(-0.55))   # c0 ~ 1.15 units / microstep
        self.myelin_gain = nn.Parameter(torch.tensor(0.50))

        # ---- shared single-cell projections (run ONLY on active (B, k, d_h))
        self.elem_embed = nn.Parameter(torch.randn(N, d_h) * 0.15)
        self.norm_h = nn.LayerNorm(d_h)
        self.fused_h_proj = nn.Linear(d_h, d_h + 12)       # msg_base (dh), motion (11), salience (1)
        self.axis_timing_proj = nn.Linear(3, d_h + 2)      # shape_sub (dh), t_inc (1), t_thr (1)

        # ---- polychronous coincidence & exact skew-symmetric arrival-order gate
        self.coinc_proj = nn.Linear(d_h, d_h, bias=False)
        self.ord_u = nn.Linear(d_h, rank_ord, bias=False)
        self.ord_out = nn.Linear(rank_ord, d_h, bias=False)
        self.gain_sync = nn.Parameter(torch.tensor(0.85))
        self.gain_ord = nn.Parameter(torch.tensor(0.65))

        # ---- low-rank mass-asymmetric field coupling (control share < 5.5%)
        self.td_down = nn.Linear(d_h, rank_ctrl, bias=False)
        self.td_up = nn.Linear(rank_ctrl, d_h + 8, bias=False)
        self.td_expect = nn.Linear(rank_ctrl, d_h)
        self.bu_down = nn.Linear(d_h, rank_ctrl, bias=False)
        self.bu_up = nn.Linear(rank_ctrl, d_h + 8, bias=False)

        # ---- active-set gated state update (bounded convex recurrence)
        self.gru_h = nn.Linear(d_h, 3 * d_h)
        self.gru_d = nn.Linear(d_h, 3 * d_h, bias=False)

        # ---- cached GPU buffers & homeostatic running stats
        self.register_buffer("arange_n", torch.arange(N).view(1, 1, N))
        self.register_buffer("arange_flat", torch.arange(N).view(1, N))
        self.register_buffer("running_intact_density", torch.tensor(4.5))
        self.register_buffer("running_surprise_mean", torch.tensor(0.5))
        self.register_buffer("running_surprise_std", torch.tensor(0.2))
        self.register_buffer("running_surprise_theta", torch.tensor(0.68))
        self._surp_init = False
        self._dens_init = False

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

    def init_state(
        self,
        batch_size: int,
        tau_morph: float = 0.8,
        alive_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B, N, dh = batch_size, self.N, self.d_h
        raw_p0 = self.init_raw_p.unsqueeze(0).expand(B, -1, -1).contiguous()
        p0 = constrain_positions(raw_p0, box_limit=self.box_limit)
        ml0 = self.morph_prior().unsqueeze(0).expand(B, -1, -1).contiguous()
        dr0 = self.init_delta_r.unsqueeze(0).expand(B, -1, -1).contiguous()
        r0, _, pr0 = select_cell_morphology(ml0, dr0, tau=tau_morph, training=self.training)
        adj0 = init_full_adjacency(
            p0, r0, alpha=self.alpha_cauchy, length_scale=self.length_scale, alive_mask=alive_mask,
        )
        h0 = torch.tanh(self.elem_embed).unsqueeze(0).expand(B, -1, -1).contiguous()
        dev, dt = h0.device, h0.dtype
        hn0 = self.norm_h(h0)
        z_td0 = self.td_down(hn0)
        z_bu0 = torch.zeros(B, N, self.rank_ctrl, device=dev, dtype=dt)
        return {
            "raw_p": raw_p0, "p": p0, "morph_logits": ml0, "delta_r": dr0, "r": r0,
            "morph_probs": pr0, "adj": adj0, "h": h0,
            "u_fast": torch.zeros(B, N, dh, device=dev, dtype=dt),
            "u_slow": torch.zeros(B, N, dh, device=dev, dtype=dt),
            "v": torch.zeros(B, N, device=dev, dtype=dt),
            "kin": torch.zeros(B, N, device=dev, dtype=dt),
            "last_msg": torch.zeros(B, N, dh, device=dev, dtype=dt),
            "ring": torch.zeros(B, self.l_buf, N, dh, device=dev, dtype=dt),
            "energy_ring": torch.zeros(B, self.l_buf, N, device=dev, dtype=dt),
            "z_td_all": z_td0,
            "z_bu_all": z_bu0,
        }

    def compute_surprise_gate(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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
                        0.12 * (cur_rate - self.target_rate) * self.running_surprise_std
                    )
        theta = self.running_surprise_theta.detach().clone()
        g_soft = torch.sigmoid(self.surprise_beta * (s - theta))
        hard = (s > theta).to(s.dtype)
        g_fwd = hard * g_soft
        g_ste = g_fwd + (g_soft - g_soft.detach()) if self.training else g_fwd
        return g_ste, hard

    def step(
        self,
        state: Dict[str, torch.Tensor],
        ext_drive: torch.Tensor,
        step_idx: int = 0,
        active_only: bool = False,
        freeze_geometry: bool = False,
        enable_delay: bool = True,
        enable_coincidence: bool = True,
        scramble_delay: bool = False,
        alive_mask: Optional[torch.Tensor] = None,
        rho_geom: float = 0.5,
        rho_act: Optional[float] = None,
        delta_t: int = 1,
        tau_morph: float = 0.8,
        latched_recv: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        raw_p, p, ml, dr, r = state["raw_p"], state["p"], state["morph_logits"], state["delta_r"], state["r"]
        probs, adj, h = state["morph_probs"], state["adj"], state["h"]
        u_fast, u_slow, v, kin = state["u_fast"], state["u_slow"], state["v"], state["kin"]
        last_msg, ring, energy_ring = state["last_msg"], state["ring"], state["energy_ring"]
        z_td_all, z_bu_all = state["z_td_all"], state["z_bu_all"]

        B, N, dh = h.shape
        m = self.mass()
        mB = m.view(1, N)

        if alive_mask is not None:
            ext_drive = ext_drive * alive_mask.unsqueeze(-1)

        # ---- 1. Cheap O(N^2) scalar wavefront preview & local coverage deficit
        field_density = adj.sum(dim=-1)
        if self.training and alive_mask is None:
            with torch.no_grad():
                d_mean = field_density.detach().mean()
                if not self._dens_init:
                    self.running_intact_density.copy_(d_mean)
                    self._dens_init = True
                else:
                    self.running_intact_density.mul_(0.95).add_(0.05 * d_mean)
        ref_dens = 0.85 * self.running_intact_density.detach().clone() + 0.10 * torch.tanh(self.target_field_density)
        deficit = 0.35 * F.softplus(2.5 * (ref_dens - field_density))

        arr_energy, _ = preview_arrival_energy(
            energy_ring, p, r, adj, self.raw_speed, self.myelin_gain, self.arange_n,
            enable_delay=enable_delay, scramble_delay=scramble_delay,
        )
        ext_energy = ext_drive.norm(dim=-1) / math.sqrt(dh)

        # ---- 2. True Active-Set selection (fixed static k for CUDAGraph safety)
        use_rho_act = self.rho_act if rho_act is None else rho_act
        if active_only:
            k = max(1, min(N, int(round(use_rho_act * N))))
            act_score = 1.35 * ext_energy + 1.85 * arr_energy + 0.30 * deficit + 0.25 * (1.0 - mB)
            if alive_mask is not None:
                act_score = act_score.masked_fill(alive_mask <= 0.5, -1e9)
            _, idx = torch.topk(act_score, k=k, dim=-1, sorted=False)   # (B, k)
            is_full = False
        else:
            k = N
            idx = self.arange_flat.expand(B, N)
            is_full = True

        # ---- 3. Gather ONLY active (B, k, ...) tensors
        if is_full:
            h_act, ext_act = h, ext_drive
            uf_act, us_act, v_act = u_fast, u_slow, v
            p_act, raw_act, ml_act, dr_act, r_act = p, raw_p, ml, dr, r
            m_act = mB.expand(B, N)
            def_act, fd_act = deficit, field_density
            adj_rows = adj
        else:
            h_act = _gat3(h, idx)
            ext_act = _gat3(ext_drive, idx)
            uf_act = _gat3(u_fast, idx)
            us_act = _gat3(u_slow, idx)
            v_act = torch.gather(v, 1, idx)
            p_act = _gat3(p, idx)
            raw_act = _gat3(raw_p, idx)
            ml_act = _gat3(ml, idx)
            dr_act = _gat3(dr, idx)
            r_act = _gat3(r, idx)
            m_act = torch.gather(mB.expand(B, N), 1, idx)
            def_act = torch.gather(deficit, 1, idx)
            fd_act = torch.gather(field_density, 1, idx)
            adj_rows = torch.gather(adj, 1, idx.unsqueeze(-1).expand(-1, -1, N))

        hn_act = self.norm_h(h_act)

        # ---- 4. Fused per-active-element projection (ONE GEMM on (B, k, d_h))
        fp = self.fused_h_proj(hn_act)
        msg_base, motion_raw, sal_raw = torch.split(fp, [dh, 11, 1], dim=-1)

        # ---- 5. Mass-asymmetric low-rank top-down expectation on (B, k, N)
        m_j = m.view(1, 1, N)
        m_i = m_act.unsqueeze(-1)                                       # (B, k, 1)
        w_td = F.relu(m_j - m_i) * adj_rows                             # (B, k, N)
        w_td = w_td / w_td.sum(dim=-1, keepdim=True).clamp(min=0.5)
        z_td = torch.bmm(w_td, z_td_all)                                # (B, k, rc)
        td_cmd = self.td_up(z_td)
        td_state, td_pos, td_morph = torch.split(td_cmd, [dh, 3, 5], dim=-1)
        expected_h = self.td_expect(z_td.detach())

        # Upward coupling from currently cached gated senders z_bu_all
        w_bu_raw = F.relu(m_i - m_j) * adj_rows                         # (B, k, N)
        bu_recv_prev = torch.tanh(w_bu_raw.sum(dim=-1))
        w_bu = w_bu_raw / (w_bu_raw.sum(dim=-1, keepdim=True) + 0.5)
        bu_cmd = self.bu_up(torch.bmm(w_bu, z_bu_all))
        bu_state, bu_pos, bu_morph = torch.split(bu_cmd, [dh, 3, 5], dim=-1)

        # ---- 6. 3D Geometry + 1/4/8-Cell Update (true O(k_geom * N))
        kin_act = torch.zeros(B, k, device=h.device, dtype=h.dtype)
        kin_new = torch.zeros_like(kin)
        do_geom = (not freeze_geometry) and (step_idx % max(1, delta_t) == 0)
        if do_geom:
            if is_full:
                k_geom = max(1, min(N, int(round(rho_geom * N))))
                g_score = (1.0 - 0.65 * mB) * (1.5 + torch.tanh(sal_raw.squeeze(-1))) + 0.35 * deficit + 0.6 * bu_recv_prev
                if alive_mask is not None:
                    g_score = g_score.masked_fill(alive_mask <= 0.5, -1e9)
                _, g_idx = torch.topk(g_score, k=k_geom, dim=-1, sorted=False)
                p_g, raw_g = _gat3(p, g_idx), _gat3(raw_p, g_idx)
                ml_g, dr_g = _gat3(ml, g_idx), _gat3(dr, g_idx)
                def_g = torch.gather(deficit, 1, g_idx).unsqueeze(-1)
                rec_g = torch.gather(bu_recv_prev, 1, g_idx)
                m_g = torch.gather(mB.expand(B, N), 1, g_idx)
                mot_g = _gat3(motion_raw, g_idx)
                u_pos_g = _gat3(td_pos, g_idx) + _gat3(bu_pos, g_idx)
                u_mor_g = _gat3(td_morph, g_idx) + _gat3(bu_morph, g_idx)
            else:
                g_idx = idx
                p_g, raw_g, ml_g, dr_g = p_act, raw_act, ml_act, dr_act
                def_g = def_act.unsqueeze(-1)
                rec_g = bu_recv_prev
                m_g = m_act
                mot_g = motion_raw
                u_pos_g = td_pos + bu_pos
                u_mor_g = td_morph + bu_morph

            dp_l, dm_l, ddr_l = mot_g[..., :3], mot_g[..., 3:8], mot_g[..., 8:11]
            prior_g = _gat3(self.morph_prior().unsqueeze(0).expand(B, -1, -1), g_idx)
            w_m = m.view(1, N, 1)
            center = (p * w_m).sum(dim=1, keepdim=True) / w_m.sum(dim=1, keepdim=True)
            to_center = center - p_g
            diff_g = p_g.unsqueeze(2) - p.unsqueeze(1)
            d2_g = diff_g.pow(2).sum(dim=-1).clamp(min=1e-4)
            rep_push = (torch.exp(-d2_g / 0.45).unsqueeze(-1) * diff_g).sum(dim=2)

            mobility = ((1.0 - m_g) * 0.72 + 0.25 * rec_g).unsqueeze(-1)
            step_dp = mobility * (0.90 * torch.tanh(dp_l + 1.4 * u_pos_g) + 0.14 * rep_push) \
                + 0.28 * def_g * torch.tanh(to_center)
            raw_new = 0.88 * raw_g + step_dp
            p_new = constrain_positions(raw_new, box_limit=self.box_limit)
            kin_g = (p_new - p_g).norm(dim=-1)
            kin_new = kin_new.scatter(1, g_idx, kin_g)

            homeo = (def_g * 1.6) * self.homeostatic_morph_gain.view(1, 1, 5)
            ml_new = 0.72 * ml_g + 0.28 * prior_g + 0.55 * (dm_l + u_mor_g) + homeo
            dr_new = 0.85 * dr_g + 0.25 * ddr_l
            r_new, _, pr_new = select_cell_morphology(ml_new, dr_new, tau=tau_morph, training=self.training)

            g3 = g_idx.unsqueeze(-1).expand(-1, -1, 3)
            g5 = g_idx.unsqueeze(-1).expand(-1, -1, 5)
            raw_p = raw_p.scatter(1, g3, raw_new)
            p = p.scatter(1, g3, p_new)
            ml = ml.scatter(1, g5, ml_new)
            dr = dr.scatter(1, g3, dr_new)
            r = r.scatter(1, g3, r_new)
            probs = probs.scatter(1, g5, pr_new)
            adj = partial_update_adjacency(
                adj, p, r, g_idx, alpha=self.alpha_cauchy,
                length_scale=self.length_scale, alive_mask=alive_mask,
            )
            if is_full:
                p_act, r_act, kin_act = p, r, kin_new
                adj_rows = adj
            else:
                p_act, r_act, kin_act = p_new, r_new, kin_g
                adj_rows = torch.gather(adj, 1, idx.unsqueeze(-1).expand(-1, -1, N))

        # ---- 7. Differentiable 3D Conduction-Delay Ring Readout on (B, k, N)
        deg_act = adj_rows.sum(dim=-1, keepdim=True).clamp(min=1.0)
        adj_rows_norm = adj_rows / deg_act.sqrt()
        d_act, delta_act = compute_delays(
            p_act, p, r, self.raw_speed, self.myelin_gain, self.l_buf,
            enable_delay=enable_delay, scramble_delay=scramble_delay,
        )
        arr_near, arr_far = read_delayed_waves(ring, adj_rows_norm, delta_act, self.arange_n)
        wave_in = arr_near + arr_far + ext_act

        # ---- 8. SNN Dual Synaptic Traces + Polychronous Coincidence & Order Resonance
        beta_slow = (0.72 + 0.23 * m_act).unsqueeze(-1)
        us_new = beta_slow * us_act + (1.0 - beta_slow) * uf_act
        uf_new = 0.30 * uf_act + 0.70 * torch.tanh(wave_in)
        if enable_coincidence:
            near_now = torch.tanh(arr_near + ext_act)
            far_mem = torch.tanh(arr_far) if enable_delay else us_new
            c_sync = self.coinc_proj(near_now * far_mem + 0.50 * uf_new * us_new)
            c_order = torch.tanh(self.ord_out(self.ord_u(us_new))) * uf_new - torch.tanh(self.ord_out(self.ord_u(uf_new))) * us_new
            poly_res = self.gain_sync * c_sync + self.gain_ord * c_order
        else:
            poly_res = 0.0

        # ---- 9. Surprise Gate (active elements only -> natural event-driven wave!)
        pred_aux = (wave_in.detach() - expected_h).pow(2).mean()
        surprise_act = (wave_in - expected_h.detach()).norm(dim=-1) / math.sqrt(dh) + 0.30 * kin_act
        g_act, hard_act = self.compute_surprise_gate(surprise_act)
        if alive_mask is not None:
            am_act = torch.gather(alive_mask, 1, idx)
            g_act = g_act * am_act
            hard_act = hard_act * am_act

        # Compute upward surprise reception for current step
        g_full = g_act if is_full else torch.zeros(B, N, device=h.device, dtype=h.dtype).scatter(1, idx, g_act)
        hard_full = hard_act if is_full else torch.zeros(B, N, device=h.device, dtype=h.dtype).scatter(1, idx, hard_act)
        recv_now_full = torch.tanh((F.relu(m.view(1, N, 1) - m.view(1, 1, N)) * adj * g_full.unsqueeze(1)).sum(dim=-1))
        eff_recv_full = recv_now_full if latched_recv is None else torch.maximum(recv_now_full, latched_recv)
        eff_recv_act = eff_recv_full if is_full else torch.gather(eff_recv_full, 1, idx)

        # ---- 10. Active-Set Bounded Convex Gated State Update (NO recurrent LayerNorm!)
        total_drive = wave_in + poly_res + td_state + bu_state
        z_h, r_h, n_h = self.gru_h(hn_act).chunk(3, dim=-1)
        z_d, r_d, n_d = self.gru_d(total_drive).chunk(3, dim=-1)
        z_gate = torch.sigmoid(z_h + z_d)
        r_gate = torch.sigmoid(r_h + r_d)
        cand = torch.tanh(n_d + r_gate * n_h)
        plasticity = ((1.0 - m_act) * 0.88 + 0.05 + 1.55 * m_act * eff_recv_act).clamp(0.04, 1.0)
        z_eff = plasticity.unsqueeze(-1) * z_gate
        h_act_new = (1.0 - z_eff) * h_act + z_eff * cand

        # ---- 11. SNN Phase-Timing Pulse & Message Emission on (B, k, d_h)
        r_norm = r_act / r_act.norm(dim=-1, keepdim=True).clamp(min=1e-4)
        at = self.axis_timing_proj(r_norm)
        shape_sub = torch.sigmoid(at[..., :dh])
        t_inc = at[..., dh]
        t_thr = at[..., dh + 1]
        coinc_e = (arr_near * arr_far).abs().mean(dim=-1)
        v_cand = 0.72 * v_act + t_inc + 0.12 * fd_act + 0.35 * coinc_e
        v_th = 0.65 + 0.25 * torch.sigmoid(t_thr)
        pulse_soft = torch.sigmoid(4.0 * (v_cand - v_th))
        pulse_hard = (v_cand > v_th).to(h.dtype)
        pulse = pulse_hard + (pulse_soft - pulse_soft.detach()) if self.training else pulse_hard
        v_act_new = v_cand * (1.0 - 0.65 * pulse)

        msg_act = msg_base * shape_sub * (1.0 + 0.60 * pulse.unsqueeze(-1))
        hn_act_new = self.norm_h(h_act_new)
        z_td_act = self.td_down(hn_act_new)
        z_bu_act = self.bu_down(hn_act_new) * g_act.unsqueeze(-1)

        if alive_mask is not None:
            am_a = torch.gather(alive_mask, 1, idx).unsqueeze(-1)
            h_act_new = h_act_new * am_a
            uf_new = uf_new * am_a
            us_new = us_new * am_a
            msg_act = msg_act * am_a
            v_act_new = v_act_new * am_a.squeeze(-1)

        # ---- 12. Scatter back to (B, N, ...) & shift fixed-shape ring buffers
        if is_full:
            dh_full = (h_act_new - h).detach().norm(dim=-1)
            h_next, uf_next, us_next, v_next = h_act_new, uf_new, us_new, v_act_new
            last_msg_next = msg_act
            z_td_next = z_td_act
            z_bu_next = z_bu_act
        else:
            id_dh = idx.unsqueeze(-1).expand(-1, -1, dh)
            id_rc = idx.unsqueeze(-1).expand(-1, -1, self.rank_ctrl)
            dh_act = (h_act_new - h_act).detach().norm(dim=-1)
            dh_full = torch.zeros(B, N, device=h.device, dtype=h.dtype).scatter(1, idx, dh_act)
            h_next = h.scatter(1, id_dh, h_act_new)
            uf_next = u_fast.scatter(1, id_dh, uf_new)
            us_next = u_slow.scatter(1, id_dh, us_new)
            v_next = v.scatter(1, idx, v_act_new)
            last_msg_next = last_msg.scatter(1, id_dh, msg_act)
            z_td_next = z_td_all.scatter(1, id_rc, z_td_act)
            z_bu_next = torch.zeros_like(z_bu_all).scatter(1, id_rc, z_bu_act)

        msg_energy_now = last_msg_next.norm(dim=-1) / math.sqrt(dh)
        # Boost energy ring slot for elements that just fired a surprise pulse
        wave_emit_e = msg_energy_now * (1.0 + 1.5 * g_full)
        ring_next = torch.cat([last_msg_next.unsqueeze(1), ring[:, :-1, :, :]], dim=1)
        energy_ring_next = torch.cat([wave_emit_e.unsqueeze(1), energy_ring[:, :-1, :]], dim=1)

        new_state = {
            "raw_p": raw_p, "p": p, "morph_logits": ml, "delta_r": dr, "r": r,
            "morph_probs": probs, "adj": adj, "h": h_next,
            "u_fast": uf_next, "u_slow": us_next, "v": v_next, "kin": kin_new,
            "last_msg": last_msg_next, "ring": ring_next, "energy_ring": energy_ring_next,
            "z_td_all": z_td_next, "z_bu_all": z_bu_next,
        }
        diag = {
            "hard_fire": hard_full.detach(),
            "recv": recv_now_full.detach(),
            "arr_energy": arr_energy.detach(),
            "dh": dh_full,
            "pred_aux": pred_aux,
            "mean_delay": delta_act.detach().mean(),
            "delta_act": delta_act.detach(),
            "dist_act": d_act.detach(),
        }
        return new_state, diag
