"""
TNN Core Dynamical Cell (S <-> M Dual Dynamics, SNN Timing & True Partial Update)
=================================================================================
Implements Section 2.1 - 2.4 of the Project TNN specification:
  - Stable Backbone S (indices 0 .. N_S-1) & Mobile Morphers M (indices N_S .. N-1).
  - 3D virtual coordinates p_i(t), 1/4/8-cell anisotropic radii r_i(t), internal
    state h_i(t), and SNN-inspired leaky phase-timing pulse variable v_i(t).
  - True O(kN) indexed partial updates on top-k active mobile elements (rho = k/N_M)
    every delta_t steps.
  - S -> M top-down command (u_pos, u_morph, u_state).
  - M => S STE hard-threshold surprise backflow gate g(t):
      g(t) = I[S(t) > theta] * sigmoid(beta * (S(t) - theta))
    Completely skips S geometry/adjacency update when g_fwd(t) == 0.
  - Homeostatic local field-density sensing: under inference-time element loss
    (Phase 5 lesion), surviving mobile elements detect reduced local field density
    and autonomously expand toward 4/8-cell templates and migrate to restore routing.
"""
from typing import Dict, Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import (
    CELL_VOLUMES,
    constrain_positions,
    select_cell_morphology,
    compute_repulsion_energy,
)
from .partial_adj import (
    init_full_adjacency,
    partial_update_adjacency,
    select_topk_mobile_indices,
)


class TNNCell(nn.Module):
    def __init__(
        self,
        n_stable: int,
        n_mobile: int,
        d_h: int,
        box_limit: float = 3.5,
        alpha_cauchy: float = 0.05,
        length_scale: float = 0.90,
        surprise_z: float = 1.05,
        surprise_beta: float = 4.0,
        # Ablation flags (Phase 4)
        enable_translation: bool = True,
        fixed_1cell: bool = False,
        homogeneous: bool = False,
        enable_topdown: bool = True,
        enable_surprise: bool = True,
    ):
        super().__init__()
        self.n_stable = 0 if homogeneous else n_stable
        self.n_mobile = (n_stable + n_mobile) if homogeneous else n_mobile
        self.n_total = n_stable + n_mobile
        self.orig_n_stable = n_stable
        self.d_h = d_h
        self.box_limit = box_limit
        self.alpha_cauchy = alpha_cauchy
        self.length_scale = length_scale
        self.surprise_z = surprise_z
        self.surprise_beta = surprise_beta

        # Ablation switches
        self.enable_translation = enable_translation
        self.fixed_1cell = fixed_1cell
        self.homogeneous = homogeneous
        self.enable_topdown = enable_topdown
        self.enable_surprise = enable_surprise

        # 1. Learned resting 3D skeleton positions (raw unconstrained) & identity embeddings
        init_p = torch.zeros(self.n_total, 3)
        # Arrange S as well-spaced 3D anchor hubs, M on outer shell
        for i in range(self.n_total):
            phi = math.acos(1.0 - 2.0 * (i + 0.5) / self.n_total)
            theta_ang = math.pi * (1.0 + 5.0 ** 0.5) * i
            rad = 1.15 if (not homogeneous and i < n_stable) else 1.85
            init_p[i, 0] = rad * math.sin(phi) * math.cos(theta_ang)
            init_p[i, 1] = rad * math.sin(phi) * math.sin(theta_ang)
            init_p[i, 2] = rad * math.cos(phi)
        self.init_raw_p = nn.Parameter(init_p)

        # 2. Initial 5-template morph logits: S biased toward 4/8-cell, M toward 1-cell
        init_morph = torch.zeros(self.n_total, 5)
        if homogeneous:
            init_morph[:, :] = torch.tensor([0.3, 0.0, 0.0, 0.0, 0.0])
        else:
            # S: [1-cell, 4-XY, 4-XZ, 4-YZ, 8-cube] -> 4/8-cell hub bias
            init_morph[:n_stable] = torch.tensor([-0.9, 0.45, 0.45, 0.45, 0.85])
            # M: agile 1-cell point bias initially, free to morph to 4/8-cell on demand
            init_morph[n_stable:] = torch.tensor([1.05, -0.15, -0.15, -0.15, -0.55])
        self.init_morph_logits = nn.Parameter(init_morph)
        self.init_delta_r = nn.Parameter(torch.zeros(self.n_total, 3))

        # Compact element identity embedding
        self.elem_embed = nn.Parameter(torch.randn(self.n_total, d_h) * 0.15)

        # 3. Salience scorer for top-k active mobile selection (includes state + timing readiness)
        self.salience_proj = nn.Linear(d_h + 1, 1)

        # 4. S -> M Top-Down Command generator (operates ONLY on k active mobile elements)
        if not homogeneous and enable_topdown and self.n_stable > 0:
            self.s_pool_proj = nn.Linear(d_h, d_h)
            self.cmd_net = nn.Linear(2 * d_h, 3 + 5 + d_h)
            self.s_expect_proj = nn.Linear(d_h, d_h)
        else:
            self.s_pool_proj = None
            self.cmd_net = None
            self.s_expect_proj = None

        # Local mobile self-navigation & morph policy (operates ONLY on k active elements)
        self.mobile_motion_net = nn.Linear(2 * d_h + 4, 3 + 5 + 3)
        # Learnable homeostatic coverage-deficit response (drives 4/8-cell expansion when neighbors lost)
        self.homeostatic_morph_gain = nn.Parameter(torch.tensor([-0.65, 0.35, 0.35, 0.35, 0.90]))
        self.target_field_density = nn.Parameter(torch.tensor(4.2))
        self.register_buffer("running_intact_density", torch.tensor(4.5))
        self._density_init_flag = False

        # 5. M => S Surprise Backflow Gate & Backbone Plasticity (Homeostatic 15% Target Rate)
        self.register_buffer("running_surprise_mean", torch.tensor(0.5))
        self.register_buffer("running_surprise_std", torch.tensor(0.2))
        self.register_buffer("running_surprise_theta", torch.tensor(0.7))
        self._surp_init_flag = False
        self.theta_offset = nn.Parameter(torch.tensor(0.0))

        if not homogeneous and enable_surprise and self.n_stable > 0:
            self.backflow_net = nn.Linear(2 * d_h, d_h + 3 + 5)
        else:
            self.backflow_net = None

        # 6. Anisotropic Spatial Message Passing, Bilinear Docking & SNN-inspired Timing Gate
        self.msg_proj = nn.Linear(d_h, d_h, bias=False)
        self.bilinear_dock = nn.Linear(d_h, d_h, bias=False)
        self.axis_gate = nn.Linear(3, d_h)
        self.timing_drive = nn.Linear(d_h, 2)  # [membrane_increment, threshold_mod]

        # Gated state transition (compact shared weights across all N elements)
        self.state_gru_gate = nn.Linear(2 * d_h, 2 * d_h)
        self.state_candidate = nn.Linear(2 * d_h, d_h)
        self.norm_h = nn.LayerNorm(d_h)

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        tau_morph: float = 0.8,
        alive_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Initialize element positions, morphologies, base adjacency A(0), states, and timing."""
        raw_p0 = self.init_raw_p.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
        p0 = constrain_positions(raw_p0, box_limit=self.box_limit)

        m_logits0 = self.init_morph_logits.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
        dr0 = self.init_delta_r.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
        r0, w_st0, probs0 = select_cell_morphology(
            m_logits0, dr0, tau=tau_morph, training=self.training, fixed_1cell=self.fixed_1cell
        )

        # Compute base adjacency A(0) once at t=0
        adj0 = init_full_adjacency(
            p0, r0, alpha=self.alpha_cauchy, length_scale=self.length_scale, alive_mask=alive_mask
        )

        h0 = self.elem_embed.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
        if alive_mask is not None:
            h0 = h0 * alive_mask.unsqueeze(-1)
        v0 = torch.zeros(batch_size, self.n_total, device=device, dtype=h0.dtype)

        return {
            "raw_p": raw_p0,
            "p": p0,
            "morph_logits": m_logits0,
            "delta_r": dr0,
            "r": r0,
            "morph_weights": w_st0,
            "morph_probs": probs0,
            "adj": adj0,
            "h": h0,
            "v": v0,  # SNN membrane/phase timing potential
        }

    def compute_surprise_gate(self, surprise_val: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute STE hard-threshold surprise gate with homeostatic threshold calibration:
            g(t) = I[S(t) > theta] * sigmoid(beta * (S(t) - theta))
        Calibrates running_surprise_theta toward ~15% sparse firing during normal training,
        while freezing during eval so sudden mid-stream rule shifts trigger sharp bursts.
        """
        if not self.enable_surprise or self.homogeneous or self.n_stable == 0:
            z = torch.zeros_like(surprise_val)
            return z, z

        s_det = surprise_val.detach()
        if self.training:
            with torch.no_grad():
                b_mean = s_det.mean()
                b_std = s_det.std(unbiased=False).clamp(min=1e-3)
                if not self._surp_init_flag:
                    self.running_surprise_mean.copy_(b_mean)
                    self.running_surprise_std.copy_(b_std)
                    self.running_surprise_theta.copy_(b_mean + self.surprise_z * b_std)
                    self._surp_init_flag = True
                else:
                    self.running_surprise_mean.mul_(0.94).add_(0.06 * b_mean)
                    self.running_surprise_std.mul_(0.94).add_(0.06 * b_std)
                    # Proportional homeostatic rate control toward target sparse rate p* = 0.15
                    cur_rate = (s_det > self.running_surprise_theta).float().mean()
                    self.running_surprise_theta.add_(0.12 * (cur_rate - 0.15) * self.running_surprise_std)

        r_theta = self.running_surprise_theta.detach().clone()
        r_std = self.running_surprise_std.detach().clone()
        theta = r_theta + 0.08 * torch.tanh(self.theta_offset) * r_std
        margin = self.surprise_beta * (surprise_val - theta)
        g_soft = torch.sigmoid(margin)
        hard_mask = (surprise_val > theta).to(surprise_val.dtype)
        g_fwd = hard_mask * g_soft
        g_ste = g_fwd + (g_soft - g_soft.detach()) if self.training else g_fwd
        return g_ste, hard_mask

    def step(
        self,
        state: Dict[str, torch.Tensor],
        ext_drive: torch.Tensor,
        step_idx: int,
        rho: float = 0.5,
        delta_t: int = 1,
        tau_morph: float = 0.8,
        alive_mask: Optional[torch.Tensor] = None,
        n_alive_mobile: Optional[int] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Execute one spatiotemporal inference step t -> t+1.

        Args:
            state:      State dict from init_state or previous step.
            ext_drive:  (B, N, d_h) external stimulus/context injected at step t.
            step_idx:   0-based step counter.
            rho:        Active mobile fraction k / N_M in (0, 1].
            delta_t:    Interval (in steps) between coordinate/adjacency updates.
            tau_morph:  Morphology Gumbel-Softmax temperature.
            alive_mask: Optional (B, N) binary survival mask (1=alive, 0=destroyed).
        """
        raw_p = state["raw_p"]
        p = state["p"]
        m_logits = state["morph_logits"]
        delta_r = state["delta_r"]
        r = state["r"]
        w_st = state["morph_weights"]
        probs = state["morph_probs"]
        adj = state["adj"]
        h = state["h"]
        v = state["v"]

        bsz = h.shape[0]
        ns = self.n_stable
        nm = self.n_mobile

        if alive_mask is not None:
            ext_drive = ext_drive * alive_mask.unsqueeze(-1)
            h = h * alive_mask.unsqueeze(-1)

        h_in = h + ext_drive

        # Local field density sensed by each element from current virtual adjacency
        field_density = adj.sum(dim=-1)  # (B, N)
        if self.training and alive_mask is None:
            with torch.no_grad():
                d_mean = field_density.detach().mean()
                if not self._density_init_flag:
                    self.running_intact_density.copy_(d_mean)
                    self._density_init_flag = True
                else:
                    self.running_intact_density.mul_(0.95).add_(0.05 * d_mean)
        ref_dens = 0.85 * self.running_intact_density.detach().clone() + 0.10 * torch.tanh(self.target_field_density)
        # Smooth softplus deficit: small & differentiable when intact, large (>1.0) when neighbors are lesioned!
        density_deficit = 0.35 * F.softplus(2.5 * (ref_dens - field_density))

        # Representative Stable Backbone context summary from PRIOR state h[:, :ns, :] (true top-down prior!)
        if ns > 0 and self.s_pool_proj is not None:
            h_s_prior = h[:, :ns, :] if step_idx > 0 else h_in[:, :ns, :]
            s_weights = F.softmax(h_s_prior.norm(dim=-1), dim=-1).unsqueeze(-1)
            s_context = self.s_pool_proj((h_s_prior * s_weights).sum(dim=1))  # (B, d_h)
        else:
            s_context = None

        do_geom_update = (step_idx % max(1, delta_t)) == 0
        kinetic_energy = torch.zeros(bsz, device=h.device, dtype=h.dtype)
        u_state_full = torch.zeros_like(h_in)

        # ------------------------------------------------------------------
        # A. TRUE O(kN) INDEXED PARTIAL UPDATE FOR MOBILE MORPHERS M
        # ------------------------------------------------------------------
        if nm > 0 and (do_geom_update or (s_context is not None)):
            h_m = h_in[:, ns:, :]  # (B, N_M, d_h)
            v_m = v[:, ns:].unsqueeze(-1)  # (B, N_M, 1)
            salience = self.salience_proj(torch.cat([h_m, v_m], dim=-1)).squeeze(-1)
            # Boost salience of elements experiencing coverage deficit so healing prioritizes near-void survivors
            salience = salience + 0.35 * density_deficit[:, ns:]

            alive_m = alive_mask[:, ns:] if alive_mask is not None else None
            local_idx, global_idx, k_act = select_topk_mobile_indices(
                salience, ns, rho, alive_m, n_alive_mobile=n_alive_mobile
            )
        else:
            local_idx, global_idx, k_act = None, None, 0

        if k_act > 0:
            idx_dh = global_idx.unsqueeze(-1).expand(-1, -1, self.d_h)
            h_act = torch.gather(h_in, dim=1, index=idx_dh)  # (B, k, d_h)
            # STE salience gating passes smooth task gradients into salience_proj while keeping exact value 1.0 in forward!
            sal_act = torch.gather(salience, dim=1, index=local_idx).unsqueeze(-1)  # (B, k, 1)
            sal_sig = torch.sigmoid(sal_act)
            sal_ste = 1.0 + (sal_sig - sal_sig.detach()) if self.training else 1.0
            h_act = h_act * sal_ste
            id_act = torch.gather(self.elem_embed.unsqueeze(0).expand(bsz, -1, -1), dim=1, index=idx_dh)

            # 1) S -> M Top-Down Command ONLY for k active mobile elements: O(k * d_h^2)
            if s_context is not None and self.cmd_net is not None:
                s_ctx_exp = s_context.unsqueeze(1).expand(-1, k_act, -1)
                # Condition command on global S context + element identity/state so S routes specific slots!
                cmd_raw = self.cmd_net(torch.cat([s_ctx_exp, h_act + id_act], dim=-1))  # (B, k, 8 + d_h)
                u_pos = cmd_raw[..., :3]
                u_morph = cmd_raw[..., 3:8]
                u_state = cmd_raw[..., 8:]
                u_state_full = u_state_full.scatter(1, idx_dh, u_state)
            else:
                u_pos = 0.0
                u_morph = 0.0

            # 2) Coordinate & 1/4/8-Cell Morphology Update ONLY on scheduled delta_t steps
            if do_geom_update:
                idx_3 = global_idx.unsqueeze(-1).expand(-1, -1, 3)
                idx_5 = global_idx.unsqueeze(-1).expand(-1, -1, 5)
                p_act_prev = torch.gather(p, dim=1, index=idx_3)
                raw_p_act = torch.gather(raw_p, dim=1, index=idx_3)
                m_log_act = torch.gather(m_logits, dim=1, index=idx_5)
                m_prior_act = torch.gather(
                    self.init_morph_logits.unsqueeze(0).expand(bsz, -1, -1), dim=1, index=idx_5
                )
                dr_act = torch.gather(delta_r, dim=1, index=idx_3)
                def_act = torch.gather(density_deficit, dim=1, index=global_idx).unsqueeze(-1)  # (B, k, 1)

                if ns > 0:
                    s_center = p[:, :ns, :].mean(dim=1, keepdim=True)  # (B, 1, 3)
                else:
                    s_center = p.mean(dim=1, keepdim=True)
                to_center = s_center - p_act_prev  # (B, k, 3)

                # O(kN) short-range pairwise repulsion ONLY for the k active elements against N
                diff_act = p_act_prev.unsqueeze(2) - p.unsqueeze(1)  # (B, k, N, 3)
                d2_act = diff_act.pow(2).sum(dim=-1).clamp(min=1e-4)  # (B, k, N)
                rep_push = (torch.exp(-d2_act / 0.45).unsqueeze(-1) * diff_act).sum(dim=2)  # (B, k, 3)

                mot_in = torch.cat([h_act, id_act, p_act_prev, def_act], dim=-1)  # (B, k, 2*d_h + 4)
                mot_out = self.mobile_motion_net(mot_in)
                dp_local = mot_out[..., :3]
                dm_local = mot_out[..., 3:8]
                ddr_local = mot_out[..., 8:11]

                if self.enable_translation:
                    step_dp = (
                        0.65 * torch.tanh(dp_local + 1.4 * u_pos)
                        + 0.14 * rep_push
                        + 0.28 * def_act * torch.tanh(to_center)
                    )
                    raw_p_act_new = 0.85 * raw_p_act + step_dp
                    p_act_new = constrain_positions(raw_p_act_new, box_limit=self.box_limit)
                else:
                    raw_p_act_new = raw_p_act
                    p_act_new = p_act_prev

                kinetic_energy = (p_act_new - p_act_prev).norm(dim=-1).mean(dim=-1)  # (B,)

                # Morph update anchored smoothly to M's 1-cell prior + context morphing + homeostatic lesion expansion
                homeo_boost = (def_act * 1.6) * self.homeostatic_morph_gain.view(1, 1, 5)
                m_log_act_new = 0.72 * m_log_act + 0.28 * m_prior_act + 0.55 * (dm_local + u_morph) + homeo_boost
                dr_act_new = 0.85 * dr_act + 0.25 * ddr_local

                r_act_new, wst_act_new, pr_act_new = select_cell_morphology(
                    m_log_act_new, dr_act_new, tau=tau_morph, training=self.training, fixed_1cell=self.fixed_1cell
                )

                # Scatter ONLY the k updated elements back into state tensors
                raw_p = raw_p.scatter(1, idx_3, raw_p_act_new)
                p = p.scatter(1, idx_3, p_act_new)
                m_logits = m_logits.scatter(1, idx_5, m_log_act_new)
                delta_r = delta_r.scatter(1, idx_3, dr_act_new)
                r = r.scatter(1, idx_3, r_act_new)
                w_st = w_st.scatter(1, idx_5, wst_act_new)
                probs = probs.scatter(1, idx_5, pr_act_new)

                # TRUE O(kN) row & column slice adjacency update!
                adj = partial_update_adjacency(
                    adj, p, r, global_idx,
                    alpha=self.alpha_cauchy, length_scale=self.length_scale, alive_mask=alive_mask
                )

        # ------------------------------------------------------------------
        # B. M => S SURPRISE BACKFLOW GATE (SKIPPED COMPLETELY WHEN g(t)==0)
        # ------------------------------------------------------------------
        if ns > 0 and nm > 0:
            h_m_curr = h_in[:, ns:, :]
            if alive_mask is not None:
                m_denom = alive_mask[:, ns:].sum(dim=-1, keepdim=True).clamp(min=1.0)
                m_mean = (h_m_curr * alive_mask[:, ns:].unsqueeze(-1)).sum(dim=1) / m_denom
            else:
                m_mean = h_m_curr.mean(dim=1)  # (B, d_h)

            if s_context is not None and self.s_expect_proj is not None:
                expected_m = self.s_expect_proj(s_context)
                # Predictive coding error trains s_expect_proj, while surprise_val detaches expected_m
                pred_aux_loss = (m_mean.detach() - expected_m).pow(2).mean()
                pred_tension = (m_mean - expected_m.detach()).norm(dim=-1) / math.sqrt(self.d_h)
            else:
                pred_aux_loss = torch.zeros((), device=h.device, dtype=h.dtype)
                pred_tension = (h_m_curr - h[:, ns:, :]).norm(dim=-1).mean(dim=-1) / math.sqrt(self.d_h)

            surprise_val = pred_tension + 0.30 * kinetic_energy  # (B,)
            g_ste, hard_fire = self.compute_surprise_gate(surprise_val)
        else:
            pred_aux_loss = torch.zeros((), device=h.device, dtype=h.dtype)
            surprise_val = torch.zeros(bsz, device=h.device, dtype=h.dtype)
            g_ste = surprise_val
            hard_fire = surprise_val
            m_mean = None

        # Execute S backflow without blocking CUDA stream on large batches; skip completely in streaming (B<=4) when g==0
        if self.backflow_net is not None and ns > 0:
            run_bf = True
            if (not self.training) and bsz <= 4:
                run_bf = bool((hard_fire > 0).any().item())
            if run_bf:
                h_s_curr = h_in[:, :ns, :]  # (B, N_S, d_h)
                m_exp = m_mean.unsqueeze(1).expand(-1, ns, -1)
                bf_out = self.backflow_net(torch.cat([h_s_curr, m_exp], dim=-1))  # (B, N_S, d_h + 8)
                g_scale = g_ste.view(bsz, 1, 1)

                dh_s_bf = g_scale * bf_out[..., :self.d_h]
                u_state_s = u_state_full[:, :ns, :] + dh_s_bf
                u_state_full = torch.cat([u_state_s, u_state_full[:, ns:, :]], dim=1)

                if do_geom_update:
                    dp_s = g_scale * 0.15 * torch.tanh(bf_out[..., self.d_h:self.d_h + 3])
                    dm_s = g_scale * 0.25 * bf_out[..., self.d_h + 3:self.d_h + 8]

                    if self.enable_translation:
                        raw_p_s = raw_p[:, :ns, :] + dp_s
                        p_s = constrain_positions(raw_p_s, box_limit=self.box_limit)
                        raw_p = torch.cat([raw_p_s, raw_p[:, ns:, :]], dim=1)
                        p = torch.cat([p_s, p[:, ns:, :]], dim=1)

                    # Stable Backbone S preserves its 4/8-cell hub prior when g_scale == 0!
                    s_prior = self.init_morph_logits[:ns, :].unsqueeze(0).expand(bsz, -1, -1)
                    m_log_s = (1.0 - 0.15 * g_scale) * m_logits[:, :ns, :] + 0.15 * g_scale * s_prior + dm_s
                    r_s, wst_s, pr_s = select_cell_morphology(
                        m_log_s, delta_r[:, :ns, :], tau=tau_morph, training=self.training, fixed_1cell=self.fixed_1cell
                    )
                    m_logits = torch.cat([m_log_s, m_logits[:, ns:, :]], dim=1)
                    r = torch.cat([r_s, r[:, ns:, :]], dim=1)
                    w_st = torch.cat([wst_s, w_st[:, ns:, :]], dim=1)
                    probs = torch.cat([pr_s, probs[:, ns:, :]], dim=1)

                    s_idx = torch.arange(ns, device=h.device).unsqueeze(0).expand(bsz, -1)
                    adj = partial_update_adjacency(
                        adj, p, r, s_idx,
                        alpha=self.alpha_cauchy, length_scale=self.length_scale, alive_mask=alive_mask
                    )

        # ------------------------------------------------------------------
        # C. SNN-INSPIRED TIMING PULSE & ANISOTROPIC SPATIAL MESSAGE PASSING
        # ------------------------------------------------------------------
        # Anisotropic shape signature r_i / ||r_i|| modulates outgoing subspace channels
        r_normed = r / r.norm(dim=-1, keepdim=True).clamp(min=1e-4)  # (B, N, 3)
        shape_subspace = torch.sigmoid(self.axis_gate(r_normed))  # (B, N, d_h)

        # Leaky phase-timing potential v_i(t) & timed pulse event psi_i(t)
        td = self.timing_drive(h_in)
        v_cand = 0.72 * v + td[..., 0] + 0.15 * field_density
        v_thresh = 0.65 + 0.25 * torch.sigmoid(td[..., 1])
        pulse_soft = torch.sigmoid(4.0 * (v_cand - v_thresh))
        pulse_hard = (v_cand > v_thresh).to(h.dtype)
        pulse_ste = (pulse_hard + (pulse_soft - pulse_soft.detach())) if self.training else pulse_hard
        # Refractory soft reset on firing
        v_next = v_cand * (1.0 - 0.65 * pulse_ste)

        # Outgoing signal combines tonic state + timed spike pulse (1 + 0.6 * psi_i(t))
        msg_emit = self.msg_proj(h_in) * shape_subspace * (1.0 + 0.60 * pulse_ste.unsqueeze(-1))
        if alive_mask is not None:
            msg_emit = msg_emit * alive_mask.unsqueeze(-1)

        # Degree-normalized virtual adjacency routing + bilinear spatial docking interaction!
        deg = adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
        adj_norm = adj / deg.sqrt()
        spatial_linear = torch.bmm(adj_norm, msg_emit)  # (B, N, d_h)
        # Multiplicative bilinear resonance when two elements dock closely in 3D space!
        dock_bilinear = self.bilinear_dock(h_in * shape_subspace) * spatial_linear
        spatial_msg = spatial_linear + dock_bilinear

        # Asymmetric time-constant gated update (S retains longer context than agile M)
        total_drive = spatial_msg + ext_drive + u_state_full
        cat_hm = torch.cat([h, total_drive], dim=-1)
        zr = torch.sigmoid(self.state_gru_gate(cat_hm))
        z_gate, r_gate = zr.chunk(2, dim=-1)

        if not self.homogeneous and ns > 0:
            # S has strong inertia bias (slow backbone), M has agile plasticity
            z_s = 0.35 * z_gate[:, :ns, :]
            z_m = 0.85 * z_gate[:, ns:, :] + 0.15
            z_eff = torch.cat([z_s, z_m], dim=1)
        else:
            z_eff = z_gate

        cand = torch.tanh(self.state_candidate(torch.cat([r_gate * h, total_drive], dim=-1)))
        h_next = self.norm_h((1.0 - z_eff) * h + z_eff * cand)
        if alive_mask is not None:
            h_next = h_next * alive_mask.unsqueeze(-1)
            v_next = v_next * alive_mask

        new_state = {
            "raw_p": raw_p,
            "p": p,
            "morph_logits": m_logits,
            "delta_r": delta_r,
            "r": r,
            "morph_weights": w_st,
            "morph_probs": probs,
            "adj": adj,
            "h": h_next,
            "v": v_next,
        }
        step_Diagnostics = {
            "surprise": surprise_val,
            "pred_aux_loss": pred_aux_loss,
            "gate_ste": g_ste,
            "gate_fired": hard_fire,
            "pulse_rate": pulse_hard.mean(),
            "k_active": k_act,
            "s_geom_updated": hard_fire.mean() if (do_geom_update and self.backflow_net is not None and ns > 0) else torch.zeros((), device=h.device),
        }
        return new_state, step_Diagnostics
