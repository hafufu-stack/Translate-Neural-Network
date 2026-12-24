"""
Experiment 43B Models (~24K +/- 1.0%): Zero-Detection Confound Control, Non-Zero Faults & NeuOS Entropy Guard.

Models:
  1. G1_DelayGRU_Raw                : Standard MultiTap Delay GRU (TG2 baseline, no fault guard)
  2. G2_DelayGRU_ZeroDetect_Rescaled: Identical GRU architecture with zero-activity detection at inference,
                                      rescaling ONLY hidden-input projection & readout by 1/alive_rate
                                      (never scaling recurrent carry h) -- fair zero-detection baseline
  3. G3_VarDropGRU_Rescaled         : Variable-rate p ~ Uniform(0, 0.6) unscaled sequence-fixed mask training
                                      + channel dropout + same inference zero-detect rescaling as G2
  4. G4_TNN_Guard_ZeroDetect        : Legacy TG4 (zero-activity detection only)
  5. G5_TNN_NeuOS_EntropyGuard      : NeuOS-style strictly non-oracle intrinsic multi-symptom health monitor:
                                      detects (a) zero silence, (b) temporal variance collapse (stuck-at-rail +2.0),
                                      and (c) cross-element MAD-RMS & temporal-jump spikes (erratic noise N(0, 2.5^2)),
                                      softly isolating bad elements in both 3D routing & readout + 4-bit Chaos SR

Non-oracle hardware fault modes (severity 30% & 50%, injected from t >= T//4):
  - stuck_at_zero : Faulty units clamped to 0.0
  - stuck_at_rail : Faulty units stuck at constant non-zero rail +2.0 (invisible to zero-detection!)
  - erratic_noise : Faulty units emit N(0, 2.5^2) storm every timestep (invisible to zero-detection!)
"""
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn_v8.stats_v8 import assert_param_budget, count_params, orthogonal_unit_init
from src.tnn_v8.tnn_guard import (
    RMSNorm,
    _make_unit_mask,
    quantize_4bit_uniform,
    snn_chaos_step,
)

MODELS_43B = [
    "G1_DelayGRU_Raw",
    "G2_DelayGRU_ZeroDetect_Rescaled",
    "G3_VarDropGRU_Rescaled",
    "G4_TNN_Guard_ZeroDetect",
    "G5_TNN_NeuOS_EntropyGuard",
]

SHORT_43B = {
    "G1_DelayGRU_Raw": "G1 GRU-Raw",
    "G2_DelayGRU_ZeroDetect_Rescaled": "G2 GRU-ZD",
    "G3_VarDropGRU_Rescaled": "G3 VarDrop",
    "G4_TNN_Guard_ZeroDetect": "G4 TNN-ZD",
    "G5_TNN_NeuOS_EntropyGuard": "G5 NeuOS-G",
}

FAULT_MODES_43B = ["stuck_at_zero", "stuck_at_rail", "erratic_noise"]


def apply_unit_fault_step(
    h: torch.Tensor,
    alive_mask: torch.Tensor,
    fault_mode: str,
    step_seed: int,
    rail_val: float = 2.0,
    noise_std: float = 2.5,
) -> torch.Tensor:
    """
    Injects physical compute-unit fault onto dead units (alive_mask == 0).
    Supports both 2D GRU hidden states (B, H) and 3D TNN element states (B, N, Dh).
    Deterministic per (step_seed) for reproducibility; never invoked during clean CUDA Graph replay.
    """
    m = alive_mask.unsqueeze(-1) if h.dim() == 3 else alive_mask
    if fault_mode == "stuck_at_zero":
        return h * m
    if fault_mode == "stuck_at_rail":
        return h * m + (1.0 - m) * float(rail_val)
    if fault_mode == "erratic_noise":
        g = torch.Generator(device="cpu").manual_seed(int(step_seed))
        storm = torch.randn(h.shape, generator=g, dtype=h.dtype).to(h.device) * float(noise_std)
        return h * m + (1.0 - m) * storm
    raise ValueError(f"Unknown fault_mode: {fault_mode}")


class DelayGRUControl43B(nn.Module):
    """Covers G1 (raw), G2 (zero-detect rescaled), and G3 (variable Uniform(0,0.6) dropout + zero-detect rescaled)."""

    def __init__(
        self,
        in_ch: int,
        n_classes: int,
        hidden_dim: int,
        taps: Tuple[int, ...] = (1, 4, 16, 48),
        zero_detect_rescale: bool = False,
        var_dropout_max: float = 0.0,
        var_channel_drop_max: float = 0.0,
    ):
        super().__init__()
        self.in_ch = in_ch
        self.hidden_dim = hidden_dim
        self.taps = taps
        self.zero_detect_rescale = bool(zero_detect_rescale)
        self.var_dropout_max = float(var_dropout_max)
        self.var_channel_drop_max = float(var_channel_drop_max)

        self.gru = nn.GRU(in_ch, hidden_dim, num_layers=1, batch_first=True)
        self.tap_weights = nn.Parameter(torch.ones(len(taps)) / float(len(taps)))
        self.norm = RMSNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim * 2, n_classes)
        orthogonal_unit_init(self)

    def forward(
        self,
        x: torch.Tensor,
        fault_mode: str = "none",
        fault_frac: float = 0.0,
        fault_seed: int = 0,
    ) -> torch.Tensor:
        B, T, C = x.shape
        if self.training and self.var_channel_drop_max > 0.0:
            pc = float(torch.empty(1).uniform_(0.0, self.var_channel_drop_max).item())
            if pc > 0.01:
                if C > 1:
                    cmask = (torch.rand((B, 1, C), device=x.device) >= pc).float()
                    x = x * cmask / max(0.2, 1.0 - pc)
                else:
                    tmask = (torch.rand((B, T, 1), device=x.device) >= pc).float()
                    x = x * tmask / max(0.2, 1.0 - pc)

        has_fault = (fault_frac > 0.0) and (fault_mode != "none")
        train_drop = self.training and (self.var_dropout_max > 0.0)

        if (not has_fault) and (not train_drop) and (not self.zero_detect_rescale):
            out, _ = self.gru(x)
            ro_out = out
        else:
            h = x.new_zeros((B, self.hidden_dim))
            t_fault = T // 4
            if has_fault:
                alive = _make_unit_mask(B, self.hidden_dim, fault_frac, x.device, fault_seed)
            elif train_drop:
                # Per-sample failure rate p ~ Uniform(0, 0.6), unscaled {0,1} sequence-fixed mask
                p_samp = torch.empty((B, 1), device=x.device).uniform_(0.0, self.var_dropout_max)
                alive = (torch.rand((B, self.hidden_dim), device=x.device) >= p_samp).float()
            else:
                alive = None

            w_ih = self.gru.weight_ih_l0
            w_hh = self.gru.weight_hh_l0
            b_ih = self.gru.bias_ih_l0
            b_hh = self.gru.bias_hh_l0
            gi_all = F.linear(x, w_ih, b_ih)

            ro_outs = []
            for t in range(T):
                if self.zero_detect_rescale and t > 0:
                    obs_alive = (h.detach().abs() > 1e-6).float()
                    alive_rate = obs_alive.mean(dim=-1, keepdim=True).clamp(min=0.15)
                    # Rescale ONLY recurrent projection contribution (never rescale carry h itself!)
                    gh = F.linear(h, w_hh) / alive_rate + b_hh
                else:
                    gh = F.linear(h, w_hh, b_hh)

                i_r, i_z, i_n = gi_all[:, t].chunk(3, dim=-1)
                h_r, h_z, h_n = gh.chunk(3, dim=-1)
                r = torch.sigmoid(i_r + h_r)
                z = torch.sigmoid(i_z + h_z)
                n = torch.tanh(i_n + r * h_n)
                h = (1.0 - z) * n + z * h

                if has_fault and t >= t_fault:
                    h = apply_unit_fault_step(h, alive, fault_mode=fault_mode, step_seed=fault_seed * 1009 + t)
                elif train_drop and t >= t_fault:
                    h = h * alive

                if self.zero_detect_rescale:
                    obs_post = (h.detach().abs() > 1e-6).float()
                    post_rate = obs_post.mean(dim=-1, keepdim=True).clamp(min=0.15)
                    ro_outs.append(h / post_rate)
                else:
                    ro_outs.append(h)

            ro_out = torch.stack(ro_outs, dim=1)

        w_t = F.softmax(self.tap_weights, dim=0)
        tap_sum = ro_out.new_zeros((B, self.hidden_dim))
        for k, tap in enumerate(self.taps):
            idx = max(0, T - 1 - tap)
            tap_sum = tap_sum + w_t[k] * ro_out[:, idx, :]
        feat = torch.cat([self.norm(ro_out.mean(dim=1)), self.norm(tap_sum)], dim=-1)
        return self.head(feat)


def compute_neuos_intrinsic_health(
    h: torch.Tensor,
    ring: torch.Tensor,
    step_idx: int,
) -> torch.Tensor:
    """
    Strictly Non-Oracle NeuOS Multi-Symptom Intrinsic Element Health Estimator (CUDA Graph safe):
    Returns soft health score in (0, 1] of shape (B, N) detecting:
      1. Zero silence (stuck_at_zero): mean(|h_j|) < 1e-5
      2. Temporal variance collapse (stuck_at_rail +2.0 or any constant): Var_t(ring[:3]) < 1e-5
      3. Amplitude & temporal-jump spike (erratic_noise N(0, 2.5^2)): cross-element MAD-RMS z-score
         or step-delta |h_t - h_{t-1}| outlier relative to healthy sibling elements
    """
    B, N, _ = h.shape
    if step_idx == 0:
        return h.new_ones((B, N))

    hd = h.detach()
    # 1. Zero-activity check
    abs_mean = hd.abs().mean(dim=-1)  # (B, N)
    alive_zero = torch.sigmoid((abs_mean - 1e-4) * 5000.0)

    # 2. Temporal variance collapse check (active once >= 3 frames exist in ring buffer)
    if step_idx >= 3:
        # Compare current h with previous two frames ring[:, 0], ring[:, 1]
        win3 = torch.stack([hd, ring[:, 0].detach(), ring[:, 1].detach()], dim=1)  # (B, 3, N, Dh)
        t_var = win3.var(dim=1, unbiased=False).mean(dim=-1)  # (B, N)
        # Healthy dynamic GRU elements have t_var >> 1e-4; constant rails have t_var == 0.0
        alive_var = torch.sigmoid((t_var - 2e-5) * 200000.0)
    else:
        alive_var = h.new_ones((B, N))

    # 3. Cross-element robust MAD-RMS & temporal jump anomaly check (catches erratic noise storms)
    # Use deterministic sort-based median (exact for both even/odd N, 100% bit-exact in CUDA Graphs)
    i_lo = (N - 1) // 2
    i_hi = N // 2
    rms = torch.sqrt(hd.pow(2).mean(dim=-1) + 1e-8)  # (B, N)
    rms_s = torch.sort(rms, dim=1).values
    med_rms = 0.5 * (rms_s[:, i_lo : i_lo + 1] + rms_s[:, i_hi : i_hi + 1])
    dev_rms_s = torch.sort((rms - med_rms).abs(), dim=1).values
    mad_rms = (0.5 * (dev_rms_s[:, i_lo : i_lo + 1] + dev_rms_s[:, i_hi : i_hi + 1])).clamp(min=0.06)
    z_rms = (rms - med_rms) / (1.4826 * mad_rms)

    # Also check high absolute ceiling (> 1.25 exceeds GRU tanh bound [-1, 1]!)
    over_bound = (rms - 1.25).clamp(min=0.0)
    # Temporal jump relative to sibling median
    prev_h = ring[:, 0].detach()
    jump = torch.sqrt((hd - prev_h).pow(2).mean(dim=-1) + 1e-8)
    jump_s = torch.sort(jump, dim=1).values
    med_j = 0.5 * (jump_s[:, i_lo : i_lo + 1] + jump_s[:, i_hi : i_hi + 1])
    dev_j_s = torch.sort((jump - med_j).abs(), dim=1).values
    mad_j = (0.5 * (dev_j_s[:, i_lo : i_lo + 1] + dev_j_s[:, i_hi : i_hi + 1])).clamp(min=0.08)
    z_jump = (jump - med_j) / (1.4826 * mad_j)

    # Smooth suppression when clearly anomalous (intact healthy elements stay at z < 3, over_bound == 0 -> ~1.0)
    spike_score = torch.maximum(z_rms - 4.0, z_jump - 4.5).clamp(min=0.0) + 12.0 * over_bound
    alive_amp = torch.sigmoid(3.5 - 2.5 * spike_score)

    health = (alive_zero * alive_var * alive_amp).clamp(0.0, 1.0)
    return health


class TNNGuard43B(nn.Module):
    """Covers G4 (legacy zero-detect only) and G5 (NeuOS multi-symptom intrinsic health guard + 4-bit Chaos SR)."""

    def __init__(
        self,
        in_ch: int,
        n_classes: int,
        n_elem: int = 16,
        d_h: int = 36,
        l_buf: int = 8,
        use_neuos_guard: bool = False,
        use_4bit_chaos: bool = False,
        stride: int = 8,
        ro_h: Optional[int] = None,
    ):
        super().__init__()
        self.in_ch = in_ch
        self.n_classes = n_classes
        self.n_elem = n_elem
        self.d_h = d_h
        self.l_buf = l_buf
        self.use_neuos_guard = bool(use_neuos_guard)
        self.use_4bit_chaos = bool(use_4bit_chaos)
        self.stride = stride
        self.n_bands = 4
        assert d_h % self.n_bands == 0
        self.band_dim = d_h // self.n_bands

        self.stem_conv = nn.Conv1d(in_ch, d_h, kernel_size=stride + 3, stride=stride, padding=(stride + 3) // 2)
        self.stem_norm = RMSNorm(d_h)
        self.elem_in_w = nn.Parameter(torch.randn(n_elem, d_h) * 0.85)
        self.elem_in_b = nn.Parameter(torch.zeros(n_elem, d_h))

        self.init_pos = nn.Parameter(torch.randn(n_elem, 3) * 0.9)
        self.inertia_logit = nn.Parameter(torch.linspace(-2.0, 2.0, n_elem))
        self.log_speed = nn.Parameter(torch.zeros(n_elem))
        self.omega = nn.Parameter(torch.linspace(0.4, 2.2, self.n_bands).view(1, self.n_bands, 1, 1))
        self.phase_off = nn.Parameter(torch.zeros(n_elem, self.n_bands))

        r_aff = max(8, d_h // 2)
        self.aff_q = nn.Linear(d_h, r_aff, bias=False)
        self.aff_k = nn.Linear(d_h, r_aff, bias=False)
        self.cell = nn.GRUCell(2 * d_h, d_h)
        self.move_net = nn.Linear(2 * d_h + 1, 3)
        self.wake_scale = nn.Parameter(torch.tensor(2.0))
        self.wake_bias = nn.Parameter(torch.tensor(-0.5))

        self.out_norm = RMSNorm(d_h)
        rh = int(ro_h) if ro_h is not None else d_h
        self.readout = nn.Sequential(
            nn.Linear(2 * d_h, rh),
            nn.SiLU(),
            nn.Linear(rh, n_classes),
        )
        orthogonal_unit_init(self)
        with torch.no_grad():
            self.elem_in_w.copy_(torch.randn_like(self.elem_in_w) * 0.85)

    def forward(
        self,
        x: torch.Tensor,
        fault_mode: str = "none",
        fault_frac: float = 0.0,
        fault_seed: int = 0,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        N, Dh, Lbuf = self.n_elem, self.d_h, self.l_buf

        frames = F.silu(self.stem_norm(self.stem_conv(x.transpose(1, 2)).transpose(1, 2)))
        S = frames.shape[1]

        pos = 2.5 * torch.tanh(self.init_pos).unsqueeze(0).expand(B, N, 3).clone()
        h = x.new_zeros((B, N, Dh))
        ring = x.new_zeros((B, Lbuf, N, Dh))
        z_chaos = torch.linspace(-0.7, 0.7, N, device=x.device).view(1, N, 1).expand(B, N, 3).clone()

        mass = torch.sigmoid(self.inertia_logit).view(1, N, 1)
        speed = (F.softplus(self.log_speed) + 0.45).view(1, 1, N)

        s_fault = max(1, S // 4)
        has_fault = (fault_frac > 0.0) and (fault_mode != "none")
        hw_mask = _make_unit_mask(B, N, fault_frac, x.device, fault_seed) if has_fault else x.new_ones((B, N))

        pooled_hist = []
        for s in range(S):
            if self.use_neuos_guard:
                health = compute_neuos_intrinsic_health(h, ring, s)
            else:
                # Legacy G4 zero-activity detection only
                health = x.new_ones((B, N)) if s == 0 else (h.detach().abs().sum(dim=-1) > 1e-6).float()

            obs_def = (1.0 - health.mean(dim=1, keepdim=True)).unsqueeze(-1).expand(B, N, 1)

            if self.use_4bit_chaos:
                # Use health-gated h_drive so erratic noise cannot hijack oscillator
                h_drv = (h[..., :3] * health.unsqueeze(-1)).detach()
                z_chaos = snn_chaos_step(z_chaos, h_drv)
                pos_eff = quantize_4bit_uniform(pos, -2.5, 2.5, dither=z_chaos)
            else:
                pos_eff = pos

            diff = pos_eff.unsqueeze(2) - pos_eff.unsqueeze(1)
            dist = torch.sqrt(diff.pow(2).sum(dim=-1) + 1e-5)
            delay = (dist / speed).clamp(0.0, float(Lbuf - 1) - 1e-4)
            if self.use_4bit_chaos:
                delay = quantize_4bit_uniform(delay, 0.0, float(Lbuf - 1) - 1e-4, dither=z_chaos[..., 0].unsqueeze(2))

            # Clean affinity routing: softly isolate unhealthy senders before softmax!
            h_clean = h * health.unsqueeze(-1) if self.use_neuos_guard else h
            q_a = self.aff_q(h_clean)
            k_a = self.aff_k(h_clean)
            aff_logits = torch.matmul(q_a, k_a.transpose(-2, -1)) * (1.0 / math.sqrt(q_a.shape[-1]))
            if self.use_neuos_guard:
                # Log-health barrier suppresses unhealthy senders smoothly (falls back cleanly if all low)
                aff_logits = aff_logits + torch.log(health.clamp(min=1e-4)).unsqueeze(1) * 4.0
            else:
                aff_logits = aff_logits.masked_fill(health.unsqueeze(1) < 0.5, -1e9)
            aff = F.softmax(aff_logits, dim=-1)

            t0 = delay.floor().long().clamp(0, Lbuf - 1)
            t1 = (t0 + 1).clamp(max=Lbuf - 1)
            alpha = (delay - t0.float()).unsqueeze(-1)

            r_flat = ring.permute(0, 2, 1, 3).reshape(B * N, Lbuf, Dh)
            b_idx = torch.arange(B, device=x.device).view(B, 1, 1)
            j_idx = torch.arange(N, device=x.device).view(1, 1, N)
            flat_j = (b_idx * N + j_idx).expand(B, N, N)
            v_del = (1.0 - alpha) * r_flat[flat_j, t0] + alpha * r_flat[flat_j, t1]

            ph_i = self.phase_off.transpose(0, 1).view(1, self.n_bands, N, 1)
            ph_j = self.phase_off.transpose(0, 1).view(1, self.n_bands, 1, N)
            wave = torch.cos(self.omega * delay.unsqueeze(1) + ph_i - ph_j)
            w_eff = aff.unsqueeze(1) * (0.5 + 0.5 * wave)

            v_b = v_del.view(B, N, N, self.n_bands, self.band_dim).permute(0, 3, 1, 2, 4)
            msg = (w_eff.unsqueeze(-1) * v_b).sum(dim=3).permute(0, 2, 1, 3).reshape(B, N, Dh)

            inp = frames[:, s].unsqueeze(1) * self.elem_in_w.unsqueeze(0) + self.elem_in_b.unsqueeze(0)
            surp = (inp - msg).pow(2).mean(dim=-1, keepdim=True).sqrt()
            wake = torch.sigmoid(self.wake_scale * (surp + 2.5 * obs_def) + self.wake_bias)

            cell_in = torch.cat([inp, msg], dim=-1).reshape(B * N, 2 * Dh)
            h_new = self.cell(cell_in, h.reshape(B * N, Dh)).view(B, N, Dh)
            leak = (1.0 - mass) * 0.85 + 0.15 + 0.65 * mass * wake
            h = h + leak.clamp(0.05, 1.0) * (h_new - h)

            if has_fault and s >= s_fault:
                h = apply_unit_fault_step(h, hw_mask, fault_mode=fault_mode, step_seed=fault_seed * 1009 + s)

            # Re-evaluate post-fault intrinsic health for readout & 3D relocation (strictly non-oracle!)
            if self.use_neuos_guard:
                post_health = compute_neuos_intrinsic_health(h, ring, s)
            else:
                post_health = health

            rep_vec = diff / (dist.unsqueeze(-1).pow(3) + 0.15)
            rep_mask = (post_health.unsqueeze(1) * post_health.unsqueeze(2)).unsqueeze(-1)
            steric = (rep_vec * rep_mask).sum(dim=2) * 0.04
            dp = 0.25 * torch.tanh(self.move_net(torch.cat([inp, msg, obs_def], dim=-1)))
            mobility = (1.0 - mass) * (0.25 + 0.75 * wake) * post_health.unsqueeze(-1)
            pos = (pos + mobility * (dp + steric)).clamp(-2.5, 2.5)

            ring = torch.cat([h.unsqueeze(1), ring[:, :-1]], dim=1)

            if self.use_neuos_guard:
                # Health-weighted pool prevents +2.0 rails and N(0, 2.5^2) storms from poisoning readout!
                w_pool = post_health / post_health.sum(dim=1, keepdim=True).clamp(min=1e-4)
                pooled_hist.append((h * w_pool.unsqueeze(-1)).sum(dim=1))
            else:
                pooled_hist.append(h.mean(dim=1))

        h_seq = torch.stack(pooled_hist, dim=1)
        feat = torch.cat([self.out_norm(h_seq.mean(dim=1)), self.out_norm(h_seq[:, -1, :])], dim=-1)
        return self.readout(feat)


def build_exp43b_matched(
    variant: str,
    in_ch: int,
    n_classes: int,
    target_params: int = 24000,
) -> Tuple[nn.Module, int, float]:
    best_m = None
    best_err = 1e9
    best_n = 0

    if variant in ("G1_DelayGRU_Raw", "G2_DelayGRU_ZeroDetect_Rescaled", "G3_VarDropGRU_Rescaled"):
        zd = variant in ("G2_DelayGRU_ZeroDetect_Rescaled", "G3_VarDropGRU_Rescaled")
        vdrop = 0.60 if variant == "G3_VarDropGRU_Rescaled" else 0.0
        cdrop = 0.30 if variant == "G3_VarDropGRU_Rescaled" else 0.0
        for h in range(70, 105):
            m = DelayGRUControl43B(
                in_ch, n_classes, hidden_dim=h,
                zero_detect_rescale=zd, var_dropout_max=vdrop, var_channel_drop_max=cdrop,
            )
            n = count_params(m)
            err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
    elif variant in ("G4_TNN_Guard_ZeroDetect", "G5_TNN_NeuOS_EntropyGuard"):
        neuos = variant == "G5_TNN_NeuOS_EntropyGuard"
        chaos = variant == "G5_TNN_NeuOS_EntropyGuard"
        for dh in [36, 32, 40]:
            for ne in [16, 18, 20]:
                for rh in range(20, 96, 2):
                    m = TNNGuard43B(
                        in_ch, n_classes, n_elem=ne, d_h=dh, l_buf=8,
                        use_neuos_guard=neuos, use_4bit_chaos=chaos, stride=8, ro_h=rh,
                    )
                    n = count_params(m)
                    err = abs(n - target_params) / float(target_params) * 100.0
                    if err < best_err:
                        best_err, best_m, best_n = err, m, n
            if best_m is not None and best_err <= 0.35:
                break
    else:
        raise ValueError(f"Unknown Exp 43B variant: {variant}")

    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name=variant)
    return best_m, best_n, best_err
