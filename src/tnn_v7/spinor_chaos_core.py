"""
TNN-VII Core: Quantum-Inspired Complex Bloch Spinor (S-Qubit) & SNN-Genesis Surprise-Chaos Phase Core.

Implements:
  - Exp 31 S-Qubit Spinor Modes (Q1..Q5, all static 3D):
      Q1_PosSoftmax_Static3D          : non-negative softmax routing
      Q2_ClassicalCosWave_Static3D    : 4-band real cos(phi) wave interference
      Q3_UnitarySpinor_LinearReadout  : 4-band unitary spinor e^{i phi} without Born quadratic gate
      Q4_SQubit_Spinor_Born_Static3D  : unitary spinor + decoherence e^{-eta delta} + Born quadratic gate
      Q5_SQubit_ContextualPauli_Static3D : Q4 + context-conditioned local SU(2) Pauli rotation
  - Exp 32 SNN-Genesis Surprise-Gated Chaotic Phase Transitions (G1..G5):
      G1_AlwaysStatic_Crystal
      G2_AlwaysDynamic_Liquid
      G3_SurprisePhase_DetUnfreeze_NoChaos
      G4_SurprisePhase_WhiteGaussian_Ctrl
      G5_SurprisePhase_SNNGenesis_Chaos
  - 4-Bit Quantized Delay & Dithering Modes (fp32, 4bit_nodither, 4bit_gaussian_sr, 4bit_chaos_sr)
  - 100% static-shape torch.cuda.CUDAGraph compatibility (predicated multiplication, zero torch.nonzero).
"""
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from src.tnn_v5.stochastic_core import apply_lesion, make_alive_mask
from .fast_gather import SlotFactorizedSpinorGather

CELL_VOLUMES = (1.0, 4.0, 4.0, 4.0, 8.0)

CONDITIONS_V7_Q: Dict[str, Dict] = {
    "Q1_PosSoftmax_Static3D": dict(
        pos_mode="static", gather_mode="pos_softmax", use_decohere=False,
        born_gate=False, contextual_pauli=False, phase_mode="crystal", sigma_0=0.0, has_sigma=False,
    ),
    "Q2_ClassicalCosWave_Static3D": dict(
        pos_mode="static", gather_mode="cos_wave", use_decohere=False,
        born_gate=False, contextual_pauli=False, phase_mode="crystal", sigma_0=0.0, has_sigma=False,
    ),
    "Q3_UnitarySpinor_LinearReadout": dict(
        pos_mode="static", gather_mode="complex_spinor", use_decohere=False,
        born_gate=False, contextual_pauli=False, phase_mode="crystal", sigma_0=0.0, has_sigma=False,
    ),
    "Q4_SQubit_Spinor_Born_Static3D": dict(
        pos_mode="static", gather_mode="complex_spinor", use_decohere=True,
        born_gate=True, contextual_pauli=False, phase_mode="crystal", sigma_0=0.0, has_sigma=False,
    ),
    "Q5_SQubit_ContextualPauli_Static3D": dict(
        pos_mode="static", gather_mode="complex_spinor", use_decohere=True,
        born_gate=True, contextual_pauli=True, phase_mode="crystal", sigma_0=0.0, has_sigma=False,
    ),
}

CONDITIONS_V7_G: Dict[str, Dict] = {
    "G1_AlwaysStatic_Crystal": dict(
        pos_mode="static", gather_mode="complex_spinor", use_decohere=True,
        born_gate=True, contextual_pauli=False, phase_mode="crystal", sigma_0=0.0, has_sigma=False,
    ),
    "G2_AlwaysDynamic_Liquid": dict(
        pos_mode="dynamic", gather_mode="complex_spinor", use_decohere=True,
        born_gate=True, contextual_pauli=False, phase_mode="liquid", sigma_0=0.35, has_sigma=True,
    ),
    "G3_SurprisePhase_DetUnfreeze_NoChaos": dict(
        pos_mode="dynamic", gather_mode="complex_spinor", use_decohere=True,
        born_gate=True, contextual_pauli=False, phase_mode="surprise_det", sigma_0=0.0, has_sigma=False,
    ),
    "G4_SurprisePhase_WhiteGaussian_Ctrl": dict(
        pos_mode="dynamic", gather_mode="complex_spinor", use_decohere=True,
        born_gate=True, contextual_pauli=False, phase_mode="surprise_gauss", sigma_0=0.35, has_sigma=True,
    ),
    "G5_SurprisePhase_SNNGenesis_Chaos": dict(
        pos_mode="dynamic", gather_mode="complex_spinor", use_decohere=True,
        born_gate=True, contextual_pauli=False, phase_mode="surprise_chaos", sigma_0=0.35, has_sigma=True,
    ),
}

QUANT_MODES_V7 = ("fp32", "4bit_nodither", "4bit_gaussian_sr", "4bit_chaos_sr")


def _fib_points(n: int, r_lo: float = 0.35, r_hi: float = 3.00) -> torch.Tensor:
    pts = torch.zeros(n, 3)
    for i in range(n):
        phi = math.acos(1.0 - 2.0 * (i + 0.5) / n)
        th = math.pi * (1.0 + 5.0 ** 0.5) * i
        rad = r_lo + (r_hi - r_lo) * (i / max(1, n - 1))
        pts[i, 0] = rad * math.sin(phi) * math.cos(th)
        pts[i, 1] = rad * math.sin(phi) * math.sin(th)
        pts[i, 2] = rad * math.cos(phi)
    return pts


def _quantize_uniform(x: torch.Tensor, vmin: float, vmax: float, levels: int = 16) -> torch.Tensor:
    step = (vmax - vmin) / float(levels - 1)
    return torch.round((x.clamp(vmin, vmax) - vmin) / step) * step + vmin


def _init_chaos_seed(n: int) -> torch.Tensor:
    idx = torch.arange(1, n * 3 + 1, dtype=torch.float32).view(1, n, 3)
    return 0.55 * torch.sin(idx * 1.61803398875)


def snn_chaos_step(z_prev: torch.Tensor, drive: torch.Tensor) -> torch.Tensor:
    """
    Deterministic zero-parameter coupled 3D sinusoidal chaotic spiking oscillator
    in (-1, 1)^3 with positive temporal autocorrelation (0.30 <= ACF(1) <= 0.80) and zero RNG calls.
    """
    z_rot = torch.roll(z_prev, shifts=1, dims=-1)
    c_chaos = torch.sin(math.pi * (1.97 * z_rot + 0.71 * z_prev + 0.15 * torch.tanh(drive[..., :3])))
    return torch.tanh(0.76 * z_prev + 0.40 * c_chaos)


class TNNV7Core(nn.Module):
    """
    TNN-VII Core combining:
      - HBM-free SlotFactorizedSpinorGather
      - Complex Bloch Spinor + Decoherence + Born Quadratic Interference + Contextual SU(2) Pauli Rotation
      - SNN-Genesis Surprise-Gated Crystal <-> Chaos-Liquid Phase Transitions
      - 4-Bit Delay Quantization & Chaos-Dithered Stochastic Resonance
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        n_elements: int = 16,
        d_h: int = 16,
        l_buf: int = 12,
        pos_mode: str = "dynamic",
        gather_mode: str = "complex_spinor",
        use_decohere: bool = True,
        born_gate: bool = True,
        contextual_pauli: bool = False,
        phase_mode: str = "surprise_chaos",
        sigma_0: float = 0.35,
        ro_hidden: int = 16,
        d_r: int = 6,
        B_freq: int = 4,
        with_readout: bool = True,
        box_limit: float = 3.5,
        r_steric: float = 0.65,
        target_bg_wake: float = 0.06,
    ):
        super().__init__()
        assert pos_mode in ("static", "dynamic")
        assert gather_mode in ("pos_softmax", "cos_wave", "complex_spinor")
        assert phase_mode in ("crystal", "liquid", "surprise_det", "surprise_gauss", "surprise_chaos")
        assert d_h % (2 * B_freq) == 0, f"d_h={d_h} must be divisible by 2*B_freq={2*B_freq}"

        self.d_in, self.d_out = d_in, d_out
        self.N, self.dh, self.l_buf = n_elements, d_h, l_buf
        self.pos_mode = pos_mode
        self.gather_mode = gather_mode
        self.use_decohere = bool(use_decohere)
        self.born_gate = bool(born_gate)
        self.contextual_pauli = bool(contextual_pauli)
        self.phase_mode = phase_mode
        self.sigma_0 = float(sigma_0)
        self.d_r = d_r
        self.B_freq = B_freq
        self.cb = d_h // (2 * B_freq)
        self.box = box_limit
        self.r_steric = r_steric
        self.with_readout = with_readout
        self.target_bg_wake = float(target_bg_wake)

        self._cur_epoch = 0
        self._total_epochs = 60

        N, dh = n_elements, d_h
        self.elem_embed = nn.Parameter(torch.randn(N, dh) * 0.15)
        self.in_proj = nn.Linear(d_in, 2 * dh)
        mix = torch.randn(N, 2, dh) * 0.25
        mix[:, 0] += 0.75
        self.elem_mix = nn.Parameter(mix)
        self.raw_mass = nn.Parameter(torch.linspace(2.2, -2.2, N))
        self.norm = nn.LayerNorm(dh)
        self.msg_proj = nn.Linear(dh, dh)

        self.gru_h = nn.Linear(dh, 3 * dh)
        self.gru_ef = nn.Linear(2 * dh, 3 * dh, bias=False)
        self.beta_raw = nn.Parameter(torch.tensor(1.5))

        self.Wq_Wk = nn.Linear(dh, 2 * d_r)
        self.Eq = nn.Parameter(torch.randn(N, d_r) * 0.5)
        self.Ek = nn.Parameter(torch.randn(N, d_r) * 0.5)

        if gather_mode in ("cos_wave", "complex_spinor"):
            self.omega = nn.Parameter(torch.tensor([0.4, 0.9, 1.6, 2.5], dtype=torch.float32))
            self.theta_phase = nn.Parameter(torch.randn(N, B_freq) * 0.25)
        if gather_mode == "complex_spinor" and self.use_decohere:
            self.eta_raw = nn.Parameter(torch.full((B_freq,), -3.5))  # softplus(-3.5) ~ 0.03

        if self.born_gate:
            self.born_beta = nn.Parameter(torch.zeros(B_freq))
            self.born_norm = nn.LayerNorm(dh)
            self.born_mix = nn.Parameter(torch.zeros(2, dh))

        if self.contextual_pauli:
            self.ctx_su2 = nn.Linear(d_in, 2 * B_freq)
            self.ctx_bias = nn.Parameter(torch.zeros(N, 2, B_freq))

        init_p = _fib_points(N)
        self.raw_p0 = nn.Parameter(init_p.clone())
        self.raw_speed = nn.Parameter(torch.tensor(-1.8))
        self.ml0 = nn.Parameter(torch.zeros(N, 5))

        if pos_mode == "dynamic":
            self.motion_head = nn.Linear(dh, 3 + 5)
            self.mob_raw = nn.Parameter(torch.zeros(N))

        self.gather_kernel = SlotFactorizedSpinorGather(N, l_buf, B_freq=B_freq)

        self.register_buffer("vol_t", torch.tensor(CELL_VOLUMES))
        self.register_buffer("off_diag", (1.0 - torch.eye(N)).view(1, N, N))
        self.register_buffer("z_init_seed", _init_chaos_seed(N))

        # Homeostatic surprise phase-transition statistics
        self.register_buffer("surp_mu", torch.tensor(0.45))
        self.register_buffer("surp_sd", torch.tensor(0.15))
        self.register_buffer("surp_theta", torch.tensor(1.5))
        self.register_buffer("surp_init", torch.tensor(0.0))

        if with_readout:
            self.ro_score = nn.Linear(dh, 1)
            self.ro_norm = nn.LayerNorm(2 * dh)
            self.ro_head = nn.Sequential(nn.Linear(2 * dh, ro_hidden), nn.SiLU(), nn.Linear(ro_hidden, d_out))
        else:
            self.ro_norm = nn.LayerNorm(2 * dh)

    def set_epoch(self, ep: int, total_epochs: int) -> None:
        self._cur_epoch = int(ep)
        self._total_epochs = max(1, int(total_epochs))

    def anneal_kappa(self) -> float:
        if not self.training or self.sigma_0 <= 0.0:
            return 0.0
        e_anneal = max(1, int(0.75 * self._total_epochs))
        if self._cur_epoch >= e_anneal:
            return 0.0
        return 0.5 * (1.0 + math.cos(math.pi * float(self._cur_epoch) / float(e_anneal)))

    @property
    def has_geom(self) -> bool:
        return True

    def init_state(self, B: int, device=None) -> Dict[str, torch.Tensor]:
        N, dh = self.N, self.dh
        h0 = torch.tanh(self.elem_embed).unsqueeze(0).expand(B, -1, -1).contiguous()
        dev, dt = h0.device, h0.dtype
        return {
            "h": h0,
            "uf": torch.zeros(B, N, dh, device=dev, dtype=dt),
            "us": torch.zeros(B, N, dh, device=dev, dtype=dt),
            "ring": torch.zeros(B, self.l_buf, N, dh, device=dev, dtype=dt),
            "rawp": self.raw_p0.unsqueeze(0).expand(B, -1, -1).contiguous(),
            "ml": self.ml0.unsqueeze(0).expand(B, -1, -1).contiguous(),
            "z_chaos": self.z_init_seed.to(device=dev, dtype=dt).expand(B, -1, -1).contiguous(),
            "psi_hat": torch.zeros(B, N, dh, device=dev, dtype=dt),
        }

    def mass(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_mass)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        fa, fb = self.in_proj(x).chunk(2, dim=-1)
        fa = F.silu(fa)
        return fa.unsqueeze(-2) * self.elem_mix[:, 0] + fb.unsqueeze(-2) * self.elem_mix[:, 1]

    def encode_ctx(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        if not self.contextual_pauli:
            return None
        return self.ctx_su2(x)

    def _delays_from_p(self, p: torch.Tensor, ml: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        diff = p.unsqueeze(2) - p.unsqueeze(1)
        d = torch.sqrt(diff.pow(2).sum(-1) + 1e-4)
        probs = F.softmax(ml, dim=-1)
        vol = (probs * self.vol_t).sum(-1)
        c0 = 0.35 + 1.5 * torch.sigmoid(self.raw_speed)
        c = c0 * (1.0 + 0.25 * torch.tanh((vol - 3.0) / 3.0))
        delta = (d / c.unsqueeze(1)).clamp(0.0, self.l_buf - 1.001)
        return d, delta

    def _apply_contextual_pauli(
        self,
        psi_nu: torch.Tensor,
        psi_nv: torch.Tensor,
        psi_fu: torch.Tensor,
        psi_fv: torch.Tensor,
        ctx_ang: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = psi_nu.shape[0]
        if ctx_ang is not None:
            ang = ctx_ang.view(B, 1, 2, self.B_freq) + self.ctx_bias.unsqueeze(0)
        else:
            ang = self.ctx_bias.unsqueeze(0).expand(B, -1, -1, -1)
        # (B, N, B_freq) -> (B, B_freq, N, 1)
        theta_m = (math.pi * torch.tanh(ang[:, :, 0, :])).permute(0, 2, 1).unsqueeze(-1)
        phi_m = (math.pi * torch.tanh(ang[:, :, 1, :])).permute(0, 2, 1).unsqueeze(-1)

        c_p = torch.cos(phi_m)
        s_p = torch.sin(phi_m)
        # Phase shift R_z(phi) with opposite sign on near vs far basis
        nu_1 = c_p * psi_nu - s_p * psi_nv
        nv_1 = s_p * psi_nu + c_p * psi_nv
        fu_1 = c_p * psi_fu + s_p * psi_fv
        fv_1 = -s_p * psi_fu + c_p * psi_fv

        # Non-commuting SU(2) sigma_y rotation R_y(theta) across the (near, far) spinor doublet
        c_t = torch.cos(0.5 * theta_m)
        s_t = torch.sin(0.5 * theta_m)
        nu_rot = c_t * nu_1 - s_t * fu_1
        nv_rot = c_t * nv_1 - s_t * fv_1
        fu_rot = s_t * nu_1 + c_t * fu_1
        fv_rot = s_t * nv_1 + c_t * fv_1
        return nu_rot, nv_rot, fu_rot, fv_rot

    def _born_interference(
        self,
        psi_nu: torch.Tensor,
        psi_nv: torch.Tensor,
        psi_fu: torch.Tensor,
        psi_fv: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, Bf, N, cb = psi_nu.shape
        dh = self.dh
        amp_near = torch.cat([psi_nu, psi_nv], dim=-1).permute(0, 2, 1, 3).reshape(B, N, dh)
        amp_far = torch.cat([psi_fu, psi_fv], dim=-1).permute(0, 2, 1, 3).reshape(B, N, dh)

        if not self.born_gate:
            return amp_near, amp_far, amp_near + amp_far

        c_b = torch.cos(self.born_beta).view(1, Bf, 1, 1)
        s_b = torch.sin(self.born_beta).view(1, Bf, 1, 1)

        # Psi_tot = Psi_near + e^{i beta} Psi_far
        fu_rot = c_b * psi_fu - s_b * psi_fv
        fv_rot = s_b * psi_fu + c_b * psi_fv
        tot_u = psi_nu + fu_rot
        tot_v = psi_nv + fv_rot
        E_born = tot_u.pow(2) + tot_v.pow(2)  # (B, Bf, N, cb)

        # I_cross = 2 * Re(e^{-i beta} (Psi_near)^* * Psi_far)
        re_prod = psi_nu * psi_fu + psi_nv * psi_fv
        im_prod = psi_nu * psi_fv - psi_nv * psi_fu
        I_cross = 2.0 * (c_b * re_prod + s_b * im_prod)  # (B, Bf, N, cb)

        born_raw = torch.cat([E_born, I_cross], dim=-1).permute(0, 2, 1, 3).reshape(B, N, dh)
        born_feat = self.born_norm(born_raw)

        gn = torch.sigmoid(self.born_mix[0]).view(1, 1, dh)
        gf = torch.sigmoid(self.born_mix[1]).view(1, 1, dh)
        arr_near = amp_near + gn * born_feat
        arr_far = amp_far + gf * born_feat
        return arr_near, arr_far, amp_near + amp_far

    def _compute_surprise_gate(
        self,
        hn: torch.Tensor,
        ext: torch.Tensor,
        psi_cur: torch.Tensor,
        psi_hat: torch.Tensor,
        deficit: torch.Tensor,
        t_step: int,
        surp_override: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        surp_record: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes per-element surprise phase gate g_liq in [0, 1] and updated psi_hat."""
        B, N, dh = hn.shape
        if t_step == 0:
            psi_hat_new = psi_cur.detach()
            err_wave = torch.zeros(B, N, device=hn.device, dtype=hn.dtype)
        else:
            err_wave = (psi_cur - psi_hat).norm(dim=-1) / math.sqrt(float(dh))
            psi_hat_new = 0.70 * psi_hat + 0.30 * psi_cur.detach()

        surp_ext = (ext - psi_cur).norm(dim=-1) / math.sqrt(float(dh))
        p_st = F.softmax(hn, dim=-1)
        ent_st = -(p_st * torch.log(p_st.clamp(min=1e-8))).sum(-1) / math.log(float(dh))

        s_raw = (0.45 * err_wave + 0.35 * surp_ext + 0.20 * ent_st).detach()
        if surp_override is not None:
            mu_use, sd_use, th_use = surp_override
        else:
            if self.training and t_step > 0:
                with torch.no_grad():
                    bm = s_raw.mean()
                    bs = s_raw.std(unbiased=False).clamp(min=1e-3)
                    if self.surp_init.item() < 0.5:
                        self.surp_mu.copy_(bm)
                        self.surp_sd.copy_(bs)
                        self.surp_init.fill_(1.0)
                    else:
                        self.surp_mu.mul_(0.95).add_(0.05 * bm)
                        self.surp_sd.mul_(0.95).add_(0.05 * bs)
            mu_use, sd_use, th_use = self.surp_mu, self.surp_sd, self.surp_theta

        z_surp = (s_raw - mu_use) / sd_use.clamp(min=1e-3)
        if surp_override is None and self.training and t_step > 0:
            with torch.no_grad():
                cur_rate = (z_surp > self.surp_theta).float().mean()
                self.surp_theta.add_(0.05 * (cur_rate - self.target_bg_wake)).clamp_(0.35, 3.5)
                th_use = self.surp_theta

        if surp_record is not None:
            surp_record.append((mu_use.detach().clone(), sd_use.detach().clone(), th_use.detach().clone()))

        z_eff = z_surp + 4.0 * deficit
        if self.training:
            g_liq = torch.sigmoid(4.0 * (z_eff - th_use))
        else:
            g_liq = (z_eff > th_use).to(hn.dtype)
        return g_liq, psi_hat_new

    def step(
        self,
        st: Dict[str, torch.Tensor],
        ext: torch.Tensor,
        ctx_ang: Optional[torch.Tensor] = None,
        alive: Optional[torch.Tensor] = None,
        reconfig_on: bool = True,
        freeze_geom: bool = False,
        t_step: int = 0,
        quant_mode: str = "fp32",
        dither_sigma: float = 0.25,
        surp_override: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        surp_record: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
    ) -> Dict[str, torch.Tensor]:
        assert quant_mode in QUANT_MODES_V7, f"Unknown quant_mode: {quant_mode}"
        h, uf, us, ring = st["h"], st["uf"], st["us"], st["ring"]
        rawp, ml = st["rawp"], st["ml"]
        z_chaos, psi_hat = st["z_chaos"], st["psi_hat"]
        B, N, dh = h.shape
        kappa = self.anneal_kappa()
        hn = self.norm(h)

        # Coupling weights A (B, N, N)
        q_lin, k_lin = self.Wq_Wk(hn).chunk(2, dim=-1)
        q = q_lin + self.Eq.unsqueeze(0)
        k = k_lin + self.Ek.unsqueeze(0)
        lg = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(float(self.d_r))
        A_pre = F.softmax(lg, dim=-1)

        if alive is not None and reconfig_on:
            lg_masked = lg.masked_fill(alive.unsqueeze(1) < 0.5, -1e9)
            A = F.softmax(lg_masked, dim=-1)
        elif alive is not None and not reconfig_on:
            A = A_pre * alive.unsqueeze(1)
        else:
            A = A_pre

        if alive is not None:
            deficit = F.relu(1.0 - (A_pre * alive.unsqueeze(1)).sum(-1))  # (B, N)
        else:
            deficit = torch.zeros(B, N, device=h.device, dtype=h.dtype)

        # Deterministic SNN-Genesis chaotic oscillator update (always runs in static shape;
        # no_grad prevents exponential BPTT explosion through positive-Lyapunov chaos across long T)
        with torch.no_grad():
            z_new = snn_chaos_step(z_chaos, hn)
            if alive is not None:
                z_new = z_new * alive.unsqueeze(-1)

        # Evaluate current positions and delays (before next-step motion, or updated via phase gate)
        # Note: computing wave gather with current rawp/ml first gives psi_cur for surprise gate,
        # or we can use previous psi_hat + current ext for surprise gate and apply motion to rawp!
        # Using current rawp -> delta -> gather -> psi_cur -> surprise gate -> update rawp_next:
        # Let's apply training/dither perturbation to evaluation p/delta:
        rawp_eval = rawp
        if self.phase_mode == "liquid" and kappa > 0.0:
            rawp_eval = rawp_eval + (self.sigma_0 * kappa) * torch.randn_like(rawp_eval)

        p = self.box * torch.tanh(rawp_eval / self.box)

        if quant_mode != "fp32":
            if quant_mode == "4bit_gaussian_sr" and dither_sigma > 0.0:
                p = p + dither_sigma * torch.randn_like(p)
            elif quant_mode == "4bit_chaos_sr" and dither_sigma > 0.0:
                p = p + dither_sigma * z_new
            p = _quantize_uniform(p, -self.box, self.box, levels=16)

        _, delta = self._delays_from_p(p, ml)

        if quant_mode != "fp32":
            if quant_mode == "4bit_gaussian_sr" and dither_sigma > 0.0:
                delta = delta + (0.5 * dither_sigma) * torch.randn_like(delta)
            elif quant_mode == "4bit_chaos_sr" and dither_sigma > 0.0:
                # Deterministic pairwise chaotic dither from z_new (zero RNG, CUDAGraph exact)
                z_pair = torch.tanh(z_new.unsqueeze(2) - z_new.unsqueeze(1)).mean(dim=-1)
                delta = delta + (0.5 * dither_sigma) * z_pair
            delta = _quantize_uniform(delta, 0.0, self.l_buf - 1.001, levels=16)

        w_far = torch.sigmoid(2.0 * (delta - 1.5))

        omega = self.omega if self.gather_mode in ("cos_wave", "complex_spinor") else None
        theta_p = self.theta_phase if self.gather_mode in ("cos_wave", "complex_spinor") else None
        eta = F.softplus(self.eta_raw) if (self.gather_mode == "complex_spinor" and self.use_decohere) else None

        gathered = self.gather_kernel(
            ring, delta, A, w_far,
            mode=self.gather_mode,
            omega=omega,
            theta_phase=theta_p,
            eta_decohere=eta,
        )

        if self.gather_mode == "complex_spinor":
            psi_nu, psi_nv, psi_fu, psi_fv = gathered
            if self.contextual_pauli:
                psi_nu, psi_nv, psi_fu, psi_fv = self._apply_contextual_pauli(
                    psi_nu, psi_nv, psi_fu, psi_fv, ctx_ang
                )
            arr_near, arr_far, psi_cur = self._born_interference(psi_nu, psi_nv, psi_fu, psi_fv)
        else:
            arr_near, arr_far = gathered
            psi_cur = arr_near + arr_far

        # Surprise-Gated Crystal <-> Chaos-Liquid Phase Transition
        g_liq, psi_hat_new = self._compute_surprise_gate(
            hn, ext, psi_cur, psi_hat, deficit, t_step,
            surp_override=surp_override, surp_record=surp_record,
        )

        if self.pos_mode == "dynamic" and not freeze_geom:
            p_cur = self.box * torch.tanh(rawp / self.box)
            diff_cur = p_cur.unsqueeze(2) - p_cur.unsqueeze(1)
            dist_cur = torch.sqrt(diff_cur.pow(2).sum(-1) + 1e-4)
            rep_mag = F.relu(self.r_steric - dist_cur) * self.off_diag
            if alive is not None:
                rep_mag = rep_mag * alive.unsqueeze(1)
            dir_ij = diff_cur / dist_cur.unsqueeze(-1)
            rep_disp = 0.35 * (rep_mag.unsqueeze(-1) * dir_ij).sum(dim=2)
            if alive is not None:
                rep_disp = rep_disp * alive.unsqueeze(-1)

            mh = self.motion_head(hn + 0.5 * torch.tanh(ext))
            mob = torch.sigmoid(self.mob_raw).view(1, N, 1)
            rawp_cand = (
                0.90 * rawp
                + 0.10 * self.raw_p0.unsqueeze(0)
                + mob * 0.85 * torch.tanh(mh[..., :3])
                + rep_disp
            )
            ml_cand = 0.85 * ml + 0.15 * self.ml0.unsqueeze(0) + 0.5 * mh[..., 3:]

            if self.phase_mode == "liquid":
                rawp_next = rawp_cand
                ml_next = ml_cand
                gate_val = torch.ones_like(g_liq)
            else:
                # Predicated crystal <-> liquid unfreeze (zero torch.nonzero, CUDAGraph safe)
                g3 = g_liq.unsqueeze(-1)
                rawp_next = rawp + g3 * (rawp_cand - rawp)
                ml_next = ml + g3 * (ml_cand - ml)
                kick_sigma = self.sigma_0 if self.sigma_0 > 0.0 else 0.35
                if self.phase_mode == "surprise_gauss":
                    kick = kick_sigma * g3 * (0.35 + deficit.unsqueeze(-1)) * torch.randn_like(rawp)
                    rawp_next = rawp_next + kick
                elif self.phase_mode == "surprise_chaos":
                    kick = kick_sigma * g3 * (0.35 + deficit.unsqueeze(-1)) * z_new
                    rawp_next = rawp_next + kick
                gate_val = g_liq
            if alive is not None:
                rawp_next = rawp_next * alive.unsqueeze(-1) + rawp * (1.0 - alive.unsqueeze(-1))
        else:
            rawp_next = rawp
            ml_next = ml
            gate_val = torch.zeros_like(g_liq)

        # SNN dual traces + gated state update
        uf_new = 0.30 * uf + 0.70 * torch.tanh(arr_near + arr_far + ext)
        beta = torch.sigmoid(self.beta_raw)
        us_new = beta * us + (1.0 - beta) * uf_new
        far_in = arr_far + 0.25 * us_new

        zh, rh, nh = self.gru_h(h).chunk(3, dim=-1)
        zef, ref, nef = self.gru_ef(torch.cat([ext + 0.5 * arr_near, far_in], dim=-1)).chunk(3, dim=-1)
        zg = torch.sigmoid(zh + zef)
        rg = torch.sigmoid(rh + ref)
        cand = torch.tanh(nef + rg * nh)

        m = self.mass().view(1, N)
        surp = (ext - arr_near).norm(dim=-1) / math.sqrt(float(dh))
        plast = ((1.0 - m) * 0.86 + 0.06 + 0.45 * m * torch.tanh(surp)).clamp(0.05, 1.0)
        z_eff = plast.unsqueeze(-1) * zg
        h_new = (1.0 - z_eff) * h + z_eff * cand
        msg = self.msg_proj(self.norm(h_new))

        if alive is not None:
            a3 = alive.unsqueeze(-1)
            h_new = h_new * a3
            msg = msg * a3
            uf_new = uf_new * a3
            us_new = us_new * a3

        ring_new = torch.cat([msg.unsqueeze(1), ring[:, :-1]], dim=1)
        return {
            "h": h_new,
            "uf": uf_new,
            "us": us_new,
            "ring": ring_new,
            "rawp": rawp_next,
            "ml": ml_next,
            "z_chaos": z_new,
            "psi_hat": psi_hat_new,
            "g_liq": gate_val.detach(),
            "mean_delay": delta.mean().detach(),
            "A_pre": A_pre.detach(),
        }

    def pooled_feature(self, h: torch.Tensor, alive: Optional[torch.Tensor] = None) -> torch.Tensor:
        lg = self.ro_score(h).squeeze(-1) if self.with_readout else h.mean(-1)
        if alive is not None:
            lg = lg.masked_fill(alive < 0.5, -1e9)
        attn = F.softmax(lg, dim=-1).unsqueeze(-1)
        pooled = (h * attn).sum(1)
        if alive is None:
            mean = h.mean(1)
        else:
            mean = (h * alive.unsqueeze(-1)).sum(1) / alive.sum(1, keepdim=True).clamp(min=1.0)
        return self.ro_norm(torch.cat([pooled, mean], dim=-1))

    def readout(self, h: torch.Tensor, alive: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.ro_head(self.pooled_feature(h, alive))

    def run_sequence(
        self,
        ext_all: torch.Tensor,
        ctx_all: Optional[torch.Tensor] = None,
        is_seq: bool = True,
        T: Optional[int] = None,
        lesion_frac: float = 0.0,
        lesion_step: int = 32,
        lesion_seed: int = 999,
        reconfig_on: bool = True,
        freeze_geom: bool = False,
        quant_mode: str = "fp32",
        dither_sigma: float = 0.25,
        mode: str = "features",
        chunk_size: int = 16,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], Optional[torch.Tensor]]:
        """
        Runs a sequence of T steps through TNNV7Core with automatic chunked gradient checkpointing
        when training with T >= 48 to avoid O(T) SlotFactorizedSpinorGather activation blowup.
        mode in {"features", "readout_seq", "readout_last"}.
        Returns (output_tensor, gate_traj, last_state, alive_mask).
        """
        B = ext_all.shape[0]
        seq_T = ext_all.shape[1] if (is_seq and T is None) else int(T if T is not None else ext_all.shape[1])
        st = self.init_state(B)
        dev, dt = st["h"].device, st["h"].dtype
        alive_const = (
            make_alive_mask(B, self.N, lesion_frac, lesion_seed, dev, dt)
            if (lesion_frac > 0.0 and lesion_step < seq_T)
            else None
        )
        eff_chunk = 6 if (seq_T < 48 and B >= 256 and chunk_size > 0) else chunk_size
        use_ckpt = (
            self.training
            and torch.is_grad_enabled()
            and (eff_chunk > 0)
            and (seq_T >= 48 or (seq_T >= 16 and B >= 256))
        )

        def _get_ext_ctx(t_idx: int, alive_t: Optional[torch.Tensor]):
            ext = ext_all[:, t_idx] if is_seq else ext_all * (1.0 if t_idx == 0 else 0.6)
            if alive_t is not None:
                ext = ext * alive_t.unsqueeze(-1)
            ctx_t = (ctx_all[:, t_idx] if is_seq else ctx_all) if ctx_all is not None else None
            return ext, ctx_t

        def _emit(h_t: torch.Tensor, alive_t: Optional[torch.Tensor]) -> torch.Tensor:
            if mode == "features":
                return self.pooled_feature(h_t, alive_t)
            return self.readout(h_t, alive_t)

        if not use_ckpt:
            alive = None
            outs: List[torch.Tensor] = []
            gates: List[torch.Tensor] = []
            for t in range(seq_T):
                if lesion_frac > 0.0 and alive is None and t >= lesion_step:
                    alive = alive_const if alive_const is not None else make_alive_mask(B, self.N, lesion_frac, lesion_seed, dev, dt)
                    st = apply_lesion(st, alive)
                ext, ctx_t = _get_ext_ctx(t, alive)
                st = self.step(
                    st, ext, ctx_ang=ctx_t, alive=alive,
                    reconfig_on=reconfig_on, freeze_geom=freeze_geom,
                    t_step=t, quant_mode=quant_mode, dither_sigma=dither_sigma,
                )
                gates.append(st["g_liq"].mean().detach())
                if mode != "readout_last" or t == seq_T - 1:
                    outs.append(_emit(st["h"], alive))
            out_t = torch.stack(outs, dim=1) if mode != "readout_last" else outs[-1]
            return out_t, torch.stack(gates).detach(), st, alive

        state_keys = ("h", "uf", "us", "ring", "rawp", "ml", "z_chaos", "psi_hat")
        all_outs: List[torch.Tensor] = []
        all_gates: List[torch.Tensor] = []
        alive_cur: Optional[torch.Tensor] = None

        for t0 in range(0, seq_T, eff_chunk):
            t1 = min(seq_T, t0 + eff_chunk)
            # Apply lesion exactly at t == lesion_step outside checkpoint boundaries if aligned,
            # or handle step-by-step inside the single boundary-crossing chunk.
            surp_record: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
            first_pass = [True]
            ext_in = ext_all[:, t0:t1] if is_seq else ext_all
            ctx_in = (ctx_all[:, t0:t1] if is_seq else ctx_all) if ctx_all is not None else None
            has_lesion_in_chunk = (alive_const is not None) and (alive_cur is None) and (t0 <= lesion_step < t1)

            def _chunk_fn(
                ext_c: torch.Tensor,
                ctx_c: Optional[torch.Tensor],
                h0: torch.Tensor,
                uf0: torch.Tensor,
                us0: torch.Tensor,
                ring0: torch.Tensor,
                rawp0: torch.Tensor,
                ml0: torch.Tensor,
                zc0: torch.Tensor,
                ph0: torch.Tensor,
                _t0: int = t0,
                _t1: int = t1,
                _alive_pre: Optional[torch.Tensor] = alive_cur,
                _surp_rec: List = surp_record,
                _fp: List[bool] = first_pass,
            ):
                is_first = _fp[0]
                if is_first:
                    _fp[0] = False
                st_c = {
                    "h": h0, "uf": uf0, "us": us0, "ring": ring0,
                    "rawp": rawp0, "ml": ml0, "z_chaos": zc0, "psi_hat": ph0,
                }
                a_c = _alive_pre
                chunk_outs = []
                chunk_gates = []
                for idx_local, t in enumerate(range(_t0, _t1)):
                    if alive_const is not None and a_c is None and t >= lesion_step:
                        a_c = alive_const
                        st_c = apply_lesion(st_c, a_c)
                    ext_t = ext_c[:, idx_local] if is_seq else ext_c * (1.0 if t == 0 else 0.6)
                    if a_c is not None:
                        ext_t = ext_t * a_c.unsqueeze(-1)
                    ctx_t = (ctx_c[:, idx_local] if is_seq else ctx_c) if ctx_c is not None else None
                    st_c = self.step(
                        st_c, ext_t, ctx_ang=ctx_t, alive=a_c,
                        reconfig_on=reconfig_on, freeze_geom=freeze_geom,
                        t_step=t, quant_mode=quant_mode, dither_sigma=dither_sigma,
                        surp_override=None if is_first else _surp_rec[idx_local],
                        surp_record=_surp_rec if is_first else None,
                    )
                    chunk_gates.append(st_c["g_liq"].mean().detach())
                    if mode != "readout_last" or t == seq_T - 1:
                        chunk_outs.append(_emit(st_c["h"], a_c))
                if mode == "readout_last":
                    out_stack = chunk_outs[-1] if len(chunk_outs) > 0 else torch.empty(0, device=h0.device, dtype=h0.dtype)
                else:
                    out_stack = torch.stack(chunk_outs, dim=1)
                return (
                    st_c["h"], st_c["uf"], st_c["us"], st_c["ring"],
                    st_c["rawp"], st_c["ml"], st_c["z_chaos"], st_c["psi_hat"],
                    out_stack, torch.stack(chunk_gates).detach(),
                )

            res = torch_checkpoint(
                _chunk_fn,
                ext_in,
                ctx_in,
                *(st[k] for k in state_keys),
                use_reentrant=False,
                preserve_rng_state=True,
            )
            st = {k: res[i] for i, k in enumerate(state_keys)}
            out_chunk, gates_chunk = res[8], res[9]
            if has_lesion_in_chunk:
                alive_cur = alive_const
            all_gates.append(gates_chunk)
            if mode != "readout_last" or t1 == seq_T:
                all_outs.append(out_chunk)

        out_final = all_outs[-1] if mode == "readout_last" else torch.cat(all_outs, dim=1)
        return out_final, torch.cat(all_gates, dim=0), st, alive_cur


class TNNV7Model(nn.Module):
    """Sequence wrapper around TNNV7Core supporting Exp 31, Exp 32, and Exp 33B."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        n_elements: int = 16,
        d_h: int = 16,
        l_buf: int = 12,
        ro_hidden: int = 16,
        static_steps: int = 6,
        pos_mode: str = "dynamic",
        gather_mode: str = "complex_spinor",
        use_decohere: bool = True,
        born_gate: bool = True,
        contextual_pauli: bool = False,
        phase_mode: str = "surprise_chaos",
        sigma_0: float = 0.35,
        d_r: int = 6,
        B_freq: int = 4,
        quant_mode: str = "fp32",
        **_,
    ):
        super().__init__()
        assert quant_mode in QUANT_MODES_V7, f"Unknown quant_mode: {quant_mode}"
        self.core = TNNV7Core(
            d_in=d_in,
            d_out=d_out,
            n_elements=n_elements,
            d_h=d_h,
            l_buf=l_buf,
            pos_mode=pos_mode,
            gather_mode=gather_mode,
            use_decohere=use_decohere,
            born_gate=born_gate,
            contextual_pauli=contextual_pauli,
            phase_mode=phase_mode,
            sigma_0=sigma_0,
            ro_hidden=ro_hidden,
            d_r=d_r,
            B_freq=B_freq,
            with_readout=True,
        )
        self.d_in, self.d_out, self.N = d_in, d_out, n_elements
        self.static_steps = static_steps
        self.quant_mode = quant_mode
        self.last_gate_traj: Optional[torch.Tensor] = None

    def set_epoch(self, ep: int, total_epochs: int) -> None:
        self.core.set_epoch(ep, total_epochs)

    def forward(
        self,
        x: torch.Tensor,
        return_sequence: bool = False,
        lesion_frac: float = 0.0,
        lesion_step: int = 4,
        lesion_seed: int = 999,
        reconfig_on: bool = True,
        freeze_geom: bool = False,
        quant_mode: Optional[str] = None,
        dither_sigma: float = 0.25,
    ) -> torch.Tensor:
        core = self.core
        qm = self.quant_mode if quant_mode is None else quant_mode
        is_seq = x.dim() == 3
        T = x.shape[1] if is_seq else self.static_steps
        ext_all = core.encode(x)
        ctx_all = core.encode_ctx(x)
        out, g_traj, _, _ = core.run_sequence(
            ext_all,
            ctx_all=ctx_all,
            is_seq=is_seq,
            T=T,
            lesion_frac=lesion_frac,
            lesion_step=lesion_step,
            lesion_seed=lesion_seed,
            reconfig_on=reconfig_on,
            freeze_geom=freeze_geom,
            quant_mode=qm,
            dither_sigma=dither_sigma,
            mode="readout_seq" if return_sequence else "readout_last",
        )
        self.last_gate_traj = g_traj
        return out


class CUDAGraphV7Wrapper:
    """Fixed-shape CUDA Graph capture wrapper for v7 models."""

    def __init__(self, model: nn.Module, example_x: torch.Tensor, **kw):
        self.model = model.eval()
        self.static_x = example_x.clone()
        self.kw = kw
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.no_grad():
            with torch.cuda.stream(s):
                for _ in range(3):
                    self.model(self.static_x, **kw)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.no_grad():
            with torch.cuda.graph(self.graph):
                self.static_out = self.model(self.static_x, **kw)

    def __call__(self, x: torch.Tensor, **_):
        self.static_x.copy_(x)
        self.graph.replay()
        return self.static_out
