"""
TNN-V Core: Stochastic Spatial Langevin Annealing + 4 Inference-Time Stochastic Resonance Regimes.

High-throughput, static-shape torch.cuda.CUDAGraph compatible myelinated 3D delay-line core.
Supports:
  - Exp 25 conditions: N1_Det_Static3D .. N6_SoftGaussianTap_Anneal
  - Exp 26 SR regimes: SR1_Smooth_Intact, SR2_Subthreshold_Excitable,
                       SR3_Quantized_4Bit_Delay, SR4_Lesioned_30_50_ThermalDispersion
  - Epoch-aware cosine annealing: kappa(e) = 0.5*(1 + cos(pi*e/E_anneal)) for e < int(0.75*E), else 0.
"""
import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

CELL_VOLUMES = (1.0, 4.0, 4.0, 4.0, 8.0)

CONDITIONS_V5: Dict[str, Dict] = {
    "N1_Det_Static3D": dict(pos_mode="static", stoch_mode="none", sigma_0=0.0, has_sigma=False),
    "N2_Det_Dynamic3D": dict(pos_mode="dynamic", stoch_mode="none", sigma_0=0.0, has_sigma=False),
    "N3_StateNoise_Dynamic3D_Ctrl": dict(pos_mode="dynamic", stoch_mode="state", sigma_0=0.35, has_sigma=True),
    "N4_SpatialAnneal_Static3D": dict(pos_mode="static", stoch_mode="spatial", sigma_0=0.35, has_sigma=True),
    "N5_SpatialAnneal_Dynamic3D": dict(pos_mode="dynamic", stoch_mode="spatial", sigma_0=0.35, has_sigma=True),
    "N6_SoftGaussianTap_Anneal": dict(pos_mode="dynamic", stoch_mode="soft_tap", sigma_0=0.35, has_sigma=True),
}

SR_REGIMES = (
    "SR1_Smooth_Intact",
    "SR2_Subthreshold_Excitable",
    "SR3_Quantized_4Bit_Delay",
    "SR4_Lesioned_30_50_ThermalDispersion",
)


def _fib_points(n: int, r_lo: float = 0.35, r_hi: float = 3.10) -> torch.Tensor:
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
    q = torch.round((x.clamp(vmin, vmax) - vmin) / step) * step + vmin
    return q


_ALIVE_CACHE: Dict[tuple, torch.Tensor] = {}


def make_alive_mask(B: int, N: int, frac: float, seed: int, device, dtype) -> torch.Tensor:
    n_kill = int(round(frac * N))
    key = (N, n_kill, int(seed), str(device), str(dtype))
    base = _ALIVE_CACHE.get(key)
    if base is None:
        base = torch.ones(1, N, device=device, dtype=dtype)
        if n_kill > 0:
            if torch.cuda.is_available() and torch.device(device).type == "cuda" and torch.cuda.is_current_stream_capturing():
                gen = torch.Generator(device=device)
                gen.manual_seed(seed)
                perm = torch.randperm(N, generator=gen, device=device)[:n_kill]
            else:
                gen = torch.Generator(device="cpu")
                gen.manual_seed(seed)
                perm = torch.randperm(N, generator=gen)[:n_kill].to(device)
            base[:, perm] = 0.0
        _ALIVE_CACHE[key] = base
    return base.expand(B, N).clone()


def apply_lesion(st: Dict[str, torch.Tensor], alive: torch.Tensor) -> Dict[str, torch.Tensor]:
    a3 = alive.unsqueeze(-1)
    out = dict(st)
    out["h"] = st["h"] * a3
    out["uf"] = st["uf"] * a3
    out["us"] = st["us"] * a3
    out["ring"] = st["ring"] * alive.view(alive.shape[0], 1, alive.shape[1], 1)
    return out


class StochasticMyelinCore(nn.Module):
    """High-throughput stochastic myelinated 3D delay-line core."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        n_elements: int = 16,
        d_h: int = 20,
        l_buf: int = 12,
        pos_mode: str = "dynamic",
        stoch_mode: str = "none",
        sigma_0: float = 0.35,
        ro_hidden: int = 16,
        d_r: int = 6,
        with_readout: bool = True,
        box_limit: float = 3.5,
        excitable_gate: bool = False,
        exc_beta: float = 14.0,
        exc_theta: float = 0.42,
    ):
        super().__init__()
        assert pos_mode in ("static", "dynamic")
        assert stoch_mode in ("none", "state", "spatial", "soft_tap")
        self.d_in, self.d_out = d_in, d_out
        self.N, self.dh, self.l_buf = n_elements, d_h, l_buf
        self.pos_mode = pos_mode
        self.stoch_mode = stoch_mode
        self.sigma_0 = float(sigma_0)
        self.d_r = d_r
        self.box = box_limit
        self.with_readout = with_readout
        self.excitable_gate = excitable_gate
        self.exc_beta = exc_beta
        self.exc_theta = exc_theta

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

        # Fused projections for high GPU throughput
        self.gru_h = nn.Linear(dh, 3 * dh)
        self.gru_ef = nn.Linear(2 * dh, 3 * dh, bias=False)
        self.beta_raw = nn.Parameter(torch.tensor(1.5))

        self.Wq_Wk = nn.Linear(dh, 2 * d_r)
        self.Eq = nn.Parameter(torch.randn(N, d_r) * 0.5)
        self.Ek = nn.Parameter(torch.randn(N, d_r) * 0.5)

        init_p = _fib_points(N)
        self.raw_p0 = nn.Parameter(init_p.clone())
        self.raw_speed = nn.Parameter(torch.tensor(-1.8))
        self.ml0 = nn.Parameter(torch.zeros(N, 5))
        if pos_mode == "dynamic":
            self.motion_head = nn.Linear(dh, 8)
            self.mob_raw = nn.Parameter(torch.zeros(N))

        self.register_buffer("vol_t", torch.tensor(CELL_VOLUMES))
        self.register_buffer("arange_n", torch.arange(N).view(1, 1, N))
        self.register_buffer("tau_grid", torch.arange(l_buf, dtype=torch.float32).view(1, 1, 1, l_buf))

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
        if not self.training or self.stoch_mode == "none" or self.sigma_0 <= 0.0:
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
        }

    def mass(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_mass)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        fa, fb = self.in_proj(x).chunk(2, dim=-1)
        fa = F.silu(fa)
        return fa.unsqueeze(-2) * self.elem_mix[:, 0] + fb.unsqueeze(-2) * self.elem_mix[:, 1]

    def _delays_from_p(self, p: torch.Tensor, ml: torch.Tensor):
        diff = p.unsqueeze(2) - p.unsqueeze(1)
        d = torch.sqrt(diff.pow(2).sum(-1) + 1e-4)
        probs = F.softmax(ml, dim=-1)
        vol = (probs * self.vol_t).sum(-1)
        c0 = 0.35 + 1.5 * torch.sigmoid(self.raw_speed)
        c = c0 * (1.0 + 0.25 * torch.tanh((vol - 3.0) / 3.0))
        delta = (d / c.unsqueeze(1)).clamp(0.0, self.l_buf - 1.001)
        return d, delta

    def step(
        self,
        st: Dict[str, torch.Tensor],
        ext: torch.Tensor,
        alive: Optional[torch.Tensor] = None,
        reconfig_on: bool = True,
        freeze_geom: bool = False,
        t_step: int = 0,
        lesion_step: int = 4,
        sr_regime: str = "SR1_Smooth_Intact",
        sigma_inf: float = 0.0,
        thermal_dispersion_sigma: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        h, uf, us, ring = st["h"], st["uf"], st["us"], st["ring"]
        B, N, dh = h.shape
        kappa = self.anneal_kappa()

        hn = self.norm(h)
        if self.stoch_mode == "state" and kappa > 0.0:
            hn = hn + (self.sigma_0 * kappa) * torch.randn_like(hn)

        # Coupling logits & pre-mask affinity (needed for SR4 reception deficit)
        q_lin, k_lin = self.Wq_Wk(hn).chunk(2, dim=-1)
        q = q_lin + self.Eq.unsqueeze(0)
        k = k_lin + self.Ek.unsqueeze(0)
        lg = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.d_r)
        A_pre = F.softmax(lg, dim=-1)

        if alive is not None and reconfig_on:
            lg_masked = lg.masked_fill(alive.unsqueeze(1) < 0.5, -1e9)
            A = F.softmax(lg_masked, dim=-1)
        elif alive is not None and not reconfig_on:
            A = A_pre * alive.unsqueeze(1)
        else:
            A = A_pre

        # Dynamic geometry update
        rawp, ml = st["rawp"], st["ml"]
        if self.pos_mode == "dynamic" and not freeze_geom:
            mh = self.motion_head(hn + 0.5 * torch.tanh(ext))
            mob = torch.sigmoid(self.mob_raw).view(1, N, 1)
            rawp = 0.90 * rawp + 0.10 * self.raw_p0.unsqueeze(0) + mob * 0.85 * torch.tanh(mh[..., :3])
            ml = 0.85 * ml + 0.15 * self.ml0.unsqueeze(0) + 0.5 * mh[..., 3:]

        # Optional SR4 thermal dispersion kick upon lesion
        disp_sigma = thermal_dispersion_sigma if thermal_dispersion_sigma > 0.0 else (
            sigma_inf if (not self.training and sr_regime == "SR4_Lesioned_30_50_ThermalDispersion") else 0.0
        )
        if alive is not None and disp_sigma > 0.0:
            deficit = F.relu(1.0 - (A_pre * alive.unsqueeze(1)).sum(-1))
            decay = math.exp(-0.25 * max(0, t_step - lesion_step))
            kick = disp_sigma * decay * deficit.unsqueeze(-1) * torch.randn_like(rawp) * alive.unsqueeze(-1)
            rawp = rawp + kick

        # Coordinate perturbation before delay evaluation
        rawp_eval = rawp
        if self.stoch_mode == "spatial" and kappa > 0.0:
            rawp_eval = rawp_eval + (self.sigma_0 * kappa) * torch.randn_like(rawp_eval)
        elif not self.training and sigma_inf > 0.0 and sr_regime == "SR1_Smooth_Intact":
            rawp_eval = rawp_eval + sigma_inf * torch.randn_like(rawp_eval)

        p = self.box * torch.tanh(rawp_eval / self.box)

        # SR3 4-bit quantized coordinates & delay taps with stochastic dithering
        if not self.training and sr_regime == "SR3_Quantized_4Bit_Delay":
            if sigma_inf > 0.0:
                p = p + sigma_inf * torch.randn_like(p)
            p = _quantize_uniform(p, -self.box, self.box, levels=16)

        _, delta = self._delays_from_p(p, ml)

        if not self.training and sr_regime == "SR3_Quantized_4Bit_Delay":
            if sigma_inf > 0.0:
                delta = delta + (0.5 * sigma_inf) * torch.randn_like(delta)
            delta = _quantize_uniform(delta, 0.0, self.l_buf - 1.001, levels=16)

        # 2-tap linear interpolation readout
        tau0 = delta.floor().long().clamp(0, self.l_buf - 2)
        alpha = delta - tau0.to(delta.dtype)
        ring_flat = ring.reshape(B, self.l_buf * N, dh)
        flat0 = (tau0 * N + self.arange_n).reshape(B, N * N)
        m0 = torch.gather(ring_flat, 1, flat0.unsqueeze(-1).expand(-1, -1, dh)).view(B, N, N, dh)
        m1 = torch.gather(ring_flat, 1, (flat0 + N).unsqueeze(-1).expand(-1, -1, dh)).view(B, N, N, dh)
        interp = (1.0 - alpha).unsqueeze(-1) * m0 + alpha.unsqueeze(-1) * m1

        # N6 Soft-Gaussian multi-tap delay-landscape smoothing during training annealing
        if self.stoch_mode == "soft_tap" and kappa > 0.0:
            s_e = max(0.08, self.sigma_0 * 3.0 * kappa)
            w_gauss = F.softmax(-0.5 * ((self.tau_grid.to(delta.dtype) - delta.unsqueeze(-1)) / s_e).pow(2), dim=-1)
            ring_perm = ring.permute(0, 2, 1, 3)                                   # (B, N_j, l_buf, dh)
            interp_soft = torch.matmul(w_gauss.transpose(1, 2), ring_perm).transpose(1, 2)
            interp = kappa * interp_soft + (1.0 - kappa) * interp

        w_far = torch.sigmoid(2.0 * (delta - 1.5))
        W_pair = torch.stack([A * (1.0 - w_far), A * w_far], dim=2)                # (B, N, 2, N)
        nf = torch.matmul(W_pair, interp)                                          # (B, N, 2, dh)
        arr_near, arr_far = nf[:, :, 0], nf[:, :, 1]

        # SR2 Excitable threshold gate on delayed far channel
        use_exc = self.excitable_gate or (not self.training and sr_regime == "SR2_Subthreshold_Excitable")
        if use_exc:
            if not self.training and sr_regime == "SR2_Subthreshold_Excitable" and sigma_inf > 0.0:
                arr_far = arr_far + sigma_inf * torch.randn_like(arr_far)
            u_far = arr_far.norm(dim=-1, keepdim=True) / math.sqrt(dh)
            g_exc = torch.sigmoid(self.exc_beta * (u_far - self.exc_theta))
            arr_far = arr_far * g_exc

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
        surp = (ext - arr_near).norm(dim=-1) / math.sqrt(dh)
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
            "rawp": rawp,
            "ml": ml,
            "mean_delay": delta.mean().detach(),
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


class StochasticTNNModel(nn.Module):
    """Wrapper around StochasticMyelinCore with epoch-aware annealing and SR inference flags."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        n_elements: int = 16,
        d_h: int = 20,
        l_buf: int = 12,
        ro_hidden: int = 16,
        static_steps: int = 6,
        pos_mode: str = "dynamic",
        stoch_mode: str = "none",
        sigma_0: float = 0.35,
        d_r: int = 6,
        excitable_gate: bool = False,
        **_,
    ):
        super().__init__()
        self.core = StochasticMyelinCore(
            d_in=d_in,
            d_out=d_out,
            n_elements=n_elements,
            d_h=d_h,
            l_buf=l_buf,
            pos_mode=pos_mode,
            stoch_mode=stoch_mode,
            sigma_0=sigma_0,
            ro_hidden=ro_hidden,
            d_r=d_r,
            with_readout=True,
            excitable_gate=excitable_gate,
        )
        self.d_in, self.d_out, self.N = d_in, d_out, n_elements
        self.static_steps = static_steps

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
        mask_dead_senders: Optional[bool] = None,
        motion_after_lesion: Optional[bool] = None,
        sr_regime: str = "SR1_Smooth_Intact",
        sigma_inf: float = 0.0,
        thermal_dispersion_sigma: float = 0.0,
    ) -> torch.Tensor:
        core = self.core
        is_seq = x.dim() == 3
        B = x.shape[0]
        T = x.shape[1] if is_seq else self.static_steps
        st = core.init_state(B)
        alive = None
        outs = []
        ext_all = core.encode(x)
        use_mask = reconfig_on if mask_dead_senders is None else mask_dead_senders
        use_motion = reconfig_on if motion_after_lesion is None else motion_after_lesion

        for t in range(T):
            if lesion_frac > 0.0 and alive is None and t >= lesion_step:
                alive = make_alive_mask(B, self.N, lesion_frac, lesion_seed, x.device, x.dtype)
                st = apply_lesion(st, alive)
            ext = ext_all[:, t] if is_seq else ext_all * (1.0 if t == 0 else 0.6)
            if alive is not None:
                ext = ext * alive.unsqueeze(-1)
            frz = freeze_geom or (alive is not None and not use_motion)
            st = core.step(
                st,
                ext,
                alive=alive,
                reconfig_on=use_mask,
                freeze_geom=frz,
                t_step=t,
                lesion_step=lesion_step,
                sr_regime=sr_regime,
                sigma_inf=sigma_inf,
                thermal_dispersion_sigma=thermal_dispersion_sigma,
            )
            if return_sequence or t == T - 1:
                outs.append(core.readout(st["h"], alive))
        return torch.stack(outs, dim=1) if return_sequence else outs[-1]


class CUDAGraphV5Wrapper:
    """Fixed-shape CUDA Graph capture wrapper for v5 models."""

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
