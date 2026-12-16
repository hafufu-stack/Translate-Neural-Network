"""
TNN-VI Core: Differentiable 3D Delay-Phase Wave Interference + Spatial Dimension Sweep
(D in {0, 1, 2, 3, 6} + Free-NxN) + Spatial Langevin Annealing + 3-Factor Lesion Recovery.

100% static-shape torch.cuda.CUDAGraph compatible.
"""
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn_v5.stochastic_core import apply_lesion, make_alive_mask

CELL_VOLUMES = (1.0, 4.0, 4.0, 4.0, 8.0)

CONDITIONS_V6: Dict[str, Dict] = {
    "W1_PosSoftmax_Static3D": dict(
        pos_mode="static", spatial_dim=3, wave_mode=False, signed_content=False, sigma_0=0.0, has_sigma=False
    ),
    "W2_PosSoftmax_Dynamic3D_Stoch": dict(
        pos_mode="dynamic", spatial_dim=3, wave_mode=False, signed_content=False, sigma_0=0.35, has_sigma=True
    ),
    "W3_SignedContent_NoDelayPhase_Ctrl": dict(
        pos_mode="dynamic", spatial_dim=3, wave_mode=False, signed_content=True, sigma_0=0.35, has_sigma=True
    ),
    "W4_DelayPhaseWave_Static3D": dict(
        pos_mode="static", spatial_dim=3, wave_mode=True, signed_content=False, sigma_0=0.0, has_sigma=False
    ),
    "W5_DelayPhaseWave_Dynamic3D_Stoch": dict(
        pos_mode="dynamic", spatial_dim=3, wave_mode=True, signed_content=False, sigma_0=0.35, has_sigma=True
    ),
}

DIM_MODES_V6: Dict[str, Dict] = {
    "D0_FixedMultiTap": dict(pos_mode="fixed_multitap", spatial_dim=0, wave_mode=True, sigma_0=0.0, has_sigma=False),
    "D1_Dynamic1D": dict(pos_mode="dynamic", spatial_dim=1, wave_mode=True, sigma_0=0.35, has_sigma=True),
    "D2_Dynamic2D": dict(pos_mode="dynamic", spatial_dim=2, wave_mode=True, sigma_0=0.35, has_sigma=True),
    "D3_Dynamic3D": dict(pos_mode="dynamic", spatial_dim=3, wave_mode=True, sigma_0=0.35, has_sigma=True),
    "D6_Dynamic6D": dict(pos_mode="dynamic", spatial_dim=6, wave_mode=True, sigma_0=0.35, has_sigma=True),
    "Free_NxN": dict(pos_mode="free_nxn", spatial_dim=0, wave_mode=True, sigma_0=0.35, has_sigma=True),
}


def _init_points(n: int, dim: int, r_lo: float = 0.35, r_hi: float = 3.00) -> torch.Tensor:
    if dim == 1:
        return torch.linspace(-2.8, 2.8, n).unsqueeze(1)
    if dim == 2:
        pts = torch.zeros(n, 2)
        ga = math.pi * (3.0 - math.sqrt(5.0))
        for i in range(n):
            rad = r_lo + (r_hi - r_lo) * math.sqrt((i + 0.5) / n)
            th = ga * i
            pts[i, 0] = rad * math.cos(th)
            pts[i, 1] = rad * math.sin(th)
        return pts
    if dim == 3:
        pts = torch.zeros(n, 3)
        for i in range(n):
            phi = math.acos(1.0 - 2.0 * (i + 0.5) / n)
            th = math.pi * (1.0 + 5.0 ** 0.5) * i
            rad = r_lo + (r_hi - r_lo) * (i / max(1, n - 1))
            pts[i, 0] = rad * math.sin(phi) * math.cos(th)
            pts[i, 1] = rad * math.sin(phi) * math.sin(th)
            pts[i, 2] = rad * math.cos(phi)
        return pts
    # General D-dimensional deterministic embedding (e.g. D=6)
    pts = torch.zeros(n, dim)
    for i in range(n):
        rad = r_lo + (r_hi - r_lo) * (i / max(1, n - 1))
        vec = torch.zeros(dim)
        for c in range(dim):
            angle = (i + 1) * (c + 1) * 1.61803398875
            vec[c] = math.sin(angle) if (c % 2 == 0) else math.cos(angle)
        vec = vec / vec.norm().clamp(min=1e-6)
        pts[i] = rad * vec
    return pts


class WaveMyelinCore(nn.Module):
    """
    Myelinated delay-line core with:
      - 4-band differentiable delay-phase wave interference cos(omega_b * delta_ij + theta_i,b - theta_j,b)
      - Arbitrary spatial dimension D in {1, 2, 3, 6} + steric repulsion, D=0 fixed multi-tap, or Free-NxN
      - Cosine spatial Langevin annealing during first 75% epochs
      - 3-factor lesion recovery (mask_dead_senders, motion_after_lesion, thermal_dispersion_sigma)
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        n_elements: int = 16,
        d_h: int = 20,
        l_buf: int = 12,
        pos_mode: str = "dynamic",
        spatial_dim: int = 3,
        wave_mode: bool = True,
        signed_content: bool = False,
        sigma_0: float = 0.35,
        ro_hidden: int = 16,
        d_r: int = 6,
        n_freq_bands: int = 4,
        with_readout: bool = True,
        box_limit: float = 3.5,
        r_steric: float = 0.65,
    ):
        super().__init__()
        assert pos_mode in ("static", "dynamic", "fixed_multitap", "free_nxn")
        self.d_in, self.d_out = d_in, d_out
        self.N, self.dh, self.l_buf = n_elements, d_h, l_buf
        self.pos_mode = pos_mode
        self.spatial_dim = spatial_dim
        self.wave_mode = wave_mode
        self.signed_content = signed_content
        self.sigma_0 = float(sigma_0)
        self.d_r = d_r
        self.B_freq = n_freq_bands
        self.box = box_limit
        self.r_steric = r_steric
        self.with_readout = with_readout

        self._cur_epoch = 0
        self._total_epochs = 60

        N, dh = n_elements, d_h
        # Partition dh into B_freq=4 bands, last band taking any remainder
        base_b = dh // self.B_freq
        assert base_b >= 1, f"d_h={dh} must be >= {self.B_freq}"
        self.band_sizes = [base_b] * (self.B_freq - 1) + [dh - base_b * (self.B_freq - 1)]
        bounds = []
        cur = 0
        for sz in self.band_sizes:
            bounds.append((cur, cur + sz))
            cur += sz
        self.band_bounds: Tuple[Tuple[int, int], ...] = tuple(bounds)
        self.uniform_bands = all(sz == base_b for sz in self.band_sizes)
        self.band_width = base_b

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

        if self.wave_mode:
            self.omega = nn.Parameter(torch.tensor([0.4, 0.9, 1.6, 2.5], dtype=torch.float32))
            self.theta_phase = nn.Parameter(torch.randn(N, self.B_freq) * 0.25)

        if pos_mode in ("static", "dynamic"):
            assert spatial_dim >= 1
            init_p = _init_points(N, spatial_dim)
            self.raw_p0 = nn.Parameter(init_p.clone())
            self.raw_speed = nn.Parameter(torch.tensor(-1.8))
            self.ml0 = nn.Parameter(torch.zeros(N, 5))
            if pos_mode == "dynamic":
                self.motion_head = nn.Linear(dh, spatial_dim + 5)
                self.mob_raw = nn.Parameter(torch.zeros(N))
        elif pos_mode == "fixed_multitap":
            taps = [min(t, l_buf - 1) for t in (1, 3, 6, 10)]
            self.fixed_taps = tuple(taps)
            self.tap_logits = nn.Parameter(torch.zeros(N, 4))
            self.register_buffer("fixed_mean_delay", torch.tensor(float(sum(taps)) / 4.0))
        elif pos_mode == "free_nxn":
            self.raw_delta = nn.Parameter(torch.randn(N, N) * 0.5)
            self.delta_qk = nn.Linear(dh, 8)

        self.register_buffer("vol_t", torch.tensor(CELL_VOLUMES))
        self.register_buffer("arange_n", torch.arange(N).view(1, 1, N))
        self.register_buffer("off_diag", (1.0 - torch.eye(N)).view(1, N, N))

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
        return self.pos_mode in ("static", "dynamic")

    def init_state(self, B: int, device=None) -> Dict[str, torch.Tensor]:
        N, dh = self.N, self.dh
        h0 = torch.tanh(self.elem_embed).unsqueeze(0).expand(B, -1, -1).contiguous()
        dev, dt = h0.device, h0.dtype
        st = {
            "h": h0,
            "uf": torch.zeros(B, N, dh, device=dev, dtype=dt),
            "us": torch.zeros(B, N, dh, device=dev, dtype=dt),
            "ring": torch.zeros(B, self.l_buf, N, dh, device=dev, dtype=dt),
        }
        if self.has_geom:
            st["rawp"] = self.raw_p0.unsqueeze(0).expand(B, -1, -1).contiguous()
            st["ml"] = self.ml0.unsqueeze(0).expand(B, -1, -1).contiguous()
        return st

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

    def _wave_contract_interp(
        self,
        A: torch.Tensor,
        w_far: torch.Tensor,
        delta: torch.Tensor,
        interp: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, _, dh = interp.shape
        if not self.wave_mode:
            W_pair = torch.stack([A * (1.0 - w_far), A * w_far], dim=2)
            nf = torch.matmul(W_pair, interp)
            return nf[:, :, 0], nf[:, :, 1]

        # phi_ij,b = omega_b * delta_ij + theta_i,b - theta_j,b  -> (B, 4, N_i, N_j)
        th_t = self.theta_phase.t()
        phi = (
            self.omega.view(1, self.B_freq, 1, 1) * delta.unsqueeze(1)
            + th_t.view(1, self.B_freq, N, 1)
            - th_t.view(1, self.B_freq, 1, N)
        )
        cos_phi = torch.cos(phi)
        W_near = (A * (1.0 - w_far)).unsqueeze(1) * cos_phi
        W_far = (A * w_far).unsqueeze(1) * cos_phi

        if self.uniform_bands:
            interp_b = interp.view(B, N, N, self.B_freq, self.band_width).permute(0, 3, 1, 2, 4)
            arr_near = (W_near.unsqueeze(-1) * interp_b).sum(dim=3).permute(0, 2, 1, 3).reshape(B, N, dh)
            arr_far = (W_far.unsqueeze(-1) * interp_b).sum(dim=3).permute(0, 2, 1, 3).reshape(B, N, dh)
            return arr_near, arr_far

        near_parts = []
        far_parts = []
        for b, (s, e) in enumerate(self.band_bounds):
            mb = interp[..., s:e]
            near_parts.append((W_near[:, b].unsqueeze(-1) * mb).sum(dim=2))
            far_parts.append((W_far[:, b].unsqueeze(-1) * mb).sum(dim=2))
        return torch.cat(near_parts, dim=-1), torch.cat(far_parts, dim=-1)

    def _fixed_multitap_readout(
        self,
        A: torch.Tensor,
        ring: torch.Tensor,
        B: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        N, dh = self.N, self.dh
        alpha_tap = F.softmax(self.tap_logits, dim=-1)                  # (N, 4)
        arr_near = torch.zeros(B, N, dh, device=ring.device, dtype=ring.dtype)
        arr_far = torch.zeros(B, N, dh, device=ring.device, dtype=ring.dtype)
        th_t = self.theta_phase.t() if self.wave_mode else None

        for k, tap_idx in enumerate(self.fixed_taps):
            mk = ring[:, tap_idx]                                       # (B, N_j, dh)
            wf = 1.0 / (1.0 + math.exp(-2.0 * (float(tap_idx) - 1.5)))
            w_elem = alpha_tap[:, k].view(1, N, 1)
            if self.wave_mode:
                phi_k = (
                    self.omega.view(1, self.B_freq, 1, 1) * float(tap_idx)
                    + th_t.view(1, self.B_freq, N, 1)
                    - th_t.view(1, self.B_freq, 1, N)
                )
                W_k = A.unsqueeze(1) * torch.cos(phi_k)                 # (B, 4, N, N)
                parts = [torch.bmm(W_k[:, b], mk[..., s:e]) for b, (s, e) in enumerate(self.band_bounds)]
                arr_k = torch.cat(parts, dim=-1)
            else:
                arr_k = torch.bmm(A, mk)
            arr_near = arr_near + w_elem * (1.0 - wf) * arr_k
            arr_far = arr_far + w_elem * wf * arr_k
        return arr_near, arr_far

    def step(
        self,
        st: Dict[str, torch.Tensor],
        ext: torch.Tensor,
        alive: Optional[torch.Tensor] = None,
        reconfig_on: bool = True,
        freeze_geom: bool = False,
        t_step: int = 0,
        lesion_step: int = 4,
        thermal_dispersion_sigma: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        h, uf, us, ring = st["h"], st["uf"], st["us"], st["ring"]
        B, N, dh = h.shape
        kappa = self.anneal_kappa()
        hn = self.norm(h)

        # Coupling weights A (B, N, N)
        q_lin, k_lin = self.Wq_Wk(hn).chunk(2, dim=-1)
        q = q_lin + self.Eq.unsqueeze(0)
        k = k_lin + self.Ek.unsqueeze(0)
        lg = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.d_r)
        A_pre = F.softmax(lg, dim=-1)

        if self.signed_content:
            A = torch.tanh(lg) / math.sqrt(float(N))
            if alive is not None:
                A = A * alive.unsqueeze(1)
        else:
            if alive is not None and reconfig_on:
                lg_masked = lg.masked_fill(alive.unsqueeze(1) < 0.5, -1e9)
                A = F.softmax(lg_masked, dim=-1)
            elif alive is not None and not reconfig_on:
                A = A_pre * alive.unsqueeze(1)
            else:
                A = A_pre

        rawp = ml = None
        if self.has_geom:
            rawp, ml = st["rawp"], st["ml"]
            if self.pos_mode == "dynamic" and not freeze_geom:
                # Short-range soft steric repulsion in D dimensions
                p_cur = self.box * torch.tanh(rawp / self.box)
                diff_cur = p_cur.unsqueeze(2) - p_cur.unsqueeze(1)       # (B, N, N, D)
                dist_cur = torch.sqrt(diff_cur.pow(2).sum(-1) + 1e-4)   # (B, N, N)
                rep_mag = F.relu(self.r_steric - dist_cur) * self.off_diag
                if alive is not None:
                    rep_mag = rep_mag * alive.unsqueeze(1)
                dir_ij = diff_cur / dist_cur.unsqueeze(-1)
                rep_disp = 0.35 * (rep_mag.unsqueeze(-1) * dir_ij).sum(dim=2)
                if alive is not None:
                    rep_disp = rep_disp * alive.unsqueeze(-1)

                mh = self.motion_head(hn + 0.5 * torch.tanh(ext))
                mob = torch.sigmoid(self.mob_raw).view(1, N, 1)
                D = self.spatial_dim
                rawp = (
                    0.90 * rawp
                    + 0.10 * self.raw_p0.unsqueeze(0)
                    + mob * 0.85 * torch.tanh(mh[..., :D])
                    + rep_disp
                )
                ml = 0.85 * ml + 0.15 * self.ml0.unsqueeze(0) + 0.5 * mh[..., D:]

            # Thermal dispersion kick upon lesion (when enabled)
            if alive is not None and thermal_dispersion_sigma > 0.0:
                deficit = F.relu(1.0 - (A_pre * alive.unsqueeze(1)).sum(-1))
                decay = math.exp(-0.25 * max(0, t_step - lesion_step))
                kick = (
                    thermal_dispersion_sigma
                    * decay
                    * deficit.unsqueeze(-1)
                    * torch.randn_like(rawp)
                    * alive.unsqueeze(-1)
                )
                rawp = rawp + kick

            rawp_eval = rawp
            if kappa > 0.0:
                rawp_eval = rawp_eval + (self.sigma_0 * kappa) * torch.randn_like(rawp_eval)
            p = self.box * torch.tanh(rawp_eval / self.box)
            _, delta = self._delays_from_p(p, ml)
        elif self.pos_mode == "free_nxn":
            dq, dk = self.delta_qk(hn).chunk(2, dim=-1)
            mod = torch.bmm(dq, dk.transpose(1, 2)) / 2.0
            raw_d = self.raw_delta.unsqueeze(0) + 0.5 * mod
            if kappa > 0.0:
                raw_d = raw_d + (self.sigma_0 * kappa) * torch.randn_like(raw_d)
            delta = (self.l_buf - 1.001) * torch.sigmoid(raw_d)
        else:
            delta = None

        # Delayed wave readout
        if self.pos_mode == "fixed_multitap":
            arr_near, arr_far = self._fixed_multitap_readout(A, ring, B)
            mean_delay = self.fixed_mean_delay
        else:
            tau0 = delta.floor().long().clamp(0, self.l_buf - 2)
            alpha = delta - tau0.to(delta.dtype)
            ring_flat = ring.reshape(B, self.l_buf * N, dh)
            flat0 = (tau0 * N + self.arange_n).reshape(B, N * N)
            m0 = torch.gather(ring_flat, 1, flat0.unsqueeze(-1).expand(-1, -1, dh)).view(B, N, N, dh)
            m1 = torch.gather(ring_flat, 1, (flat0 + N).unsqueeze(-1).expand(-1, -1, dh)).view(B, N, N, dh)
            interp = (1.0 - alpha).unsqueeze(-1) * m0 + alpha.unsqueeze(-1) * m1
            w_far = torch.sigmoid(2.0 * (delta - 1.5))
            arr_near, arr_far = self._wave_contract_interp(A, w_far, delta, interp)
            mean_delay = delta.mean().detach()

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
        out = {
            "h": h_new,
            "uf": uf_new,
            "us": us_new,
            "ring": ring_new,
            "mean_delay": mean_delay,
            "A_pre": A_pre,
        }
        if self.has_geom:
            out["rawp"], out["ml"] = rawp, ml
        return out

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


class WaveTNNModel(nn.Module):
    """Wrapper around WaveMyelinCore supporting Exp 27, Exp 28, and Exp 29."""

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
        spatial_dim: int = 3,
        wave_mode: bool = True,
        signed_content: bool = False,
        sigma_0: float = 0.35,
        d_r: int = 6,
        **_,
    ):
        super().__init__()
        self.core = WaveMyelinCore(
            d_in=d_in,
            d_out=d_out,
            n_elements=n_elements,
            d_h=d_h,
            l_buf=l_buf,
            pos_mode=pos_mode,
            spatial_dim=spatial_dim,
            wave_mode=wave_mode,
            signed_content=signed_content,
            sigma_0=sigma_0,
            ro_hidden=ro_hidden,
            d_r=d_r,
            with_readout=True,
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
                thermal_dispersion_sigma=thermal_dispersion_sigma,
            )
            if return_sequence or t == T - 1:
                outs.append(core.readout(st["h"], alive))
        return torch.stack(outs, dim=1) if return_sequence else outs[-1]


class CUDAGraphV6Wrapper:
    """Fixed-shape CUDA Graph capture wrapper for v6 models."""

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
