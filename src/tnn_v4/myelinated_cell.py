"""
TNN-IV core: myelinated (amplitude/delay decoupled) 3D delay-line cell.

One element = one shared GRU-style cell. Elements differ through their learned
embedding, input gain and 3D position. Sender->receiver coupling has two modes:

  coupling="myelinated": A_ij = softmax_j(q_i . k_j / sqrt(d_r)) (receptor affinity,
                         independent of 3D distance); 3D distance only sets the delay.
  coupling="coupled"   : A_ij from a Gaussian + Cauchy kernel of the 3D distance
                         (amplitude and delay both depend on distance, as in TNN-III).

pos_mode:
  "none"    : no geometry (delay disabled, used for the content-attention control)
  "random"  : fixed random positions (buffer)
  "static"  : learned positions, constant over the episode
  "dynamic" : learned initial positions + input/state dependent translation during the episode
"""
import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

CELL_VOLUMES = (1.0, 4.0, 4.0, 4.0, 8.0)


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


class MyelinCore(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_out: int,
        n_elements: int = 16,
        d_h: int = 20,
        l_buf: int = 12,
        pos_mode: str = "dynamic",
        coupling: str = "myelinated",
        delay: bool = True,
        ro_hidden: int = 16,
        d_r: int = 6,
        with_readout: bool = True,
        box_limit: float = 3.5,
    ):
        super().__init__()
        assert pos_mode in ("none", "random", "static", "dynamic")
        assert coupling in ("myelinated", "coupled")
        self.d_in, self.d_out = d_in, d_out
        self.N, self.dh, self.l_buf = n_elements, d_h, l_buf
        self.pos_mode, self.coupling, self.delay = pos_mode, coupling, delay
        self.d_r = d_r
        self.box = box_limit
        self.with_readout = with_readout
        N, dh = n_elements, d_h

        self.elem_embed = nn.Parameter(torch.randn(N, dh) * 0.15)
        self.in_proj = nn.Linear(d_in, 2 * dh)
        mix = torch.randn(N, 2, dh) * 0.25
        mix[:, 0] += 0.75
        self.elem_mix = nn.Parameter(mix)
        self.raw_mass = nn.Parameter(torch.linspace(2.2, -2.2, N))      # inertia spectrum m_i in (0, 1)
        self.norm = nn.LayerNorm(dh)
        self.msg_proj = nn.Linear(dh, dh)
        self.gru_h = nn.Linear(dh, 3 * dh)
        self.gru_ext = nn.Linear(dh, 3 * dh, bias=False)
        self.gru_far = nn.Linear(dh, 3 * dh, bias=False)
        self.beta_raw = nn.Parameter(torch.tensor(1.5))

        if coupling == "myelinated":
            self.Wq = nn.Linear(dh, d_r)
            self.Wk = nn.Linear(dh, d_r)
            self.Eq = nn.Parameter(torch.randn(N, d_r) * 0.5)
            self.Ek = nn.Parameter(torch.randn(N, d_r) * 0.5)

        init_p = _fib_points(N)
        if delay and pos_mode in ("static", "dynamic"):
            self.raw_p0 = nn.Parameter(init_p.clone())
        elif delay and pos_mode == "random":
            rp = torch.randn(N, 3)
            rp = rp / rp.norm(dim=1, keepdim=True) * (0.35 + 2.75 * torch.rand(N, 1))
            self.register_buffer("raw_p0", rp)
        else:
            self.register_buffer("raw_p0", init_p.clone())
        if delay and pos_mode != "none":
            self.raw_speed = nn.Parameter(torch.tensor(-1.8))     # c0 = 0.35 + 1.5 sigmoid -> ~0.56
            self.ml0 = nn.Parameter(torch.zeros(N, 5))
        if delay and pos_mode == "dynamic":
            self.motion_head = nn.Linear(dh, 8)
            self.mob_raw = nn.Parameter(torch.zeros(N))
        self.register_buffer("vol_t", torch.tensor(CELL_VOLUMES))
        self.register_buffer("arange_n", torch.arange(N).view(1, 1, N))

        if with_readout:
            self.ro_score = nn.Linear(dh, 1)
            self.ro_norm = nn.LayerNorm(2 * dh)
            self.ro_head = nn.Sequential(nn.Linear(2 * dh, ro_hidden), nn.SiLU(), nn.Linear(ro_hidden, d_out))
        else:
            self.ro_norm = nn.LayerNorm(2 * dh)

    # ---------------------------------------------------------------- state
    @property
    def has_geom(self) -> bool:
        return self.delay and self.pos_mode != "none"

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
        """(B, d_in) -> (B, N, dh) or (B, T, d_in) -> (B, T, N, dh)."""
        fa, fb = self.in_proj(x).chunk(2, dim=-1)
        fa = F.silu(fa)
        return fa.unsqueeze(-2) * self.elem_mix[:, 0] + fb.unsqueeze(-2) * self.elem_mix[:, 1]

    # ---------------------------------------------------------------- geometry
    def _delays(self, rawp: torch.Tensor, ml: torch.Tensor):
        p = self.box * torch.tanh(rawp / self.box)                   # (B or 1, N, 3)
        diff = p.unsqueeze(2) - p.unsqueeze(1)
        d = torch.sqrt(diff.pow(2).sum(-1) + 1e-4)                    # (B, N, N) receiver i, sender j
        probs = F.softmax(ml, dim=-1)
        vol = (probs * self.vol_t).sum(-1)                            # (B, N)
        c0 = 0.35 + 1.5 * torch.sigmoid(self.raw_speed)
        c = c0 * (1.0 + 0.25 * torch.tanh((vol - 3.0) / 3.0))
        delta = (d / c.unsqueeze(1)).clamp(0.0, self.l_buf - 1.001)
        return d, delta

    # ---------------------------------------------------------------- step
    def step(
        self,
        st: Dict[str, torch.Tensor],
        ext: torch.Tensor,
        alive: Optional[torch.Tensor] = None,
        reconfig_on: bool = True,
        freeze_geom: bool = False,
    ) -> Dict[str, torch.Tensor]:
        h, uf, us, ring = st["h"], st["uf"], st["us"], st["ring"]
        B, N, dh = h.shape
        hn = self.norm(h)

        # ---- geometry: dynamic translation happens BEFORE the delays are evaluated
        rawp = ml = None
        if self.has_geom:
            rawp, ml = st["rawp"], st["ml"]
            if self.pos_mode == "dynamic" and not freeze_geom:
                mh = self.motion_head(hn + 0.5 * torch.tanh(ext))
                mob = torch.sigmoid(self.mob_raw).view(1, N, 1)
                rawp = 0.90 * rawp + 0.10 * self.raw_p0.unsqueeze(0) + mob * 0.85 * torch.tanh(mh[..., :3])
                ml = 0.85 * ml + 0.15 * self.ml0.unsqueeze(0) + 0.5 * mh[..., 3:]

        # ---- distances / delays
        if self.has_geom:
            d_ij, delta = self._delays(rawp, ml)
            if d_ij.shape[0] != B:
                d_ij, delta = d_ij.expand(B, -1, -1), delta.expand(B, -1, -1)
        else:
            d_ij, delta = None, None

        # ---- coupling weights A (B, N, N), rows = receivers
        if self.coupling == "myelinated":
            q = self.Wq(hn) + self.Eq.unsqueeze(0)
            k = self.Wk(hn) + self.Ek.unsqueeze(0)
            lg = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.d_r)
            if alive is not None and reconfig_on:
                lg = lg.masked_fill(alive.unsqueeze(1) < 0.5, -1e9)
            A = F.softmax(lg, dim=-1)
            if alive is not None and not reconfig_on:
                A = A * alive.unsqueeze(1)
        else:
            D2 = d_ij.pow(2) / (1.4 ** 2)
            A0 = 0.95 * torch.exp(-0.5 * D2) + 0.05 / (1.0 + D2)
            if alive is not None:
                if reconfig_on:
                    A0 = A0 * alive.unsqueeze(1) * alive.unsqueeze(2)
                    deg = A0.sum(-1, keepdim=True).clamp(min=1.0)
                else:
                    deg = A0.sum(-1, keepdim=True).clamp(min=1.0)
                    A0 = A0 * alive.unsqueeze(1)
                A = A0 / deg.sqrt()
            else:
                A = A0 / A0.sum(-1, keepdim=True).clamp(min=1.0).sqrt()

        # ---- delayed wave readout (2-tap linear interpolation)
        if self.delay and delta is not None:
            tau0 = delta.floor().long().clamp(0, self.l_buf - 2)
            alpha = delta - tau0.to(delta.dtype)
            ring_flat = ring.reshape(B, self.l_buf * N, dh)
            flat0 = (tau0 * N + self.arange_n).reshape(B, N * N)
            m0 = torch.gather(ring_flat, 1, flat0.unsqueeze(-1).expand(-1, -1, dh)).view(B, N, N, dh)
            m1 = torch.gather(ring_flat, 1, (flat0 + N).unsqueeze(-1).expand(-1, -1, dh)).view(B, N, N, dh)
            interp = (1.0 - alpha).unsqueeze(-1) * m0 + alpha.unsqueeze(-1) * m1
            w_far = torch.sigmoid(2.0 * (delta - 1.5))
            W_pair = torch.stack([A * (1.0 - w_far), A * w_far], dim=2)      # (B, N, 2, N)
            nf = torch.matmul(W_pair, interp)                                # (B, N, 2, dh)
            arr_near, arr_far = nf[:, :, 0], nf[:, :, 1]
        else:
            arr_near = torch.bmm(A, ring[:, 0])
            arr_far = torch.zeros_like(arr_near)

        # ---- SNN dual traces + coincidence + gated state update
        uf_new = 0.30 * uf + 0.70 * torch.tanh(arr_near + arr_far + ext)
        beta = torch.sigmoid(self.beta_raw)
        us_new = beta * us + (1.0 - beta) * uf_new
        far_in = (arr_far + 0.25 * us_new) if (self.delay and delta is not None) else us_new
        zh, rh, nh = self.gru_h(h).chunk(3, dim=-1)
        ze, re, ne = self.gru_ext(ext + 0.5 * arr_near).chunk(3, dim=-1)
        zf, rf, nfar = self.gru_far(far_in).chunk(3, dim=-1)
        zg = torch.sigmoid(zh + ze + zf)
        rg = torch.sigmoid(rh + re + rf)
        cand = torch.tanh(ne + nfar + rg * nh)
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

        out = {"h": h_new, "uf": uf_new, "us": us_new, "ring": ring_new}
        if self.has_geom:
            out["rawp"], out["ml"] = rawp, ml
        out["mean_delay"] = delta.mean().detach() if delta is not None else torch.zeros((), device=h.device)
        return out

    # ---------------------------------------------------------------- readout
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


def make_alive_mask(B: int, N: int, frac: float, seed: int, device, dtype) -> torch.Tensor:
    alive = torch.ones(B, N, device=device, dtype=dtype)
    n_kill = int(round(frac * N))
    if n_kill > 0:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        perm = torch.randperm(N, generator=gen)[:n_kill].to(device)
        alive[:, perm] = 0.0
    return alive


def apply_lesion(st: Dict[str, torch.Tensor], alive: torch.Tensor) -> Dict[str, torch.Tensor]:
    a3 = alive.unsqueeze(-1)
    st = dict(st)
    st["h"] = st["h"] * a3
    st["uf"] = st["uf"] * a3
    st["us"] = st["us"] * a3
    st["ring"] = st["ring"] * alive.view(alive.shape[0], 1, alive.shape[1], 1)
    return st
