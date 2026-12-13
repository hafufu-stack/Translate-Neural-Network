"""Exo-Liquid hybrids: GRU skeleton (System 1) + myelinated TNN-IV (System 2) or a sub-GRU control."""
import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .baselines_v4 import make_head
from .myelinated_cell import MyelinCore, apply_lesion, make_alive_mask


class HybridModel(nn.Module):
    """
    kind = "dual"  : exo GRU + sub-GRU, fused through the surprise gate (non-TNN control)
    kind = "tx"    : exo GRU + TNN-IV core, always on, learned fusion gate
    kind = "rev9"  : exo GRU + TNN-IV core that is woken by a surprise trigger (metabolic sleep otherwise)
    """

    def __init__(self, kind: str, d_in: int, d_out: int, He: int, core_cfg: Optional[Dict] = None,
                 Hs: int = 0, static_steps: int = 6, trig_target: float = 0.12, wake_window: int = 2,
                 out_hidden: int = 0):
        super().__init__()
        assert kind in ("dual", "tx", "rev9")
        self.kind, self.d_in, self.d_out, self.He = kind, d_in, d_out, He
        self.static_steps = static_steps
        self.trig_target = trig_target
        self.wake_window = wake_window
        self.in_e = nn.Linear(d_in, He)
        self.gru_e = nn.GRUCell(He, He)
        self.norm_e = nn.LayerNorm(He)
        self.out = make_head(He, out_hidden, d_out)
        if kind == "dual":
            self.Hs = Hs
            self.in_s = nn.Linear(d_in, Hs)
            self.gru_s = nn.GRUCell(Hs, Hs)
            self.u_proj = nn.Linear(Hs, He)
        else:
            cfg = dict(core_cfg)
            self.core = MyelinCore(d_in, d_out, with_readout=False, **cfg)
            self.u_proj = nn.Linear(2 * self.core.dh, He)
            self.gate = nn.Linear(He + 2 * self.core.dh, 1)
        if kind in ("dual", "rev9"):
            self.register_buffer("s_mu", torch.tensor(0.5))
            self.register_buffer("s_sd", torch.tensor(0.2))
            self.register_buffer("theta", torch.tensor(1.0))
            self.register_buffer("stat_init", torch.tensor(0.0))
        self.last_wake = None

    # ----------------------------------------------------------------- surprise
    def _surprise(self, he_new, he_old, logits_exo):
        ch = (he_new - he_old).norm(dim=-1) / math.sqrt(self.He)
        p = F.softmax(logits_exo, dim=-1)
        ent = -(p * torch.log(p.clamp(min=1e-8))).sum(-1) / math.log(self.d_out)
        s_raw = (ch + ent).detach()
        if self.training:
            with torch.no_grad():
                bm, bs = s_raw.mean(), s_raw.std(unbiased=False).clamp(min=1e-3)
                if self.stat_init.item() < 0.5:
                    self.s_mu.copy_(bm)
                    self.s_sd.copy_(bs)
                    self.stat_init.fill_(1.0)
                else:
                    self.s_mu.mul_(0.95).add_(0.05 * bm)
                    self.s_sd.mul_(0.95).add_(0.05 * bs)
        z = (s_raw - self.s_mu) / self.s_sd.clamp(min=1e-3)
        if self.training:
            with torch.no_grad():
                cur = (z > self.theta).float().mean()
                self.theta.add_(0.5 * (cur - self.trig_target))
        soft = torch.sigmoid(4.0 * (z - self.theta))
        hard = (z > self.theta).to(soft.dtype)
        g = hard + (soft - soft.detach()) if self.training else hard
        return g, hard

    # ----------------------------------------------------------------- forward
    def forward(self, x, return_sequence: bool = False, lesion_frac: float = 0.0, lesion_step: int = 4,
                lesion_seed: int = 999, reconfig_on: bool = True, skip_sleep: bool = True,
                mask_dead_senders: Optional[bool] = None, motion_after_lesion: Optional[bool] = None):
        is_seq = x.dim() == 3
        B = x.shape[0]
        dev, dt = x.device, x.dtype
        T = x.shape[1] if is_seq else self.static_steps
        he = torch.zeros(B, self.He, device=dev, dtype=dt)
        hs = torch.zeros(B, getattr(self, "Hs", 1), device=dev, dtype=dt)
        mask_e = mask_s = alive = None
        if self.kind != "dual":
            st = self.core.init_state(B)
        gate_hist = []
        wake_rates = []
        outs = []
        static_e = None if is_seq else F.silu(self.in_e(x))
        e_all = F.silu(self.in_e(x)) if is_seq else None
        if self.kind == "dual":
            s_all = F.silu(self.in_s(x)) if is_seq else F.silu(self.in_s(x))
        else:
            ext_all = self.core.encode(x)
        use_mask = reconfig_on if mask_dead_senders is None else mask_dead_senders
        use_motion = reconfig_on if motion_after_lesion is None else motion_after_lesion
        for t in range(T):
            if lesion_frac > 0 and mask_e is None and t >= lesion_step:
                mask_e = make_alive_mask(B, self.He, lesion_frac, lesion_seed, dev, dt)
                he = he * mask_e
                if self.kind == "dual":
                    mask_s = make_alive_mask(B, self.Hs, lesion_frac, lesion_seed + 1, dev, dt)
                    hs = hs * mask_s
                else:
                    alive = make_alive_mask(B, self.core.N, lesion_frac, lesion_seed + 2, dev, dt)
                    st = apply_lesion(st, alive)
            xt = x[:, t] if is_seq else x
            e_in = e_all[:, t] if is_seq else static_e * (1.0 if t == 0 else 0.6)
            he_old = he
            he = self.gru_e(e_in, he)
            if mask_e is not None:
                he = he * mask_e
            f_e = self.norm_e(he)
            logits_exo = self.out(f_e)

            if self.kind == "dual":
                g, _ = self._surprise(he, he_old, logits_exo)
                s_in = s_all[:, t] if is_seq else s_all * (1.0 if t == 0 else 0.6)
                hs = self.gru_s(s_in, hs)
                if mask_s is not None:
                    hs = hs * mask_s
                fused = f_e + g.unsqueeze(-1) * self.u_proj(hs)
                wake_rates.append(g.detach().mean())
            else:
                ext = ext_all[:, t] if is_seq else ext_all * (1.0 if t == 0 else 0.6)
                if alive is not None:
                    ext = ext * alive.unsqueeze(-1)
                frz = alive is not None and not use_motion
                if self.kind == "tx":
                    st = self.core.step(st, ext, alive=alive, reconfig_on=use_mask, freeze_geom=frz)
                    wake_rates.append(torch.ones((), device=dev))
                else:
                    g, hard = self._surprise(he, he_old, logits_exo)
                    gate_hist.append(g)
                    w = g
                    for k in range(1, self.wake_window + 1):
                        if len(gate_hist) > k:
                            w = torch.maximum(w, gate_hist[-1 - k])
                    if t == 0:
                        w = torch.ones_like(w)
                    st = self._rev9_step(st, ext, w, alive, use_mask, frz, skip_sleep)
                    wake_rates.append((w > 0.5).float().mean().detach())
                feat = self.core.pooled_feature(st["h"], alive)
                u = self.u_proj(feat)
                gl = torch.sigmoid(self.gate(torch.cat([f_e, feat], dim=-1)))
                fused = f_e + gl * u
            if return_sequence or t == T - 1:
                outs.append(self.out(fused))
        self.last_wake = torch.stack(wake_rates).detach()
        return torch.stack(outs, dim=1) if return_sequence else outs[-1]

    # ----------------------------------------------------------------- rev9 metabolic sleep
    def _rev9_step(self, st, ext, w, alive, reconfig_on, frz, skip_sleep):
        core = self.core
        B = ext.shape[0]
        msg_sleep = torch.tanh(ext)
        if alive is not None:
            msg_sleep = msg_sleep * alive.unsqueeze(-1)
        ring_sleep = torch.cat([msg_sleep.unsqueeze(1), st["ring"][:, :-1]], dim=1)
        keys = [k for k in ("h", "uf", "us", "rawp", "ml") if k in st]
        if self.training or not skip_sleep:
            full = core.step(st, ext, alive=alive, reconfig_on=reconfig_on, freeze_geom=frz)
            w3 = w.view(B, 1, 1)
            new = {k: w3 * full[k] + (1.0 - w3) * st[k] for k in keys}
            new["ring"] = w.view(B, 1, 1, 1) * full["ring"] + (1.0 - w.view(B, 1, 1, 1)) * ring_sleep
            return new
        awake_idx = torch.nonzero(w > 0.5).squeeze(1)
        new = {k: st[k].clone() for k in keys}
        new["ring"] = ring_sleep
        if awake_idx.numel() > 0:
            sub = {k: v[awake_idx] for k, v in st.items()}
            sub_alive = alive[awake_idx] if alive is not None else None
            out = core.step(sub, ext[awake_idx], alive=sub_alive, reconfig_on=reconfig_on, freeze_geom=frz)
            for k in keys + ["ring"]:
                new[k] = new[k].index_copy(0, awake_idx, out[k])
        return new
