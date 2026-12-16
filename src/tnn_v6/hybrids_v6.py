"""
Exo-Liquid Hybrids for TNN-VI Exp 29 Showdown:
  - M6_Hybrid_TX_V_Stochastic       (~70% GRU + ~30% Stochastic TNN-V N5)
  - M7_Hybrid_TX_VI_StochasticWave  (~70% GRU + ~30% Wave TNN-VI W5)
  - M8_Hybrid_Rev9_VI_Predicated    (Lesion-invariant wake trigger + Static-shape Predicated CUDAGraph execution)

Supports 3-factor lesion toggles (mask_dead_senders, motion_after_lesion, thermal_dispersion_sigma)
and epoch-aware annealing via set_epoch(ep, total_epochs).
"""
import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn_v5.stochastic_core import StochasticMyelinCore, apply_lesion, make_alive_mask
from .isomac_baselines import make_head
from .wave_core import WaveMyelinCore


class HybridV6Model(nn.Module):
    """
    kind = "tx_v"    : exo GRU + StochasticMyelinCore (N5), always on
    kind = "tx_vi"   : exo GRU + WaveMyelinCore (W5), always on
    kind = "rev9_vi" : exo GRU + WaveMyelinCore (W5) with lesion-invariant wake trigger & static-shape predication
    """

    def __init__(
        self,
        kind: str,
        d_in: int,
        d_out: int,
        He: int,
        core_cfg: Dict,
        static_steps: int = 6,
        trig_target: float = 0.15,
        wake_window: int = 2,
        out_hidden: int = 0,
    ):
        super().__init__()
        assert kind in ("tx_v", "tx_vi", "rev9_vi")
        self.kind, self.d_in, self.d_out, self.He = kind, d_in, d_out, He
        self.static_steps = static_steps
        self.trig_target = trig_target
        self.wake_window = wake_window

        self.in_e = nn.Linear(d_in, He)
        self.gru_e = nn.GRUCell(He, He)
        self.norm_e = nn.LayerNorm(He)
        self.out = make_head(He, out_hidden, d_out)

        cfg = dict(core_cfg)
        if kind == "tx_v":
            self.core = StochasticMyelinCore(d_in, d_out, with_readout=False, **cfg)
        else:
            self.core = WaveMyelinCore(d_in, d_out, with_readout=False, **cfg)

        self.u_proj = nn.Linear(2 * self.core.dh, He)
        self.gate = nn.Linear(He + 2 * self.core.dh, 1)

        if kind == "rev9_vi":
            self.register_buffer("s_mu", torch.tensor(0.5))
            self.register_buffer("s_sd", torch.tensor(0.2))
            self.register_buffer("theta", torch.tensor(1.0))
            self.register_buffer("stat_init", torch.tensor(0.0))

        self.last_wake: Optional[torch.Tensor] = None

    def set_epoch(self, ep: int, total_epochs: int) -> None:
        self.core.set_epoch(ep, total_epochs)

    def _lesion_invariant_surprise(
        self,
        logits_exo: torch.Tensor,
        mask_e: Optional[torch.Tensor],
        alive: Optional[torch.Tensor],
    ):
        """
        Lesion-invariant wake trigger:
        Normalized predictive entropy H(p_exo)/ln(d_out) + local surviving-density deficit
        (completely removing raw ||h_t - h_{t-1}||_2 which shrank under lesion in V2).
        """
        p = F.softmax(logits_exo, dim=-1)
        ent = -(p * torch.log(p.clamp(min=1e-8))).sum(-1) / math.log(max(2, self.d_out))
        if mask_e is not None and alive is not None:
            exo_def = 1.0 - mask_e.mean(dim=-1)
            tnn_def = 1.0 - alive.mean(dim=-1)
            def_sig = 0.5 * (exo_def + tnn_def)
        elif mask_e is not None:
            def_sig = 1.0 - mask_e.mean(dim=-1)
        else:
            def_sig = torch.zeros_like(ent)

        s_raw = (ent + 1.5 * def_sig).detach()
        if self.training:
            with torch.no_grad():
                bm = s_raw.mean()
                bs = s_raw.std(unbiased=False).clamp(min=1e-3)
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

    def _predicated_rev9_step(
        self,
        st: Dict[str, torch.Tensor],
        ext: torch.Tensor,
        w: torch.Tensor,
        alive: Optional[torch.Tensor],
        reconfig_on: bool,
        frz: bool,
        t_step: int,
        lesion_step: int,
        thermal_dispersion_sigma: float,
    ) -> Dict[str, torch.Tensor]:
        """Static-shape predicated execution (zero torch.nonzero, CUDAGraph bit-exact)."""
        B = ext.shape[0]
        msg_sleep = torch.tanh(ext)
        if alive is not None:
            msg_sleep = msg_sleep * alive.unsqueeze(-1)
        ring_sleep = torch.cat([msg_sleep.unsqueeze(1), st["ring"][:, :-1]], dim=1)

        full = self.core.step(
            st,
            ext,
            alive=alive,
            reconfig_on=reconfig_on,
            freeze_geom=frz,
            t_step=t_step,
            lesion_step=lesion_step,
            thermal_dispersion_sigma=thermal_dispersion_sigma,
        )
        w3 = w.view(B, 1, 1)
        w4 = w.view(B, 1, 1, 1)
        keys = [k for k in ("h", "uf", "us", "rawp", "ml") if k in st and k in full]
        new = {k: w3 * full[k] + (1.0 - w3) * st[k] for k in keys}
        new["ring"] = w4 * full["ring"] + (1.0 - w4) * ring_sleep
        return new

    def forward(
        self,
        x: torch.Tensor,
        return_sequence: bool = False,
        lesion_frac: float = 0.0,
        lesion_step: int = 4,
        lesion_seed: int = 999,
        reconfig_on: bool = True,
        mask_dead_senders: Optional[bool] = None,
        motion_after_lesion: Optional[bool] = None,
        thermal_dispersion_sigma: float = 0.0,
        **_,
    ) -> torch.Tensor:
        is_seq = x.dim() == 3
        B = x.shape[0]
        dev, dt = x.device, x.dtype
        T = x.shape[1] if is_seq else self.static_steps

        he = torch.zeros(B, self.He, device=dev, dtype=dt)
        mask_e = alive = None
        st = self.core.init_state(B)
        gate_hist = []
        wake_rates = []
        outs = []

        static_e = None if is_seq else F.silu(self.in_e(x))
        e_all = F.silu(self.in_e(x)) if is_seq else None
        ext_all = self.core.encode(x)

        use_mask = reconfig_on if mask_dead_senders is None else mask_dead_senders
        use_motion = reconfig_on if motion_after_lesion is None else motion_after_lesion

        for t in range(T):
            if lesion_frac > 0.0 and mask_e is None and t >= lesion_step:
                mask_e = make_alive_mask(B, self.He, lesion_frac, lesion_seed, dev, dt)
                he = he * mask_e
                alive = make_alive_mask(B, self.core.N, lesion_frac, lesion_seed + 2, dev, dt)
                st = apply_lesion(st, alive)

            e_in = e_all[:, t] if is_seq else static_e * (1.0 if t == 0 else 0.6)
            he = self.gru_e(e_in, he)
            if mask_e is not None:
                he = he * mask_e
            f_e = self.norm_e(he)
            logits_exo = self.out(f_e)

            ext = ext_all[:, t] if is_seq else ext_all * (1.0 if t == 0 else 0.6)
            if alive is not None:
                ext = ext * alive.unsqueeze(-1)
            frz = alive is not None and not use_motion

            if self.kind in ("tx_v", "tx_vi"):
                st = self.core.step(
                    st,
                    ext,
                    alive=alive,
                    reconfig_on=use_mask,
                    freeze_geom=frz,
                    t_step=t,
                    lesion_step=lesion_step,
                    thermal_dispersion_sigma=thermal_dispersion_sigma,
                )
                wake_rates.append(torch.ones((), device=dev))
            else:
                g, _ = self._lesion_invariant_surprise(logits_exo, mask_e, alive)
                gate_hist.append(g)
                w = g
                for k in range(1, self.wake_window + 1):
                    if len(gate_hist) > k:
                        w = torch.maximum(w, gate_hist[-1 - k])
                if t == 0:
                    w = torch.ones_like(w)
                st = self._predicated_rev9_step(
                    st, ext, w, alive, use_mask, frz, t, lesion_step, thermal_dispersion_sigma
                )
                wake_rates.append((w > 0.5).float().mean().detach())

            feat = self.core.pooled_feature(st["h"], alive)
            u = self.u_proj(feat)
            gl = torch.sigmoid(self.gate(torch.cat([f_e, feat], dim=-1)))
            fused = f_e + gl * u
            if return_sequence or t == T - 1:
                outs.append(self.out(fused))

        self.last_wake = torch.stack(wake_rates).detach()
        return torch.stack(outs, dim=1) if return_sequence else outs[-1]


class M6_Hybrid_TX_V_Stochastic(HybridV6Model):
    def __init__(self, d_in: int, d_out: int, He: int, core_cfg: Dict, static_steps: int = 6, out_hidden: int = 0):
        super().__init__("tx_v", d_in, d_out, He, core_cfg, static_steps=static_steps, out_hidden=out_hidden)


class M7_Hybrid_TX_VI_StochasticWave(HybridV6Model):
    def __init__(self, d_in: int, d_out: int, He: int, core_cfg: Dict, static_steps: int = 6, out_hidden: int = 0):
        super().__init__("tx_vi", d_in, d_out, He, core_cfg, static_steps=static_steps, out_hidden=out_hidden)


class M8_Hybrid_Rev9_VI_Predicated(HybridV6Model):
    def __init__(
        self,
        d_in: int,
        d_out: int,
        He: int,
        core_cfg: Dict,
        static_steps: int = 6,
        trig_target: float = 0.15,
        wake_window: int = 2,
        out_hidden: int = 0,
    ):
        super().__init__(
            "rev9_vi",
            d_in,
            d_out,
            He,
            core_cfg,
            static_steps=static_steps,
            trig_target=trig_target,
            wake_window=wake_window,
            out_hidden=out_hidden,
        )
