"""
Stage A2 Models: Unit-Ball Confined & Degree-Normalized Switchboard (`SwitchConfined`).

Preserves ALL hard port-budget rules of `sonnet_geonet/switch_budget.py` verbatim:
  - Strictly ONE port plugged per element per step (straight-through Gumbel during training,
    deterministic hard argmax ONLY at evaluation).
  - Hard velocity norm limit `V_MAX = 0.45`, hidden dim `D = 32`, `P = 5`, `SIGMA = 0.8`.
  - Context `c` broadcast identically to every element at every step.

Adds ONLY two targeted physical fixes diagnosed in Stage 1 trajectory analysis:
  1. Unit-Ball Confinement (`||p||_2 <= 1.0`): prevents unbounded Gumbel temperature drift
     (`||p|| -> 3.64`) that froze late-step angular motion and inter-element communication.
  2. Degree-Normalized Message Passing (`K / (K.sum(-1, keepdim=True) + 1.0)`): prevents
     GRU input variance explosion when `N` scales up (e.g., `M=8, N=16 static`).
"""
import math
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

OUT_DIR = Path(__file__).resolve().parent
SONNET_DIR = OUT_DIR.parent
if str(SONNET_DIR) not in sys.path:
    sys.path.insert(0, str(SONNET_DIR))

import switch_budget as sb

P, D, V_MAX, SIGMA = sb.P, sb.D, sb.V_MAX, sb.SIGMA


class SwitchConfined(nn.Module):
    def __init__(self, M: int, N: int, mode: str, seed: int, T: int = 8):
        super().__init__()
        assert mode in ("dynamic_confined", "static_norm"), f"Invalid mode: {mode}"
        self.M = int(M)
        self.N = int(N)
        self.mode = mode
        self.dynamic = (mode == "dynamic_confined")
        self.T = int(T)

        g = torch.Generator().manual_seed(1234 + seed)
        self.register_buffer("ports", sb.sphere(2 * self.M)[torch.randperm(2 * self.M, generator=g)])
        self.pos0 = nn.Parameter(torch.randn(self.N, 3) * 0.3)
        self.plug = nn.Parameter(torch.randn(self.N, 2 * self.M) * 0.1)
        self.val = nn.Parameter(torch.randn(P, D) * 0.5)
        self.pid = nn.Parameter(torch.randn(2 * self.M, D) * 0.5)
        self.ctx = nn.Parameter(torch.randn(self.M, D) * 0.5)
        self.msg = nn.Linear(D, D, bias=False)
        self.cell = nn.GRUCell(4 * D, D)
        self.vel = nn.Sequential(
            nn.Linear(2 * D + 4, 96), nn.SiLU(),
            nn.Linear(96, 96), nn.SiLU(),
            nn.Linear(96, 3),
        )
        self.head = nn.Sequential(nn.Linear(D, 96), nn.SiLU(), nn.Linear(96, P))

    def _confine_ball(self, p: torch.Tensor) -> torch.Tensor:
        return p / p.norm(dim=-1, keepdim=True).clamp_min(1.0)

    def forward(self, x: torch.Tensor, c: torch.Tensor, tau: float = 0.05, noise: bool = False, trace: bool = False):
        B, N = x.shape[0], self.N
        ex = self.val[x] + self.pid[None]
        cx = self.ctx[c][:, None].expand(B, N, D)
        h = ex.new_zeros(B, N, D)

        if self.dynamic:
            p0 = self._confine_ball(self.pos0)
            p = p0.expand(B, N, 3)
        else:
            p = (self.pos0 * 0.0).expand(B, N, 3)

        plugs = []
        eye = torch.eye(N, device=x.device, dtype=ex.dtype)
        oracle_lg = None
        if not self.dynamic:
            oracle_lg = 1e4 * F.one_hot(torch.arange(N, device=x.device) % (2 * self.M), 2 * self.M).float().expand(B, N, -1)

        for t in range(self.T):
            if self.dynamic:
                lg = -((p[:, :, None] - self.ports[None, None]) ** 2).sum(-1) / tau
            else:
                lg = oracle_lg

            if noise:
                lg = lg + -torch.log(-torch.log(torch.rand_like(lg).clamp(1e-9, 1.0 - 1e-9)))
            hard = F.one_hot(lg.argmax(-1), 2 * self.M).float()
            if noise:
                soft = lg.softmax(-1)
                pi = hard - soft.detach() + soft
            else:
                pi = hard
            plugs.append(hard)
            u = pi @ ex

            K = torch.exp(-((p[:, :, None] - p[:, None]) ** 2).sum(-1) / (2.0 * SIGMA ** 2)) * (1.0 - eye)
            K_norm = K / (K.sum(-1, keepdim=True) + 1.0)
            m = K_norm @ self.msg(h)

            h = self.cell(
                torch.cat([m, u, cx, u * cx], -1).reshape(B * N, 4 * D),
                h.reshape(B * N, D),
            ).reshape(B, N, D)

            if self.dynamic:
                tt = torch.full((B, N, 1), t / float(self.T), device=x.device, dtype=ex.dtype)
                v = self.vel(torch.cat([h, cx, p, tt], -1))
                v = v * (V_MAX / v.norm(dim=-1, keepdim=True).clamp_min(V_MAX))
                p = self._confine_ball(p + v)

        w = torch.softmax(-(p ** 2).sum(-1) / (2.0 * SIGMA ** 2), 1)
        out = self.head((w[..., None] * h).sum(1))
        return (out, torch.stack(plugs, 1)) if trace else out


@torch.no_grad()
def analyze_switch_trajectory(net: nn.Module, M: int, seed: int, confined: bool) -> Dict[str, Any]:
    """
    Read-only trajectory diagnostics on deterministic hard-plug evaluation (20,000 samples).
    Works cleanly for both unmodified `switch_budget.Switch` (confined=False, T=8) and
    `SwitchConfined` (confined=True, T=8 or T=12).
    """
    T_steps = int(getattr(net, "T", sb.T))
    x, c, y = sb.batch(M, 20000, torch.Generator().manual_seed(999 + seed))
    B, N = x.shape[0], net.N
    ex = net.val[x] + net.pid[None]
    cx = net.ctx[c][:, None].expand(B, N, D)
    h = ex.new_zeros(B, N, D)
    p0 = net._confine_ball(net.pos0) if confined else net.pos0
    p = p0.expand(B, N, 3).clone()
    eye = torch.eye(N)

    pos_trace = [p.clone()]
    plugs = []
    for t in range(T_steps):
        lg = -((p[:, :, None] - net.ports[None, None]) ** 2).sum(-1) / 0.05
        hard = F.one_hot(lg.argmax(-1), 2 * M).float()
        plugs.append(hard)
        u = hard @ ex
        K = torch.exp(-((p[:, :, None] - p[:, None]) ** 2).sum(-1) / (2.0 * SIGMA ** 2)) * (1.0 - eye)
        if confined:
            m = (K / (K.sum(-1, keepdim=True) + 1.0)) @ net.msg(h)
        else:
            m = K @ net.msg(h)
        h = net.cell(
            torch.cat([m, u, cx, u * cx], -1).reshape(B * N, 4 * D),
            h.reshape(B * N, D),
        ).reshape(B, N, D)
        tt = torch.full((B, N, 1), t / float(T_steps))
        v = net.vel(torch.cat([h, cx, p, tt], -1))
        v = v * (V_MAX / v.norm(dim=-1, keepdim=True).clamp_min(V_MAX))
        p = net._confine_ball(p + v) if confined else (p + v)
        pos_trace.append(p.clone())

    w = torch.softmax(-(p ** 2).sum(-1) / (2.0 * SIGMA ** 2), 1)
    out = net.head((w[..., None] * h).sum(1))
    correct = (out.argmax(-1) == y).float()
    plugs_t = torch.stack(plugs, dim=1)
    seen_all = plugs_t.sum((1, 2)) > 0
    ar = torch.arange(B)
    cov_sample = (seen_all[ar, 2 * c] & seen_all[ar, 2 * c + 1]).float()

    per_ctx = []
    for ci in range(M):
        mask = (c == ci)
        d_c = float((net.ports[2 * ci] - net.ports[2 * ci + 1]).norm().item())
        per_ctx.append({
            "context": ci,
            "port_dist": round(d_c, 5),
            "acc": round(float(correct[mask].mean().item()), 5),
            "covered": round(float(cov_sample[mask].mean().item()), 5),
            "n_samples": int(mask.sum().item()),
        })

    per_step = []
    cum_a = torch.zeros(B, dtype=torch.bool)
    cum_b = torch.zeros(B, dtype=torch.bool)
    for t in range(T_steps):
        vis_t = plugs_t[:, t].sum(1) > 0
        va = vis_t[ar, 2 * c]
        vb = vis_t[ar, 2 * c + 1]
        cum_a = cum_a | va
        cum_b = cum_b | vb
        p_norm = pos_trace[t].norm(dim=-1)
        per_step.append({
            "t": t,
            "visit_2c": round(float(va.float().mean().item()), 4),
            "visit_2c1": round(float(vb.float().mean().item()), 4),
            "visit_either": round(float((va | vb).float().mean().item()), 4),
            "cum_both_covered": round(float((cum_a & cum_b).float().mean().item()), 4),
            "mean_origin_dist": round(float(p_norm.mean().item()), 4),
            "min_origin_dist": round(float(p_norm.min(dim=1).values.mean().item()), 4),
            "max_origin_dist": round(float(p_norm.max().item()), 4),
        })

    p_end_norm = pos_trace[T_steps].norm(dim=-1)
    cov_t4 = per_step[min(4, T_steps - 1)]["cum_both_covered"]
    cov_end = per_step[T_steps - 1]["cum_both_covered"]
    return {
        "seed": seed,
        "M": M,
        "N": N,
        "T": T_steps,
        "confined": confined,
        "overall_acc": round(float(correct.mean().item()), 5),
        "overall_covered": round(float(cov_sample.mean().item()), 5),
        "cum_cov_t4": cov_t4,
        "cum_cov_end": cov_end,
        "cum_cov_gain_t4_to_end": round(cov_end - cov_t4, 4),
        "final_origin_dist_mean": round(float(p_end_norm.mean().item()), 4),
        "final_origin_dist_min": round(float(p_end_norm.min(dim=1).values.mean().item()), 4),
        "final_origin_dist_max": round(float(p_end_norm.max().item()), 4),
        "per_context": per_ctx,
        "per_step": per_step,
    }
