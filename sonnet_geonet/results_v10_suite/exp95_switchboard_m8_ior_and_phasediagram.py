"""
Experiment 95 (Critique 3 + Extra Proposal D):
Hard Port-Budget Dynamic Switchboard M=8, N=8 --
Non-Oracle Spatial Inhibition-of-Return (IOR), Spherical Tangent Velocity, and
Space-Time Horizon Phase Diagram (V_MAX x T, n = 10 main seeds).

Strict Fairness Guarantees (Zero Cheating):
  1. Hard 1-Port-Per-Element Budget: At every step t, every element plugs into AT MOST ONE port
     strictly by nearest-port Euclidean distance `lg = -||p_i - q_p||^2 / tau` (deterministic hard
     argmax at evaluation -- NO IOR bias in port plugging logits, NO port teleportation!).
  2. Strict Speed Limit & Unit-Ball Confinement: ||p_{t+1} - p_t||_2 <= V_MAX AND ||p_t||_2 <= 1.0
     verified explicitly by assertion at evaluation.
  3. Zero Oracle Context-Port Info: Context `c` is broadcast identically via `ctx[c]`; static
     oracle ceiling for N = M remains strictly 0.600.

Optimizations (Mathematically Exact, Zero Approximation):
  - On-device batch generation (eliminates CPU->GPU copy overhead every step).
  - Vectorized self-history spatial IOR computation (zero inner Python loop over t).
  - Read-Only reuse & deterministic re-evaluation of identical V9 10,000-step `SwitchConfined`
    checkpoints from `sonnet_geonet/results_v9_final_gate/ckpts_stageA/`.
  - Optional multi-worker execution (`--workers`) keeping peak VRAM <= 1.0 GB << 8.0 GB.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import json
import math
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SUITE_DIR = Path(__file__).resolve().parent
SONNET_DIR = SUITE_DIR.parent
V9_DIR = SONNET_DIR / "results_v9_final_gate"
V9_CKPT_DIR = V9_DIR / "ckpts_stageA"
for p in (str(SONNET_DIR), str(V9_DIR), str(SUITE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import switch_budget as sb
from v10_common import (
    fsync_write_json,
    fsync_save_state,
    mean_sd,
    paired_wilcoxon,
    check_vram_under_limit,
    cleanup_cuda,
    assert_no_nonfinite,
)

CKPT_DIR = SUITE_DIR / "ckpts_exp95"
RUN_CACHE_DIR = SUITE_DIR / "runs_exp95"
P_MOD, D_DIM, SIGMA = sb.P, sb.D, sb.SIGMA


class SwitchBoardV10(nn.Module):
    """
    Unified hard 1-port-per-element switchboard supporting:
      - static_norm     : Oracle fixed wiring (i -> i mod 2M) + degree-normalized messaging
      - dynamic_noIOR   : Unit-ball confined SwitchConfined (V9 A2 exact compatible state_dict!)
      - dynamic_IOR     : Unit-ball confined + non-oracle self-history Spatial IOR + tangent velocity
    """
    def __init__(self, M: int, N: int, mode: str, seed: int, T: int = 8, v_max: float = 0.45):
        super().__init__()
        assert mode in ("static_norm", "dynamic_noIOR", "dynamic_IOR")
        self.M = int(M)
        self.N = int(N)
        self.mode = mode
        self.dynamic = mode in ("dynamic_noIOR", "dynamic_IOR")
        self.use_ior = (mode == "dynamic_IOR")
        self.T = int(T)
        self.v_max = float(v_max)

        g = torch.Generator().manual_seed(1234 + seed)
        self.register_buffer("ports", sb.sphere(2 * self.M)[torch.randperm(2 * self.M, generator=g)])
        self.pos0 = nn.Parameter(torch.randn(self.N, 3) * 0.3)
        self.plug = nn.Parameter(torch.randn(self.N, 2 * self.M) * 0.1)  # kept for state_dict compatibility with V9 SwitchConfined
        self.val = nn.Parameter(torch.randn(P_MOD, D_DIM) * 0.5)
        self.pid = nn.Parameter(torch.randn(2 * self.M, D_DIM) * 0.5)
        self.ctx = nn.Parameter(torch.randn(self.M, D_DIM) * 0.5)
        self.msg = nn.Linear(D_DIM, D_DIM, bias=False)
        self.cell = nn.GRUCell(4 * D_DIM, D_DIM)
        v_in_dim = (2 * D_DIM + 8) if self.use_ior else (2 * D_DIM + 4)
        self.vel = nn.Sequential(
            nn.Linear(v_in_dim, 96), nn.SiLU(),
            nn.Linear(96, 96), nn.SiLU(),
            nn.Linear(96, 3),
        )
        if self.use_ior:
            self.alpha_ior = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))
        self.head = nn.Sequential(nn.Linear(D_DIM, 96), nn.SiLU(), nn.Linear(96, P_MOD))
        self.register_buffer("_eye", torch.eye(self.N), persistent=False)
        self.register_buffer(
            "_oracle_lg",
            1e4 * F.one_hot(torch.arange(self.N) % (2 * self.M), 2 * self.M).float(),
            persistent=False,
        )
        # Precomputed geometric decay weights for vectorized spatial IOR (max T=16)
        self.register_buffer("_ior_decays", torch.tensor([0.85 ** k for k in range(16)], dtype=torch.float32), persistent=False)

    def _confine_ball(self, p: torch.Tensor) -> torch.Tensor:
        return p / p.norm(dim=-1, keepdim=True).clamp_min(1.0)

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        tau: float = 0.05,
        noise: bool = False,
        return_aux: bool = False,
    ):
        B, N = x.shape[0], self.N
        dev = x.device
        ex = self.val[x] + self.pid[None]
        cx = self.ctx[c][:, None].expand(B, N, D_DIM)
        h = ex.new_zeros(B, N, D_DIM)

        if self.dynamic:
            p = self._confine_ball(self.pos0).expand(B, N, 3).clone()
        else:
            p = (self.pos0 * 0.0).expand(B, N, 3)

        plugs = []
        soft_accum = torch.zeros(B, N, 2 * self.M, device=dev) if (noise and self.use_ior) else None
        ior_port = torch.zeros(B, N, 2 * self.M, device=dev)
        p_hist = torch.empty(B, self.T, N, 3, device=dev) if self.use_ior else None
        max_step_disp = 0.0
        inv_2s2 = 1.0 / (2.0 * SIGMA ** 2)

        for t in range(self.T):
            # STRICT NEAREST-PORT PLUGGING (ZERO IOR BIAS IN LOGITS!)
            if self.dynamic:
                lg = -((p[:, :, None] - self.ports[None, None]) ** 2).sum(-1) / tau
            else:
                lg = self._oracle_lg.expand(B, N, -1)

            if noise:
                lg_noisy = lg - torch.log(-torch.log(torch.rand_like(lg).clamp(1e-9, 1.0 - 1e-9)))
                hard = F.one_hot(lg_noisy.argmax(-1), 2 * self.M).float()
                soft = lg_noisy.softmax(-1)
                pi = hard - soft.detach() + soft
                if soft_accum is not None:
                    soft_accum = soft_accum + lg.softmax(-1)
            else:
                hard = F.one_hot(lg.argmax(-1), 2 * self.M).float()
                pi = hard
            plugs.append(hard)
            u = pi @ ex

            K = torch.exp(-((p[:, :, None] - p[:, None]) ** 2).sum(-1) * inv_2s2) * (1.0 - self._eye)
            K_norm = K / (K.sum(-1, keepdim=True) + 1.0)
            m = K_norm @ self.msg(h)

            h = self.cell(
                torch.cat([m, u, cx, u * cx], -1).reshape(B * N, 4 * D_DIM),
                h.reshape(B * N, D_DIM),
            ).reshape(B, N, D_DIM)

            if self.dynamic:
                tt = torch.full((B, N, 1), t / float(self.T), device=dev, dtype=ex.dtype)
                if self.use_ior:
                    revisit_flag = (ior_port * hard).sum(-1, keepdim=True).clamp(0.0, 1.0)
                    if t > 0 and p_hist is not None:
                        # Vectorized non-oracle self-history spatial IOR over all s in 0..t-1 at once!
                        prev_slice = p_hist[:, :t]  # (B, t, N, 3)
                        dp_h = p.detach()[:, None, :, :] - prev_slice  # (B, t, N, 3)
                        d2_h = (dp_h * dp_h).sum(-1, keepdim=True) + 0.15  # (B, t, N, 1)
                        # Decay weight 0.85^(t-1-s)
                        w_dec = self._ior_decays[:t].flip(0).view(1, t, 1, 1)
                        f_ior = (w_dec * (dp_h / d2_h)).sum(dim=1)  # (B, N, 3)
                        p_hat = p.detach() / p.detach().norm(dim=-1, keepdim=True).clamp_min(1e-4)
                        f_ior = f_ior - (f_ior * p_hat).sum(-1, keepdim=True) * p_hat
                        f_ior = f_ior / f_ior.norm(dim=-1, keepdim=True).clamp_min(1.0)
                    else:
                        f_ior = torch.zeros_like(p)

                    v_raw = self.vel(torch.cat([h, cx, p, tt, f_ior, revisit_flag], -1))
                    v_raw = v_raw + F.softplus(self.alpha_ior) * 0.25 * f_ior

                    # Spherical tangent-plane projection when near shell ||p|| >= 0.92 and moving outward
                    p_norm = p.norm(dim=-1, keepdim=True)
                    p_hat = p / p_norm.clamp_min(1e-5)
                    rad = (v_raw * p_hat).sum(-1, keepdim=True)
                    near_shell = (p_norm >= 0.92).float()
                    v = v_raw - near_shell * F.relu(rad) * p_hat
                    v = v * (self.v_max / v.norm(dim=-1, keepdim=True).clamp_min(self.v_max))
                    p_next = self._confine_ball(p + v)
                    if p_hist is not None:
                        p_hist[:, t] = p.detach()
                    ior_port = 0.85 * ior_port + hard.detach()
                else:
                    v = self.vel(torch.cat([h, cx, p, tt], -1))
                    v = v * (self.v_max / v.norm(dim=-1, keepdim=True).clamp_min(self.v_max))
                    p_next = self._confine_ball(p + v)

                if not noise and return_aux:
                    disp = float((p_next - p).norm(dim=-1).max().item())
                    if disp > max_step_disp:
                        max_step_disp = disp
                p = p_next

        w = torch.softmax(-(p ** 2).sum(-1) * inv_2s2, 1)
        out = self.head((w[..., None] * h).sum(1))

        if return_aux:
            div_bonus = None
            if soft_accum is not None:
                distinct_soft = soft_accum.clamp(max=1.0).sum(-1) / float(self.T)
                div_bonus = distinct_soft.mean()
            return out, torch.stack(plugs, 1), div_bonus, max_step_disp, float(p.norm(dim=-1).max().item())
        return out


def _batch_on_device(M: int, n: int, g: torch.Generator, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.randint(P_MOD, (n, 2 * M), generator=g, device=dev)
    c = torch.randint(M, (n,), generator=g, device=dev)
    ar = torch.arange(n, device=dev)
    y = (x[ar, 2 * c] + x[ar, 2 * c + 1]) % P_MOD
    return x, c, y


def _map_readonly_v9_ckpt(cond_key: str, seed: int, steps: int) -> Optional[Path]:
    """Maps identical 10,000-step V9 Stage-A2 checkpoints for Read-Only reuse (zero retraining!)."""
    if steps != 10000:
        return None
    mapping = {
        "M8_N16_static_norm_T8": "A2_M8_N16_static_norm_T8",
        "M4_N4_static_norm_T8": "A2_M4_N4_static_norm_T8",
        "M4_N4_dynamic_noIOR_T8": "A2_M4_N4_dynamic_confined_T8",
        "M8_N8_static_norm_T8": "A2_M8_N8_static_norm_T8",
        "M8_N8_dynamic_noIOR_T8": "A2_M8_N8_dynamic_confined_T8",
        "M8_N8_dynamic_noIOR_T12": "A2_M8_N8_dynamic_confined_T12",
    }
    v9_k = mapping.get(cond_key)
    if v9_k is None:
        return None
    p = V9_CKPT_DIR / f"final_{v9_k}_s{seed}_10000.pt"
    return p if p.exists() else None


def _worker_switch(task: Tuple[str, int, int, str, int, float, int, int, str]) -> Dict[str, Any]:
    cond_key, M, N, mode, T_steps, v_max, seed, steps, dev_str = task
    if dev_str == "cpu":
        torch.set_num_threads(4)
    device = torch.device(dev_str)
    RUN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = RUN_CACHE_DIR / f"exp95_{cond_key}_s{seed}_{steps}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    net = SwitchBoardV10(M=M, N=N, mode=mode, seed=seed, T=T_steps, v_max=v_max).to(device)

    ro_v9 = _map_readonly_v9_ckpt(cond_key, seed, steps)
    reused_v9 = False
    if ro_v9 is not None:
        st = torch.load(ro_v9, map_location=device, weights_only=True)
        net.load_state_dict(st, strict=False)
        reused_v9 = True
    else:
        g = torch.Generator(device=device).manual_seed(seed)
        lr, bs = 5e-3, 256
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 10.0)
        for step in range(steps):
            tau = max(0.05, 1.0 * (0.05 / 1.0) ** (step / (0.7 * steps)))
            x_d, c_d, y_d = _batch_on_device(M, bs, g, device)
            if mode == "dynamic_IOR":
                out, _, div_bonus, _, _ = net(x_d, c_d, tau=tau, noise=True, return_aux=True)
                ce = F.cross_entropy(out, y_d)
                div_anneal = max(0.0, 1.0 - step / (0.35 * steps))
                loss = ce - 0.06 * div_anneal * div_bonus
            else:
                out = net(x_d, c_d, tau=tau, noise=True, return_aux=False)
                loss = F.cross_entropy(out, y_d)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sch.step()
        if steps == 10000:
            CKPT_DIR.mkdir(parents=True, exist_ok=True)
            fsync_save_state(CKPT_DIR / f"final_{cond_key}_s{seed}_{steps}.pt", {k: v.cpu() for k, v in net.state_dict().items()})

    net.eval()
    with torch.no_grad():
        # Exact same 20,000-sample CPU generator as switch_budget.py for 100% comparability!
        x_ev, c_ev, y_ev = sb.batch(M, 20000, torch.Generator().manual_seed(999 + seed))
        out_ev, plugs_ev, _, max_disp, max_rad = net(x_ev.to(device), c_ev.to(device), tau=0.05, noise=False, return_aux=True)
        assert max_disp <= v_max + 1e-4, f"Speed limit violated: {max_disp} > {v_max}"
        assert max_rad <= 1.0 + 1e-4, f"Unit ball violated: {max_rad}"
        assert torch.allclose(plugs_ev.sum(-1), torch.ones_like(plugs_ev.sum(-1))), "Hard 1-port budget violated!"

        pred_ev = out_ev.argmax(-1).cpu()
        acc = float((pred_ev == y_ev).float().mean().item())
        plugs_cpu = plugs_ev.cpu()
        seen = plugs_cpu.sum((1, 2)) > 0
        ar = torch.arange(len(c_ev))
        covered = float((seen[ar, 2 * c_ev] & seen[ar, 2 * c_ev + 1]).float().mean().item())
        elem_distinct = float((plugs_cpu.sum(1) > 0).float().sum(-1).mean().item())
        cum_a = torch.zeros(len(c_ev), dtype=torch.bool)
        cum_b = torch.zeros(len(c_ev), dtype=torch.bool)
        step_cov = []
        for t_i in range(T_steps):
            vis_t = plugs_cpu[:, t_i].sum(1) > 0
            cum_a = cum_a | vis_t[ar, 2 * c_ev]
            cum_b = cum_b | vis_t[ar, 2 * c_ev + 1]
            step_cov.append(round(float((cum_a & cum_b).float().mean().item()), 4))

    half = min(N // 2, M)
    ceil = (half + 0.2 * (M - half)) / M
    rec = {
        "cond_key": cond_key,
        "M": M,
        "N": N,
        "mode": mode,
        "T": T_steps,
        "v_max": v_max,
        "horizon_VT": round(v_max * T_steps, 3),
        "seed": seed,
        "steps": steps,
        "reused_readonly_v9_ckpt": reused_v9,
        "static_ceiling": round(ceil, 4),
        "acc": round(acc, 5),
        "covered": round(covered, 5),
        "elem_distinct_ports": round(elem_distinct, 4),
        "step_cum_cov": step_cov,
        "max_step_disp": round(max_disp, 5),
        "max_radius": round(max_rad, 5),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    del net
    if device.type == "cuda":
        torch.cuda.empty_cache()
    fsync_write_json(cache, rec)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast 2-seed smoke verification")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    t_all = time.perf_counter()
    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    RUN_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    steps = 1500 if args.smoke else 10000
    seeds10 = [0, 1] if args.smoke else list(range(10))
    seeds5 = [0, 1] if args.smoke else list(range(5))

    print(f"=== Exp 95 Switchboard M=8 IOR & Phase Diagram (smoke={args.smoke}, steps={steps}, device={dev_str}, workers={args.workers}) ===", flush=True)

    schedule = [
        ("M8_N16_static_norm_T8", 8, 16, "static_norm", 8, 0.45, seeds5),
        ("M4_N4_static_norm_T8", 4, 4, "static_norm", 8, 0.45, seeds10),
        ("M4_N4_dynamic_noIOR_T8", 4, 4, "dynamic_noIOR", 8, 0.45, seeds10),
        ("M4_N4_dynamic_IOR_T8", 4, 4, "dynamic_IOR", 8, 0.45, seeds10),
        ("M8_N8_static_norm_T8", 8, 8, "static_norm", 8, 0.45, seeds10),
        ("M8_N8_dynamic_noIOR_T8", 8, 8, "dynamic_noIOR", 8, 0.45, seeds10),
        ("M8_N8_dynamic_noIOR_T12", 8, 8, "dynamic_noIOR", 12, 0.45, seeds10),
        ("M8_N8_dynamic_IOR_V045_T8", 8, 8, "dynamic_IOR", 8, 0.45, seeds10),
        ("M8_N8_dynamic_IOR_V045_T12", 8, 8, "dynamic_IOR", 12, 0.45, seeds10),
        ("M8_N8_dynamic_IOR_V025_T6", 8, 8, "dynamic_IOR", 6, 0.25, seeds5),
        ("M8_N8_dynamic_IOR_V025_T8", 8, 8, "dynamic_IOR", 8, 0.25, seeds5),
        ("M8_N8_dynamic_IOR_V025_T12", 8, 8, "dynamic_IOR", 12, 0.25, seeds5),
        ("M8_N8_dynamic_IOR_V045_T6", 8, 8, "dynamic_IOR", 6, 0.45, seeds5),
        ("M8_N8_dynamic_IOR_V075_T6", 8, 8, "dynamic_IOR", 6, 0.75, seeds5),
        ("M8_N8_dynamic_IOR_V075_T8", 8, 8, "dynamic_IOR", 8, 0.75, seeds5),
        ("M8_N8_dynamic_IOR_V075_T12", 8, 8, "dynamic_IOR", 12, 0.75, seeds5),
        ("M8_N8_dynamic_noIOR_V075_T12", 8, 8, "dynamic_noIOR", 12, 0.75, seeds5),
    ]

    if args.smoke:
        # In smoke mode test ONLY 4 representative conditions (including IOR & high-horizon)
        schedule = [
            ("M4_N4_dynamic_IOR_T8", 4, 4, "dynamic_IOR", 8, 0.45, [0, 1]),
            ("M8_N8_dynamic_IOR_V045_T8", 8, 8, "dynamic_IOR", 8, 0.45, [0, 1]),
            ("M8_N8_dynamic_IOR_V075_T12", 8, 8, "dynamic_IOR", 12, 0.75, [0, 1]),
        ]

    all_tasks = []
    for cond_key, M, N, mode, T_s, vm, s_list in schedule:
        for s in s_list:
            all_tasks.append((cond_key, M, N, mode, T_s, vm, s, steps, dev_str))

    records_by_cond: Dict[str, List[Dict[str, Any]]] = {ck: [] for ck, *_ in schedule}
    if args.workers <= 1:
        for tk in all_tasks:
            r = _worker_switch(tk)
            records_by_cond[r["cond_key"]].append(r)
            if len(records_by_cond[r["cond_key"]]) == len([x for x in all_tasks if x[0] == r["cond_key"]]):
                recs = sorted(records_by_cond[r["cond_key"]], key=lambda z: z["seed"])
                records_by_cond[r["cond_key"]] = recs
                accs = [z["acc"] for z in recs]
                covs = [z["covered"] for z in recs]
                n_ab = sum(1 for z in recs if z["acc"] > z["static_ceiling"] + 0.01)
                print(
                    f"  [{r['cond_key']:30s}] H={r['horizon_VT']:4.2f} | acc={np.mean(accs):.3f}+/-{(np.std(accs, ddof=1) if len(accs)>1 else 0.0):.3f} "
                    f"| cov={np.mean(covs):.3f} | >ceil={n_ab}/{len(recs)} | dist_ports={np.mean([z['elem_distinct_ports'] for z in recs]):.2f}",
                    flush=True,
                )
    else:
        n_done = 0
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(_worker_switch, all_tasks):
                n_done += 1
                records_by_cond[r["cond_key"]].append(r)
                exp_len = len([x for x in all_tasks if x[0] == r["cond_key"]])
                if len(records_by_cond[r["cond_key"]]) == exp_len:
                    recs = sorted(records_by_cond[r["cond_key"]], key=lambda z: z["seed"])
                    records_by_cond[r["cond_key"]] = recs
                    accs = [z["acc"] for z in recs]
                    covs = [z["covered"] for z in recs]
                    n_ab = sum(1 for z in recs if z["acc"] > z["static_ceiling"] + 0.01)
                    print(
                        f"  [{r['cond_key']:30s}] ({n_done}/{len(all_tasks)}) H={r['horizon_VT']:4.2f} | "
                        f"acc={np.mean(accs):.3f}+/-{(np.std(accs, ddof=1) if len(accs)>1 else 0.0):.3f} "
                        f"| cov={np.mean(covs):.3f} | >ceil={n_ab}/{len(recs)} | dist_ports={np.mean([z['elem_distinct_ports'] for z in recs]):.2f}",
                        flush=True,
                    )

    for ck in records_by_cond:
        records_by_cond[ck] = sorted(records_by_cond[ck], key=lambda z: z["seed"])

    cleanup_cuda()
    gc.collect()

    cond_summary: Dict[str, Any] = {}
    for ck, recs in records_by_cond.items():
        ceil = recs[0]["static_ceiling"]
        cond_summary[ck] = {
            "M": recs[0]["M"],
            "N": recs[0]["N"],
            "mode": recs[0]["mode"],
            "T": recs[0]["T"],
            "v_max": recs[0]["v_max"],
            "horizon_VT": recs[0]["horizon_VT"],
            "static_ceiling": ceil,
            "n": len(recs),
            "acc": mean_sd([r["acc"] for r in recs]),
            "covered": mean_sd([r["covered"] for r in recs]),
            "elem_distinct_ports": mean_sd([r["elem_distinct_ports"] for r in recs]),
            "n_above_ceiling": int(sum(1 for r in recs if r["acc"] > ceil + 0.01)),
            "n_ge_95": int(sum(1 for r in recs if r["acc"] >= 0.95)),
            "mean_step_cum_cov": [round(float(np.mean([r["step_cum_cov"][t] for r in recs])), 4) for t in range(recs[0]["T"])],
        }

    tests: Dict[str, Any] = {}
    phase_grid: List[List[Dict[str, Any]]] = []
    if not args.smoke:
        tests = {
            "M4N4_IOR_vs_static": paired_wilcoxon(
                [r["acc"] for r in records_by_cond["M4_N4_dynamic_IOR_T8"]],
                [r["acc"] for r in records_by_cond["M4_N4_static_norm_T8"]],
            ),
            "M4N4_IOR_vs_noIOR": paired_wilcoxon(
                [r["acc"] for r in records_by_cond["M4_N4_dynamic_IOR_T8"]],
                [r["acc"] for r in records_by_cond["M4_N4_dynamic_noIOR_T8"]],
            ),
            "M8N8_IOR_V045_T8_vs_static": paired_wilcoxon(
                [r["acc"] for r in records_by_cond["M8_N8_dynamic_IOR_V045_T8"]],
                [r["acc"] for r in records_by_cond["M8_N8_static_norm_T8"]],
            ),
            "M8N8_IOR_V045_T8_vs_noIOR_T8": paired_wilcoxon(
                [r["acc"] for r in records_by_cond["M8_N8_dynamic_IOR_V045_T8"]],
                [r["acc"] for r in records_by_cond["M8_N8_dynamic_noIOR_T8"]],
            ),
            "M8N8_IOR_V045_T12_vs_static": paired_wilcoxon(
                [r["acc"] for r in records_by_cond["M8_N8_dynamic_IOR_V045_T12"]],
                [r["acc"] for r in records_by_cond["M8_N8_static_norm_T8"]],
            ),
            "M8N8_IOR_V045_T12_vs_noIOR_T12": paired_wilcoxon(
                [r["acc"] for r in records_by_cond["M8_N8_dynamic_IOR_V045_T12"]],
                [r["acc"] for r in records_by_cond["M8_N8_dynamic_noIOR_T12"]],
            ),
            "M8N8_IOR_V075_T8_vs_static5": paired_wilcoxon(
                [r["acc"] for r in records_by_cond["M8_N8_dynamic_IOR_V075_T8"]],
                [r["acc"] for r in records_by_cond["M8_N8_static_norm_T8"][:5]],
            ),
            "M8N8_IOR_V075_T12_vs_static5": paired_wilcoxon(
                [r["acc"] for r in records_by_cond["M8_N8_dynamic_IOR_V075_T12"]],
                [r["acc"] for r in records_by_cond["M8_N8_static_norm_T8"][:5]],
            ),
            "M8N8_IOR_V075_T12_vs_noIOR_V075_T12": paired_wilcoxon(
                [r["acc"] for r in records_by_cond["M8_N8_dynamic_IOR_V075_T12"]],
                [r["acc"] for r in records_by_cond["M8_N8_dynamic_noIOR_V075_T12"]],
            ),
        }
        vm_keys = [(0.25, "V025"), (0.45, "V045"), (0.75, "V075")]
        t_vals = [6, 8, 12]
        for vm, vtag in vm_keys:
            row = []
            for tv in t_vals:
                ck = f"M8_N8_dynamic_IOR_{vtag}_T{tv}"
                cs = cond_summary[ck]
                row.append({
                    "cond_key": ck,
                    "v_max": vm,
                    "T": tv,
                    "horizon_VT": round(vm * tv, 3),
                    "acc_mean": cs["acc"]["mean"],
                    "acc_sd": cs["acc"]["sd"],
                    "cov_mean": cs["covered"]["mean"],
                    "n_above_ceiling": cs["n_above_ceiling"],
                    "n": cs["n"],
                })
            phase_grid.append(row)

    payload = {
        "metadata": {
            "experiment": "Exp 95: Switchboard M=8 IOR & Space-Time Horizon Phase Diagram",
            "smoke": bool(args.smoke),
            "steps": steps,
            "device": dev_str,
            "workers": int(args.workers),
            "elapsed_sec": round(time.perf_counter() - t_all, 2),
        },
        "condition_summary": cond_summary,
        "wilcoxon_tests": tests,
        "phase_diagram_3x3": phase_grid,
        "per_condition_records": records_by_cond,
    }
    assert_no_nonfinite(payload)
    out_path = SUITE_DIR / ("exp95_smoke.json" if args.smoke else "exp95_switchboard_m8_ior_and_phasediagram.json")
    fsync_write_json(out_path, payload)
    print(f"Saved: {out_path} ({payload['metadata']['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
