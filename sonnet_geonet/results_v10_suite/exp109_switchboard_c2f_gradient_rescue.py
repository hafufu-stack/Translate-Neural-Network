"""
Experiment 109 (Sonnet Proposal A -- Coarse-to-Fine Sigma Annealing for Gradient-Only M=8 Switchboard Rescue,
n = 10 seeds, 100% Offline, Pre-Registered Pass Criteria):

Tests whether the task-agnostic Coarse-to-Fine (C2F) Gaussian width annealing that solved Exp 96B's
outer-ring horizon can rescue pure gradient-based Gumbel-ST training (ZERO ES!) on hard 1-port
dynamic switchboards under strict unit-ball confinement (||p_t|| <= 1.0), speed limit (V_max = 0.45),
and deterministic hard nearest-port argmax evaluation.

Pre-Registered Pass Criteria (locked before execution):
  - Criterion 1 (Ceiling Break): >= 8/10 seeds exceed ceiling by >= +0.05
      * M=8, N=8, T=8 : > 0.650 (static oracle ceiling = 0.600)
      * M=8, N=2, T=4 : > 0.650 (open-loop TDM info ceiling = 0.600)
      * M=8, N=2, T=6 : > 0.850 (open-loop TDM info ceiling = 0.800)
  - Criterion 2 (Full Solve): >= 8/10 seeds achieve deterministic hard-plug accuracy >= 0.950.

Two Sub-Experiments:
  - Exp 109A (M=8, N=8, T=8, Closed-Loop MLP SwitchBoardV10 -- Exp 95 scored 0.530 [3/10 > 0.60]):
      1. `GumbelST_FixedSigma`          : sigma_msg = sigma_read = 0.6, tau_port: 1.0 -> 0.05
      2. `GumbelST_C2F_CouplingReadout` : sigma_msg & sigma_read: 2.0 -> 0.6 (evaluated strictly at 0.6)
      3. `GumbelST_C2F_Full`            : sigma_msg & sigma_read: 2.0 -> 0.6 + wide-to-sharp port
                                          receptive field tau_port: 2.5 -> 0.05 (hard argmax at eval)
  - Exp 109B (Pigeonhole Regime M=8, N=2, T in {4, 6}, NT < 2M = 16 -- Exp 105A-2 Active-ES = 1.000
              vs Active-GumbelST = 0.297/0.314):
      1. `MLP_GumbelST_C2F_Full`        : closed-loop MLP + C2F full gradient annealing (NO ES!)
      2. `WP48p_GumbelST_FixedSigma`    : compact 48p waypoint policy + fixed sigma=0.6 (NO ES!)
      3. `WP48p_GumbelST_C2F_Full`      : compact 48p waypoint policy + C2F full gradient annealing (NO ES!)
      Compared against Read-Only Exp 105A-2 OpenLoop-Blind-ES (0.592 / 0.700) & Active-ES (1.000 / 1.000).
"""
import argparse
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
for p in (str(SONNET_DIR), str(SUITE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import switch_budget as sb
from exp95_switchboard_m8_ior_and_phasediagram import SwitchBoardV10, _batch_on_device
from exp105_switchboard_2x2_and_soup_gate3 import ContextCondWaypointNet
from v10_common import (
    fsync_write_json,
    mean_sd,
    paired_wilcoxon,
    check_vram_under_limit,
    cleanup_cuda,
    assert_no_nonfinite,
    check_gate1_chance_and_solved,
    check_gate2_zero_intervention_identity,
    check_gate3_control_solvability,
    check_gate4_info_perturbation_symmetry,
    check_gate5_storage_and_prior_symmetry,
)

RUN_CACHE_DIR = SUITE_DIR / "runs_exp109"
P_MOD, D_DIM, SIGMA_END = sb.P, sb.D, sb.SIGMA
V_MAX = 0.45

# LOCKED PRE-REGISTERED PASS CRITERIA (BEFORE EXECUTION)
PRE_REGISTERED_CRITERIA = {
    "min_seeds_required_out_of_10": 8,
    "ceiling_break_margin": 0.05,
    "full_solve_threshold": 0.95,
    "M8_N8_T8_ceiling": 0.600,
    "M8_N2_T4_openloop_ceiling": 0.600,
    "M8_N2_T6_openloop_ceiling": 0.800,
}


def _forward_switch_c2f(
    net: SwitchBoardV10,
    x: torch.Tensor,
    c: torch.Tensor,
    tau_port: float = 0.05,
    sigma_msg: float = SIGMA_END,
    sigma_read: float = SIGMA_END,
    plug_mode: str = "hard",
    return_aux: bool = False,
):
    """
    Exact SwitchBoardV10 forward with controllable coarse-to-fine sigma_msg & sigma_read.
    plug_mode:
      - 'hard'      : deterministic hard nearest-port argmax (strict evaluation mode!)
      - 'gumbel_st' : noisy Gumbel-Softmax straight-through (Exp 95 baseline)
      - 'soft'      : deterministic smooth receptive field softmax(-dist^2 / tau_port) (C2F coarse phase!)
      - 'det_st'    : deterministic Straight-Through hard-argmax without Gumbel noise (C2F fine phase!)
    """
    B, N = x.shape[0], net.N
    dev = x.device
    ex = net.val[x] + net.pid[None]
    cx = net.ctx[c][:, None].expand(B, N, D_DIM)
    h = ex.new_zeros(B, N, D_DIM)
    p = net._confine_ball(net.pos0).expand(B, N, 3).clone()

    inv_2sm = 1.0 / (2.0 * sigma_msg ** 2)
    inv_2sr = 1.0 / (2.0 * sigma_read ** 2)
    plugs = []
    max_disp = 0.0

    for t in range(net.T):
        lg = -((p[:, :, None] - net.ports[None, None]) ** 2).sum(-1) / tau_port
        if plug_mode == "gumbel_st":
            lg_n = lg - torch.log(-torch.log(torch.rand_like(lg).clamp(1e-9, 1.0 - 1e-9)))
            hard = F.one_hot(lg_n.argmax(-1), 2 * net.M).float()
            soft = lg_n.softmax(-1)
            pi = hard - soft.detach() + soft
        elif plug_mode == "soft":
            hard = F.one_hot(lg.argmax(-1), 2 * net.M).float()
            pi = lg.softmax(-1)
        elif plug_mode == "det_st":
            hard = F.one_hot(lg.argmax(-1), 2 * net.M).float()
            soft = lg.softmax(-1)
            pi = hard - soft.detach() + soft
        else:
            hard = F.one_hot(lg.argmax(-1), 2 * net.M).float()
            pi = hard
        plugs.append(hard)
        u = pi @ ex

        K = torch.exp(-((p[:, :, None] - p[:, None]) ** 2).sum(-1) * inv_2sm) * (1.0 - net._eye)
        m = (K / (K.sum(-1, keepdim=True) + 1.0)) @ net.msg(h)
        h = net.cell(
            torch.cat([m, u, cx, u * cx], -1).reshape(B * N, 4 * D_DIM),
            h.reshape(B * N, D_DIM),
        ).reshape(B, N, D_DIM)

        tt = torch.full((B, N, 1), t / float(net.T), device=dev, dtype=ex.dtype)
        v = net.vel(torch.cat([h, cx, p, tt], -1))
        v = v * (net.v_max / v.norm(dim=-1, keepdim=True).clamp_min(net.v_max))
        p_next = net._confine_ball(p + v)
        if return_aux:
            md = float((p_next - p).norm(dim=-1).max().item())
            if md > max_disp:
                max_disp = md
        p = p_next

    w = torch.softmax(-(p ** 2).sum(-1) * inv_2sr, 1)
    out = net.head((w[..., None] * h).sum(1))
    if return_aux:
        max_norm = float(p.norm(dim=-1).max().item())
        return out, torch.stack(plugs, dim=1), max_disp, max_norm
    return out


def _forward_wp_c2f(
    net: ContextCondWaypointNet,
    x: torch.Tensor,
    c: torch.Tensor,
    p_seq_b: torch.Tensor,
    tau_port: float = 0.05,
    sigma_msg: float = SIGMA_END,
    sigma_read: float = SIGMA_END,
    plug_mode: str = "hard",
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, N = x.shape[0], net.N
    inv_2sm = 1.0 / (2.0 * sigma_msg ** 2)
    inv_2sr = 1.0 / (2.0 * sigma_read ** 2)
    ex = net.val[x] + net.pid[None]
    cx = net.ctx[c][:, None].expand(B, N, D_DIM)
    h = ex.new_zeros(B, N, D_DIM)
    hard_list = []
    for t in range(net.T):
        p = p_seq_b[:, t]
        lg = -((p[:, :, None] - net.ports[None, None]) ** 2).sum(-1) / tau_port
        if plug_mode == "gumbel_st":
            lg_n = lg - torch.log(-torch.log(torch.rand_like(lg).clamp(1e-9, 1.0 - 1e-9)))
            hard = F.one_hot(lg_n.argmax(-1), 2 * net.M).float()
            soft = lg_n.softmax(-1)
            pi = hard - soft.detach() + soft
        elif plug_mode == "soft":
            hard = F.one_hot(lg.argmax(-1), 2 * net.M).float()
            pi = lg.softmax(-1)
        elif plug_mode == "det_st":
            hard = F.one_hot(lg.argmax(-1), 2 * net.M).float()
            soft = lg.softmax(-1)
            pi = hard - soft.detach() + soft
        else:
            hard = F.one_hot(lg.argmax(-1), 2 * net.M).float()
            pi = hard
        hard_list.append(hard)
        u = pi @ ex
        K = torch.exp(-((p[:, :, None] - p[:, None]) ** 2).sum(-1) * inv_2sm) * (1.0 - net._eye)
        m = (K / (K.sum(-1, keepdim=True) + 1.0)) @ net.msg(h)
        h = net.cell(
            torch.cat([m, u, cx, u * cx], -1).reshape(B * N, 4 * D_DIM),
            h.reshape(B * N, D_DIM),
        ).reshape(B, N, D_DIM)
    w = torch.softmax(-(p_seq_b[:, -1] ** 2).sum(-1) * inv_2sr, 1)
    out = net.head((w[..., None] * h).sum(1))
    return out, torch.stack(hard_list, dim=1)


def run_mlp_c2f_one(M: int, N: int, T_steps: int, mode: str, seed: int, steps: int, device: torch.device) -> Dict[str, Any]:
    cache = RUN_CACHE_DIR / f"109v2_mlp_{mode}_M{M}_N{N}_T{T_steps}_s{seed}_{steps}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    torch.manual_seed(109000 + 100 * N + 10 * T_steps + seed)
    net = SwitchBoardV10(M, N, "dynamic_noIOR", seed, T=T_steps, v_max=V_MAX).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=4e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=3e-4)
    g = torch.Generator(device=device).manual_seed(109100 + 100 * N + 10 * T_steps + seed)

    for st in range(steps):
        xb, cb, yb = _batch_on_device(M, 512, g, device)
        prog = st / max(steps - 1, 1)
        frac = min(1.0, st / max(0.70 * steps, 1.0))
        if mode == "FixedSigma":
            sig_m = sig_r = SIGMA_END
            tau = 1.0 * ((0.05 / 1.0) ** prog)
            pm = "gumbel_st"
        elif mode == "C2F_CouplingReadout":
            sig_m = sig_r = 2.0 * ((SIGMA_END / 2.0) ** frac)
            tau = 1.0 * ((0.05 / 1.0) ** prog)
            pm = "gumbel_st"
        elif mode == "C2F_Full":
            # TRUE Deterministic Coarse-to-Fine relaxation (ZERO Gumbel noise scrambling!):
            # Phase 1 (0..60%): wide-to-medium smooth softmax port kernel (tau: 1.8 -> 0.12) + sigma: 2.0 -> 0.6
            # Phase 2 (60..100%): deterministic Straight-Through hard-plug fine-tuning (tau: 0.12 -> 0.04, sigma = 0.6)
            sig_m = sig_r = 2.0 * ((SIGMA_END / 2.0) ** frac)
            if prog < 0.60:
                p1 = prog / 0.60
                tau = 1.8 * ((0.12 / 1.8) ** p1)
                pm = "soft"
            else:
                p2 = (prog - 0.60) / 0.40
                tau = 0.12 * ((0.04 / 0.12) ** p2)
                pm = "det_st"
        else:
            raise ValueError(mode)
        lg = _forward_switch_c2f(net, xb, cb, tau_port=tau, sigma_msg=sig_m, sigma_read=sig_r, plug_mode=pm)
        loss = F.cross_entropy(lg, yb)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sch.step()

    net.eval()
    with torch.no_grad():
        g_ev = torch.Generator(device=device).manual_seed(95999 + seed)
        xe, ce, ye = _batch_on_device(M, 2000, g_ev, device)
        lg, plugs, md, mn = _forward_switch_c2f(
            net, xe, ce, tau_port=0.05, sigma_msg=SIGMA_END, sigma_read=SIGMA_END, plug_mode="hard", return_aux=True
        )
        assert md <= V_MAX + 1e-4 and mn <= 1.0 + 1e-4, f"Physics violation: disp={md}, norm={mn}"
        # Gate 2 zero-intervention identity against native SwitchBoardV10.forward!
        lg_ref = net(xe, ce, tau=0.05, noise=False)
        g2 = check_gate2_zero_intervention_identity(lg_ref, lg, name=f"109_mlp_{mode}_M{M}_N{N}_T{T_steps}_s{seed}")
        acc = float((lg.argmax(-1) == ye).float().mean().item())
        vis = plugs.sum(1).sum(1)
        ar = torch.arange(2000, device=device)
        cov = float(((vis[ar, 2 * ce] > 0.5) & (vis[ar, 2 * ce + 1] > 0.5)).float().mean().item())
    del net
    rec = {
        "policy": "ClosedLoop_MLP", "mode": mode, "M": M, "N": N, "T": T_steps, "seed": seed,
        "acc": round(acc, 5), "cov": round(cov, 5), "max_disp": round(md, 5), "max_norm": round(mn, 5),
        "gate2_diff": g2["max_abs_diff"], "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    fsync_write_json(cache, rec)
    return rec


def run_wp_c2f_one(M: int, N: int, T_steps: int, mode: str, seed: int, steps: int, device: torch.device) -> Dict[str, Any]:
    cache = RUN_CACHE_DIR / f"109v2_wp_{mode}_M{M}_N{N}_T{T_steps}_s{seed}_{steps}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    torch.manual_seed(109500 + 100 * N + 10 * T_steps + seed)
    net = ContextCondWaypointNet(M, N, seed, T=T_steps, v_max=V_MAX).to(device)
    # Give waypoint positions a clean LR so they glide smoothly across the unit sphere during C2F!
    opt = torch.optim.Adam([
        {"params": [net.wp_out], "lr": 1.8e-2},
        {"params": [p for n, p in net.named_parameters() if n != "wp_out"], "lr": 4e-3},
    ])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=5e-4)
    g = torch.Generator(device=device).manual_seed(109600 + 100 * N + 10 * T_steps + seed)

    for st in range(steps):
        xb, cb, yb = _batch_on_device(M, 512, g, device)
        prog = st / max(steps - 1, 1)
        frac = min(1.0, st / max(0.70 * steps, 1.0))
        if mode == "FixedSigma":
            sig_m = sig_r = SIGMA_END
            tau = 1.0 * ((0.05 / 1.0) ** prog)
            pm = "gumbel_st"
        elif mode == "C2F_Full":
            sig_m = sig_r = 2.0 * ((SIGMA_END / 2.0) ** frac)
            if prog < 0.60:
                p1 = prog / 0.60
                tau = 1.8 * ((0.12 / 1.8) ** p1)
                pm = "soft"
            else:
                p2 = (prog - 0.60) / 0.40
                tau = 0.12 * ((0.04 / 0.12) ** p2)
                pm = "det_st"
        else:
            raise ValueError(mode)
        p_all, _, _, _ = net.rollout_policy(net.wp_out)
        lg, _ = _forward_wp_c2f(net, xb, cb, p_all[cb], tau_port=tau, sigma_msg=sig_m, sigma_read=sig_r, plug_mode=pm)
        loss = F.cross_entropy(lg, yb)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sch.step()

    net.eval()
    with torch.no_grad():
        p_all, _, md, mn = net.rollout_policy(net.wp_out)
        assert md <= V_MAX + 1e-4 and mn <= 1.0 + 1e-4
        g_ev = torch.Generator(device=device).manual_seed(95999 + seed)
        xe, ce, ye = _batch_on_device(M, 2000, g_ev, device)
        lg, hard = _forward_wp_c2f(net, xe, ce, p_all[ce], tau_port=0.05, sigma_msg=SIGMA_END, sigma_read=SIGMA_END, plug_mode="hard")
        lg_ref, _ = net.forward_core(xe, ce, p_all[ce], tau=0.05, noise=False)
        g2 = check_gate2_zero_intervention_identity(lg_ref, lg, name=f"109_wp_{mode}_M{M}_N{N}_T{T_steps}_s{seed}")
        acc = float((lg.argmax(-1) == ye).float().mean().item())
        vis = hard.sum(1).sum(1)
        ar = torch.arange(2000, device=device)
        cov = float(((vis[ar, 2 * ce] > 0.5) & (vis[ar, 2 * ce + 1] > 0.5)).float().mean().item())
    del net
    rec = {
        "policy": f"Waypoint_{M*N*3}p", "mode": mode, "M": M, "N": N, "T": T_steps, "seed": seed,
        "acc": round(acc, 5), "cov": round(cov, 5), "max_disp": round(md, 5), "max_norm": round(mn, 5),
        "gate2_diff": g2["max_abs_diff"], "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    fsync_write_json(cache, rec)
    return rec


def _summarize_arm(rows: List[Dict[str, Any]], ceiling: float) -> Dict[str, Any]:
    accs = [r["acc"] for r in rows]
    covs = [r["cov"] for r in rows]
    n_tot = len(rows)
    n_above_ceil = int(sum(1 for a in accs if a > ceiling + 1e-4))
    n_pass_c1 = int(sum(1 for a in accs if a >= ceiling + PRE_REGISTERED_CRITERIA["ceiling_break_margin"]))
    n_pass_c2 = int(sum(1 for a in accs if a >= PRE_REGISTERED_CRITERIA["full_solve_threshold"]))
    req = max(1, int(round(0.8 * n_tot)))
    return {
        "acc": mean_sd(accs),
        "cov": mean_sd(covs),
        "ceiling": ceiling,
        "n_above_ceiling": n_above_ceil,
        "n_pass_criterion1_ceil_plus_005": n_pass_c1,
        "pass_criterion1": bool(n_pass_c1 >= req),
        "n_pass_criterion2_ge_095": n_pass_c2,
        "pass_criterion2": bool(n_pass_c2 >= req),
        "wilcoxon_vs_ceiling": paired_wilcoxon(accs, [ceiling] * n_tot),
        "per_seed": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast 2-seed smoke verification")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
    ap.add_argument("--part", choices=["all", "A", "B"], default="all", help="Optional sub-part for parallel cache fill")
    args = ap.parse_args()

    t_all = time.perf_counter()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device)
    if device.type == "cpu":
        torch.set_num_threads(6)
    RUN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    seeds = [0, 1] if args.smoke else list(range(10))
    steps_mlp = 800 if args.smoke else 2400
    steps_wp = 800 if args.smoke else 1600

    print(f"=== Exp 109 C2F Gradient Switchboard Rescue (smoke={args.smoke}, part={args.part}, device={device}) ===", flush=True)

    # Read-Only references from Exp 105
    d105 = json.loads((SUITE_DIR / "exp105_switchboard_2x2_and_soup_gate3.json").read_text(encoding="utf-8"))

    # --- Exp 109A: M=8, N=8, T=8 Closed-Loop MLP ---
    res_109a: Dict[str, Any] = {}
    raw_109a: Dict[str, List[Dict[str, Any]]] = {}
    if args.part in ("all", "A"):
        print("\n--- [109A] M=8, N=8, T=8 Closed-Loop MLP (Static Ceiling = 0.600) ---", flush=True)
        for mode in ("FixedSigma", "C2F_CouplingReadout", "C2F_Full"):
            rows = [run_mlp_c2f_one(8, 8, 8, mode, s, steps_mlp, device) for s in seeds]
            raw_109a[mode] = rows
            res_109a[mode] = _summarize_arm(rows, ceiling=0.600)
            s_a = res_109a[mode]
            print(
                f"  [109A MLP_{mode:20s}] acc={s_a['acc']['mean']:.3f}+/-{s_a['acc']['sd']:.3f} | "
                f"cov={s_a['cov']['mean']:.3f} | C1(>0.65)={s_a['n_pass_criterion1_ceil_plus_005']}/{len(seeds)} ({s_a['pass_criterion1']}) | "
                f"C2(>=0.95)={s_a['n_pass_criterion2_ge_095']}/{len(seeds)} ({s_a['pass_criterion2']})",
                flush=True,
            )
    if args.part == "A":
        print(f"Finished part A in {time.perf_counter() - t_all:.1f}s", flush=True)
        return

    # --- Exp 109B: Pigeonhole M=8, N=2, T in {4, 6} ---
    res_109b: Dict[str, Any] = {}
    if args.part in ("all", "B"):
        print("\n--- [109B] Pigeonhole M=8, N=2 (NT < 2M = 16, Gradient-Only vs Read-Only ES) ---", flush=True)
        for T_p, ceil_v in ((4, 0.600), (6, 0.800)):
            tk = f"M8_N2_T{T_p}"
            r_mlp_c2f = [run_mlp_c2f_one(8, 2, T_p, "C2F_Full", s, steps_mlp, device) for s in seeds]
            r_wp_fix = [run_wp_c2f_one(8, 2, T_p, "FixedSigma", s, steps_wp, device) for s in seeds]
            r_wp_c2f = [run_wp_c2f_one(8, 2, T_p, "C2F_Full", s, steps_wp, device) for s in seeds]

            ref_es = [r["acc"] for r in d105["exp105a2_pigeonhole_M8_N2"][tk]["ContextSteered_Active_ES"]["per_seed"]][:len(seeds)]
            ref_ol = [r["acc"] for r in d105["exp105a2_pigeonhole_M8_N2"][tk]["OpenLoop_Blind_ES"]["per_seed"]][:len(seeds)]

            res_109b[tk] = {
                "openloop_info_ceiling": ceil_v,
                "MLP_GumbelST_C2F_Full": _summarize_arm(r_mlp_c2f, ceil_v),
                "WP48p_GumbelST_FixedSigma": _summarize_arm(r_wp_fix, ceil_v),
                "WP48p_GumbelST_C2F_Full": _summarize_arm(r_wp_c2f, ceil_v),
                "readonly_Exp105_OpenLoop_Blind_ES": mean_sd(ref_ol),
                "readonly_Exp105_Active_Context_ES": mean_sd(ref_es),
                "wilcoxon_WP_C2F_vs_WP_Fixed": paired_wilcoxon([r["acc"] for r in r_wp_c2f], [r["acc"] for r in r_wp_fix]),
                "wilcoxon_WP_C2F_vs_OpenLoop_ES": paired_wilcoxon([r["acc"] for r in r_wp_c2f], ref_ol),
                "wilcoxon_WP_C2F_vs_Active_ES": paired_wilcoxon([r["acc"] for r in r_wp_c2f], ref_es),
                "wilcoxon_MLP_C2F_vs_Active_ES": paired_wilcoxon([r["acc"] for r in r_mlp_c2f], ref_es),
            }
            for name_k in ("MLP_GumbelST_C2F_Full", "WP48p_GumbelST_FixedSigma", "WP48p_GumbelST_C2F_Full"):
                sa = res_109b[tk][name_k]
                print(
                    f"  [109B {tk} {name_k:26s}] acc={sa['acc']['mean']:.3f}+/-{sa['acc']['sd']:.3f} | "
                    f"cov={sa['cov']['mean']:.3f} | C1(>{ceil_v+0.05:.2f})={sa['n_pass_criterion1_ceil_plus_005']}/{len(seeds)} ({sa['pass_criterion1']}) | "
                    f"C2(>=0.95)={sa['n_pass_criterion2_ge_095']}/{len(seeds)} ({sa['pass_criterion2']})",
                    flush=True,
                )
    if args.part == "B":
        print(f"Finished part B in {time.perf_counter() - t_all:.1f}s", flush=True)
        return

    wilc_109a = {
        "C2F_CouplingReadout_vs_FixedSigma": paired_wilcoxon([r["acc"] for r in raw_109a["C2F_CouplingReadout"]], [r["acc"] for r in raw_109a["FixedSigma"]]),
        "C2F_Full_vs_FixedSigma": paired_wilcoxon([r["acc"] for r in raw_109a["C2F_Full"]], [r["acc"] for r in raw_109a["FixedSigma"]]),
        "C2F_Full_vs_C2F_CouplingReadout": paired_wilcoxon([r["acc"] for r in raw_109a["C2F_Full"]], [r["acc"] for r in raw_109a["C2F_CouplingReadout"]]),
    }

    g4 = check_gate4_info_perturbation_symmetry(
        {k: {"has_task_observation": True, "perturbed_target": "none"} for k in ("MLP_Fixed", "MLP_C2F_CR", "MLP_C2F_Full", "WP_Fixed", "WP_C2F_Full")},
        name="Exp109_C2F_Switchboard",
    )
    g5 = check_gate5_storage_and_prior_symmetry(
        {
            "MLP_SwitchBoardV10": {"placed_structural_prior_bytes": 0, "policy_params": 16535},
            "WP48p_Pigeonhole": {"placed_structural_prior_bytes": 0, "policy_params": 48},
        },
        require_symmetric_cartridge_storage=False,
        require_placed_prior_disclosed=True,
        name="Exp109_PriorDisclosure",
    )

    peak_vram = check_vram_under_limit(8.0)
    cleanup_cuda()
    gc.collect()

    payload = {
        "metadata": {
            "experiment": "Exp 109 (Sonnet Proposal A): Coarse-to-Fine Sigma Annealing for Gradient-Only M=8 Switchboard Rescue",
            "smoke": bool(args.smoke),
            "device": str(device),
            "v_max": V_MAX,
            "sigma_end": SIGMA_END,
            "strict_hard_argmax_and_unit_ball_verified": True,
            "peak_vram_gb": round(peak_vram, 4),
            "elapsed_sec": round(time.perf_counter() - t_all, 2),
        },
        "pre_registered_criteria": PRE_REGISTERED_CRITERIA,
        "exp109a_M8_N8_T8_mlp": res_109a,
        "exp109a_wilcoxon": wilc_109a,
        "exp109b_pigeonhole_M8_N2": res_109b,
        "gate4_audit": g4,
        "gate5_audit": g5,
    }
    assert_no_nonfinite(payload, "exp109")
    out_path = SUITE_DIR / ("exp109_smoke.json" if args.smoke else "exp109_switchboard_c2f_gradient_rescue.json")
    fsync_write_json(out_path, payload)
    print(f"\nSaved: {out_path} ({payload['metadata']['elapsed_sec']}s, peak VRAM {peak_vram:.3f} GB)", flush=True)


if __name__ == "__main__":
    main()
