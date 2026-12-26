"""
Experiment 79 (Part XVIII / TNN-XVIII "Liquid Growth"):
Autonomous Continuous-Depth Layer Migration & 2-Endpoint Wormhole (`Qwen2.5-0.5B` 24L & `Llama-3.2-1B` 16L, n=8 seeds).

Assigns TNN migration coordinates DIRECTLY to the frozen ANN's layer depth topology `z in [0, L - 1]`
and tests whether liquid tiles autonomously migrate to task-specific optimal depths across 3 distinct tasks:
  1. Task_Factual_Write            (novel fictional factual injection)
  2. Task_Algorithmic_Carry        (multi-digit carry-register classification)
  3. Task_Type2_Suppression_Rescue (counterfactual prior-override bypass wormhole)

Compares 7 strictly matched configurations:
  D1_Fixed_Early_Layer, D2_Fixed_Mid_Layer, D3_Fixed_Late_Layer, D4_Random_Fixed_Depth,
  D5_SingleDepth_Migrating_TNN (z), D6_DualDepth_Wormhole_TNN (z_read <= z_write),
  D7_BruteForce_AllLayer_Oracle (exhaustive per-layer search upper bound + speedup ratio!).
"""
import argparse
import datetime
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tnn_v8.parallel_runner_v8 import profile_idle_gpu_model
from src.tnn_v8.stats_v8 import (
    FIGURES_DIR,
    RESULTS_DIR,
    SEEDS_8,
    MarathonLogger,
    add_holm,
    atomic_write_json,
    describe_series,
    enable_offline_guard,
    free_cuda,
    paired_test_v8,
    run_resumable_seeds,
    set_seed,
)
from src.tnn_v16_mosaic.llm_pool_offline import (
    get_transformer_blocks,
    load_llm_fp16_offline,
    score_candidates_with_live_hooks,
    unload_llm,
)
from src.tnn_v17_liquid_growth import (
    compute_cand_ce_loss,
    get_cached_llm_spec,
    prebuild_cand_pack,
)
from src.tnn_v17_liquid_growth.continuous_depth_wormhole import (
    DepthMigratingWormholeTNN,
    build_exp79_wormhole_module,
)
from src.tnn_v17_liquid_growth.datasets_v17 import build_3depth_migration_tasks

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXP79_LOG = RESULTS_DIR / "exp79_continuous_depth_layer_migration.log"

CONDS_79 = [
    "D1_Fixed_Early_Layer",
    "D2_Fixed_Mid_Layer",
    "D3_Fixed_Late_Layer",
    "D4_Random_Fixed_Depth",
    "D5_SingleDepth_Migrating_TNN",
    "D6_DualDepth_Wormhole_TNN",
    "D7_BruteForce_AllLayer_Oracle",
]
SHORT_79 = {
    "D1_Fixed_Early_Layer": "D1 Early",
    "D2_Fixed_Mid_Layer": "D2 Mid",
    "D3_Fixed_Late_Layer": "D3 Late",
    "D4_Random_Fixed_Depth": "D4 Rand",
    "D5_SingleDepth_Migrating_TNN": "D5 SingleZ",
    "D6_DualDepth_Wormhole_TNN": "D6 Wormhole",
    "D7_BruteForce_AllLayer_Oracle": "D7 Oracle",
}
TASK_ORDER_79 = ["Task_Factual_Write", "Task_Algorithmic_Carry", "Task_Type2_Suppression_Rescue"]


def _train_and_eval_depth_module(
    model: nn.Module,
    tok: Any,
    tr_pack: Dict[str, Any],
    te_items: List[Dict[str, Any]],
    mode: str,
    fixed_layer: int,
    seed: int,
    device: torch.device,
    target_params: int,
    n_epochs: int = 10,
    micro_bs: int = 6,
) -> Dict[str, Any]:
    set_seed(seed)
    blocks = get_transformer_blocks(model)
    L = len(blocks)
    d_model = int(model.config.hidden_size)
    mod, n_p, err = build_exp79_wormhole_module(
        d_model=d_model, n_layers=L, mode=mode, fixed_layer=fixed_layer, target_params=target_params
    )
    mod.to(device)

    # Higher LR for continuous depth coordinates (modulated by inertia_m) so tiles migrate smoothly across layers!
    depth_params = [p for n, p in mod.named_parameters() if "alpha_" in n and p.requires_grad]
    body_params = [p for n, p in mod.named_parameters() if "alpha_" not in n and p.requires_grad]
    pgs = [{"params": body_params, "lr": 4e-3, "weight_decay": 1e-2}]
    if depth_params:
        pgs.append({"params": depth_params, "lr": 0.22, "weight_decay": 0.0})
    opt = torch.optim.AdamW(pgs)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_epochs))

    t0 = time.perf_counter()
    ctx: Dict[str, Any] = {"anc_pos": None, "sigma_z": float(L) / 5.0, "h_buf": [None] * L}
    handles = []
    for li in range(L):
        def _mk(l_idx):
            def _hk(_m, _i, out):
                hs = out[0] if isinstance(out, tuple) else out
                pos = ctx["anc_pos"]
                if pos is None:
                    return out
                ar = torch.arange(hs.shape[0], device=hs.device)
                h_anc = hs[ar, pos].float()
                ctx["h_buf"][l_idx] = h_anc
                delta = mod.compute_layer_injection(l_idx, ctx["h_buf"], ctx["sigma_z"])
                if delta.abs().max().item() == 0.0 and not delta.requires_grad:
                    return out
                hs_o = hs.clone()
                hs_o[ar, pos] = (h_anc + delta).to(dtype=hs.dtype)
                return (hs_o,) + out[1:] if isinstance(out, tuple) else hs_o
            return _hk
        handles.append(blocks[li].register_forward_hook(_mk(li)))

    N = tr_pack["inp"].shape[0]
    sigma_start = max(1.8, float(L) / 5.0)
    sigma_end = 0.45
    traj_r, traj_w = [], []
    try:
        for ep in range(n_epochs):
            frac = float(ep) / float(max(1, n_epochs - 1))
            ctx["sigma_z"] = sigma_start * ((sigma_end / sigma_start) ** frac)
            perm = torch.randperm(N)
            for st in range(0, N, micro_bs):
                idx = perm[st : st + micro_bs]
                B = idx.shape[0]
                inp_b = tr_pack["inp"][idx].reshape(B * 4, -1).to(device)
                att_b = tr_pack["att"][idx].reshape(B * 4, -1).to(device)
                pl_b = tr_pack["p_lens"][idx].reshape(B * 4).to(device)
                cl_b = tr_pack["c_lens"][idx].reshape(B * 4).to(device)
                yb = tr_pack["y_true"][idx].to(device)
                ctx["anc_pos"] = pl_b - 1
                ctx["h_buf"] = [None] * L

                opt.zero_grad(set_to_none=True)
                lg = model(input_ids=inp_b, attention_mask=att_b, use_cache=False).logits
                loss = compute_cand_ce_loss(lg, inp_b, pl_b, cl_b, yb, temp=2.0)
                if torch.isfinite(loss):
                    loss.backward()
                    # Scale depth gradients by inertial-asymmetry factor `(1 - m_i)`!
                    if mod.alpha_read.grad is not None:
                        mod.alpha_read.grad.mul_(1.0 - mod.inertia_m.to(device))
                    if mod.alpha_jump.grad is not None:
                        mod.alpha_jump.grad.mul_(1.0 - mod.inertia_m.to(device))
                    torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.5)
                    opt.step()
            sch.step()
            with torch.no_grad():
                zr, zw = mod.get_depths()
                traj_r.append(round(float(zr.mean().item()), 3))
                traj_w.append(round(float(zw.mean().item()), 3))

        # Snap continuous depths to discrete optimal layer pair & run 2 fast post-snap polish epochs!
        snapped_pairs = mod.snap_to_discrete_layers()
        if mode in ("single_depth", "dual_wormhole"):
            opt_p = torch.optim.AdamW(body_params, lr=2e-3, weight_decay=1e-2)
            for _ in range(2):
                perm = torch.randperm(N)
                for st in range(0, N, micro_bs):
                    idx = perm[st : st + micro_bs]
                    B = idx.shape[0]
                    inp_b = tr_pack["inp"][idx].reshape(B * 4, -1).to(device)
                    att_b = tr_pack["att"][idx].reshape(B * 4, -1).to(device)
                    pl_b = tr_pack["p_lens"][idx].reshape(B * 4).to(device)
                    cl_b = tr_pack["c_lens"][idx].reshape(B * 4).to(device)
                    yb = tr_pack["y_true"][idx].to(device)
                    ctx["anc_pos"] = pl_b - 1
                    ctx["h_buf"] = [None] * L
                    opt_p.zero_grad(set_to_none=True)
                    lg = model(input_ids=inp_b, attention_mask=att_b, use_cache=False).logits
                    loss = compute_cand_ce_loss(lg, inp_b, pl_b, cl_b, yb, temp=2.0)
                    if torch.isfinite(loss):
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(body_params, 1.0)
                        opt_p.step()
    finally:
        ctx["anc_pos"] = None
        for h in handles:
            h.remove()

    train_s = time.perf_counter() - t0
    mod.eval()

    # Clean discrete-layer evaluation (ONLY hooks the snapped read/write layers!)
    eval_buf: Dict[int, torch.Tensor] = {}
    needed_layers = sorted(set([p[0] for p in snapped_pairs] + [p[1] for p in snapped_pairs]))
    ev_hooks = []
    for li in needed_layers:
        def _mk_ev(l_idx):
            def _fn(ha, _iids):
                eval_buf[l_idx] = ha.float()
                delta = torch.zeros_like(ha.float())
                for ti, (lr_i, lw_i) in enumerate(snapped_pairs):
                    if l_idx == lw_i:
                        delta = delta + mod.tile_delta(ti, eval_buf[lr_i])
                return ha.float() + delta
            return _fn
        ev_hooks.append((li, _mk_ev(li)))

    ev = score_candidates_with_live_hooks(model, tok, te_items, device, ev_hooks)
    z_r_f, z_w_f = mod.get_depths()
    mean_zr = float(z_r_f.mean().item())
    mean_zw = float(z_w_f.mean().item())
    del mod
    return {
        "acc_pct": float(ev["cand_acc_pct"]),
        "train_s": round(train_s, 3),
        "params": n_p,
        "param_err_pct": round(err, 4),
        "z_read": round(mean_zr, 3),
        "z_write": round(mean_zw, 3),
        "z_read_norm": round(mean_zr / float(L - 1), 4),
        "z_write_norm": round(mean_zw / float(L - 1), 4),
        "wormhole_span": round(mean_zw - mean_zr, 3),
        "snapped_pairs": snapped_pairs,
        "traj_r": traj_r,
        "traj_w": traj_w,
    }


def _run_model_exp79(model_short: str, smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    seeds = SEEDS_8[:2] if smoke else SEEDS_8
    n_ep = 4 if smoke else 10
    tasks = build_3depth_migration_tasks(smoke=smoke, seed=2026)

    spec = get_cached_llm_spec(model_short)
    model, tok, load_gb = load_llm_fp16_offline(spec, DEVICE)
    L = int(spec["n_layers"])
    d_model = int(spec["hidden_size"])
    # Exact matched budget (64K for Qwen2.5-0.5B D=896; 131K = 2*2*2048*16+2048 for Llama-3.2-1B D=2048 so err < 1%!)
    target_p = 64000 if d_model <= 1024 else 133126

    early_l = max(1, int(round(0.15 * (L - 1))))
    mid_l = int(round(0.50 * (L - 1)))
    late_l = min(L - 2, int(round(0.88 * (L - 1))))

    # Brute-force layer grid: evenly covering full depth (4 layers in smoke, ALL L/2 = 12 or 8 layers in prod!)
    bf_grid = sorted(list(set(np.linspace(0, L - 1, 4 if smoke else (12 if L >= 20 else 8)).round().astype(int).tolist())))
    tr_packs = {tn: prebuild_cand_pack(tok, tasks[tn]["train"]) for tn in TASK_ORDER_79}
    base_accs = {
        tn: float(score_candidates_with_live_hooks(model, tok, tasks[tn]["test"], DEVICE, None)["cand_acc_pct"])
        for tn in TASK_ORDER_79
    }

    def _run_seed(sd: int, _: Dict[str, Any]) -> Dict[str, Any]:
        rng = np.random.default_rng(sd + 7900)
        s_out: Dict[str, Any] = {"by_task": {}}
        for tn in TASK_ORDER_79:
            tp = tr_packs[tn]; te = tasks[tn]["test"]
            rand_l = int(rng.integers(0, L))
            t_res: Dict[str, Any] = {}
            t_res["D1_Fixed_Early_Layer"] = _train_and_eval_depth_module(model, tok, tp, te, "fixed", early_l, sd, DEVICE, target_p, n_epochs=n_ep)
            t_res["D2_Fixed_Mid_Layer"] = _train_and_eval_depth_module(model, tok, tp, te, "fixed", mid_l, sd, DEVICE, target_p, n_epochs=n_ep)
            t_res["D3_Fixed_Late_Layer"] = _train_and_eval_depth_module(model, tok, tp, te, "fixed", late_l, sd, DEVICE, target_p, n_epochs=n_ep)
            t_res["D4_Random_Fixed_Depth"] = _train_and_eval_depth_module(model, tok, tp, te, "fixed", rand_l, sd, DEVICE, target_p, n_epochs=n_ep)
            t_res["D5_SingleDepth_Migrating_TNN"] = _train_and_eval_depth_module(model, tok, tp, te, "single_depth", mid_l, sd, DEVICE, target_p, n_epochs=n_ep)
            t_res["D6_DualDepth_Wormhole_TNN"] = _train_and_eval_depth_module(model, tok, tp, te, "dual_wormhole", mid_l, sd, DEVICE, target_p, n_epochs=n_ep)

            # D7: BruteForce All-Layer Oracle sweep (measure exact layer profile + total search time!)
            bf_profile = {}
            tot_bf_s = 0.0
            best_acc, best_l = -1.0, 0
            for gl in bf_grid:
                r_g = _train_and_eval_depth_module(model, tok, tp, te, "fixed", gl, sd, DEVICE, target_p, n_epochs=max(3, n_ep - 2))
                bf_profile[str(gl)] = r_g["acc_pct"]
                tot_bf_s += r_g["train_s"]
                if r_g["acc_pct"] > best_acc:
                    best_acc, best_l = r_g["acc_pct"], gl
            t_res["D7_BruteForce_AllLayer_Oracle"] = {
                "acc_pct": best_acc,
                "best_layer": best_l,
                "best_layer_norm": round(best_l / float(L - 1), 4),
                "total_search_s": round(tot_bf_s, 3),
                "layer_profile": bf_profile,
                "speedup_vs_d5": round(tot_bf_s / max(1e-3, t_res["D5_SingleDepth_Migrating_TNN"]["train_s"]), 2),
                "speedup_vs_d6": round(tot_bf_s / max(1e-3, t_res["D6_DualDepth_Wormhole_TNN"]["train_s"]), 2),
            }
            s_out["by_task"][tn] = t_res
        return s_out

    ck = RESULTS_DIR / f"{pre}exp79_{model_short.replace('.', '_')}.json"
    raw = run_resumable_seeds(ck, {"model": model_short, "smoke": smoke}, seeds, _run_seed, logger=logger, label=f"Exp79/{model_short}")

    # Idle-GPU CUDA Graph check on D6_DualDepth_Wormhole_TNN!
    m_cg, n_pcg, err_cg = build_exp79_wormhole_module(d_model, L, "dual_wormhole", mid_l, target_params=target_p)
    m_cg.to(DEVICE).eval()
    h_cg = torch.randn(16, d_model, device=DEVICE)
    cg_prof = profile_idle_gpu_model(m_cg, h_cg, forward_fn=lambda mm, x: mm.forward_single_state_for_cudagraph(x), n_warmup=5, n_iters=20, try_cudagraph=True)
    del m_cg

    peak_gb = max(load_gb, float(torch.cuda.max_memory_allocated(DEVICE)) / (1024.0 ** 3) if DEVICE.type == "cuda" else 0.0)
    unload_llm(model)
    del model
    del tok
    free_cuda()

    # Aggregate across tasks and seeds
    task_summary: Dict[str, Any] = {}
    pooled_seed_acc = {c: [] for c in CONDS_79}
    speedups_d6 = []
    for s in seeds:
        for c in CONDS_79:
            pooled_seed_acc[c].append(float(np.mean([raw["seeds"][str(s)]["by_task"][tn][c]["acc_pct"] for tn in TASK_ORDER_79])))
        speedups_d6.append(float(np.mean([raw["seeds"][str(s)]["by_task"][tn]["D7_BruteForce_AllLayer_Oracle"]["speedup_vs_d6"] for tn in TASK_ORDER_79])))

    for tn in TASK_ORDER_79:
        ts: Dict[str, Any] = {"base_acc_pct": base_accs[tn], "conditions": {}}
        for c in CONDS_79:
            vals = [float(raw["seeds"][str(s)]["by_task"][tn][c]["acc_pct"]) for s in seeds]
            entry: Dict[str, Any] = {"acc_pct": describe_series(vals)}
            if c in ("D5_SingleDepth_Migrating_TNN", "D6_DualDepth_Wormhole_TNN"):
                entry["z_read_norm"] = describe_series([float(raw["seeds"][str(s)]["by_task"][tn][c]["z_read_norm"]) for s in seeds])
                entry["z_write_norm"] = describe_series([float(raw["seeds"][str(s)]["by_task"][tn][c]["z_write_norm"]) for s in seeds])
                entry["wormhole_span"] = describe_series([float(raw["seeds"][str(s)]["by_task"][tn][c]["wormhole_span"]) for s in seeds])
            elif c == "D7_BruteForce_AllLayer_Oracle":
                prof_mean = {
                    str(gl): round(float(np.mean([raw["seeds"][str(s)]["by_task"][tn][c]["layer_profile"][str(gl)] for s in seeds])), 2)
                    for gl in bf_grid
                }
                entry["mean_layer_profile"] = prof_mean
                entry["mean_best_layer_norm"] = round(float(np.mean([raw["seeds"][str(s)]["by_task"][tn][c]["best_layer_norm"] for s in seeds])), 4)
            ts["conditions"][c] = entry
        task_summary[tn] = ts

    return {
        "model": model_short,
        "n_layers": L,
        "d_model": d_model,
        "target_params": target_p,
        "param_meta": {"params": n_pcg, "param_err_pct": round(err_cg, 4)},
        "bf_grid": bf_grid,
        "peak_vram_gb": round(peak_gb, 3),
        "cudagraph_d6": cg_prof,
        "mean_speedup_vs_bruteforce": round(float(np.mean(speedups_d6)), 2),
        "tasks": task_summary,
        "pooled_conditions": {c: describe_series(pooled_seed_acc[c]) for c in CONDS_79},
        "pooled_seed_acc": pooled_seed_acc,
        "suppression_d6_vs_d5": {
            "d6": [float(raw["seeds"][str(s)]["by_task"]["Task_Type2_Suppression_Rescue"]["D6_DualDepth_Wormhole_TNN"]["acc_pct"]) for s in seeds],
            "d5": [float(raw["seeds"][str(s)]["by_task"]["Task_Type2_Suppression_Rescue"]["D5_SingleDepth_Migrating_TNN"]["acc_pct"]) for s in seeds],
            "span": [float(raw["seeds"][str(s)]["by_task"]["Task_Type2_Suppression_Rescue"]["D6_DualDepth_Wormhole_TNN"]["wormhole_span"]) for s in seeds],
        },
        "depth_by_task_d5": {
            tn: [float(raw["seeds"][str(s)]["by_task"][tn]["D5_SingleDepth_Migrating_TNN"]["z_read_norm"]) for s in seeds]
            for tn in TASK_ORDER_79
        },
    }


def run_exp79(smoke: bool, do_plot: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    models_79 = ["Qwen2.5-0.5B", "Llama-3.2-1B"]
    by_model = {ms: _run_model_exp79(ms, smoke=smoke, logger=logger) for ms in models_79}
    n_s = len(by_model["Qwen2.5-0.5B"]["pooled_seed_acc"]["D6_DualDepth_Wormhole_TNN"])

    # Pooled across both models
    p_acc = {
        c: [float(np.mean([by_model[ms]["pooled_seed_acc"][c][i] for ms in models_79])) for i in range(n_s)]
        for c in CONDS_79
    }
    sup_d6 = [float(np.mean([by_model[ms]["suppression_d6_vs_d5"]["d6"][i] for ms in models_79])) for i in range(n_s)]
    sup_d5 = [float(np.mean([by_model[ms]["suppression_d6_vs_d5"]["d5"][i] for ms in models_79])) for i in range(n_s)]
    sup_span = [float(np.mean([by_model[ms]["suppression_d6_vs_d5"]["span"][i] for ms in models_79])) for i in range(n_s)]

    contrasts = {
        "Pooled_D6Wormhole_vs_D4Random": paired_test_v8(p_acc["D6_DualDepth_Wormhole_TNN"], p_acc["D4_Random_Fixed_Depth"], tost_margin=1.0),
        "Pooled_D6Wormhole_vs_D1Early": paired_test_v8(p_acc["D6_DualDepth_Wormhole_TNN"], p_acc["D1_Fixed_Early_Layer"], tost_margin=1.0),
        "Pooled_D6Wormhole_vs_D2Mid": paired_test_v8(p_acc["D6_DualDepth_Wormhole_TNN"], p_acc["D2_Fixed_Mid_Layer"], tost_margin=1.0),
        "Pooled_D5SingleZ_vs_D4Random": paired_test_v8(p_acc["D5_SingleDepth_Migrating_TNN"], p_acc["D4_Random_Fixed_Depth"], tost_margin=1.0),
        "Pooled_D6Wormhole_vs_D7Oracle": paired_test_v8(p_acc["D6_DualDepth_Wormhole_TNN"], p_acc["D7_BruteForce_AllLayer_Oracle"], tost_margin=2.0),
        "Suppression_D6Wormhole_vs_D5SingleZ": paired_test_v8(sup_d6, sup_d5, tost_margin=1.0),
    }
    add_holm(contrasts)

    d6_m = float(np.mean(p_acc["D6_DualDepth_Wormhole_TNN"]))
    d7_m = float(np.mean(p_acc["D7_BruteForce_AllLayer_Oracle"]))
    oracle_reach_pct = round(100.0 * d6_m / max(1e-3, d7_m), 2)
    mean_speedup = round(float(np.mean([by_model[ms]["mean_speedup_vs_bruteforce"] for ms in models_79])), 2)

    res = {
        "experiment": "Exp79_Continuous_Depth_Layer_Migration",
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": smoke,
        "n_seeds": n_s,
        "models": by_model,
        "pooled_summary": {c: describe_series(p_acc[c]) for c in CONDS_79},
        "oracle_reach_pct_d6": oracle_reach_pct,
        "mean_search_speedup_x": mean_speedup,
        "suppression_wormhole_span": describe_series(sup_span),
        "contrasts": contrasts,
        "trained_metas": {f"{ms}/Wormhole": by_model[ms]["param_meta"] for ms in models_79},
        "max_peak_vram_gb": round(max(by_model[ms]["peak_vram_gb"] for ms in models_79), 3),
        "idle_profile": {f"D6_Wormhole_{ms}": by_model[ms]["cudagraph_d6"] for ms in models_79},
    }
    atomic_write_json(RESULTS_DIR / f"{pre}exp79_continuous_depth_layer_migration.json", res)

    if do_plot:
        _plot_exp79(res, smoke)

    logger.log(
        f"[Exp79 DONE] Pooled: D1={res['pooled_summary']['D1_Fixed_Early_Layer']['mean']:.2f}% "
        f"D2={res['pooled_summary']['D2_Fixed_Mid_Layer']['mean']:.2f}% D3={res['pooled_summary']['D3_Fixed_Late_Layer']['mean']:.2f}% "
        f"D4={res['pooled_summary']['D4_Random_Fixed_Depth']['mean']:.2f}% D5={res['pooled_summary']['D5_SingleDepth_Migrating_TNN']['mean']:.2f}% "
        f"D6={d6_m:.2f}% D7_Oracle={d7_m:.2f}% (Reach={oracle_reach_pct:.1f}%, Speedup={mean_speedup:.2f}x)"
    )
    return res


def _plot_exp79(res: Dict[str, Any], smoke: bool) -> None:
    pre = "smoke_" if smoke else ""
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.5), dpi=160)
    cols = ["#95A5A6", "#7F8C8D", "#5D6D7E", "#E67E22", "#2980B9", "#1B9E77", "#8E44AD"]
    x = np.arange(len(CONDS_79))
    labels = [SHORT_79[c] for c in CONDS_79]

    # (0,0) Pooled Accuracy Across All 7 Conditions
    ax = axes[0, 0]
    mu = [res["pooled_summary"][c]["mean"] for c in CONDS_79]
    sd = [res["pooled_summary"][c]["sd"] for c in CONDS_79]
    ax.bar(x, mu, yerr=sd, capsize=3, color=cols, alpha=0.9)
    for i, v in enumerate(mu):
        ax.text(i, v + sd[i] + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8)
    ax.set_ylabel("Pooled Acc Across 3 Tasks (%)"); ax.set_ylim(0, 114)
    ax.set_title(f"A. Depth Migration vs BruteForce Oracle\n(D6={res['oracle_reach_pct_d6']:.1f}% Oracle, {res['mean_search_speedup_x']:.1f}x faster)")
    ax.grid(axis="y", alpha=0.3)

    # (0,1..0,2) Brute-Force Layer Accuracy Curves + Autonomous Migrated Depths (Qwen2.5-0.5B & Llama-3.2-1B)
    for ci, ms in enumerate(["Qwen2.5-0.5B", "Llama-3.2-1B"]):
        ax = axes[0, 1 + ci]
        md = res["models"][ms]
        L = md["n_layers"]
        gl = md["bf_grid"]
        tcols = ["#1B9E77", "#2980B9", "#C0392B"]
        for tn, tc in zip(TASK_ORDER_79, tcols):
            prof = md["tasks"][tn]["conditions"]["D7_BruteForce_AllLayer_Oracle"]["mean_layer_profile"]
            ys = [prof[str(l)] for l in gl]
            ax.plot([l / float(L - 1) for l in gl], ys, marker="o", lw=1.8, color=tc, label=tn.replace("Task_", ""))
            zr = md["tasks"][tn]["conditions"]["D6_DualDepth_Wormhole_TNN"]["z_read_norm"]["mean"]
            zw = md["tasks"][tn]["conditions"]["D6_DualDepth_Wormhole_TNN"]["z_write_norm"]["mean"]
            acc_d6 = md["tasks"][tn]["conditions"]["D6_DualDepth_Wormhole_TNN"]["acc_pct"]["mean"]
            ax.scatter([zw], [acc_d6], s=95, marker="*", color=tc, edgecolor="black", zorder=5)
            ax.annotate("", xy=(zw, acc_d6), xytext=(zr, acc_d6), arrowprops=dict(arrowstyle="->", color=tc, lw=1.4, ls="--"))
        ax.set_xlabel("Normalized Depth z / (L - 1)"); ax.set_ylabel("Test Accuracy (%)")
        ax.set_title(f"{'B' if ci == 0 else 'C'}. {ms} ({L}L): Layer Profile & Wormhole (z_r -> z_w*)")
        ax.set_ylim(0, 110); ax.legend(fontsize=7.2, loc="lower left"); ax.grid(alpha=0.3)

    # Row 1 (3 tasks): Migrated (z_read, z_write) endpoints & accuracy breakdown
    for ti, tn in enumerate(TASK_ORDER_79):
        ax = axes[1, ti]
        qm = res["models"]["Qwen2.5-0.5B"]["tasks"][tn]["conditions"]
        lm = res["models"]["Llama-3.2-1B"]["tasks"][tn]["conditions"]
        sel = ["D1_Fixed_Early_Layer", "D2_Fixed_Mid_Layer", "D3_Fixed_Late_Layer", "D5_SingleDepth_Migrating_TNN", "D6_DualDepth_Wormhole_TNN", "D7_BruteForce_AllLayer_Oracle"]
        xs = np.arange(len(sel))
        w = 0.36
        ax.bar(xs - w / 2, [qm[c]["acc_pct"]["mean"] for c in sel], w, color="#1B9E77", alpha=0.88, label="Qwen2.5-0.5B (24L)")
        ax.bar(xs + w / 2, [lm[c]["acc_pct"]["mean"] for c in sel], w, color="#2980B9", alpha=0.88, label="Llama-3.2-1B (16L)")
        ax.set_xticks(xs); ax.set_xticklabels([SHORT_79[c] for c in sel], rotation=22, ha="right", fontsize=7.5)
        ax.set_ylabel("Test Acc (%)"); ax.set_ylim(0, 114)
        zr_q = qm["D6_DualDepth_Wormhole_TNN"]["z_read_norm"]["mean"]
        zw_q = qm["D6_DualDepth_Wormhole_TNN"]["z_write_norm"]["mean"]
        ax.set_title(f"{['D', 'E', 'F'][ti]}. {tn.replace('Task_', '')}\nQwen D6 (z_r={zr_q:.2f} -> z_w={zw_q:.2f})")
        ax.legend(fontsize=7); ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Exp 79: Autonomous Continuous-Depth Layer Migration & 2-Endpoint Wormholes", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGURES_DIR / f"{pre}exp79_continuous_depth_layer_migration.png", dpi=180)
    fig.savefig(FIGURES_DIR / f"{pre}exp79_continuous_depth_layer_migration.pdf")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--assert-offline", action="store_true")
    args = ap.parse_args()
    if args.assert_offline:
        enable_offline_guard()
    logger = MarathonLogger(EXP79_LOG)
    run_exp79(smoke=args.smoke, do_plot=args.plot or args.run, logger=logger)


if __name__ == "__main__":
    main()
