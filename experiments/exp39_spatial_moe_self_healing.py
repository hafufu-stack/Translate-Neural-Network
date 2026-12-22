"""
Experiment 39 (Part VIII / TNN-VIII, v2 Revised):
Spatial MoE — Aux-Loss-Free 3D Steric-Repulsion Load Balancing & Same-Checkpoint
Inference-Time 3D Self-Healing Isolation (Problem C Fix).

Preserves valid 8-seed SM1..SM4 checkpoints (v1) and re-runs SM5_Spatial_MoE_T1000 (v2)
evaluating EVERY trained SM5 checkpoint with BOTH:
  - heal_on_crash=True  (SM5_HealON : 3D drift + volume-conserving radius expansion ON)
  - heal_on_crash=False (SM5_HealOFF: mask-only, 3D coords & radii frozen on identical weights!)
This cleanly separates training-time steric repulsion from pure inference-time 3D self-healing.
"""
import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from adjustText import adjust_text

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tnn_v8.datasets_v8 import (
    gen_exp39_multidomain,
    load_wikitext2_sequences,
    make_loader,
    verify_v5_cache_ready,
)
from src.tnn_v8.parallel_runner_v8 import (
    probe_single_batch_vram,
    profile_idle_gpu_model,
    run_job_queue_parallel,
)
from src.tnn_v8.spatial_moe import (
    build_spatial_moe_matched,
    compute_load_balance_stats,
)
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
    make_cosine_warmup_scheduler,
    paired_test_v8,
    run_resumable_seeds,
    set_seed,
)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TARGET_PARAMS = 144000
MODELS = [
    "SM1_Dense_SwiGLU_Transformer",
    "SM2_Standard_MoE_NoAuxLoss",
    "SM3_Switch_MoE_WithAuxLoss",
    "SM4_Static3D_MoE",
    "SM5_Spatial_MoE_T1000",
]
# Preserve untouched SM1..SM4 checkpoints while adding same-checkpoint HealON/HealOFF to SM5!
VARIANT_PROTOCOL_TAG = {
    "SM1_Dense_SwiGLU_Transformer": "exp39_v8_spatial_moe_8seed_v1",
    "SM2_Standard_MoE_NoAuxLoss": "exp39_v8_spatial_moe_8seed_v1",
    "SM3_Switch_MoE_WithAuxLoss": "exp39_v8_spatial_moe_8seed_v1",
    "SM4_Static3D_MoE": "exp39_v8_spatial_moe_8seed_v1",
    "SM5_Spatial_MoE_T1000": "exp39_v8_spatial_moe_8seed_v2",
}
SHORT = {
    "SM1_Dense_SwiGLU_Transformer": "SM1 Dense",
    "SM2_Standard_MoE_NoAuxLoss": "SM2 NoAuxMoE",
    "SM3_Switch_MoE_WithAuxLoss": "SM3 SwitchMoE",
    "SM4_Static3D_MoE": "SM4 Static3D",
    "SM5_Spatial_MoE_T1000": "SM5 SpatialT1K",
}
TASKS = ["SMA_WikiText2", "SMB_MultiDomain"]
LR_GRID = [1e-3, 3e-3, 6e-3]


def ckpt_path_for(task: str, variant: str, smoke: bool = False) -> Path:
    prefix = "smoke_exp39" if smoke else "exp39"
    return RESULTS_DIR / f"{prefix}_{task}_{variant}.json"


def _get_task_data(task: str, seed: int, smoke: bool = False) -> Dict[str, torch.Tensor]:
    ntr = 256 if smoke else 4096
    nev = 128 if smoke else 512
    if task == "SMA_WikiText2":
        return load_wikitext2_sequences(seq_len=128, n_train=ntr, n_val=nev, n_test=nev, seed=seed * 19 + 7)
    if task == "SMB_MultiDomain":
        tr = gen_exp39_multidomain(ntr, seq_len=128, seed=seed * 19 + 11)
        va = gen_exp39_multidomain(nev, seq_len=128, seed=9101)
        te = gen_exp39_multidomain(nev, seq_len=128, seed=9905)
        return {
            "x_train": tr["x"],
            "y_train": tr["y"],
            "x_val": va["x"],
            "y_val": va["y"],
            "x_test": te["x"],
            "y_test": te["y"],
        }
    raise ValueError(task)


@torch.no_grad()
def _eval_lm_and_balance(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    bs: int = 64,
    crash_frac: float = 0.0,
    crash_seed: int = 0,
    collect_balance: bool = False,
    heal_on_crash: Optional[bool] = None,
) -> Dict[str, float]:
    model.eval()
    loader = make_loader([x, y], bs, shuffle=False)
    tot_nats = 0.0
    tot_ok = 0
    tot_toks = 0
    usage_accum: List[Optional[torch.Tensor]] = [None] * model.n_layers
    n_batches = 0

    for xb, yb in loader:
        xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
        lg = model(xb, crash_frac=crash_frac, crash_seed=crash_seed, return_aux=False, heal_on_crash=heal_on_crash)
        loss_sum = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1), reduction="sum")
        tot_nats += float(loss_sum.item())
        tot_ok += int((lg.argmax(dim=-1) == yb).sum().item())
        tot_toks += int(yb.numel())
        if collect_balance and model.variant != "SM1_Dense_SwiGLU_Transformer":
            for li, blk in enumerate(model.layers):
                u = blk["ffn"].last_usage
                if u is not None:
                    usage_accum[li] = u.clone() if usage_accum[li] is None else (usage_accum[li] + u)
            n_batches += 1

    ce = tot_nats / max(1, tot_toks)
    out = {
        "ce": ce,
        "bpb": ce / math.log(2.0),
        "ppl": math.exp(min(20.0, ce)),
        "acc": 100.0 * tot_ok / max(1, tot_toks),
    }
    if collect_balance:
        if model.variant == "SM1_Dense_SwiGLU_Transformer":
            out.update({"norm_entropy": 1.0, "gini": 0.0, "dead_expert_pct": 0.0, "min_share": 1.0, "max_share": 1.0})
        else:
            layer_stats = []
            for u_sum in usage_accum:
                if u_sum is not None and n_batches > 0:
                    layer_stats.append(compute_load_balance_stats(u_sum / float(n_batches)))
            if layer_stats:
                for k in layer_stats[0]:
                    out[k] = float(sum(s[k] for s in layer_stats) / len(layer_stats))
            else:
                out.update({"norm_entropy": 0.0, "gini": 1.0, "dead_expert_pct": 100.0, "min_share": 0.0, "max_share": 1.0})
    return out


def train_and_eval_one_seed(
    task: str,
    variant: str,
    seed: int,
    lr: float,
    epochs: int,
    smoke: bool = False,
    eval_test: bool = True,
) -> Dict[str, Any]:
    set_seed(seed)
    model, n_params, err_pct = build_spatial_moe_matched(variant, vocab_size=256, target_params=TARGET_PARAMS)
    model = model.to(DEV)
    data = _get_task_data(task, seed=seed, smoke=smoke)
    bs = 64
    tr_loader = make_loader([data["x_train"], data["y_train"]], bs, shuffle=True, seed=seed)

    total_steps = max(1, epochs * len(tr_loader))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sch = make_cosine_warmup_scheduler(opt, total_steps=total_steps, warmup_frac=0.10, min_lr_ratio=0.05)

    best_val = 1e9
    best_sd = None
    val_every = max(1, epochs // 5) if not smoke else 1

    for ep in range(epochs):
        model.train()
        diverged = False
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            lg, aux_loss = model(xb, return_aux=True)
            ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1))
            loss = ce + aux_loss
            if not torch.isfinite(loss.detach()):
                diverged = True
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.step_steric_repulsion()
            sch.step()
        if diverged:
            break
        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            v = _eval_lm_and_balance(model, data["x_val"], data["y_val"])["bpb"]
            if v <= best_val:
                best_val = v
                best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})

    if not eval_test:
        out = {
            "seed": int(seed),
            "lr": float(lr),
            "params": int(n_params),
            "param_err_pct": round(err_pct, 4),
            "val_bpb": float(best_val),
        }
        del model, opt, sch, best_sd
        free_cuda()
        return out

    intact = _eval_lm_and_balance(model, data["x_test"], data["y_test"], collect_balance=True)
    n_rep = 2 if smoke else 5
    c25_rows = [_eval_lm_and_balance(model, data["x_test"], data["y_test"], crash_frac=0.25, crash_seed=seed * 100 + r, heal_on_crash=True if variant == "SM5_Spatial_MoE_T1000" else None) for r in range(n_rep)]
    c50_rows = [_eval_lm_and_balance(model, data["x_test"], data["y_test"], crash_frac=0.50, crash_seed=seed * 200 + r, heal_on_crash=True if variant == "SM5_Spatial_MoE_T1000" else None) for r in range(n_rep)]

    c25_bpb = float(np.mean([r["bpb"] for r in c25_rows]))
    c25_acc = float(np.mean([r["acc"] for r in c25_rows]))
    c50_bpb = float(np.mean([r["bpb"] for r in c50_rows]))
    c50_acc = float(np.mean([r["acc"] for r in c50_rows]))

    out: Dict[str, Any] = {
        "seed": int(seed),
        "lr": float(lr),
        "params": int(n_params),
        "param_err_pct": round(err_pct, 4),
        "val_bpb": float(best_val),
        "intact_bpb": intact["bpb"],
        "intact_ppl": intact["ppl"],
        "intact_acc": intact["acc"],
        "norm_entropy": intact["norm_entropy"],
        "gini": intact["gini"],
        "dead_expert_pct": intact["dead_expert_pct"],
        "min_share": intact["min_share"],
        "max_share": intact["max_share"],
        "crash25_bpb": c25_bpb,
        "crash25_acc": c25_acc,
        "crash50_bpb": c50_bpb,
        "crash50_acc": c50_acc,
        "delta_bpb_25": c25_bpb - intact["bpb"],
        "delta_bpb_50": c50_bpb - intact["bpb"],
        "bpb_retention_25_pct": 100.0 * intact["bpb"] / max(1e-6, c25_bpb),
        "bpb_retention_50_pct": 100.0 * intact["bpb"] / max(1e-6, c50_bpb),
        "acc_retention_25_pct": 100.0 * c25_acc / max(1e-6, intact["acc"]),
        "acc_retention_50_pct": 100.0 * c50_acc / max(1e-6, intact["acc"]),
    }

    # Problem C: Same-checkpoint inference-time 3D self-healing ON vs OFF ablation on SM5
    if variant == "SM5_Spatial_MoE_T1000":
        c25_off = [_eval_lm_and_balance(model, data["x_test"], data["y_test"], crash_frac=0.25, crash_seed=seed * 100 + r, heal_on_crash=False) for r in range(n_rep)]
        c50_off = [_eval_lm_and_balance(model, data["x_test"], data["y_test"], crash_frac=0.50, crash_seed=seed * 200 + r, heal_on_crash=False) for r in range(n_rep)]
        c25_off_bpb = float(np.mean([r["bpb"] for r in c25_off]))
        c50_off_bpb = float(np.mean([r["bpb"] for r in c50_off]))
        out.update({
            "crash25_heal_off_bpb": c25_off_bpb,
            "crash25_heal_off_acc": float(np.mean([r["acc"] for r in c25_off])),
            "crash50_heal_off_bpb": c50_off_bpb,
            "crash50_heal_off_acc": float(np.mean([r["acc"] for r in c50_off])),
            "pure_heal25_delta_bpb": c25_bpb - c25_off_bpb,  # negative = 3D healing lowers BPB
            "pure_heal50_delta_bpb": c50_bpb - c50_off_bpb,
        })

    del model, opt, sch, best_sd
    free_cuda()
    return out


def run_single_job(task: str, variant: str, smoke: bool = False, logger: Optional[MarathonLogger] = None) -> Dict[str, Any]:
    log = logger if logger is not None else MarathonLogger()
    seeds = [42, 137] if smoke else SEEDS_8
    epochs = 2 if smoke else 40
    val_epochs = 2 if smoke else 18
    lrs = [3e-3] if smoke else LR_GRID

    m_tmp, n_p, err = build_spatial_moe_matched(variant, vocab_size=256, target_params=TARGET_PARAMS)
    amacs = m_tmp.active_macs(128)
    del m_tmp

    meta = {
        "protocol_tag": VARIANT_PROTOCOL_TAG[variant] + ("_smoke" if smoke else ""),
        "task": task,
        "variant": variant,
        "params": int(n_p),
        "param_err_pct": round(err, 4),
        "active_macs_128": int(amacs),
        "epochs": int(epochs),
        "n_seeds": len(seeds),
    }

    def _val_select() -> Dict[str, Any]:
        grid = {}
        best_lr, best_v = lrs[0], 1e9
        for lr in lrs:
            r = train_and_eval_one_seed(task, variant, seed=101, lr=lr, epochs=val_epochs, smoke=smoke, eval_test=False)
            grid[f"{lr:.0e}"] = round(float(r["val_bpb"]), 4)
            if r["val_bpb"] < best_v:
                best_v, best_lr = r["val_bpb"], lr
        return {"selected": {"lr": float(best_lr)}, "grid": grid}

    def _run_seed(s: int, val_info: Dict[str, Any]) -> Dict[str, Any]:
        return train_and_eval_one_seed(task, variant, seed=s, lr=float(val_info["selected"]["lr"]), epochs=epochs, smoke=smoke)

    return run_resumable_seeds(
        ckpt_path=ckpt_path_for(task, variant, smoke=smoke),
        meta=meta,
        seeds=seeds,
        run_one_seed_fn=_run_seed,
        val_select_fn=_val_select,
        logger=log,
        label=f"Exp39/{task}/{variant}",
    )


def run_idle_gpu_profile(smoke: bool = False, logger: Optional[MarathonLogger] = None) -> Dict[str, Any]:
    log = logger if logger is not None else MarathonLogger()
    log.log("[Exp39] Running single-process Idle-GPU timing & CUDAGraph audit...", to_stdout=True)
    out: Dict[str, Any] = {}
    sample_x = torch.randint(0, 256, (16, 128), device=DEV)
    n_iters = 5 if smoke else 25
    for v in MODELS:
        m, n_p, err = build_spatial_moe_matched(v, vocab_size=256, target_params=TARGET_PARAMS)
        m = m.to(DEV).eval()
        prof = profile_idle_gpu_model(m, sample_x, n_warmup=3, n_iters=n_iters, try_cudagraph=True)
        out[v] = {
            "params": int(n_p),
            "param_err_pct": round(err, 4),
            "active_macs_128": int(m.active_macs(128)),
            **prof,
        }
        log.log(
            f"  [Exp39-Idle] {SHORT[v]}: CG={prof['cudagraph_ms']:.3f}ms "
            f"(ok={prof['cudagraph_ok']}, diff={prof['cudagraph_max_abs_diff']}) tok/s={prof['tokens_per_sec']:.0f}",
            to_stdout=True,
        )
        del m
        free_cuda()
    return out


def aggregate_and_plot(idle_prof: Dict[str, Any], smoke: bool = False, logger: Optional[MarathonLogger] = None) -> Dict[str, Any]:
    log = logger if logger is not None else MarathonLogger()
    seeds = [42, 137] if smoke else SEEDS_8
    summary: Dict[str, Any] = {
        "experiment": "exp39_spatial_moe_self_healing",
        "protocol_tag": "exp39_v8_spatial_moe_8seed_v2" + ("_smoke" if smoke else ""),
        "target_params": TARGET_PARAMS,
        "seeds": seeds,
        "tasks": {},
        "contrasts": {},
        "idle_gpu_profile": idle_prof,
    }
    metric_keys = (
        "intact_bpb", "intact_ppl", "intact_acc",
        "norm_entropy", "gini", "dead_expert_pct",
        "crash25_bpb", "crash25_acc", "crash50_bpb", "crash50_acc",
        "delta_bpb_25", "delta_bpb_50",
        "bpb_retention_25_pct", "bpb_retention_50_pct",
        "acc_retention_25_pct", "acc_retention_50_pct",
    )
    sm5_extra = (
        "crash25_heal_off_bpb", "crash25_heal_off_acc",
        "crash50_heal_off_bpb", "crash50_heal_off_acc",
        "pure_heal25_delta_bpb", "pure_heal50_delta_bpb",
    )

    for task in TASKS:
        summary["tasks"][task] = {}
        for v in MODELS:
            d = json.loads(ckpt_path_for(task, v, smoke=smoke).read_text(encoding="utf-8"))
            rows = [d["seeds"][str(s)] for s in seeds]
            mkeys = list(metric_keys) + (list(sm5_extra) if v == "SM5_Spatial_MoE_T1000" else [])
            summary["tasks"][task][v] = {
                "meta": d["meta"],
                "val_selection": d["val_selection"],
                "metrics": {k: describe_series([r[k] for r in rows]) for k in mkeys},
                "per_seed": {str(s): d["seeds"][str(s)] for s in seeds},
            }

        def _vals(v: str, k: str) -> List[float]:
            return [summary["tasks"][task][v]["per_seed"][str(s)][k] for s in seeds]

        for mkey, margin in [
            ("intact_bpb", 0.02),
            ("crash25_bpb", 0.02),
            ("crash50_bpb", 0.02),
            ("delta_bpb_25", 0.02),
            ("delta_bpb_50", 0.02),
            ("norm_entropy", 0.03),
            ("gini", 0.03),
        ]:
            peers = [
                ("SM5_vs_SM4", "SM4_Static3D_MoE"),
                ("SM5_vs_SM3", "SM3_Switch_MoE_WithAuxLoss"),
                ("SM5_vs_SM2", "SM2_Standard_MoE_NoAuxLoss"),
            ]
            if mkey not in ("norm_entropy", "gini"):
                peers.append(("SM5_vs_SM1", "SM1_Dense_SwiGLU_Transformer"))
            fam = {lbl: paired_test_v8(_vals("SM5_Spatial_MoE_T1000", mkey), _vals(other, mkey), margin) for lbl, other in peers}
            add_holm(fam)
            summary["contrasts"][f"{task}_{mkey}"] = fam

        # Problem C: Dedicated same-checkpoint HealON vs HealOFF paired family
        same_ckpt_fam = {
            "SM5_HealON_vs_HealOFF_25": paired_test_v8(
                _vals("SM5_Spatial_MoE_T1000", "crash25_bpb"),
                _vals("SM5_Spatial_MoE_T1000", "crash25_heal_off_bpb"),
                0.02,
            ),
            "SM5_HealON_vs_HealOFF_50": paired_test_v8(
                _vals("SM5_Spatial_MoE_T1000", "crash50_bpb"),
                _vals("SM5_Spatial_MoE_T1000", "crash50_heal_off_bpb"),
                0.02,
            ),
            "SM5_HealOFF_vs_SM4_50": paired_test_v8(
                _vals("SM5_Spatial_MoE_T1000", "crash50_heal_off_bpb"),
                _vals("SM4_Static3D_MoE", "crash50_bpb"),
                0.02,
            ),
        }
        add_holm(same_ckpt_fam)
        summary["contrasts"][f"{task}_same_ckpt_healing"] = same_ckpt_fam

    out_json = RESULTS_DIR / ("smoke_exp39_spatial_moe_self_healing.json" if smoke else "exp39_spatial_moe_self_healing.json")
    atomic_write_json(out_json, summary)

    # 2x3 figure
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=300)
    colors = ["#4C72B0", "#DD8452", "#8172B3", "#CCB974", "#55A868"]
    x_pos = np.arange(len(MODELS))
    labels = [SHORT[m] for m in MODELS]
    w = 0.36

    # (a) Intact BPB
    ax = axes[0, 0]
    wt_m = [summary["tasks"]["SMA_WikiText2"][m]["metrics"]["intact_bpb"]["mean"] for m in MODELS]
    wt_s = [summary["tasks"]["SMA_WikiText2"][m]["metrics"]["intact_bpb"]["sd"] for m in MODELS]
    md_m = [summary["tasks"]["SMB_MultiDomain"][m]["metrics"]["intact_bpb"]["mean"] for m in MODELS]
    md_s = [summary["tasks"]["SMB_MultiDomain"][m]["metrics"]["intact_bpb"]["sd"] for m in MODELS]
    ax.bar(x_pos - w / 2, wt_m, w, yerr=wt_s, capsize=3, color="#4C72B0", label="WikiText-2")
    ax.bar(x_pos + w / 2, md_m, w, yerr=md_s, capsize=3, color="#55A868", label="Multi-Domain")
    ax.set_xticks(x_pos); ax.set_xticklabels(labels, fontsize=8, rotation=12)
    ax.set_ylabel("Intact Test BPB (lower better)"); ax.set_title("(a) Intact Modeling Performance (144K)")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    # (b) WikiText-2 Load Balance (shows SM4 collapse vs SM5 steric recovery cleanly!)
    ax = axes[0, 1]
    moe_models = MODELS[1:]
    xm = np.arange(len(moe_models))
    ent_m = [summary["tasks"]["SMA_WikiText2"][m]["metrics"]["norm_entropy"]["mean"] for m in moe_models]
    ent_s = [summary["tasks"]["SMA_WikiText2"][m]["metrics"]["norm_entropy"]["sd"] for m in moe_models]
    gin_m = [summary["tasks"]["SMA_WikiText2"][m]["metrics"]["gini"]["mean"] for m in moe_models]
    gin_s = [summary["tasks"]["SMA_WikiText2"][m]["metrics"]["gini"]["sd"] for m in moe_models]
    ax.bar(xm - w / 2, ent_m, w, yerr=ent_s, capsize=3, color="#55A868", label="Norm. Entropy (high=bal)")
    ax.bar(xm + w / 2, gin_m, w, yerr=gin_s, capsize=3, color="#C44E52", label="Gini Coeff. (low=bal)")
    ax.set_xticks(xm); ax.set_xticklabels([SHORT[m] for m in moe_models], fontsize=8)
    ax.set_ylim(0.0, 1.15); ax.set_ylabel("Balance Metric (0-1)")
    ax.set_title("(b) WikiText-2 Expert Load Balance (Aux-Free vs Aux)")
    ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

    # (c) WikiText-2 Expert Crash Curve (incl. dashed SM5 HealOFF same-ckpt!)
    c_pct = [0, 25, 50]
    for ax_i, (task, ttl) in [(axes[0, 2], ("SMA_WikiText2", "(c) WikiText-2 Expert Crash (+ SM5 HealON/OFF)")),
                              (axes[1, 0], ("SMB_MultiDomain", "(d) Multi-Domain Expert Crash (+ SM5 HealON/OFF)"))]:
        for ci, m in enumerate(MODELS):
            ys = [
                summary["tasks"][task][m]["metrics"]["intact_bpb"]["mean"],
                summary["tasks"][task][m]["metrics"]["crash25_bpb"]["mean"],
                summary["tasks"][task][m]["metrics"]["crash50_bpb"]["mean"],
            ]
            es = [
                summary["tasks"][task][m]["metrics"]["intact_bpb"]["sd"],
                summary["tasks"][task][m]["metrics"]["crash25_bpb"]["sd"],
                summary["tasks"][task][m]["metrics"]["crash50_bpb"]["sd"],
            ]
            lbl = "SM5 HealON" if m == "SM5_Spatial_MoE_T1000" else SHORT[m]
            ax_i.errorbar(c_pct, ys, yerr=es, marker="o", capsize=3, lw=2.0, color=colors[ci], label=lbl)
        # Overlay same-checkpoint SM5 HealOFF dashed curve!
        ys_off = [
            summary["tasks"][task]["SM5_Spatial_MoE_T1000"]["metrics"]["intact_bpb"]["mean"],
            summary["tasks"][task]["SM5_Spatial_MoE_T1000"]["metrics"]["crash25_heal_off_bpb"]["mean"],
            summary["tasks"][task]["SM5_Spatial_MoE_T1000"]["metrics"]["crash50_heal_off_bpb"]["mean"],
        ]
        es_off = [
            summary["tasks"][task]["SM5_Spatial_MoE_T1000"]["metrics"]["intact_bpb"]["sd"],
            summary["tasks"][task]["SM5_Spatial_MoE_T1000"]["metrics"]["crash25_heal_off_bpb"]["sd"],
            summary["tasks"][task]["SM5_Spatial_MoE_T1000"]["metrics"]["crash50_heal_off_bpb"]["sd"],
        ]
        ax_i.errorbar(c_pct, ys_off, yerr=es_off, marker="^", ls="--", capsize=3, lw=1.8, color="#222222", label="SM5 HealOFF (same ckpt)")
        ax_i.set_xticks(c_pct); ax_i.set_xlabel("Crashed Experts (%)"); ax_i.set_ylabel("Test BPB (lower better)")
        ax_i.set_title(ttl); ax_i.legend(fontsize=7.0); ax_i.grid(alpha=0.3)

    # (e) Speed vs 50%-Crash Survival Pareto
    ax = axes[1, 1]
    texts = []
    for ci, m in enumerate(MODELS):
        tps = idle_prof[m]["tokens_per_sec"] / 1000.0
        bpb50 = 0.5 * (
            summary["tasks"]["SMA_WikiText2"][m]["metrics"]["crash50_bpb"]["mean"]
            + summary["tasks"]["SMB_MultiDomain"][m]["metrics"]["crash50_bpb"]["mean"]
        )
        ax.scatter(tps, bpb50, s=110, color=colors[ci], edgecolor="black", zorder=4)
        texts.append(ax.text(tps, bpb50, f" {SHORT[m]}", fontsize=8.5))
    try:
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="gray", lw=0.6))
    except Exception:
        pass
    ax.set_xlabel("Idle-GPU Throughput (k tok/s)"); ax.set_ylabel("Mean 50%-Crash BPB (lower better)")
    ax.set_title("(e) Speed vs 50%-Expert-Crash Survival Pareto"); ax.margins(0.22); ax.invert_yaxis(); ax.grid(alpha=0.3)

    # (f) Same-Checkpoint Pure 3D Healing Isolation Forest Plot
    ax = axes[1, 2]
    items = [
        ("WT2 25% HealON vs OFF", summary["contrasts"]["SMA_WikiText2_same_ckpt_healing"]["SM5_HealON_vs_HealOFF_25"], -1.0),
        ("WT2 50% HealON vs OFF", summary["contrasts"]["SMA_WikiText2_same_ckpt_healing"]["SM5_HealON_vs_HealOFF_50"], -1.0),
        ("MD 25% HealON vs OFF", summary["contrasts"]["SMB_MultiDomain_same_ckpt_healing"]["SM5_HealON_vs_HealOFF_25"], -1.0),
        ("MD 50% HealON vs OFF", summary["contrasts"]["SMB_MultiDomain_same_ckpt_healing"]["SM5_HealON_vs_HealOFF_50"], -1.0),
        ("MD 50% HealOFF vs SM4", summary["contrasts"]["SMB_MultiDomain_same_ckpt_healing"]["SM5_HealOFF_vs_SM4_50"], -1.0),
        ("WT2 Entropy: SM5-SM2", summary["contrasts"]["SMA_WikiText2_norm_entropy"]["SM5_vs_SM2"], 1.0),
    ]
    yf = np.arange(len(items))
    for yi, (nm, ct, pol) in enumerate(items):
        dz = max(-5.5, min(5.5, pol * ct["cohen_dz"]))
        sig = ct["p_holm"] < 0.05
        col = "#2ca02c" if (sig and dz > 0) else ("#d62728" if (sig and dz < 0) else "#7f7f7f")
        ax.barh(yi, dz, height=0.55, color=col, alpha=0.85)
        ax.text(dz + (0.12 if dz >= 0 else -0.12), yi, f"p={ct['p_holm']:.3f}", va="center", ha="left" if dz >= 0 else "right", fontsize=7.5)
    ax.axvline(0.0, color="black", lw=1.0, ls="--")
    ax.margins(x=0.34)
    ax.set_yticks(yf); ax.set_yticklabels([x[0] for x in items], fontsize=8)
    ax.set_xlabel("Directional Cohen's d_z (+ favors 3D Healing/SM5)")
    ax.set_title("(f) Same-Ckpt Pure 3D Healing vs Steric Training")
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle("Experiment 39 (TNN-VIII v2): Spatial MoE Load Balancing & Same-Checkpoint 3D Healing Isolation (144K, 8 Seeds)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = FIGURES_DIR / ("smoke_exp39_spatial_moe_self_healing.png" if smoke else "exp39_spatial_moe_self_healing.png")
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    log.log(f"[Exp39] Saved summary {out_json.name} and figure {fig_path.name}", to_stdout=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assert-offline", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--single-job", nargs=2, metavar=("TASK", "VARIANT"))
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    if args.assert_offline:
        enable_offline_guard()
    verify_v5_cache_ready()
    log = MarathonLogger()

    if args.single_job:
        run_single_job(args.single_job[0], args.single_job[1], smoke=args.smoke, logger=log)
        return

    if not (args.run or args.plot):
        args.run = True
        args.plot = True

    if args.run:
        def _probe():
            m, _, _ = build_spatial_moe_matched("SM5_Spatial_MoE_T1000", vocab_size=256, target_params=TARGET_PARAMS)
            m = m.to(DEV)
            x = torch.randint(0, 256, (64, 128), device=DEV)
            y = torch.randint(0, 256, (64, 128), device=DEV)
            lg, aux = m(x, return_aux=True)
            (F.cross_entropy(lg.reshape(-1, 256), y.reshape(-1)) + aux).backward()
            del m

        vp = probe_single_batch_vram(_probe, vram_budget_gb=12.0, hard_max_workers=2, logger=log, label="Exp39")
        seeds = [42, 137] if args.smoke else SEEDS_8
        jobs = []
        for task in TASKS:
            for v in MODELS:
                p = ckpt_path_for(task, v, smoke=args.smoke)
                expected_tag = VARIANT_PROTOCOL_TAG[v] + ("_smoke" if args.smoke else "")
                done = False
                if p.exists():
                    try:
                        d = json.loads(p.read_text(encoding="utf-8"))
                        if d.get("meta", {}).get("protocol_tag") == expected_tag:
                            done = all(str(s) in d.get("seeds", {}) for s in seeds)
                    except Exception:
                        pass
                if not done:
                    j = ["--single-job", task, v]
                    if args.smoke:
                        j.append("--smoke")
                    jobs.append(j)
        if jobs:
            if args.smoke:
                for j in jobs:
                    run_single_job(j[1], j[2], smoke=True, logger=log)
            else:
                run_job_queue_parallel(
                    Path(__file__),
                    jobs,
                    max_workers=vp["max_workers"],
                    max_dedicated_vram_gb=12.4,
                    est_worker_vram_gb=vp["est_worker_vram_gb"],
                    logger=log,
                )
        idle_prof = run_idle_gpu_profile(smoke=args.smoke, logger=log)
        if args.plot:
            aggregate_and_plot(idle_prof, smoke=args.smoke, logger=log)
    elif args.plot:
        out_json = RESULTS_DIR / ("smoke_exp39_spatial_moe_self_healing.json" if args.smoke else "exp39_spatial_moe_self_healing.json")
        idle_prof = json.loads(out_json.read_text(encoding="utf-8")).get("idle_gpu_profile") if out_json.exists() else run_idle_gpu_profile(smoke=args.smoke, logger=log)
        aggregate_and_plot(idle_prof, smoke=args.smoke, logger=log)


if __name__ == "__main__":
    main()
