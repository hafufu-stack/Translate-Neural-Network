"""
Experiment 44 (Part IX / TNN-X):
Index-Free 3D Continuous-Field Tile Fission / Hemispheric Bisection-Fusion & NeuOS Hardware Adaptation (~64K +/- 1.0%, n=8 seeds).

Models (~64K +/- 1.0%, d_tile=32):
  - F1_FixedIndex_Dense_Baseline  : Fixed-index N=12 baseline (cannot change N at inference)
  - F2_IndexFree_SetAttn_NoCoords : Index-free shared tile cell trained on random N in {6..16} WITHOUT 3D coords/field/delays
  - F3_TileMorpho_TNN_3DField     : Index-free 3D continuous-field TileMorphoTNN g(p_i) + 4-band delay-phase + 3D steric + NeuOS

Single-checkpoint zero-retraining evaluations on UCI-HAR 9-axis sensor streams:
  1. Mitotic Fission Scaling: N=8 -> 16 -> 24 -> 32 (and edge shrink N=4) via p_i +/- delta + steric relaxation
  2. Hemispheric Physical Bisection (p_x < 0 vs >= 0) & Autonomous Two-Population Re-Fusion (differentiable SET Exp 06)
  3. NeuOS Idle-GPU Pareto Profiling across N in {4, 8, 12, 16, 24, 32} + 30% Non-Zero Bad-Tile Isolation (Rail +2.0 & Noise Storm)
"""
import argparse
import json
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
from sklearn.metrics import f1_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tnn_v8.datasets_v8 import load_uci_har_tensors, make_loader, verify_v5_cache_ready
from src.tnn_v8.parallel_runner_v8 import (
    probe_single_batch_vram,
    profile_idle_gpu_model,
    run_job_queue_parallel,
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
from src.tnn_v10.exp44_tile_morpho import (
    MODELS_44,
    SHORT_44,
    build_exp44_matched,
    fibonacci_sphere_3d,
    mitotic_fission_coords,
)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXP44_LOG = RESULTS_DIR / "exp44_tile_morpho.log"
PROTOCOL_TAG = "exp44_v10_tile_fission_neuos_v1"
TARGET_PARAMS = 64000
TRAIN_N_CHOICES = [6, 8, 10, 12, 14, 16]
FISSION_NS = [4, 8, 12, 16, 24, 32]


def ckpt_path_for(variant: str, smoke: bool = False) -> Path:
    pre = "smoke_exp44" if smoke else "exp44"
    return RESULTS_DIR / f"{pre}_{variant}.json"


@torch.no_grad()
def _eval_tile_model(
    model: torch.nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    n_tiles: int = 12,
    bisect_mode: str = "none",
    fault_mode: str = "none",
    fault_frac: float = 0.0,
    fault_seed: int = 0,
    custom_pos: Optional[torch.Tensor] = None,
    bs: int = 256,
) -> Dict[str, float]:
    model.eval()
    loader = make_loader([X, y], bs, shuffle=False)
    preds, trues = [], []
    for bi, (xb, yb) in enumerate(loader):
        xb = xb.to(DEV, non_blocking=True)
        lg = model(
            xb, n_tiles=n_tiles, bisect_mode=bisect_mode,
            fault_mode=fault_mode, fault_frac=fault_frac,
            fault_seed=fault_seed + bi * 13, custom_pos=custom_pos,
        )
        preds.append(lg.argmax(dim=-1).cpu().numpy())
        trues.append(yb.numpy())
    yp = np.concatenate(preds)
    yt = np.concatenate(trues)
    return {
        "acc": float((yp == yt).mean() * 100.0),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0) * 100.0),
    }


def train_eval_seed(variant: str, seed: int, lr: float, epochs: int, smoke: bool, eval_test: bool = True) -> Dict[str, Any]:
    set_seed(seed)
    ds = load_uci_har_tensors(normalize=True)
    X_tr, y_tr = ds["X_train"], ds["y_train"]
    X_va, y_va = ds["X_val"], ds["y_val"]
    X_te, y_te = ds["X_test"], ds["y_test"]
    if smoke:
        X_tr, y_tr = X_tr[:384], y_tr[:384]
        X_va, y_va = X_va[:192], y_va[:192]
        X_te, y_te = X_te[:256], y_te[:256]

    model, n_p, err = build_exp44_matched(variant, in_ch=9, n_classes=6, target_params=TARGET_PARAMS)
    model = model.to(DEV)
    tr_loader = make_loader([X_tr, y_tr], 128, shuffle=True, seed=seed)

    total_steps = max(1, epochs * len(tr_loader))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sch = make_cosine_warmup_scheduler(opt, total_steps=total_steps, warmup_frac=0.10, min_lr_ratio=0.05)

    rng_n = np.random.default_rng(seed * 73 + 11)
    best_val = -1.0
    best_sd = None
    val_every = max(1, epochs // 5) if not smoke else 1

    for ep in range(epochs):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
            n_cur = 12 if variant == "F1_FixedIndex_Dense_Baseline" else int(rng_n.choice(TRAIN_N_CHOICES))
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb, n_tiles=n_cur), yb)
            if not torch.isfinite(loss.detach()):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            v = _eval_tile_model(model, X_va, y_va, n_tiles=12)["acc"]
            if v >= best_val:
                best_val = v
                best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})

    out: Dict[str, Any] = {
        "seed": int(seed), "lr": float(lr), "val_acc": float(best_val),
        "params": int(n_p), "param_err_pct": round(err, 4),
    }
    if eval_test:
        # 1. Mitotic Fission & Edge Shrinkage (N=4, 8 -> 12 -> 16 -> 24 -> 32)
        base_8 = fibonacci_sphere_3d(8, device=DEV)
        fission: Dict[str, Dict[str, float]] = {}
        for nt in FISSION_NS:
            if variant == "F3_TileMorpho_TNN_3DField" and nt >= 12:
                pos_nt = mitotic_fission_coords(base_8, target_n=nt, relax_steps=8)
                res_nt = _eval_tile_model(model, X_te, y_te, n_tiles=nt, custom_pos=pos_nt)
            else:
                res_nt = _eval_tile_model(model, X_te, y_te, n_tiles=nt)
            fission[str(nt)] = res_nt
        out["fission"] = fission
        out["fission_gain_32_vs_8_acc"] = float(fission["32"]["acc"] - fission["8"]["acc"])
        out["fission_gain_32_vs_8_f1"] = float(fission["32"]["macro_f1"] - fission["8"]["macro_f1"])

        # 2. Hemispheric Physical Bisection & Autonomous Two-Population Re-Fusion (N=16 for index-free, 12 for F1)
        nt_bi = 12 if variant == "F1_FixedIndex_Dense_Baseline" else 16
        res_intact = _eval_tile_model(model, X_te, y_te, n_tiles=nt_bi, bisect_mode="none")
        res_sever = _eval_tile_model(model, X_te, y_te, n_tiles=nt_bi, bisect_mode="sever_only")
        res_refuse = _eval_tile_model(model, X_te, y_te, n_tiles=nt_bi, bisect_mode="sever_and_fuse")
        out["bisection"] = {
            "intact": res_intact,
            "severed": res_sever,
            "refused": res_refuse,
            "fusion_recovery_acc": float(res_refuse["acc"] - res_sever["acc"]),
            "fusion_recovery_f1": float(res_refuse["macro_f1"] - res_sever["macro_f1"]),
        }

        # 3. 30% Non-Zero Bad-Tile Isolation (Stuck-at-Rail +2.0 & Erratic Noise Storm N(0, 2.5^2))
        n_rep = 2 if smoke else 3
        bad_tile: Dict[str, Dict[str, float]] = {}
        for fm in ("stuck_at_rail", "erratic_noise"):
            accs, f1s = [], []
            for r in range(n_rep):
                rr = _eval_tile_model(model, X_te, y_te, n_tiles=nt_bi, fault_mode=fm, fault_frac=0.30, fault_seed=seed * 500 + r)
                accs.append(rr["acc"])
                f1s.append(rr["macro_f1"])
            bad_tile[fm] = {"acc": float(np.mean(accs)), "macro_f1": float(np.mean(f1s))}
        out["bad_tile_30"] = bad_tile
        out["mean_bad_tile_30_acc"] = float(0.5 * (bad_tile["stuck_at_rail"]["acc"] + bad_tile["erratic_noise"]["acc"]))
        out["mean_bad_tile_30_f1"] = float(0.5 * (bad_tile["stuck_at_rail"]["macro_f1"] + bad_tile["erratic_noise"]["macro_f1"]))

    del model, opt, sch, best_sd
    free_cuda()
    return out


def run_single_job(variant: str, smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    seeds = [42, 137] if smoke else SEEDS_8
    epochs = 2 if smoke else 28
    val_epochs = 2 if smoke else 12
    lrs = [3e-3] if smoke else [1e-3, 3e-3, 1e-2]

    m_tmp, n_p, err = build_exp44_matched(variant, in_ch=9, n_classes=6, target_params=TARGET_PARAMS)
    del m_tmp
    meta = {
        "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
        "variant": variant, "params": int(n_p), "param_err_pct": round(err, 4),
        "epochs": int(epochs), "n_seeds": len(seeds),
    }

    def _val_select() -> Dict[str, Any]:
        grid = {}
        best_lr, best_v = lrs[0], -1.0
        for lr in lrs:
            r = train_eval_seed(variant, seed=101, lr=lr, epochs=val_epochs, smoke=smoke, eval_test=False)
            grid[f"{lr:.0e}"] = round(float(r["val_acc"]), 4)
            if r["val_acc"] > best_v:
                best_v, best_lr = r["val_acc"], lr
        return {"selected": {"lr": float(best_lr)}, "grid": grid}

    def _run_seed(s: int, val_info: Dict[str, Any]) -> Dict[str, Any]:
        return train_eval_seed(variant, seed=s, lr=float(val_info["selected"]["lr"]), epochs=epochs, smoke=smoke)

    return run_resumable_seeds(
        ckpt_path_for(variant, smoke=smoke), meta, seeds, _run_seed, _val_select,
        logger=logger, label=f"Exp44/{variant}",
    )


def run_idle_gpu_neuos_probe(smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    """NeuOS Hardware Self-Diagnosis: Idle-GPU CUDA Graph latency/throughput/VRAM sweep across N=4..32."""
    logger.log("[Exp44] Running single-process Idle-GPU NeuOS self-diagnosis across N=4..32...", to_stdout=True)
    n_it = 5 if smoke else 25
    sample_x = torch.randn(64, 128, 9, device=DEV)
    out: Dict[str, Any] = {}
    for v in MODELS_44:
        m, np_, err = build_exp44_matched(v, in_ch=9, n_classes=6, target_params=TARGET_PARAMS)
        m = m.to(DEV).eval()
        ns_to_prof = [12] if v == "F1_FixedIndex_Dense_Baseline" else FISSION_NS
        per_n = {}
        for nt in ns_to_prof:
            prof = profile_idle_gpu_model(
                m, sample_x,
                forward_fn=lambda mod, x, n=nt: mod(x, n_tiles=n),
                n_warmup=3, n_iters=n_it, try_cudagraph=True,
            )
            per_n[str(nt)] = prof
            logger.log(
                f"  [Exp44-NeuOS] {SHORT_44[v]} N={nt:2d}: CG={prof['cudagraph_ms']:.3f}ms "
                f"(ok={prof['cudagraph_ok']}, diff={prof['cudagraph_max_abs_diff']}) vram={prof['peak_vram_mb']:.1f}MB",
                to_stdout=True,
            )
        out[v] = {"params": int(np_), "param_err_pct": round(err, 4), "per_n": per_n}
        del m
        free_cuda()
    return out


def aggregate_and_plot(idle_prof: Dict[str, Any], smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    seeds = [42, 137] if smoke else SEEDS_8
    summary: Dict[str, Any] = {
        "experiment": "exp44_tile_fission_fusion_neuos",
        "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
        "target_params": TARGET_PARAMS,
        "seeds": seeds,
        "models": {},
        "contrasts": {},
        "idle_gpu_neuos_profile": idle_prof,
    }

    for v in MODELS_44:
        d = json.loads(ckpt_path_for(v, smoke=smoke).read_text(encoding="utf-8"))
        rows = [d["seeds"][str(s)] for s in seeds]
        ms = {
            "fission": {
                str(nt): {
                    "acc": describe_series([r["fission"][str(nt)]["acc"] for r in rows]),
                    "macro_f1": describe_series([r["fission"][str(nt)]["macro_f1"] for r in rows]),
                }
                for nt in FISSION_NS
            },
            "fission_gain_32_vs_8_acc": describe_series([r["fission_gain_32_vs_8_acc"] for r in rows]),
            "fission_gain_32_vs_8_f1": describe_series([r["fission_gain_32_vs_8_f1"] for r in rows]),
            "bisection_intact_acc": describe_series([r["bisection"]["intact"]["acc"] for r in rows]),
            "bisection_severed_acc": describe_series([r["bisection"]["severed"]["acc"] for r in rows]),
            "bisection_refused_acc": describe_series([r["bisection"]["refused"]["acc"] for r in rows]),
            "bisection_recovery_acc": describe_series([r["bisection"]["fusion_recovery_acc"] for r in rows]),
            "bad_tile_rail30_acc": describe_series([r["bad_tile_30"]["stuck_at_rail"]["acc"] for r in rows]),
            "bad_tile_rail30_f1": describe_series([r["bad_tile_30"]["stuck_at_rail"]["macro_f1"] for r in rows]),
            "bad_tile_noise30_acc": describe_series([r["bad_tile_30"]["erratic_noise"]["acc"] for r in rows]),
            "bad_tile_noise30_f1": describe_series([r["bad_tile_30"]["erratic_noise"]["macro_f1"] for r in rows]),
            "mean_bad_tile_30_acc": describe_series([r["mean_bad_tile_30_acc"] for r in rows]),
            "mean_bad_tile_30_f1": describe_series([r["mean_bad_tile_30_f1"] for r in rows]),
        }
        summary["models"][v] = {
            "meta": d["meta"], "val_selection": d["val_selection"], "metrics": ms,
            "per_seed": {str(s): d["seeds"][str(s)] for s in seeds},
        }

    def _v44(v: str, fn) -> List[float]:
        return [fn(summary["models"][v]["per_seed"][str(s)]) for s in seeds]

    contrasts = {
        "fission_N32_acc": {
            "F3_vs_F2": paired_test_v8(_v44("F3_TileMorpho_TNN_3DField", lambda r: r["fission"]["32"]["acc"]), _v44("F2_IndexFree_SetAttn_NoCoords", lambda r: r["fission"]["32"]["acc"]), 1.0),
            "F3_vs_F1": paired_test_v8(_v44("F3_TileMorpho_TNN_3DField", lambda r: r["fission"]["32"]["acc"]), _v44("F1_FixedIndex_Dense_Baseline", lambda r: r["fission"]["12"]["acc"]), 1.0),
            "F3_N32_vs_N8": paired_test_v8(_v44("F3_TileMorpho_TNN_3DField", lambda r: r["fission"]["32"]["acc"]), _v44("F3_TileMorpho_TNN_3DField", lambda r: r["fission"]["8"]["acc"]), 1.0),
        },
        "bisection_refused_acc": {
            "F3_vs_F2": paired_test_v8(_v44("F3_TileMorpho_TNN_3DField", lambda r: r["bisection"]["refused"]["acc"]), _v44("F2_IndexFree_SetAttn_NoCoords", lambda r: r["bisection"]["refused"]["acc"]), 1.0),
            "F3_vs_F1": paired_test_v8(_v44("F3_TileMorpho_TNN_3DField", lambda r: r["bisection"]["refused"]["acc"]), _v44("F1_FixedIndex_Dense_Baseline", lambda r: r["bisection"]["refused"]["acc"]), 1.0),
            "F3_Refused_vs_Severed": paired_test_v8(_v44("F3_TileMorpho_TNN_3DField", lambda r: r["bisection"]["refused"]["acc"]), _v44("F3_TileMorpho_TNN_3DField", lambda r: r["bisection"]["severed"]["acc"]), 1.0),
        },
        "bad_tile_30_macro_f1": {
            "F3_vs_F2_Mean": paired_test_v8(_v44("F3_TileMorpho_TNN_3DField", lambda r: r["mean_bad_tile_30_f1"]), _v44("F2_IndexFree_SetAttn_NoCoords", lambda r: r["mean_bad_tile_30_f1"]), 1.0),
            "F3_vs_F1_Mean": paired_test_v8(_v44("F3_TileMorpho_TNN_3DField", lambda r: r["mean_bad_tile_30_f1"]), _v44("F1_FixedIndex_Dense_Baseline", lambda r: r["mean_bad_tile_30_f1"]), 1.0),
            "F3_vs_F1_Rail": paired_test_v8(_v44("F3_TileMorpho_TNN_3DField", lambda r: r["bad_tile_30"]["stuck_at_rail"]["macro_f1"]), _v44("F1_FixedIndex_Dense_Baseline", lambda r: r["bad_tile_30"]["stuck_at_rail"]["macro_f1"]), 1.0),
            "F3_vs_F1_Noise": paired_test_v8(_v44("F3_TileMorpho_TNN_3DField", lambda r: r["bad_tile_30"]["erratic_noise"]["macro_f1"]), _v44("F1_FixedIndex_Dense_Baseline", lambda r: r["bad_tile_30"]["erratic_noise"]["macro_f1"]), 1.0),
        },
    }
    for fam in contrasts.values():
        add_holm(fam)
    summary["contrasts"] = contrasts

    # NeuOS Dynamic Budget Selector (picks highest-accuracy N* within latency budget on single binary F3)
    budgets_ms = [0.8, 1.5, 2.5, 4.0, 10.0, 1e9]
    budget_sel = {}
    f3_prof = idle_prof["F3_TileMorpho_TNN_3DField"]["per_n"]
    f3_fiss = summary["models"]["F3_TileMorpho_TNN_3DField"]["metrics"]["fission"]
    for b_ms in budgets_ms:
        lbl = "unconstrained" if b_ms > 1e6 else f"le_{b_ms:.1f}ms"
        feasible = [nt for nt in FISSION_NS if float(f3_prof[str(nt)]["cudagraph_ms"]) <= b_ms]
        if feasible:
            best_nt = max(feasible, key=lambda nt: float(f3_fiss[str(nt)]["acc"]["mean"]))
            budget_sel[lbl] = {
                "selected_N": int(best_nt),
                "cudagraph_ms": float(f3_prof[str(best_nt)]["cudagraph_ms"]),
                "tokens_per_sec": float(f3_prof[str(best_nt)]["tokens_per_sec"]),
                "acc_mean": float(f3_fiss[str(best_nt)]["acc"]["mean"]),
                "macro_f1_mean": float(f3_fiss[str(best_nt)]["macro_f1"]["mean"]),
            }
        else:
            min_nt = min(FISSION_NS, key=lambda nt: float(f3_prof[str(nt)]["cudagraph_ms"]))
            budget_sel[lbl] = {
                "selected_N": int(min_nt),
                "feasible": False,
                "min_available_ms": float(f3_prof[str(min_nt)]["cudagraph_ms"]),
                "acc_mean": float(f3_fiss[str(min_nt)]["acc"]["mean"]),
            }
    summary["neuos_budget_selector"] = budget_sel

    out_json = RESULTS_DIR / ("smoke_exp44_tile_fission_fusion_neuos.json" if smoke else "exp44_tile_fission_fusion_neuos.json")
    atomic_write_json(out_json, summary)

    # 6-Panel (2x3) Figure
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.6), dpi=300)
    cols = ["#4C72B0", "#DD8452", "#55A868"]

    # (a) Mitotic Fission Scaling (Acc across N=4..32)
    ax = axes[0, 0]
    for ci, v in enumerate(MODELS_44):
        if v == "F1_FixedIndex_Dense_Baseline":
            y12 = summary["models"][v]["metrics"]["fission"]["12"]["acc"]["mean"]
            ax.axhline(y12, color=cols[ci], ls=":", lw=2.0, label=f"{SHORT_44[v]} (fixed N=12)")
        else:
            ys = [summary["models"][v]["metrics"]["fission"][str(nt)]["acc"]["mean"] for nt in FISSION_NS]
            es = [summary["models"][v]["metrics"]["fission"][str(nt)]["acc"]["sd"] for nt in FISSION_NS]
            ax.errorbar(FISSION_NS, ys, yerr=es, marker="o", capsize=3, lw=2.0, color=cols[ci], label=SHORT_44[v])
    ax.axvspan(6, 16, color="gray", alpha=0.10, label="Train N range [6..16]")
    ax.set_xticks(FISSION_NS); ax.set_xlabel("Runtime Tile Population N (Zero Retraining)")
    ax.set_ylabel("UCI-HAR Test Accuracy (%)"); ax.set_title("(a) Mitotic Fission Scaling (N=4..32)")
    ax.legend(fontsize=7.5, loc="lower right"); ax.grid(alpha=0.3)

    # (b) Hemispheric Bisection & Autonomous Re-Fusion
    ax = axes[0, 1]
    xp = np.arange(len(MODELS_44))
    w = 0.26
    for si, (sk, sl, sc) in enumerate([("bisection_intact_acc", "Intact", "#4C72B0"), ("bisection_severed_acc", "Bisected", "#C44E52"), ("bisection_refused_acc", "Re-Fused", "#55A868")]):
        ys = [summary["models"][v]["metrics"][sk]["mean"] for v in MODELS_44]
        es = [summary["models"][v]["metrics"][sk]["sd"] for v in MODELS_44]
        ax.bar(xp + (si - 1) * w, ys, w, yerr=es, capsize=2.5, color=sc, label=sl)
    ax.set_xticks(xp); ax.set_xticklabels([SHORT_44[v] for v in MODELS_44], fontsize=8.5)
    ax.set_ylabel("Test Accuracy (%)"); ax.set_ylim(0, 108)
    ax.set_title("(b) Hemispheric Bisection & Two-Population Re-Fusion")
    ax.legend(fontsize=7.8, loc="lower right"); ax.grid(axis="y", alpha=0.3)

    # (c) 30% Non-Zero Bad-Tile Isolation (Macro-F1)
    ax = axes[0, 2]
    for si, (sk, sl, sc) in enumerate([("bad_tile_rail30_f1", "30% Rail (+2.0)", "#DD8452"), ("bad_tile_noise30_f1", "30% Noise N(0,2.5)", "#C44E52")]):
        ys = [summary["models"][v]["metrics"][sk]["mean"] for v in MODELS_44]
        es = [summary["models"][v]["metrics"][sk]["sd"] for v in MODELS_44]
        ax.bar(xp + (si - 0.5) * 0.34, ys, 0.34, yerr=es, capsize=3, color=sc, label=sl)
    ax.set_xticks(xp); ax.set_xticklabels([SHORT_44[v] for v in MODELS_44], fontsize=8.5)
    ax.set_ylabel("Macro-F1 (%)"); ax.set_ylim(0, 108)
    ax.set_title("(c) NeuOS 30% Non-Zero Bad-Tile Isolation")
    ax.legend(fontsize=7.8, loc="lower left"); ax.grid(axis="y", alpha=0.3)

    # (d) NeuOS Hardware Self-Diagnosis: CUDA Graph Latency vs Tile Count N
    ax = axes[1, 0]
    for ci, v in enumerate(MODELS_44):
        if v == "F1_FixedIndex_Dense_Baseline":
            lat = idle_prof[v]["per_n"]["12"]["cudagraph_ms"]
            ax.scatter([12], [lat], s=100, marker="X", color=cols[ci], label=f"{SHORT_44[v]} (N=12)")
        else:
            ys = [idle_prof[v]["per_n"][str(nt)]["cudagraph_ms"] for nt in FISSION_NS]
            ax.plot(FISSION_NS, ys, marker="s", lw=2.0, color=cols[ci], label=SHORT_44[v])
    ax.set_xticks(FISSION_NS); ax.set_xlabel("Runtime Tile Population N")
    ax.set_ylabel("Idle-GPU CUDAGraph Latency (ms/batch=64)")
    ax.set_title("(d) NeuOS Self-Diagnosis: Latency vs N")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (e) NeuOS Latency-Accuracy Dynamic Resource Pareto (single binary F3 across N=4..32)
    ax = axes[1, 1]
    texts = []
    for ci, v in enumerate(["F2_IndexFree_SetAttn_NoCoords", "F3_TileMorpho_TNN_3DField"], start=1):
        lats = [idle_prof[v]["per_n"][str(nt)]["cudagraph_ms"] for nt in FISSION_NS]
        accs = [summary["models"][v]["metrics"]["fission"][str(nt)]["acc"]["mean"] for nt in FISSION_NS]
        ax.plot(lats, accs, marker="o", lw=2.0, color=cols[ci], label=SHORT_44[v])
        if v == "F3_TileMorpho_TNN_3DField":
            for nt, lx, ay in zip(FISSION_NS, lats, accs):
                texts.append(ax.text(lx, ay, f" N={nt}", fontsize=7.8, color=cols[ci]))
    f1_lat = idle_prof["F1_FixedIndex_Dense_Baseline"]["per_n"]["12"]["cudagraph_ms"]
    f1_acc = summary["models"]["F1_FixedIndex_Dense_Baseline"]["metrics"]["fission"]["12"]["acc"]["mean"]
    ax.scatter([f1_lat], [f1_acc], s=110, marker="X", color=cols[0], edgecolor="black", zorder=5, label="F1 FixedIdx")
    try:
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="gray", lw=0.5))
    except Exception:
        pass
    ax.set_xlabel("Idle-GPU CUDAGraph Latency (ms)"); ax.set_ylabel("UCI-HAR Accuracy (%)")
    ax.set_title("(e) Single-Binary Dynamic Resource Pareto")
    ax.legend(fontsize=7.8, loc="lower right"); ax.margins(0.18); ax.grid(alpha=0.3)

    # (f) Paired Holm-Adjusted Effect Sizes
    ax = axes[1, 2]
    items = [
        ("Fission N=32: F3-F2", summary["contrasts"]["fission_N32_acc"]["F3_vs_F2"]),
        ("Fission F3: N=32-N=8", summary["contrasts"]["fission_N32_acc"]["F3_N32_vs_N8"]),
        ("Re-Fuse: F3-F2", summary["contrasts"]["bisection_refused_acc"]["F3_vs_F2"]),
        ("F3: ReFuse-Severed", summary["contrasts"]["bisection_refused_acc"]["F3_Refused_vs_Severed"]),
        ("BadTile30 F1: F3-F2", summary["contrasts"]["bad_tile_30_macro_f1"]["F3_vs_F2_Mean"]),
        ("BadTile30 F1: F3-F1", summary["contrasts"]["bad_tile_30_macro_f1"]["F3_vs_F1_Mean"]),
    ]
    yf = np.arange(len(items))
    for yi, (lbl, ct) in enumerate(items):
        dz = max(-6.0, min(6.0, ct["cohen_dz"]))
        sig = ct["p_holm"] < 0.05
        col = "#2ca02c" if (sig and dz > 0) else ("#d62728" if (sig and dz < 0) else "#7f7f7f")
        ax.barh(yi, dz, height=0.56, color=col, alpha=0.86)
        ax.text(dz + (0.12 if dz >= 0 else -0.12), yi, f"p={ct['p_holm']:.3f}", va="center", ha="left" if dz >= 0 else "right", fontsize=7.4)
    ax.axvline(0.0, color="black", lw=1.0, ls="--"); ax.margins(x=0.32)
    ax.set_yticks(yf); ax.set_yticklabels([x[0] for x in items], fontsize=7.8)
    ax.set_xlabel("Paired Cohen's d_z (+ favors F3 Tile3D)")
    ax.set_title("(f) Exp 44 Holm-Adjusted Contrasts")
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle("Experiment 44 (TNN-X / NeuOS): Index-Free 3D Continuous-Field Tile Fission, Bisection-Fusion & Bad-Tile Isolation (64K, 8 Seeds)", fontsize=11.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    stem = "smoke_exp44_tile_fission_fusion_neuos" if smoke else "exp44_tile_fission_fusion_neuos"
    fig.savefig(FIGURES_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIGURES_DIR / f"{stem}.pdf")
    plt.close(fig)
    logger.log(f"[Exp44] Saved {out_json.name} and {stem}.png/.pdf", to_stdout=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assert-offline", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--single-job", nargs=1, metavar=("VARIANT",))
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    if args.assert_offline:
        enable_offline_guard()
    verify_v5_cache_ready()
    log = MarathonLogger(EXP44_LOG)

    if args.single_job:
        run_single_job(args.single_job[0], smoke=args.smoke, logger=log)
        return

    if not (args.run or args.plot):
        args.run = True
        args.plot = True

    if args.run:
        def _probe():
            m, _, _ = build_exp44_matched("F3_TileMorpho_TNN_3DField", 9, 6, target_params=TARGET_PARAMS)
            m = m.to(DEV)
            xb = torch.randn(128, 128, 9, device=DEV)
            yb = torch.randint(0, 6, (128,), device=DEV)
            F.cross_entropy(m(xb, n_tiles=16), yb).backward()
            del m

        vinfo = probe_single_batch_vram(_probe, vram_budget_gb=12.0, hard_max_workers=2, logger=log, label="Exp44")
        seeds = [42, 137] if args.smoke else SEEDS_8
        jobs = []
        for v in MODELS_44:
            p = ckpt_path_for(v, smoke=args.smoke)
            done = False
            if p.exists():
                try:
                    d = json.loads(p.read_text(encoding="utf-8"))
                    done = d.get("meta", {}).get("protocol_tag") == (PROTOCOL_TAG + ("_smoke" if args.smoke else "")) and len(d.get("seeds", {})) >= len(seeds)
                except Exception:
                    pass
            if not done:
                jobs.append(["--single-job", v] + (["--smoke"] if args.smoke else []))
        if jobs:
            run_job_queue_parallel(
                Path(__file__), jobs, max_workers=vinfo["max_workers"],
                max_dedicated_vram_gb=12.4, est_worker_vram_gb=vinfo["est_worker_vram_gb"], logger=log,
            )

    if args.plot:
        free_cuda()
        idle_prof = run_idle_gpu_neuos_probe(smoke=args.smoke, logger=log)
        aggregate_and_plot(idle_prof, smoke=args.smoke, logger=log)


if __name__ == "__main__":
    main()
