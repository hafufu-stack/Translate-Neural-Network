"""
Experiment 45 (Part IX / TNN-X):
3D Tile Coordinates as Slow Structural Memory (192 Bytes) for Label-Free Online Adaptation
on Unseen UCI-HAR Subjects under Unknown Hardware Mounting Rotation & Gain/Offset Drift (~24K +/- 1.0%, n=10 seeds).

Strict Timescale Separation & Exact Byte-Matched Slow State (16x3 = 48 float32 = 192 bytes):
  - Fast hidden state h is STRICTLY reset to 0 at every window start w = 1..20.
  - ZERO test labels are ever exposed; adaptation minimizes unsupervised prediction entropy +
    temporal sub-crop consistency + anchor regularization (+ 3D steric repulsion for S4) on ONLY
    the 192-byte slow state while all model weights remain frozen.
  - Models:
      1. S1_FrozenCoord_Reset          : Same trained S4 checkpoint with zero carry-over (adapt=False)
      2. S2_SlowVector_GRU_MatchedBytes: Multi-tap GRU carrying 48-float (192 B) slow latent vector
      3. S3_SlowSlot_SetAttn_NoSpace   : Coordinate-free SetAttn carrying 16x3 (192 B) abstract slots
      4. S4_SlowCoord_TileTNN          : 3D Continuous-Field TileTNN carrying ONLY 3D coords p_i (192 B)
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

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
    SEEDS_10,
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
from src.tnn_v10.exp45_slow_coord_adapt import (
    MODELS_45,
    SHORT_45,
    SLOW_STATE_BYTES,
    build_exp45_matched,
    build_unseen_subject_episodes,
    run_unsupervised_episode_adaptation,
)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXP45_LOG = RESULTS_DIR / "exp45_slow_coord_adapt.log"
PROTOCOL_TAG = "exp45_v10_slow_coord_adapt_v1"
TARGET_PARAMS = 24000
TRAIN_MODELS_45 = [
    "S2_SlowVector_GRU_MatchedBytes",
    "S3_SlowSlot_SetAttn_NoSpace",
    "S4_SlowCoord_TileTNN",
]


def ckpt_path_for(variant: str, smoke: bool = False) -> Path:
    pre = "smoke_exp45" if smoke else "exp45"
    return RESULTS_DIR / f"{pre}_{variant}.json"


@torch.no_grad()
def _eval_clean(model: torch.nn.Module, X: torch.Tensor, y: torch.Tensor, bs: int = 256) -> Dict[str, float]:
    model.eval()
    loader = make_loader([X, y], bs, shuffle=False)
    preds, trues = [], []
    for xb, yb in loader:
        xb = xb.to(DEV, non_blocking=True)
        preds.append(model(xb).argmax(dim=-1).cpu().numpy())
        trues.append(yb.numpy())
    yp = np.concatenate(preds)
    yt = np.concatenate(trues)
    return {
        "acc": float((yp == yt).mean() * 100.0),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0) * 100.0),
    }


def train_model_seed(
    variant: str,
    seed: int,
    lr: float,
    epochs: int,
    smoke: bool,
) -> Dict[str, Any]:
    set_seed(seed)
    ds = load_uci_har_tensors(normalize=True)
    X_tr, y_tr = ds["X_train"], ds["y_train"]
    X_va, y_va = ds["X_val"], ds["y_val"]
    X_te, y_te = ds["X_test"], ds["y_test"]
    if smoke:
        X_tr, y_tr = X_tr[:384], y_tr[:384]
        X_va, y_va = X_va[:192], y_va[:192]
        X_te, y_te = X_te[:256], y_te[:256]

    model, n_p, err = build_exp45_matched(variant, in_ch=9, n_classes=6, target_params=TARGET_PARAMS)
    model = model.to(DEV)
    tr_loader = make_loader([X_tr, y_tr], 128, shuffle=True, seed=seed)

    total_steps = max(1, epochs * len(tr_loader))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sch = make_cosine_warmup_scheduler(opt, total_steps=total_steps, warmup_frac=0.10, min_lr_ratio=0.05)

    best_val = -1.0
    best_sd = None
    val_every = max(1, epochs // 5) if not smoke else 1
    for ep in range(epochs):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            if not torch.isfinite(loss.detach()):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            v = _eval_clean(model, X_va, y_va)["acc"]
            if v >= best_val:
                best_val = v
                best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})
    clean_te = _eval_clean(model, X_te, y_te)
    return {
        "model": model,
        "params": int(n_p),
        "param_err_pct": round(err, 4),
        "val_acc": float(best_val),
        "clean_test_acc": float(clean_te["acc"]),
        "clean_test_f1": float(clean_te["macro_f1"]),
    }


def train_eval_seed(
    variant: str,
    seed: int,
    lr: float,
    adapt_lr: float,
    epochs: int,
    smoke: bool,
) -> Dict[str, Any]:
    res = train_model_seed(variant, seed=seed, lr=lr, epochs=epochs, smoke=smoke)
    model = res["model"]
    use_steric = variant == "S4_SlowCoord_TileTNN"

    ep_data = build_unseen_subject_episodes(
        n_windows=20,
        max_episodes=12 if smoke else 45,
        seed=9500 + seed,
        split="test",
    )
    eval_frozen = run_unsupervised_episode_adaptation(
        model, ep_data["X_ep"], ep_data["y_ep"],
        adapt=False, use_steric=False, adapt_lr=adapt_lr, adapt_steps=2, device=DEV,
    )
    eval_adapt = run_unsupervised_episode_adaptation(
        model, ep_data["X_ep"], ep_data["y_ep"],
        adapt=True, use_steric=use_steric, adapt_lr=adapt_lr, adapt_steps=2, device=DEV,
    )

    out = {
        "seed": int(seed),
        "lr": float(lr),
        "adapt_lr": float(adapt_lr),
        "params": res["params"],
        "param_err_pct": res["param_err_pct"],
        "slow_state_bytes": int(model.slow_state_bytes()),
        "val_acc": res["val_acc"],
        "clean_test_acc": res["clean_test_acc"],
        "clean_test_f1": res["clean_test_f1"],
        "n_episodes": int(ep_data["n_episodes"]),
        "frozen": eval_frozen,
        "adapted": eval_adapt,
    }
    del model
    free_cuda()
    return out


def run_single_job(variant: str, smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    seeds = [42, 137] if smoke else SEEDS_10
    epochs = 2 if smoke else 26
    val_epochs = 2 if smoke else 12
    lrs = [3e-3] if smoke else [1e-3, 3e-3, 1e-2]
    adapt_lrs = [0.15] if smoke else [0.06, 0.16, 0.35]

    m_tmp, n_p, err = build_exp45_matched(variant, in_ch=9, n_classes=6, target_params=TARGET_PARAMS)
    sb = int(m_tmp.slow_state_bytes())
    del m_tmp
    meta = {
        "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
        "variant": variant,
        "params": int(n_p),
        "param_err_pct": round(err, 4),
        "slow_state_bytes": sb,
        "epochs": int(epochs),
        "n_seeds": len(seeds),
    }

    def _val_select() -> Dict[str, Any]:
        # 1. Select training lr on clean X_val (subjects 27-30, completely disjoint from X_test)
        lr_grid = {}
        best_lr, best_v = lrs[0], -1.0
        best_model = None
        for lr in lrs:
            r = train_model_seed(variant, seed=101, lr=lr, epochs=val_epochs, smoke=smoke)
            lr_grid[f"{lr:.0e}"] = round(float(r["val_acc"]), 4)
            if r["val_acc"] > best_v:
                if best_model is not None:
                    del best_model
                best_v, best_lr, best_model = r["val_acc"], lr, r["model"]
            else:
                del r["model"]
            free_cuda()

        # 2. Select unsupervised adapt_lr on drifted validation-subject episodes (zero test leakage!)
        val_ep = build_unseen_subject_episodes(
            n_windows=20, max_episodes=8 if smoke else 16, seed=9400, split="val",
        )
        use_steric = variant == "S4_SlowCoord_TileTNN"
        alr_grid = {}
        best_alr, best_ep_sc = adapt_lrs[0], -1e9
        for alr in adapt_lrs:
            ev = run_unsupervised_episode_adaptation(
                best_model, val_ep["X_ep"], val_ep["y_ep"],
                adapt=True, use_steric=use_steric, adapt_lr=alr, adapt_steps=2, device=DEV,
            )
            sc = float(ev["mean_all_acc"] + 0.5 * ev["delta_tail3_w1_acc"])
            alr_grid[f"{alr:.2f}"] = {
                "mean_all_acc": round(float(ev["mean_all_acc"]), 3),
                "delta_tail3_w1_acc": round(float(ev["delta_tail3_w1_acc"]), 3),
                "score": round(sc, 3),
            }
            if sc > best_ep_sc:
                best_ep_sc, best_alr = sc, alr

        del best_model
        free_cuda()
        return {
            "selected": {"lr": float(best_lr), "adapt_lr": float(best_alr)},
            "lr_grid": lr_grid,
            "adapt_lr_grid": alr_grid,
        }

    def _run_seed(s: int, val_info: Dict[str, Any]) -> Dict[str, Any]:
        return train_eval_seed(
            variant,
            seed=s,
            lr=float(val_info["selected"]["lr"]),
            adapt_lr=float(val_info["selected"]["adapt_lr"]),
            epochs=epochs,
            smoke=smoke,
        )

    return run_resumable_seeds(
        ckpt_path_for(variant, smoke=smoke), meta, seeds, _run_seed, _val_select,
        logger=logger, label=f"Exp45/{variant}",
    )


def run_idle_gpu_profile(smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    logger.log("[Exp45] Running single-process Idle-GPU & CUDA Graph audit for S2/S3/S4...", to_stdout=True)
    n_it = 5 if smoke else 25
    sample_x = torch.randn(64, 128, 9, device=DEV)
    out: Dict[str, Any] = {}
    for v in TRAIN_MODELS_45:
        m, np_, err = build_exp45_matched(v, in_ch=9, n_classes=6, target_params=TARGET_PARAMS)
        m = m.to(DEV).eval()
        s_init = m.get_init_slow_state(64, DEV)
        prof = profile_idle_gpu_model(
            m, sample_x,
            forward_fn=lambda mod, x, st=s_init: mod(x, slow_state=st),
            n_warmup=3, n_iters=n_it, try_cudagraph=True,
        )
        out[v] = {
            "params": int(np_),
            "param_err_pct": round(err, 4),
            "slow_state_bytes": int(m.slow_state_bytes()),
            **prof,
        }
        logger.log(
            f"  [Exp45-Idle] {SHORT_45[v]}: slow={m.slow_state_bytes()}B "
            f"CG={prof['cudagraph_ms']:.3f}ms (ok={prof['cudagraph_ok']}, diff={prof['cudagraph_max_abs_diff']})",
            to_stdout=True,
        )
        del m
        free_cuda()
    return out


def aggregate_and_plot(idle_prof: Dict[str, Any], smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    seeds = [42, 137] if smoke else SEEDS_10
    raw_loaded = {
        v: json.loads(ckpt_path_for(v, smoke=smoke).read_text(encoding="utf-8"))
        for v in TRAIN_MODELS_45
    }

    summary: Dict[str, Any] = {
        "experiment": "exp45_slow_coordinate_adaptation",
        "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
        "target_params": TARGET_PARAMS,
        "slow_state_bytes": SLOW_STATE_BYTES,
        "seeds": seeds,
        "models": {},
        "contrasts": {},
        "idle_gpu_profile": idle_prof,
    }

    def _pack_condition(name: str, src_variant: str, mode_key: str) -> Dict[str, Any]:
        d = raw_loaded[src_variant]
        rows = [d["seeds"][str(s)] for s in seeds]
        evals = [r[mode_key] for r in rows]
        acc_mat = np.array([e["win_acc"] for e in evals], dtype=np.float64)
        f1_mat = np.array([e["win_f1"] for e in evals], dtype=np.float64)
        ent_mat = np.array([e["win_ent"] for e in evals], dtype=np.float64)
        drf_mat = np.array([e["drift_norm"] for e in evals], dtype=np.float64)
        n_s = len(evals)
        sd_div = 1 if n_s > 1 else 0
        ms = {
            "clean_test_acc": describe_series([r["clean_test_acc"] for r in rows]),
            "clean_test_f1": describe_series([r["clean_test_f1"] for r in rows]),
            "w1_acc": describe_series([e["w1_acc"] for e in evals]),
            "w20_acc": describe_series([e["w20_acc"] for e in evals]),
            "w18_20_mean_acc": describe_series([e["w18_20_mean_acc"] for e in evals]),
            "delta_w20_w1_acc": describe_series([e["delta_w20_w1_acc"] for e in evals]),
            "delta_tail3_w1_acc": describe_series([e["delta_tail3_w1_acc"] for e in evals]),
            "mean_all_acc": describe_series([e["mean_all_acc"] for e in evals]),
            "acc_slope": describe_series([e["acc_slope"] for e in evals]),
            "w1_f1": describe_series([e["w1_f1"] for e in evals]),
            "w20_f1": describe_series([e["w20_f1"] for e in evals]),
            "delta_w20_w1_f1": describe_series([e["delta_w20_w1_f1"] for e in evals]),
            "delta_tail3_w1_f1": describe_series([e["delta_tail3_w1_f1"] for e in evals]),
            "mean_all_f1": describe_series([e["mean_all_f1"] for e in evals]),
            "f1_slope": describe_series([e["f1_slope"] for e in evals]),
            "curve_acc_mean": [round(float(x), 3) for x in acc_mat.mean(axis=0)],
            "curve_acc_sd": [round(float(x), 3) for x in (acc_mat.std(axis=0, ddof=sd_div))],
            "curve_f1_mean": [round(float(x), 3) for x in f1_mat.mean(axis=0)],
            "curve_f1_sd": [round(float(x), 3) for x in (f1_mat.std(axis=0, ddof=sd_div))],
            "curve_ent_mean": [round(float(x), 4) for x in ent_mat.mean(axis=0)],
            "curve_drift_mean": [round(float(x), 4) for x in drf_mat.mean(axis=0)],
        }
        return {
            "meta": {
                **d["meta"],
                "variant": name,
                "source_checkpoint": src_variant,
                "adapt_enabled": bool(mode_key == "adapted"),
                "carried_bytes": 0 if mode_key == "frozen" else SLOW_STATE_BYTES,
            },
            "val_selection": d["val_selection"],
            "metrics": ms,
            "per_seed": {str(s): d["seeds"][str(s)][mode_key] for s in seeds},
        }

    # Pack all 4 canonical conditions (S1 uses exact same S4 checkpoint with adapt=False!)
    summary["models"]["S1_FrozenCoord_Reset"] = _pack_condition("S1_FrozenCoord_Reset", "S4_SlowCoord_TileTNN", "frozen")
    summary["models"]["S2_SlowVector_GRU_MatchedBytes"] = _pack_condition("S2_SlowVector_GRU_MatchedBytes", "S2_SlowVector_GRU_MatchedBytes", "adapted")
    summary["models"]["S3_SlowSlot_SetAttn_NoSpace"] = _pack_condition("S3_SlowSlot_SetAttn_NoSpace", "S3_SlowSlot_SetAttn_NoSpace", "adapted")
    summary["models"]["S4_SlowCoord_TileTNN"] = _pack_condition("S4_SlowCoord_TileTNN", "S4_SlowCoord_TileTNN", "adapted")
    # Also record frozen controls for S2/S3 for complete transparency
    summary["frozen_controls"] = {
        "S2_Frozen": _pack_condition("S2_Frozen", "S2_SlowVector_GRU_MatchedBytes", "frozen")["metrics"]["mean_all_acc"],
        "S3_Frozen": _pack_condition("S3_Frozen", "S3_SlowSlot_SetAttn_NoSpace", "frozen")["metrics"]["mean_all_acc"],
    }

    def _v45(name: str, key: str) -> List[float]:
        return [summary["models"][name]["per_seed"][str(s)][key] for s in seeds]

    contrasts = {
        "delta_w20_w1_acc": {
            "S4_vs_S1_Frozen": paired_test_v8(_v45("S4_SlowCoord_TileTNN", "delta_w20_w1_acc"), _v45("S1_FrozenCoord_Reset", "delta_w20_w1_acc"), 1.0),
            "S4_vs_S2_SlowGRU": paired_test_v8(_v45("S4_SlowCoord_TileTNN", "delta_w20_w1_acc"), _v45("S2_SlowVector_GRU_MatchedBytes", "delta_w20_w1_acc"), 1.0),
            "S4_vs_S3_SlowSet": paired_test_v8(_v45("S4_SlowCoord_TileTNN", "delta_w20_w1_acc"), _v45("S3_SlowSlot_SetAttn_NoSpace", "delta_w20_w1_acc"), 1.0),
            "S2_vs_S1_Frozen": paired_test_v8(_v45("S2_SlowVector_GRU_MatchedBytes", "delta_w20_w1_acc"), _v45("S1_FrozenCoord_Reset", "delta_w20_w1_acc"), 1.0),
            "S3_vs_S1_Frozen": paired_test_v8(_v45("S3_SlowSlot_SetAttn_NoSpace", "delta_w20_w1_acc"), _v45("S1_FrozenCoord_Reset", "delta_w20_w1_acc"), 1.0),
        },
        "delta_tail3_w1_acc": {
            "S4_vs_S1_Frozen": paired_test_v8(_v45("S4_SlowCoord_TileTNN", "delta_tail3_w1_acc"), _v45("S1_FrozenCoord_Reset", "delta_tail3_w1_acc"), 1.0),
            "S4_vs_S2_SlowGRU": paired_test_v8(_v45("S4_SlowCoord_TileTNN", "delta_tail3_w1_acc"), _v45("S2_SlowVector_GRU_MatchedBytes", "delta_tail3_w1_acc"), 1.0),
            "S4_vs_S3_SlowSet": paired_test_v8(_v45("S4_SlowCoord_TileTNN", "delta_tail3_w1_acc"), _v45("S3_SlowSlot_SetAttn_NoSpace", "delta_tail3_w1_acc"), 1.0),
        },
        "acc_slope": {
            "S4_vs_S1_Frozen": paired_test_v8(_v45("S4_SlowCoord_TileTNN", "acc_slope"), _v45("S1_FrozenCoord_Reset", "acc_slope"), 0.05),
            "S4_vs_S2_SlowGRU": paired_test_v8(_v45("S4_SlowCoord_TileTNN", "acc_slope"), _v45("S2_SlowVector_GRU_MatchedBytes", "acc_slope"), 0.05),
            "S4_vs_S3_SlowSet": paired_test_v8(_v45("S4_SlowCoord_TileTNN", "acc_slope"), _v45("S3_SlowSlot_SetAttn_NoSpace", "acc_slope"), 0.05),
        },
        "mean_all_acc": {
            "S4_vs_S1_Frozen": paired_test_v8(_v45("S4_SlowCoord_TileTNN", "mean_all_acc"), _v45("S1_FrozenCoord_Reset", "mean_all_acc"), 1.0),
            "S4_vs_S2_SlowGRU": paired_test_v8(_v45("S4_SlowCoord_TileTNN", "mean_all_acc"), _v45("S2_SlowVector_GRU_MatchedBytes", "mean_all_acc"), 1.0),
            "S4_vs_S3_SlowSet": paired_test_v8(_v45("S4_SlowCoord_TileTNN", "mean_all_acc"), _v45("S3_SlowSlot_SetAttn_NoSpace", "mean_all_acc"), 1.0),
        },
        "delta_w20_w1_f1": {
            "S4_vs_S1_Frozen": paired_test_v8(_v45("S4_SlowCoord_TileTNN", "delta_w20_w1_f1"), _v45("S1_FrozenCoord_Reset", "delta_w20_w1_f1"), 1.0),
            "S4_vs_S2_SlowGRU": paired_test_v8(_v45("S4_SlowCoord_TileTNN", "delta_w20_w1_f1"), _v45("S2_SlowVector_GRU_MatchedBytes", "delta_w20_w1_f1"), 1.0),
            "S4_vs_S3_SlowSet": paired_test_v8(_v45("S4_SlowCoord_TileTNN", "delta_w20_w1_f1"), _v45("S3_SlowSlot_SetAttn_NoSpace", "delta_w20_w1_f1"), 1.0),
        },
        "mean_all_f1": {
            "S4_vs_S1_Frozen": paired_test_v8(_v45("S4_SlowCoord_TileTNN", "mean_all_f1"), _v45("S1_FrozenCoord_Reset", "mean_all_f1"), 1.0),
            "S4_vs_S2_SlowGRU": paired_test_v8(_v45("S4_SlowCoord_TileTNN", "mean_all_f1"), _v45("S2_SlowVector_GRU_MatchedBytes", "mean_all_f1"), 1.0),
            "S4_vs_S3_SlowSet": paired_test_v8(_v45("S4_SlowCoord_TileTNN", "mean_all_f1"), _v45("S3_SlowSlot_SetAttn_NoSpace", "mean_all_f1"), 1.0),
        },
    }
    for fam in contrasts.values():
        add_holm(fam)
    summary["contrasts"] = contrasts

    out_json = RESULTS_DIR / ("smoke_exp45_slow_coordinate_adaptation.json" if smoke else "exp45_slow_coordinate_adaptation.json")
    atomic_write_json(out_json, summary)

    # 6-Panel (2x3) Figure
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.6), dpi=300)
    cols4 = ["#7f7f7f", "#4C72B0", "#DD8452", "#55A868"]
    ws = np.arange(1, 21)

    # (a) 20-Window Accuracy Trajectory
    ax = axes[0, 0]
    for ci, v in enumerate(MODELS_45):
        mm = summary["models"][v]["metrics"]
        ys = np.array(mm["curve_acc_mean"])
        es = np.array(mm["curve_acc_sd"]) / max(1.0, np.sqrt(len(seeds)))
        ls = "--" if v == "S1_FrozenCoord_Reset" else "-"
        ax.plot(ws, ys, ls=ls, marker="o", ms=3.5, lw=2.0, color=cols4[ci], label=f"{SHORT_45[v]} (d={mm['delta_w20_w1_acc']['mean']:+.1f})")
        ax.fill_between(ws, ys - es, ys + es, color=cols4[ci], alpha=0.14)
    ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlabel("Episode Window w (Fast h=0 Reset Every Window)")
    ax.set_ylabel("Unseen-Subject Drifted Accuracy (%)")
    ax.set_title("(a) Label-Free 20-Window Acc Adaptation (192 B Slow State)")
    ax.legend(fontsize=7.4, loc="lower right"); ax.grid(alpha=0.3)

    # (b) 20-Window Macro-F1 Trajectory
    ax = axes[0, 1]
    for ci, v in enumerate(MODELS_45):
        mm = summary["models"][v]["metrics"]
        ys = np.array(mm["curve_f1_mean"])
        es = np.array(mm["curve_f1_sd"]) / max(1.0, np.sqrt(len(seeds)))
        ls = "--" if v == "S1_FrozenCoord_Reset" else "-"
        ax.plot(ws, ys, ls=ls, marker="s", ms=3.5, lw=2.0, color=cols4[ci], label=f"{SHORT_45[v]} (d={mm['delta_w20_w1_f1']['mean']:+.1f})")
        ax.fill_between(ws, ys - es, ys + es, color=cols4[ci], alpha=0.14)
    ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlabel("Episode Window w (Zero Test Labels)")
    ax.set_ylabel("Unseen-Subject Drifted Macro-F1 (%)")
    ax.set_title("(b) Label-Free 20-Window Macro-F1 Adaptation")
    ax.legend(fontsize=7.4, loc="lower right"); ax.grid(alpha=0.3)

    # (c) Adaptation Gain Delta(w20 - w1) & Tail-3 Gain
    ax = axes[0, 2]
    xp = np.arange(len(MODELS_45))
    w = 0.34
    y_acc = [summary["models"][v]["metrics"]["delta_w20_w1_acc"]["mean"] for v in MODELS_45]
    e_acc = [summary["models"][v]["metrics"]["delta_w20_w1_acc"]["sd"] for v in MODELS_45]
    y_f1 = [summary["models"][v]["metrics"]["delta_w20_w1_f1"]["mean"] for v in MODELS_45]
    e_f1 = [summary["models"][v]["metrics"]["delta_w20_w1_f1"]["sd"] for v in MODELS_45]
    ax.bar(xp - w / 2, y_acc, w, yerr=e_acc, capsize=3, color="#4C72B0", label="Delta(w20-w1) Acc")
    ax.bar(xp + w / 2, y_f1, w, yerr=e_f1, capsize=3, color="#55A868", label="Delta(w20-w1) Macro-F1")
    ax.axhline(0.0, color="black", lw=0.9, ls="--")
    ax.set_xticks(xp); ax.set_xticklabels([SHORT_45[v] for v in MODELS_45], fontsize=8.0)
    ax.set_ylabel("Adaptation Gain (percentage points)")
    ax.set_title("(c) Net Window-20 vs Window-1 Gain (Mean +/- SD)")
    ax.legend(fontsize=7.6); ax.grid(axis="y", alpha=0.3)

    # (d) Unsupervised Entropy Reduction & 192-Byte Slow-State Drift Norm
    ax = axes[1, 0]
    ax2 = ax.twinx()
    for ci, v in enumerate(MODELS_45):
        mm = summary["models"][v]["metrics"]
        ax.plot(ws, mm["curve_ent_mean"], lw=1.9, color=cols4[ci], label=f"{SHORT_45[v]} Ent")
        if v != "S1_FrozenCoord_Reset":
            ax2.plot(ws, mm["curve_drift_mean"], ls=":", lw=1.6, color=cols4[ci])
    ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlabel("Episode Window w")
    ax.set_ylabel("Prediction Entropy (solid, nats)")
    ax2.set_ylabel("Slow-State RMS Drift ||s-s0|| (dotted)")
    ax.set_title("(d) Unsupervised Entropy Collapse & 192B State Drift")
    ax.legend(fontsize=7.2, loc="upper right"); ax.grid(alpha=0.3)

    # (e) Mean Episode Accuracy vs Adaptation Slope (Exact 192B Comparison)
    ax = axes[1, 1]
    texts = []
    for ci, v in enumerate(MODELS_45):
        mm = summary["models"][v]["metrics"]
        sl = mm["acc_slope"]["mean"]
        ma = mm["mean_all_acc"]["mean"]
        ax.scatter([sl], [ma], s=115, color=cols4[ci], edgecolor="black", zorder=5)
        texts.append(ax.text(sl, ma, f" {SHORT_45[v]}\n ({ma:.1f}%, {sl:+.2f}/w)", fontsize=7.6, color=cols4[ci]))
    try:
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="gray", lw=0.5))
    except Exception:
        pass
    ax.axvline(0.0, color="gray", ls="--", lw=0.9)
    ax.set_xlabel("Linear Adaptation Slope (Acc pt / window)")
    ax.set_ylabel("Mean Accuracy Across Windows 1..20 (%)")
    ax.set_title("(e) Exact 192-Byte Slow State: Slope vs Overall Acc")
    ax.margins(0.24); ax.grid(alpha=0.3)

    # (f) Holm-Adjusted Paired Contrasts
    ax = axes[1, 2]
    items = [
        ("d(w20-w1) Acc: S4-S1", summary["contrasts"]["delta_w20_w1_acc"]["S4_vs_S1_Frozen"]),
        ("d(w20-w1) Acc: S4-S2", summary["contrasts"]["delta_w20_w1_acc"]["S4_vs_S2_SlowGRU"]),
        ("d(w20-w1) Acc: S4-S3", summary["contrasts"]["delta_w20_w1_acc"]["S4_vs_S3_SlowSet"]),
        ("Mean Acc: S4-S1", summary["contrasts"]["mean_all_acc"]["S4_vs_S1_Frozen"]),
        ("Mean Acc: S4-S2", summary["contrasts"]["mean_all_acc"]["S4_vs_S2_SlowGRU"]),
        ("Mean Acc: S4-S3", summary["contrasts"]["mean_all_acc"]["S4_vs_S3_SlowSet"]),
        ("Mean F1: S4-S2", summary["contrasts"]["mean_all_f1"]["S4_vs_S2_SlowGRU"]),
    ]
    yf = np.arange(len(items))
    for yi, (lbl, ct) in enumerate(items):
        dz = max(-6.0, min(6.0, ct["cohen_dz"]))
        sig = ct["p_holm"] < 0.05
        col = "#2ca02c" if (sig and dz > 0) else ("#d62728" if (sig and dz < 0) else "#7f7f7f")
        ax.barh(yi, dz, height=0.56, color=col, alpha=0.86)
        ax.text(dz + (0.12 if dz >= 0 else -0.12), yi, f"p={ct['p_holm']:.3f}", va="center", ha="left" if dz >= 0 else "right", fontsize=7.3)
    ax.axvline(0.0, color="black", lw=1.0, ls="--"); ax.margins(x=0.34)
    ax.set_yticks(yf); ax.set_yticklabels([x[0] for x in items], fontsize=7.6)
    ax.set_xlabel("Paired Cohen's d_z (+ favors S4 Slow3D)")
    ax.set_title("(f) Exp 45 Holm-Adjusted Paired Contrasts")
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle("Experiment 45 (TNN-X): 3D Tile Coordinates as 192-Byte Slow Structural Memory (Unseen Drifted UCI-HAR Subjects, 10 Seeds)", fontsize=11.6, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    stem = "smoke_exp45_slow_coordinate_adaptation" if smoke else "exp45_slow_coordinate_adaptation"
    fig.savefig(FIGURES_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIGURES_DIR / f"{stem}.pdf")
    plt.close(fig)
    logger.log(f"[Exp45] Saved {out_json.name} and {stem}.png/.pdf", to_stdout=True)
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
    log = MarathonLogger(EXP45_LOG)

    if args.single_job:
        run_single_job(args.single_job[0], smoke=args.smoke, logger=log)
        return

    if not (args.run or args.plot):
        args.run = True
        args.plot = True

    if args.run:
        def _probe():
            m, _, _ = build_exp45_matched("S4_SlowCoord_TileTNN", 9, 6, target_params=TARGET_PARAMS)
            m = m.to(DEV)
            xb = torch.randn(128, 128, 9, device=DEV)
            yb = torch.randint(0, 6, (128,), device=DEV)
            F.cross_entropy(m(xb), yb).backward()
            del m

        vinfo = probe_single_batch_vram(_probe, vram_budget_gb=12.0, hard_max_workers=2, logger=log, label="Exp45")
        seeds = [42, 137] if args.smoke else SEEDS_10
        jobs = []
        for v in TRAIN_MODELS_45:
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
        idle_prof = run_idle_gpu_profile(smoke=args.smoke, logger=log)
        aggregate_and_plot(idle_prof, smoke=args.smoke, logger=log)


if __name__ == "__main__":
    main()
