"""
Experiment 59 (Part XIII / TNN-XIII): Real-World 3D Scalp Electrode Network
(`PhysioNet eegmmidb`: 64-Channel International 10-10 Real 3D (x,y,z) Scalp EEG, 11 subjects, 3 motor classes)
Unified A+B Autonomous Validation (~64K +/- 1.0%, n=8 seeds):
  1. Beacon-Free Silent 3D Crater (25% = 16 contiguous scalp electrodes zeroed, averaged across 4 cortical poles)
  2. Unlabeled Stealth-Corrupted 3D Crater (25% = 16 contiguous scalp electrodes poisoned with in-range
     freeze + slow low-freq drift + spike artifact, ZERO disconnect flag / ZERO oracle mask!)

Models:
  - E1_Spatial3D_GNN                 : Fixed 3D scalp distance GCN + temporal Conv/GRU
  - E2_Spatial3D_Transformer         : 3D scalp Fourier pos embeddings + Spatial Self-Attention
  - E3_CoordFree_Set_Rebalance_HGv4  : Coordinate-free N=16 tiles + HGv4 quarantine + port rebalancing
  - E4_LiquidTNN_3D_HealOFF_HGv4     : 3D scalp continuous-field tiles + HGv4 quarantine ONLY (frozen)
  - E5_LiquidTNN_3D_HealON_HGv4      : SAME ckpt as E4 + 3D liquid crater inflow triggered by HGv4!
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
from sklearn.metrics import f1_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tnn_v8.datasets_v8 import make_loader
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
from src.tnn_v13.liquid_3deeg_fusion import (
    MODELS_59_EVAL,
    MODELS_59_TRAIN,
    SHORT_59,
    apply_3deeg_crater,
    build_exp59_model,
    load_physionet_3deeg,
)
from src.tnn_v13.liquid_sensor_metrla import verify_v13_cache_ready

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXP59_LOG = RESULTS_DIR / "exp59_real_3deeg_spoofed_crater_fusion.log"
PROTOCOL_TAG = "exp59_v13_3deeg_fusion_v1"
TARGET_PARAMS = 64000


def ckpt_path_for(variant: str, smoke: bool = False) -> Path:
    pre = "smoke_exp59" if smoke else "exp59"
    return RESULTS_DIR / f"{pre}_{variant}.json"


@torch.no_grad()
def _eval_eeg(
    model: torch.nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    crater_mode: str = "intact",
    crater_ch: List[int] = [],
    clean_q75: torch.Tensor = None,
    heal_on: bool = False,
    seed: int = 42,
    bs: int = 64,
) -> Dict[str, float]:
    model.eval()
    preds, trues = [], []
    for bi, (xb, yb) in enumerate(make_loader([X, y], bs, shuffle=False)):
        xb = xb.to(DEV, non_blocking=True)
        xc = apply_3deeg_crater(xb, crater_mode, crater_ch, clean_q75, seed=seed + bi * 13) if crater_mode != "intact" else xb
        lg = model(xc, heal_on=heal_on)
        lg = torch.where(torch.isfinite(lg), lg, torch.zeros_like(lg))
        preds.append(lg.argmax(dim=-1).cpu().numpy())
        trues.append(yb.numpy())
    yp, yt = np.concatenate(preds), np.concatenate(trues)
    return {
        "acc": round(float((yp == yt).mean() * 100.0), 4),
        "macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0) * 100.0), 4),
    }


def _eval_suite(model: torch.nn.Module, ds: Dict[str, Any], clean_q75: torch.Tensor, seed: int, heal_on: bool) -> Dict[str, Any]:
    X_te, y_te = ds["X_test"], ds["y_test"]
    res: Dict[str, Any] = {}
    res["intact"] = _eval_eeg(model, X_te, y_te, "intact", heal_on=heal_on, seed=seed)
    for cm in ("silent_crater", "stealth_crater"):
        evs = [_eval_eeg(model, X_te, y_te, cm, crater_ch=ch, clean_q75=clean_q75, heal_on=heal_on, seed=seed + ci * 101) for ci, ch in enumerate(ds["craters_16"])]
        res[cm] = {
            "acc": round(float(np.mean([e["acc"] for e in evs])), 4),
            "macro_f1": round(float(np.mean([e["macro_f1"] for e in evs])), 4),
        }
    return res


def train_eval_seed(variant: str, seed: int, lr: float, epochs: int, smoke: bool, eval_full: bool = True) -> Dict[str, Any]:
    set_seed(seed)
    ds = load_physionet_3deeg()
    X_tr, y_tr = ds["X_train"], ds["y_train"]
    X_va, y_va = ds["X_val"], ds["y_val"]
    if smoke:
        # Stratified subset across all 3 classes (T0/T1/T2) so smoke never sees a single-class slice!
        tr_idx = torch.cat([torch.where(y_tr == c)[0][:64] for c in (0, 1, 2)])
        va_idx = torch.cat([torch.where(y_va == c)[0][:32] for c in (0, 1, 2)])
        X_tr, y_tr = X_tr[tr_idx], y_tr[tr_idx]
        X_va, y_va = X_va[va_idx], y_va[va_idx]

    model, n_p, err = build_exp59_model(variant, adj_3d=ds["adj_3d"], coords_3d=ds["coords_3d"], target_params=TARGET_PARAMS)
    model = model.to(DEV)

    # Calibrate HGv4 electrode guard strictly on clean X_val BEFORE or AFTER training (depends only on raw X_val!)
    cal_info = {}
    if hasattr(model, "eeg_guard"):
        cal_info = model.eeg_guard.fit_from_clean_eeg(X_va.to(DEV))

    counts = torch.bincount(y_tr, minlength=3).float().clamp(min=1.0)
    cw = (counts.sum() / counts).pow(0.85)
    cw = (cw / cw.mean()).to(DEV)

    tr_loader = make_loader([X_tr, y_tr], 64, shuffle=True, seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sch = make_cosine_warmup_scheduler(opt, total_steps=max(1, epochs * len(tr_loader)), warmup_frac=0.10, min_lr_ratio=0.05)

    best_v, best_sd = -1.0, None
    val_every = max(1, epochs // 6) if not smoke else 1
    for ep in range(epochs):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
            xb_aug = xb + 0.05 * torch.randn_like(xb)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb_aug, heal_on=False), yb, weight=cw, label_smoothing=0.05)
            if not torch.isfinite(loss.detach()):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            v = _eval_eeg(model, X_va, y_va, "intact", heal_on=False)["macro_f1"]
            if v >= best_v:
                best_v = v
                best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})
    if hasattr(model, "eeg_guard"):
        model.eeg_guard.fit_from_clean_eeg(ds["X_val"].to(DEV))

    out: Dict[str, Any] = {"seed": int(seed), "lr": float(lr), "params": int(n_p), "param_err_pct": round(err, 4), "val_f1": round(float(best_v), 4), "guard_cal": cal_info}
    if eval_full:
        clean_q75 = torch.quantile(ds["X_val"].reshape(-1, 64, 2), 0.75, dim=0)
        if variant == "E4_LiquidTNN_3D_Base_HGv4":
            out["evals"] = {
                "E4_LiquidTNN_3D_HealOFF_HGv4": _eval_suite(model, ds, clean_q75, seed, heal_on=False),
                "E5_LiquidTNN_3D_HealON_HGv4": _eval_suite(model, ds, clean_q75, seed, heal_on=True),
            }
        else:
            out["evals"] = {variant: _eval_suite(model, ds, clean_q75, seed, heal_on=(variant == "E3_CoordFree_Set_Rebalance_HGv4"))}

    del model
    free_cuda()
    return out


def run_single_job(variant: str, smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    seeds = [42, 137] if smoke else SEEDS_8
    epochs = 2 if smoke else 36
    val_epochs = 2 if smoke else 16
    lrs = [3e-3] if smoke else [1e-3, 3e-3, 1e-2]

    ds = load_physionet_3deeg()
    m_tmp, n_p, err = build_exp59_model(variant, adj_3d=ds["adj_3d"], coords_3d=ds["coords_3d"], target_params=TARGET_PARAMS)
    del m_tmp
    meta = {"protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""), "variant": variant, "params": int(n_p), "param_err_pct": round(err, 4), "epochs": epochs, "n_seeds": len(seeds), "n_channels": 64}

    def _vs():
        grid, best_lr, best_v = {}, lrs[0], -1.0
        for lr in lrs:
            r = train_eval_seed(variant, 101, lr, val_epochs, smoke, False)
            grid[f"{lr:.0e}"] = r["val_f1"]
            if r["val_f1"] > best_v:
                best_v, best_lr = r["val_f1"], lr
        return {"selected_lr": float(best_lr), "val_grid_f1": grid}

    return run_resumable_seeds(
        ckpt_path=ckpt_path_for(variant, smoke), meta=meta, seeds=seeds, val_select_fn=_vs,
        run_one_seed_fn=lambda sd, vs: train_eval_seed(variant, sd, float(vs["selected_lr"]), epochs, smoke, True),
        logger=logger, label=f"Exp59/{variant}",
    )


def _profile_idle_gpu(smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    free_cuda()
    ds = load_physionet_3deeg()
    x_d = ds["X_test"][:16].to(DEV)
    prof: Dict[str, Any] = {}
    for v in MODELS_59_TRAIN:
        m, n_p, err = build_exp59_model(v, adj_3d=ds["adj_3d"], coords_3d=ds["coords_3d"], target_params=TARGET_PARAMS)
        m = m.to(DEV).eval()
        if hasattr(m, "eeg_guard"):
            m.eeg_guard.fit_from_clean_eeg(ds["X_val"].to(DEV))
        if v == "E4_LiquidTNN_3D_Base_HGv4":
            for nm, ho in (("E4_LiquidTNN_3D_HealOFF_HGv4", False), ("E5_LiquidTNN_3D_HealON_HGv4", True)):
                p = profile_idle_gpu_model(m, x_d, forward_fn=lambda mod, x, flag=ho: mod(x, heal_on=flag), n_warmup=3 if smoke else 6, n_iters=6 if smoke else 16)
                p["params"] = int(n_p); p["param_err_pct"] = round(err, 4)
                prof[nm] = p
                logger.log(f"[Exp59 IdleGPU] {nm}: cg={p['cudagraph_ms']:.3f}ms ok={p['cudagraph_ok']} diff={p['cudagraph_max_abs_diff']}")
        else:
            p = profile_idle_gpu_model(m, x_d, n_warmup=3 if smoke else 6, n_iters=6 if smoke else 16)
            p["params"] = int(n_p); p["param_err_pct"] = round(err, 4)
            prof[v] = p
            logger.log(f"[Exp59 IdleGPU] {v}: cg={p['cudagraph_ms']:.3f}ms ok={p['cudagraph_ok']} diff={p['cudagraph_max_abs_diff']}")
        del m; free_cuda()
    return prof


def aggregate_and_plot(smoke: bool, do_plot: bool, logger: MarathonLogger) -> Dict[str, Any]:
    s8 = [42, 137] if smoke else SEEDS_8
    summary: Dict[str, Any] = {
        "experiment": "exp59_real_3deeg_spoofed_crater_fusion",
        "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
        "smoke": bool(smoke),
        "target_params": TARGET_PARAMS,
        "models": {},
        "contrasts": {},
    }

    raw_by_eval: Dict[str, List[Dict[str, Any]]] = {m: [] for m in MODELS_59_EVAL}
    metas: Dict[str, Any] = {}
    for tv in MODELS_59_TRAIN:
        d = json.loads(ckpt_path_for(tv, smoke).read_text(encoding="utf-8"))
        metas[tv] = d["meta"]
        for s in s8:
            for em, ev in d["seeds"][str(s)]["evals"].items():
                raw_by_eval[em].append(ev)

    summary["trained_metas"] = metas
    for em in MODELS_59_EVAL:
        rs = raw_by_eval[em]
        summary["models"][em] = {
            rk: {mk: describe_series([r[rk][mk] for r in rs]) for mk in ("acc", "macro_f1")}
            for rk in ("intact", "silent_crater", "stealth_crater")
        }

    def _arr(em: str, rk: str, mk: str = "macro_f1") -> List[float]:
        return [r[rk][mk] for r in raw_by_eval[em]]

    ct = {
        "SilentCrater_F1_E5ON_vs_E4OFF": paired_test_v8(_arr("E5_LiquidTNN_3D_HealON_HGv4", "silent_crater"), _arr("E4_LiquidTNN_3D_HealOFF_HGv4", "silent_crater"), tost_margin=1.5),
        "SilentCrater_F1_E5ON_vs_E3SetHG4": paired_test_v8(_arr("E5_LiquidTNN_3D_HealON_HGv4", "silent_crater"), _arr("E3_CoordFree_Set_Rebalance_HGv4", "silent_crater"), tost_margin=1.5),
        "SilentCrater_F1_E5ON_vs_E1GNN": paired_test_v8(_arr("E5_LiquidTNN_3D_HealON_HGv4", "silent_crater"), _arr("E1_Spatial3D_GNN", "silent_crater"), tost_margin=1.5),
        "StealthCrater_F1_E5ON_vs_E4OFF": paired_test_v8(_arr("E5_LiquidTNN_3D_HealON_HGv4", "stealth_crater"), _arr("E4_LiquidTNN_3D_HealOFF_HGv4", "stealth_crater"), tost_margin=1.5),
        "StealthCrater_F1_E5ON_vs_E1GNN": paired_test_v8(_arr("E5_LiquidTNN_3D_HealON_HGv4", "stealth_crater"), _arr("E1_Spatial3D_GNN", "stealth_crater"), tost_margin=1.5),
        "StealthCrater_F1_E5ON_vs_E2TF": paired_test_v8(_arr("E5_LiquidTNN_3D_HealON_HGv4", "stealth_crater"), _arr("E2_Spatial3D_Transformer", "stealth_crater"), tost_margin=1.5),
        "StealthCrater_F1_E5ON_vs_E3SetHG4": paired_test_v8(_arr("E5_LiquidTNN_3D_HealON_HGv4", "stealth_crater"), _arr("E3_CoordFree_Set_Rebalance_HGv4", "stealth_crater"), tost_margin=1.5),
    }
    add_holm(ct)
    summary["contrasts"] = ct
    summary["idle_gpu_profile"] = _profile_idle_gpu(smoke, logger)

    pre = "smoke_" if smoke else ""
    out_json = RESULTS_DIR / f"{pre}exp59_real_3deeg_spoofed_crater_fusion.json"
    atomic_write_json(out_json, summary)

    if do_plot:
        fig, axes = plt.subplots(2, 3, figsize=(17.0, 9.8), dpi=300)
        cols = ["#4C72B0", "#8172B3", "#DD8452", "#C44E52", "#55A868"]
        x5 = np.arange(5)
        lbls = [SHORT_59[m] for m in MODELS_59_EVAL]

        def _bar(ax, rk, mk, ylab, title):
            ys = [summary["models"][m][rk][mk]["mean"] for m in MODELS_59_EVAL]
            es = [summary["models"][m][rk][mk]["sd"] for m in MODELS_59_EVAL]
            bars = ax.bar(x5, ys, yerr=es, capsize=3, color=cols)
            for b, v in zip(bars, ys):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8)
            ax.set_xticks(x5); ax.set_xticklabels(lbls, fontsize=7.8, rotation=12)
            ax.set_ylim(0, 105); ax.set_ylabel(ylab); ax.set_title(title); ax.grid(axis="y", alpha=0.3)

        _bar(axes[0, 0], "intact", "macro_f1", "Macro-F1 (%)", "(a) Intact Real 64ch 3D EEG")
        _bar(axes[0, 1], "silent_crater", "macro_f1", "Macro-F1 (%)", "(b) Beacon-Free Silent 3D Crater (16/64)")
        _bar(axes[0, 2], "stealth_crater", "macro_f1", "Macro-F1 (%)", "(c) Unlabeled Stealth-Poisoned 3D Crater")

        # (d) Degradation Drop (Intact - Stealth Crater Macro-F1, lower drop is better!)
        ax = axes[1, 0]
        drops = [summary["models"][m]["intact"]["macro_f1"]["mean"] - summary["models"][m]["stealth_crater"]["macro_f1"]["mean"] for m in MODELS_59_EVAL]
        bars = ax.bar(x5, drops, color=cols)
        for b, v in zip(bars, drops):
            ax.text(b.get_x() + b.get_width() / 2, max(v, 0) + 0.8, f"{v:+.1f}", ha="center", va="bottom", fontsize=7.8)
        ax.axhline(0.0, color="black", lw=0.8)
        ax.set_xticks(x5); ax.set_xticklabels(lbls, fontsize=7.8, rotation=12)
        ax.set_ylabel("Macro-F1 Drop under Stealth Crater (pt)")
        ax.set_title("(d) Stealth Poison Impact (Lower = More Resilient)")
        ax.grid(axis="y", alpha=0.3)

        # (e) Real 64-electrode International 10-10 Topographic Scalp Map + Left-Motor Crater
        ax = axes[1, 1]
        ds_m = load_physionet_3deeg()
        xyz = ds_m["coords_3d"].numpy()
        c0 = set(ds_m["craters_16"][0])
        is_c = np.array([i in c0 for i in range(64)])
        ax.scatter(xyz[~is_c, 0], xyz[~is_c, 1], s=32, c="#4C72B0", label="Healthy Scalp (48)")
        ax.scatter(xyz[is_c, 0], xyz[is_c, 1], s=48, c="#C44E52", marker="x", label="Left-Motor Crater (16)")
        ax.set_xlabel("X (Left -> Right)"); ax.set_ylabel("Y (Posterior -> Anterior)")
        ax.set_xlim(-1.7, 1.7); ax.set_ylim(-1.7, 1.7)
        ax.set_title("(e) Real 64ch 10-10 Scalp Geometry")
        ax.legend(fontsize=7.3); ax.grid(alpha=0.3)

        # (f) Idle-GPU Latency (100% Bit-Exact CUDA Graph)
        ax = axes[1, 2]
        cgs = [summary["idle_gpu_profile"][m]["cudagraph_ms"] for m in MODELS_59_EVAL]
        ax.bar(x5, cgs, color=cols)
        ax.set_xticks(x5); ax.set_xticklabels(lbls, fontsize=7.8, rotation=12)
        ax.set_ylabel("Idle-GPU Latency (ms, B=16)")
        ax.set_title("(f) Idle-GPU Latency (Bit-Exact CUDA Graphs)")
        ax.grid(axis="y", alpha=0.3)

        fig.suptitle("Exp 59: Real PhysioNet 64ch 3D EEG — A+B Fusion (HGv4 Quarantine + 3D Liquid Infill, n=8)", fontsize=12.2, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(FIGURES_DIR / f"{pre}exp59_real_3deeg_spoofed_crater_fusion.png", dpi=300)
        fig.savefig(FIGURES_DIR / f"{pre}exp59_real_3deeg_spoofed_crater_fusion.pdf")
        plt.close(fig)

    logger.log(f"[Exp59 DONE] Wrote {out_json.name}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--assert-offline", action="store_true")
    ap.add_argument("--worker-job", type=str, default="")
    args = ap.parse_args()

    if args.assert_offline:
        enable_offline_guard()
    verify_v13_cache_ready()
    logger = MarathonLogger(EXP59_LOG)

    if args.worker_job:
        run_single_job(args.worker_job, smoke=args.smoke, logger=logger)
        return

    if args.run:
        def _probe():
            ds = load_physionet_3deeg()
            m, _, _ = build_exp59_model("E4_LiquidTNN_3D_Base_HGv4", ds["adj_3d"], ds["coords_3d"], TARGET_PARAMS)
            m = m.to(DEV)
            x = ds["X_train"][:64].to(DEV)
            y = ds["y_train"][:64].to(DEV)
            F.cross_entropy(m(x, heal_on=True), y).backward()
            del m

        vinfo = probe_single_batch_vram(_probe, vram_budget_gb=12.0, hard_max_workers=2, logger=logger, label="Exp59")
        if args.smoke:
            for v in MODELS_59_TRAIN:
                run_single_job(v, smoke=True, logger=logger)
        else:
            run_job_queue_parallel(
                script_path=Path(__file__).resolve(),
                job_args_list=[["--worker-job", v] for v in MODELS_59_TRAIN],
                max_workers=vinfo["max_workers"],
                max_dedicated_vram_gb=12.4,
                est_worker_vram_gb=vinfo["est_worker_vram_gb"],
                logger=logger,
            )

    if args.run or args.plot:
        aggregate_and_plot(smoke=args.smoke, do_plot=args.plot, logger=logger)


if __name__ == "__main__":
    main()
