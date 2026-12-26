"""
Experiment 52 (Part XI / TNN-XII): Narrow-Slit Streaming Transmission (w_slit in {1, 2}),
No-Retransmit Packet-Loss Self-Healing, and Symmetric HomeoGuard_v3 Tamper Quarantine
(~64K +/- 1.0%, n=8 seeds).

Strict Symmetric Comparison (ZERO detector confound):
  - S1_Monolithic_CipherBlob          : Monolithic authenticated block (fails on any drop/tamper)
  - S2_FixedIndex_Ranger              : FixedIndex + D2_Ranger_Clip (SAME ckpt as S2b)
  - S2b_FixedIndex_HomeoGuardv3       : FixedIndex + IDENTICAL HomeoGuard_v3
  - S3_CoordFree_Set_HomeoGuardv3     : CoordFree Set + IDENTICAL HomeoGuard_v3 + IDENTICAL port rebalance
  - S4_Morpho3D_HealOFF_HomeoGuardv3  : Morpho3D + IDENTICAL HomeoGuard_v3 (HealOFF, SAME ckpt as S4-ON)
  - S4_Morpho3D_HealON_HomeoGuardv3   : Morpho3D + IDENTICAL HomeoGuard_v3 (HealON)

Tasks:
  1. 4zone  : 4-Zone Local-RF Embodied Binding (T=32, 8 classes)
  2. UCIHAR : Real Offline UCI-HAR 9-Axis Inertial Streams (T=128, 6 classes, Acc & Macro-F1)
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
from src.tnn_v11.bullethole_models import gen_exp48b_4zone_binding
from src.tnn_v12.homeoguard_v3 import calibrate_model_guard_v3
from src.tnn_v12.slit_streaming import (
    MODELS_52_EVAL,
    MODELS_52_TRAIN,
    SHORT_52,
    build_exp52_model,
)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXP52_LOG = RESULTS_DIR / "exp52_slit_streaming_quarantine.log"
PROTOCOL_TAG = "exp52_v12_slit_streaming_v1"
TARGET_PARAMS = 64000
TASKS_52 = ["4zone", "UCIHAR"]


def ckpt_path_for(task: str, variant: str, smoke: bool = False) -> Path:
    pre = "smoke_exp52" if smoke else "exp52"
    return RESULTS_DIR / f"{pre}_{task}_{variant}.json"


def _load_task_data(task: str, seed: int, smoke: bool) -> Dict[str, Any]:
    if task == "4zone":
        tr = gen_exp48b_4zone_binding(384 if smoke else 3200, seed=5200 + seed)
        va = gen_exp48b_4zone_binding(160 if smoke else 640, seed=5250 + seed)
        te = gen_exp48b_4zone_binding(192 if smoke else 800, seed=5300 + seed)
        return {
            "X_tr": tr["x"], "y_tr": tr["y"],
            "X_va": va["x"], "y_va": va["y"],
            "X_te": te["x"], "y_te": te["y"],
            "in_ch": 8, "n_classes": 8,
        }
    if task == "UCIHAR":
        d = load_uci_har_tensors(normalize=True)
        X_tr, y_tr = d["X_train"], d["y_train"]
        X_va, y_va = d["X_val"], d["y_val"]
        X_te, y_te = d["X_test"], d["y_test"]
        if smoke:
            X_tr, y_tr = X_tr[:384], y_tr[:384]
            X_va, y_va = X_va[:192], y_va[:192]
            X_te, y_te = X_te[:256], y_te[:256]
        return {
            "X_tr": X_tr, "y_tr": y_tr,
            "X_va": X_va, "y_va": y_va,
            "X_te": X_te, "y_te": y_te,
            "in_ch": 9, "n_classes": 6,
        }
    raise ValueError(task)


@torch.no_grad()
def _eval_channel(
    model: torch.nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    slit_width: int = 2,
    channel_mode: str = "intact",
    channel_seed: int = 0,
    heal_on: bool = True,
    bs: int = 128,
) -> Dict[str, float]:
    model.eval()
    loader = make_loader([X, y], bs, shuffle=False)
    preds, trues = [], []
    for bi, (xb, yb) in enumerate(loader):
        lg = model(
            xb.to(DEV, non_blocking=True),
            slit_width=slit_width,
            channel_mode=channel_mode,
            channel_seed=channel_seed + bi * 23,
            heal_on=heal_on,
        )
        preds.append(lg.argmax(dim=-1).cpu().numpy())
        trues.append(yb.numpy())
    yp = np.concatenate(preds)
    yt = np.concatenate(trues)
    return {
        "acc": round(float((yp == yt).mean() * 100.0), 4),
        "macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0) * 100.0), 4),
    }


def _eval_suite(model: torch.nn.Module, task: str, X_te: torch.Tensor, y_te: torch.Tensor, seed: int, heal_on: bool) -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    modes = ["intact", "drop25", "drop50", "tamper30"] + (["zone_burst"] if task == "4zone" else [])
    for w in (1, 2):
        w_dict = {}
        for cm in modes:
            w_dict[cm] = _eval_channel(model, X_te, y_te, slit_width=w, channel_mode=cm, channel_seed=seed * 31 + w * 7, heal_on=heal_on)
        res[f"w{w}"] = w_dict
    # Convenience averages across w=1 and w=2
    for cm in modes:
        res[f"mean_{cm}_acc"] = round(0.5 * (res["w1"][cm]["acc"] + res["w2"][cm]["acc"]), 4)
        res[f"mean_{cm}_f1"] = round(0.5 * (res["w1"][cm]["macro_f1"] + res["w2"][cm]["macro_f1"]), 4)
    return res


def train_eval_seed(
    task: str,
    variant: str,
    seed: int,
    lr: float,
    epochs: int,
    smoke: bool,
    eval_full: bool = True,
) -> Dict[str, Any]:
    set_seed(seed)
    ds = _load_task_data(task, seed, smoke)
    model, n_p, err = build_exp52_model(task, variant, in_ch=ds["in_ch"], n_classes=ds["n_classes"], target_params=TARGET_PARAMS)
    model = model.to(DEV)
    model.set_defense_mode("D0_Undefended")

    tr_loader = make_loader([ds["X_tr"], ds["y_tr"]], 128, shuffle=True, seed=seed)
    va_loader = make_loader([ds["X_va"], ds["y_va"]], 128, shuffle=False)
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
            loss = F.cross_entropy(model(xb, slit_width=2, channel_mode="intact"), yb)
            if not torch.isfinite(loss.detach()):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            v = _eval_channel(model, ds["X_va"], ds["y_va"], channel_mode="intact")["acc"]
            if v >= best_val:
                best_val = v
                best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})

    out: Dict[str, Any] = {
        "seed": int(seed),
        "lr": float(lr),
        "params": int(n_p),
        "param_err_pct": round(err, 4),
        "val_acc": round(float(best_val), 4),
    }

    if eval_full:
        cal_info = calibrate_model_guard_v3(model, va_loader, DEV, is_lm=False, max_batches=8)
        out["guard_cal"] = cal_info

        # Also measure intact under D0_Undefended for TOST non-regression check
        model.set_defense_mode("D0_Undefended")
        out["intact_undefended"] = _eval_channel(model, ds["X_te"], ds["y_te"], channel_mode="intact", heal_on=True)

        evals: Dict[str, Any] = {}
        if variant == "S2_FixedIndex_Base":
            model.set_defense_mode("D2_Ranger_Clip")
            evals["S2_FixedIndex_Ranger"] = _eval_suite(model, task, ds["X_te"], ds["y_te"], seed, heal_on=False)
            model.set_defense_mode("D4_HomeoGuard_v3_UnitOnly")
            evals["S2b_FixedIndex_HomeoGuardv3"] = _eval_suite(model, task, ds["X_te"], ds["y_te"], seed, heal_on=False)
        elif variant == "S3_CoordFree_Set_Base":
            model.set_defense_mode("D4_HomeoGuard_v3_UnitOnly")
            evals["S3_CoordFree_Set_HomeoGuardv3"] = _eval_suite(model, task, ds["X_te"], ds["y_te"], seed, heal_on=True)
        elif variant == "S4_Morpho3D_SlitStream_Base":
            model.set_defense_mode("D4_HomeoGuard_v3_UnitOnly")
            evals["S4_Morpho3D_HealOFF_HomeoGuardv3"] = _eval_suite(model, task, ds["X_te"], ds["y_te"], seed, heal_on=False)
            evals["S4_Morpho3D_HealON_HomeoGuardv3"] = _eval_suite(model, task, ds["X_te"], ds["y_te"], seed, heal_on=True)
        out["evals"] = evals

    del model
    free_cuda()
    return out


def run_single_job(task: str, variant: str, smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    seeds = [42, 137] if smoke else SEEDS_8
    epochs = 2 if smoke else 30
    val_epochs = 2 if smoke else 14
    lrs = [3e-3] if smoke else [1e-3, 3e-3, 1e-2]

    in_ch, n_cls = (8, 8) if task == "4zone" else (9, 6)
    m_tmp, n_p, err = build_exp52_model(task, variant, in_ch=in_ch, n_classes=n_cls, target_params=TARGET_PARAMS)
    del m_tmp
    meta = {
        "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
        "task": task,
        "variant": variant,
        "params": int(n_p),
        "param_err_pct": round(err, 4),
        "epochs": int(epochs),
        "n_seeds": len(seeds),
    }

    def _val_select() -> Dict[str, Any]:
        grid = {}
        best_lr, best_v = lrs[0], -1.0
        for lr in lrs:
            r = train_eval_seed(task, variant, seed=101, lr=lr, epochs=val_epochs, smoke=smoke, eval_full=False)
            grid[f"{lr:.0e}"] = round(float(r["val_acc"]), 4)
            if r["val_acc"] > best_v:
                best_v, best_lr = r["val_acc"], lr
        return {"selected_lr": float(best_lr), "val_grid_acc": grid}

    ckpt = ckpt_path_for(task, variant, smoke=smoke)
    return run_resumable_seeds(
        ckpt_path=ckpt,
        meta=meta,
        seeds=seeds,
        val_select_fn=_val_select,
        run_one_seed_fn=lambda sd, vs: train_eval_seed(
            task, variant, seed=sd, lr=float(vs["selected_lr"]), epochs=epochs, smoke=smoke, eval_full=True
        ),
        logger=logger,
        label=f"Exp52/{task}/{variant}",
    )


def _profile_idle_gpu(smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    free_cuda()
    prof: Dict[str, Any] = {}
    for task in TASKS_52:
        in_ch, n_cls = (8, 8) if task == "4zone" else (9, 6)
        x_d = torch.randn((16, 32, 4, 8), device=DEV) if task == "4zone" else torch.randn((16, 128, 9), device=DEV)
        prof[task] = {}
        for v in MODELS_52_TRAIN:
            m, n_p, err = build_exp52_model(task, v, in_ch=in_ch, n_classes=n_cls, target_params=TARGET_PARAMS)
            m = m.to(DEV).eval()
            m.set_defense_mode("D4_HomeoGuard_v3_UnitOnly")
            p = profile_idle_gpu_model(m, x_d, n_warmup=3 if smoke else 6, n_iters=6 if smoke else 20)
            p["params"] = int(n_p)
            p["param_err_pct"] = round(err, 4)
            prof[task][v] = p
            logger.log(
                f"[Exp52 IdleGPU] {task}/{v}: eager={p['eager_ms']:.3f}ms cg={p['cudagraph_ms']:.3f}ms "
                f"cg_ok={p['cudagraph_ok']} diff={p['cudagraph_max_abs_diff']}"
            )
            del m
            free_cuda()
    return prof


def aggregate_and_plot(smoke: bool, do_plot: bool, logger: MarathonLogger) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "experiment": "exp52_slit_streaming_quarantine",
        "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
        "smoke": bool(smoke),
        "target_params": TARGET_PARAMS,
        "tasks": {},
        "contrasts": {},
    }

    for task in TASKS_52:
        chance = 12.5 if task == "4zone" else 16.6667
        modes = ["intact", "drop25", "drop50", "tamper30"] + (["zone_burst"] if task == "4zone" else [])
        raw_by_eval: Dict[str, List[Dict[str, Any]]] = {m: [] for m in MODELS_52_EVAL}
        metas: Dict[str, Any] = {}
        s4_undef_intact = []

        seeds_ord = [42, 137] if smoke else SEEDS_8
        for tv in MODELS_52_TRAIN:
            d = json.loads(ckpt_path_for(task, tv, smoke).read_text(encoding="utf-8"))
            metas[tv] = d["meta"]
            for s in seeds_ord:
                sr = d["seeds"][str(s)]
                if tv == "S4_Morpho3D_SlitStream_Base":
                    s4_undef_intact.append(sr["intact_undefended"]["macro_f1" if task == "UCIHAR" else "acc"])
                for ev_name, ev_dict in sr["evals"].items():
                    raw_by_eval[ev_name].append(ev_dict)
                    if ev_name == "S2b_FixedIndex_HomeoGuardv3":
                        # S1_Monolithic_CipherBlob: intact equals S2b intact; ANY packet drop or tamper -> auth fail (chance!)
                        s1_d: Dict[str, Any] = {}
                        for cm in modes:
                            if cm == "intact":
                                s1_d[f"mean_{cm}_acc"] = ev_dict["mean_intact_acc"]
                                s1_d[f"mean_{cm}_f1"] = ev_dict["mean_intact_f1"]
                            else:
                                s1_d[f"mean_{cm}_acc"] = chance
                                s1_d[f"mean_{cm}_f1"] = chance
                        raw_by_eval["S1_Monolithic_CipherBlob"].append(s1_d)

        t_out: Dict[str, Any] = {"trained_metas": metas, "models": {}}
        for em in MODELS_52_EVAL:
            rs = raw_by_eval[em]
            rec = {}
            for cm in modes:
                rec[f"{cm}_acc"] = describe_series([r[f"mean_{cm}_acc"] for r in rs])
                rec[f"{cm}_f1"] = describe_series([r[f"mean_{cm}_f1"] for r in rs])
            t_out["models"][em] = rec
        summary["tasks"][task] = t_out

        # Paired statistical contrasts (primary metric: Acc on 4zone, Macro-F1 on UCIHAR)
        mk = "f1" if task == "UCIHAR" else "acc"
        def _arr(em: str, cm: str) -> List[float]:
            return [r[f"mean_{cm}_{mk}"] for r in raw_by_eval[em]]

        ct: Dict[str, Any] = {
            "Intact_S4_HG3_vs_D0_NonReg": paired_test_v8(_arr("S4_Morpho3D_HealON_HomeoGuardv3", "intact"), s4_undef_intact, tost_margin=1.0),
            "Drop25_S4ON_vs_S1Mono": paired_test_v8(_arr("S4_Morpho3D_HealON_HomeoGuardv3", "drop25"), _arr("S1_Monolithic_CipherBlob", "drop25"), tost_margin=2.0),
            "Drop50_S4ON_vs_S2bFixHG3": paired_test_v8(_arr("S4_Morpho3D_HealON_HomeoGuardv3", "drop50"), _arr("S2b_FixedIndex_HomeoGuardv3", "drop50"), tost_margin=2.0),
            "Drop50_S4ON_vs_S3SetHG3": paired_test_v8(_arr("S4_Morpho3D_HealON_HomeoGuardv3", "drop50"), _arr("S3_CoordFree_Set_HomeoGuardv3", "drop50"), tost_margin=2.0),
            "Tamper30_S2bFixHG3_vs_S2FixRanger": paired_test_v8(_arr("S2b_FixedIndex_HomeoGuardv3", "tamper30"), _arr("S2_FixedIndex_Ranger", "tamper30"), tost_margin=2.0),
            "Tamper30_S4ON_vs_S2FixRanger": paired_test_v8(_arr("S4_Morpho3D_HealON_HomeoGuardv3", "tamper30"), _arr("S2_FixedIndex_Ranger", "tamper30"), tost_margin=2.0),
            "Tamper30_S4ON_vs_S3SetHG3": paired_test_v8(_arr("S4_Morpho3D_HealON_HomeoGuardv3", "tamper30"), _arr("S3_CoordFree_Set_HomeoGuardv3", "tamper30"), tost_margin=2.0),
        }
        if task == "4zone":
            ct["ZoneBurst_S4ON_vs_S4OFF"] = paired_test_v8(_arr("S4_Morpho3D_HealON_HomeoGuardv3", "zone_burst"), _arr("S4_Morpho3D_HealOFF_HomeoGuardv3", "zone_burst"), tost_margin=2.0)
            ct["ZoneBurst_S4ON_vs_S3SetHG3"] = paired_test_v8(_arr("S4_Morpho3D_HealON_HomeoGuardv3", "zone_burst"), _arr("S3_CoordFree_Set_HomeoGuardv3", "zone_burst"), tost_margin=2.0)
            ct["ZoneBurst_S4ON_vs_S2bFixHG3"] = paired_test_v8(_arr("S4_Morpho3D_HealON_HomeoGuardv3", "zone_burst"), _arr("S2b_FixedIndex_HomeoGuardv3", "zone_burst"), tost_margin=2.0)
        add_holm(ct)
        summary["contrasts"][task] = ct

    summary["idle_gpu_profile"] = _profile_idle_gpu(smoke, logger)

    pre = "smoke_" if smoke else ""
    out_json = RESULTS_DIR / f"{pre}exp52_slit_streaming_quarantine.json"
    atomic_write_json(out_json, summary)

    if do_plot:
        fig, axes = plt.subplots(2, 3, figsize=(17.0, 9.8), dpi=300)
        cols = ["#333333", "#C44E52", "#DD8452", "#4C72B0", "#8172B3", "#55A868"]
        x = np.arange(len(MODELS_52_EVAL))
        lbls = [SHORT_52[m] for m in MODELS_52_EVAL]

        def _bar(ax, task, key, ylabel, title):
            ys = [summary["tasks"][task]["models"][m][key]["mean"] for m in MODELS_52_EVAL]
            es = [summary["tasks"][task]["models"][m][key]["sd"] for m in MODELS_52_EVAL]
            bars = ax.bar(x, ys, yerr=es, capsize=3, color=cols)
            for b, v in zip(bars, ys):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
            ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=7.5, rotation=15)
            ax.set_ylim(0, 108); ax.set_ylabel(ylabel); ax.set_title(title); ax.grid(axis="y", alpha=0.3)

        _bar(axes[0, 0], "4zone", "drop50_acc", "Accuracy (%)", "(a) 4-Zone: 50% Slit Packet Loss")
        _bar(axes[0, 1], "4zone", "zone_burst_acc", "Accuracy (%)", "(b) 4-Zone: 1-Zone Burst Drop")
        _bar(axes[0, 2], "4zone", "tamper30_acc", "Accuracy (%)", "(c) 4-Zone: 30% OOR+Stealth Tamper")
        _bar(axes[1, 0], "UCIHAR", "drop50_f1", "Macro-F1 (%)", "(d) UCI-HAR: 50% Slit Packet Loss")
        _bar(axes[1, 1], "UCIHAR", "tamper30_f1", "Macro-F1 (%)", "(e) UCI-HAR: 30% OOR+Stealth Tamper")

        # (f) Intact vs Slit-Degraded Summary across regimes (UCIHAR Macro-F1)
        ax = axes[1, 2]
        regimes = ["intact_f1", "drop25_f1", "drop50_f1", "tamper30_f1"]
        rlbls = ["Intact", "Drop25%", "Drop50%", "Tamper30%"]
        xr = np.arange(4)
        for mi, m in enumerate(["S1_Monolithic_CipherBlob", "S2_FixedIndex_Ranger", "S2b_FixedIndex_HomeoGuardv3", "S3_CoordFree_Set_HomeoGuardv3", "S4_Morpho3D_HealON_HomeoGuardv3"]):
            ys = [summary["tasks"]["UCIHAR"]["models"][m][rk]["mean"] for rk in regimes]
            ax.plot(xr, ys, marker="o", label=SHORT_52[m])
        ax.set_xticks(xr); ax.set_xticklabels(rlbls, fontsize=8.5)
        ax.set_ylim(0, 105); ax.set_ylabel("UCI-HAR Macro-F1 (%)")
        ax.set_title("(f) UCI-HAR Degradation Profile (w_slit=1,2)")
        ax.legend(fontsize=7.2, loc="lower left"); ax.grid(alpha=0.3)

        fig.suptitle("Exp 52: Narrow-Slit Streaming & Symmetric HomeoGuard_v3 Quarantine (64K, n=8)", fontsize=12.5, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(FIGURES_DIR / f"{pre}exp52_slit_streaming_quarantine.png", dpi=300)
        fig.savefig(FIGURES_DIR / f"{pre}exp52_slit_streaming_quarantine.pdf")
        plt.close(fig)

    logger.log(f"[Exp52 DONE] Wrote {out_json.name}")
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
    verify_v5_cache_ready()
    logger = MarathonLogger(EXP52_LOG)

    if args.worker_job:
        task, variant = args.worker_job.split(":", 1)
        run_single_job(task, variant, smoke=args.smoke, logger=logger)
        return

    if args.run:
        def _probe() -> None:
            m, _, _ = build_exp52_model("UCIHAR", "S4_Morpho3D_SlitStream_Base", in_ch=9, n_classes=6, target_params=TARGET_PARAMS)
            m = m.to(DEV)
            x = torch.randn((128, 128, 9), device=DEV)
            y = torch.randint(0, 6, (128,), device=DEV)
            F.cross_entropy(m(x), y).backward()
            del m

        vinfo = probe_single_batch_vram(_probe, vram_budget_gb=12.0, hard_max_workers=2, logger=logger, label="Exp52")

        jobs = [f"{t}:{v}" for t in TASKS_52 for v in MODELS_52_TRAIN]
        if args.smoke:
            for j in jobs:
                t, v = j.split(":", 1)
                run_single_job(t, v, smoke=True, logger=logger)
        else:
            job_args = [["--worker-job", j] for j in jobs]
            run_job_queue_parallel(
                script_path=Path(__file__).resolve(),
                job_args_list=job_args,
                max_workers=vinfo["max_workers"],
                max_dedicated_vram_gb=12.4,
                est_worker_vram_gb=vinfo["est_worker_vram_gb"],
                logger=logger,
            )

    if args.run or args.plot:
        aggregate_and_plot(smoke=args.smoke, do_plot=args.plot, logger=logger)


if __name__ == "__main__":
    main()
