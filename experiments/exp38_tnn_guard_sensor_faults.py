"""
Experiment 38 (Part VIII / TNN-VIII, v2 Revised):
TNN-Guard — Real Physical Sensor Waveforms (UCI-HAR & ECG5000) under 4 Fair Hardware Faults.

Key Fixes in v2:
  - Problem A fixed: TG3_FaultTrained_UnitDropout_GRU removes recurrent 1/(1-p)^T blowup
    (uses unscaled sequence-fixed 15% {0,1} unit mask matching test-time stuck-at-zero),
    plus mandatory automated majority-class convergence assertion in production mode.
  - Problem B fixed: Fault (iv) `quant4_drift` applies IDENTICAL 4-bit weight quantization +
    thermal parameter drift ONCE to weights AND 4-bit ADC + thermal sensor drift ONCE to input x
    across all 5 architectures (zero recurrent-step amplification bias).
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

from src.tnn_v8.datasets_v8 import (
    load_ecg5000_tensors,
    load_uci_har_tensors,
    make_loader,
    verify_v5_cache_ready,
)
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
from src.tnn_v8.tnn_guard import (
    apply_adc4_input_drift,
    apply_quant4_weight_drift,
    apply_sensor_blackout_and_noise,
    apply_sram_weight_bitflip,
    build_tnn_guard_matched,
    restore_weights,
)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PROTOCOL_TAG = "exp38_v8_tnn_guard_10seed_v2"
TARGET_PARAMS = 24000
MODELS = [
    "TG1_IsoMAC_Causal_Transformer",
    "TG2_MultiTap_Delay_GRU",
    "TG3_FaultTrained_UnitDropout_GRU",
    "TG4_TNN_Guard_FP32",
    "TG5_TNN_Guard_4Bit_ChaosSR",
]
SHORT = {
    "TG1_IsoMAC_Causal_Transformer": "TG1 IsoTF",
    "TG2_MultiTap_Delay_GRU": "TG2 DelayGRU",
    "TG3_FaultTrained_UnitDropout_GRU": "TG3 DropGRU",
    "TG4_TNN_Guard_FP32": "TG4 Guard-FP32",
    "TG5_TNN_Guard_4Bit_ChaosSR": "TG5 Guard-4bSR",
}
TASKS = ["TGA_UCIHAR", "TGB_ECG5000"]
# Minimum validation accuracy floor strictly above majority-class baseline (UCI-HAR 18.2%, ECG5000 58.4%)
MIN_CONVERGENCE_VAL_ACC = {"TGA_UCIHAR": 70.0, "TGB_ECG5000": 75.0}
LR_GRID = [1e-3, 3e-3, 1e-2]
SEVERITIES = [0.0, 0.10, 0.30, 0.50]
BERS = [0.0, 1e-4, 5e-4, 2e-3]


def ckpt_path_for(task: str, variant: str, smoke: bool = False) -> Path:
    prefix = "smoke_exp38" if smoke else "exp38"
    return RESULTS_DIR / f"{prefix}_{task}_{variant}.json"


def _load_task(task: str) -> Dict[str, Any]:
    if task == "TGA_UCIHAR":
        return load_uci_har_tensors(normalize=True)
    if task == "TGB_ECG5000":
        return load_ecg5000_tensors(normalize=True)
    raise ValueError(task)


@torch.no_grad()
def _eval_acc_f1(
    model: torch.nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    bs: int = 256,
    sensor_sev: float = 0.0,
    stuck_frac: float = 0.0,
    adc4_sev: float = 0.0,
    fault_seed: int = 0,
) -> Dict[str, float]:
    model.eval()
    loader = make_loader([X, y], bs, shuffle=False)
    preds, trues = [], []
    for bi, (xb, yb) in enumerate(loader):
        xb = xb.to(DEV, non_blocking=True)
        if sensor_sev > 0.0:
            xb = apply_sensor_blackout_and_noise(xb, sensor_sev, seed=fault_seed + bi * 13)
        if adc4_sev > 0.0:
            xb = apply_adc4_input_drift(xb, adc4_sev, seed=fault_seed + bi * 17)
        lg = model(xb, stuck_frac=stuck_frac, stuck_seed=fault_seed)
        preds.append(lg.argmax(dim=-1).cpu().numpy())
        trues.append(yb.numpy())
    yp = np.concatenate(preds)
    yt = np.concatenate(trues)
    acc = float((yp == yt).mean() * 100.0)
    mf1 = float(f1_score(yt, yp, average="macro", zero_division=0) * 100.0)
    return {"acc": acc, "macro_f1": mf1}


def _eval_all_faults(model: torch.nn.Module, X_te: torch.Tensor, y_te: torch.Tensor, seed: int, smoke: bool) -> Dict[str, Any]:
    n_rep = 2 if smoke else 3
    intact = _eval_acc_f1(model, X_te, y_te)
    faults: Dict[str, Dict[str, float]] = {
        "sensor_blackout": {"0.0": intact["acc"]},
        "stuck_at_zero": {"0.0": intact["acc"]},
        "sram_bitflip": {"0.0": intact["acc"]},
        "quant4_drift": {"0.0": intact["acc"]},
    }
    for sev in SEVERITIES[1:]:
        sk = f"{sev:.2f}"
        # (i) Sensor blackout & noise (identical raw input x)
        vals = [_eval_acc_f1(model, X_te, y_te, sensor_sev=sev, fault_seed=seed * 100 + r)["acc"] for r in range(n_rep)]
        faults["sensor_blackout"][sk] = float(np.mean(vals))
        # (ii) Stuck-at-zero compute fault (identical unit fraction from t >= T/4)
        vals = [_eval_acc_f1(model, X_te, y_te, stuck_frac=sev, fault_seed=seed * 200 + r)["acc"] for r in range(n_rep)]
        faults["stuck_at_zero"][sk] = float(np.mean(vals))
        # (iv) Model-uniform 4-bit weight quantization + thermal drift + 4-bit ADC input drift
        vals = []
        for r in range(n_rep):
            bk = apply_quant4_weight_drift(model, severity=sev, seed=seed * 400 + r)
            try:
                vals.append(_eval_acc_f1(model, X_te, y_te, adc4_sev=sev, fault_seed=seed * 450 + r)["acc"])
            finally:
                restore_weights(model, bk)
        faults["quant4_drift"][sk] = float(np.mean(vals))

    # (iii) SRAM weight bit-flip (SEU, identical weight BER)
    for sev, ber in zip(SEVERITIES[1:], BERS[1:]):
        sk = f"{sev:.2f}"
        vals = []
        for r in range(n_rep):
            bk = apply_sram_weight_bitflip(model, ber=ber, seed=seed * 300 + r)
            try:
                vals.append(_eval_acc_f1(model, X_te, y_te)["acc"])
            finally:
                restore_weights(model, bk)
        faults["sram_bitflip"][sk] = float(np.mean(vals))

    mean_fault_30 = float(np.mean([faults[m]["0.30"] for m in faults]))
    mean_fault_50 = float(np.mean([faults[m]["0.50"] for m in faults]))
    return {
        "intact_acc": intact["acc"],
        "intact_macro_f1": intact["macro_f1"],
        "faults": faults,
        "mean_fault_30": mean_fault_30,
        "mean_fault_50": mean_fault_50,
        "retention_30_pct": 100.0 * mean_fault_30 / max(1e-6, intact["acc"]),
    }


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
    ds = _load_task(task)
    X_tr, y_tr = ds["X_train"], ds["y_train"]
    X_va, y_va = ds["X_val"], ds["y_val"]
    X_te, y_te = ds["X_test"], ds["y_test"]
    if smoke:
        X_tr, y_tr = X_tr[:384], y_tr[:384]
        X_va, y_va = X_va[:192], y_va[:192]
        X_te, y_te = X_te[:256], y_te[:256]

    model, n_params, err_pct = build_tnn_guard_matched(variant, in_ch=ds["C"], n_classes=ds["n_classes"], target_params=TARGET_PARAMS)
    model = model.to(DEV)
    bs = 128
    tr_loader = make_loader([X_tr, y_tr], bs, shuffle=True, seed=seed)

    if task == "TGB_ECG5000":
        counts = torch.bincount(y_tr, minlength=ds["n_classes"]).float().clamp(min=1.0)
        cw = (counts.sum() / counts).pow(0.35)
        cw = (cw / cw.mean()).to(DEV)
    else:
        cw = None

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
            lg = model(xb)
            loss = F.cross_entropy(lg, yb, weight=cw)
            if not torch.isfinite(loss.detach()):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            v = _eval_acc_f1(model, X_va, y_va)["acc"]
            if v >= best_val:
                best_val = v
                best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})

    # Problem A automated convergence guard: catch any collapsed baseline immediately!
    if (not smoke) and eval_test:
        floor = MIN_CONVERGENCE_VAL_ACC[task]
        if best_val < floor:
            raise RuntimeError(
                f"CONVERGENCE_GUARD FAILED: {task}/{variant} seed={seed} lr={lr} got val_acc={best_val:.2f}% < floor {floor:.1f}%"
            )

    res = _eval_all_faults(model, X_te, y_te, seed=seed, smoke=smoke) if eval_test else {}
    res.update({
        "seed": int(seed),
        "lr": float(lr),
        "val_acc": float(best_val),
        "params": int(n_params),
        "param_err_pct": round(err_pct, 4),
    })
    del model, opt, sch, best_sd
    free_cuda()
    return res


def run_single_job(task: str, variant: str, smoke: bool = False, logger: Optional[MarathonLogger] = None) -> Dict[str, Any]:
    log = logger if logger is not None else MarathonLogger()
    ds = _load_task(task)
    seeds = [42, 137] if smoke else SEEDS_10
    epochs = 2 if smoke else 28
    val_epochs = 2 if smoke else 12
    lrs = [3e-3] if smoke else LR_GRID

    m_tmp, n_params, err_pct = build_tnn_guard_matched(variant, in_ch=ds["C"], n_classes=ds["n_classes"], target_params=TARGET_PARAMS)
    macs = m_tmp.estimate_macs(ds["T"])
    del m_tmp

    meta = {
        "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
        "task": task,
        "variant": variant,
        "params": int(n_params),
        "param_err_pct": round(err_pct, 4),
        "macs": int(macs),
        "epochs": int(epochs),
        "n_seeds": len(seeds),
    }

    def _val_select() -> Dict[str, Any]:
        grid = {}
        best_lr, best_v = lrs[0], -1.0
        for lr in lrs:
            r = train_and_eval_one_seed(task, variant, seed=101, lr=lr, epochs=val_epochs, smoke=smoke, eval_test=False)
            grid[f"{lr:.0e}"] = round(float(r["val_acc"]), 4)
            if r["val_acc"] > best_v:
                best_v, best_lr = r["val_acc"], lr
        if (not smoke) and best_v < MIN_CONVERGENCE_VAL_ACC[task]:
            raise RuntimeError(
                f"VAL_CONVERGENCE_GUARD FAILED: {task}/{variant} best_val={best_v:.2f}% < {MIN_CONVERGENCE_VAL_ACC[task]}% (grid={grid})"
            )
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
        label=f"Exp38/{task}/{variant}",
    )


def run_idle_gpu_profile(smoke: bool = False, logger: Optional[MarathonLogger] = None) -> Dict[str, Any]:
    log = logger if logger is not None else MarathonLogger()
    log.log("[Exp38] Running single-process Idle-GPU timing & bit-exact CUDA Graph audit...", to_stdout=True)
    out: Dict[str, Any] = {}
    n_iters = 5 if smoke else 25
    for task in TASKS:
        ds = _load_task(task)
        out[task] = {}
        sample_x = torch.randn(128, ds["T"], ds["C"], device=DEV)
        for v in MODELS:
            m, n_p, err = build_tnn_guard_matched(v, in_ch=ds["C"], n_classes=ds["n_classes"], target_params=TARGET_PARAMS)
            m = m.to(DEV).eval()
            prof = profile_idle_gpu_model(m, sample_x, n_warmup=3, n_iters=n_iters, try_cudagraph=True)
            out[task][v] = {"params": int(n_p), "param_err_pct": round(err, 4), "macs": int(m.estimate_macs(ds["T"])), **prof}
            log.log(
                f"  [Exp38-Idle] {task} {SHORT[v]}: CG={prof['cudagraph_ms']:.3f}ms "
                f"(ok={prof['cudagraph_ok']}, diff={prof['cudagraph_max_abs_diff']})",
                to_stdout=True,
            )
            del m
            free_cuda()
    return out


def aggregate_and_plot(idle_prof: Dict[str, Any], smoke: bool = False, logger: Optional[MarathonLogger] = None) -> Dict[str, Any]:
    log = logger if logger is not None else MarathonLogger()
    seeds = [42, 137] if smoke else SEEDS_10
    summary: Dict[str, Any] = {
        "experiment": "exp38_tnn_guard_sensor_faults",
        "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
        "target_params": TARGET_PARAMS,
        "seeds": seeds,
        "tasks": {},
        "contrasts": {},
        "idle_gpu_profile": idle_prof,
    }

    fault_modes = ["sensor_blackout", "stuck_at_zero", "sram_bitflip", "quant4_drift"]
    sev_keys = ["0.0", "0.10", "0.30", "0.50"]

    for task in TASKS:
        summary["tasks"][task] = {}
        for v in MODELS:
            d = json.loads(ckpt_path_for(task, v, smoke=smoke).read_text(encoding="utf-8"))
            rows = [d["seeds"][str(s)] for s in seeds]
            m_sum = {
                "intact_acc": describe_series([r["intact_acc"] for r in rows]),
                "intact_macro_f1": describe_series([r["intact_macro_f1"] for r in rows]),
                "mean_fault_30": describe_series([r["mean_fault_30"] for r in rows]),
                "mean_fault_50": describe_series([r["mean_fault_50"] for r in rows]),
                "retention_30_pct": describe_series([r["retention_30_pct"] for r in rows]),
                "fault_curves": {
                    fm: {sk: describe_series([r["faults"][fm][sk] for r in rows]) for sk in sev_keys}
                    for fm in fault_modes
                },
            }
            summary["tasks"][task][v] = {
                "meta": d["meta"],
                "val_selection": d["val_selection"],
                "metrics": m_sum,
                "per_seed": {str(s): d["seeds"][str(s)] for s in seeds},
            }

        def _fvals(v: str, fm: str, sk: str) -> List[float]:
            return [summary["tasks"][task][v]["per_seed"][str(s)]["faults"][fm][sk] for s in seeds]

        def _mvals(v: str, key: str) -> List[float]:
            return [summary["tasks"][task][v]["per_seed"][str(s)][key] for s in seeds]

        for metric_lbl, getter in [
            ("intact_acc", lambda v: _mvals(v, "intact_acc")),
            ("mean_fault_30", lambda v: _mvals(v, "mean_fault_30")),
            ("stuck_30", lambda v: _fvals(v, "stuck_at_zero", "0.30")),
            ("stuck_50", lambda v: _fvals(v, "stuck_at_zero", "0.50")),
            ("sram_30", lambda v: _fvals(v, "sram_bitflip", "0.30")),
            ("sensor_30", lambda v: _fvals(v, "sensor_blackout", "0.30")),
            ("quant4_30", lambda v: _fvals(v, "quant4_drift", "0.30")),
        ]:
            fam = {
                "TG4_vs_TG3": paired_test_v8(getter("TG4_TNN_Guard_FP32"), getter("TG3_FaultTrained_UnitDropout_GRU"), 1.0),
                "TG4_vs_TG2": paired_test_v8(getter("TG4_TNN_Guard_FP32"), getter("TG2_MultiTap_Delay_GRU"), 1.0),
                "TG4_vs_TG1": paired_test_v8(getter("TG4_TNN_Guard_FP32"), getter("TG1_IsoMAC_Causal_Transformer"), 1.0),
                "TG5_vs_TG3": paired_test_v8(getter("TG5_TNN_Guard_4Bit_ChaosSR"), getter("TG3_FaultTrained_UnitDropout_GRU"), 1.0),
                "TG5_vs_TG4": paired_test_v8(getter("TG5_TNN_Guard_4Bit_ChaosSR"), getter("TG4_TNN_Guard_FP32"), 1.0),
            }
            add_holm(fam)
            summary["contrasts"][f"{task}_{metric_lbl}"] = fam

    out_json = RESULTS_DIR / ("smoke_exp38_tnn_guard_sensor_faults.json" if smoke else "exp38_tnn_guard_sensor_faults.json")
    atomic_write_json(out_json, summary)

    # 2x3 figure
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=300)
    colors = ["#4C72B0", "#DD8452", "#8172B3", "#55A868", "#C44E52"]
    sevs_pct = [0, 10, 30, 50]

    def _plot_curve(ax, task, fm, title, xlabel="Fault Severity (%)"):
        for ci, v in enumerate(MODELS):
            ys = [summary["tasks"][task][v]["metrics"]["fault_curves"][fm][sk]["mean"] for sk in sev_keys]
            es = [summary["tasks"][task][v]["metrics"]["fault_curves"][fm][sk]["sd"] for sk in sev_keys]
            ax.errorbar(sevs_pct, ys, yerr=es, marker="o", capsize=3, lw=2.0, color=colors[ci], label=SHORT[v])
        ax.set_xticks(sevs_pct); ax.set_xlabel(xlabel); ax.set_ylabel("Test Accuracy (%)")
        ax.set_title(title); ax.grid(alpha=0.3); ax.legend(fontsize=7.5, loc="lower left")

    _plot_curve(axes[0, 0], "TGA_UCIHAR", "sensor_blackout", "(a) UCI-HAR: Sensor Blackout + Noise")
    _plot_curve(axes[0, 1], "TGA_UCIHAR", "quant4_drift", "(b) UCI-HAR: Uniform 4-Bit Weight/ADC Drift")
    _plot_curve(axes[0, 2], "TGA_UCIHAR", "sram_bitflip", "(c) UCI-HAR: SRAM Weight Bit-Flip (SEU)")
    _plot_curve(axes[1, 0], "TGB_ECG5000", "stuck_at_zero", "(d) ECG5000: Stuck-at-Zero Compute Fault")

    # (e) Idle-GPU Latency vs Mean 30%-Fault Survival Pareto
    ax = axes[1, 1]
    texts = []
    for ci, v in enumerate(MODELS):
        lat = idle_prof["TGA_UCIHAR"][v]["cudagraph_ms"]
        surv = 0.5 * (
            summary["tasks"]["TGA_UCIHAR"][v]["metrics"]["mean_fault_30"]["mean"]
            + summary["tasks"]["TGB_ECG5000"][v]["metrics"]["mean_fault_30"]["mean"]
        )
        ax.scatter(lat, surv, s=110, color=colors[ci], edgecolor="black", zorder=4)
        texts.append(ax.text(lat, surv, f" {SHORT[v]}", fontsize=8.5))
    try:
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="gray", lw=0.6))
    except Exception:
        pass
    ax.set_xlabel("Idle-GPU CUDAGraph Latency (ms/batch, UCI-HAR)")
    ax.set_ylabel("Mean 30%-Fault Accuracy (HAR+ECG Avg, %)")
    ax.set_title("(e) Edge Speed vs Hardware Fault Survival Pareto")
    ax.margins(0.22); ax.grid(alpha=0.3)

    # (f) Forest plot of TG4 vs TG3 (Fixed DropGRU) & TG2 across modes
    ax = axes[1, 2]
    items = [
        ("HAR Mean30: TG4-TG3", summary["contrasts"]["TGA_UCIHAR_mean_fault_30"]["TG4_vs_TG3"]),
        ("HAR Q4Drift30: TG4-TG2", summary["contrasts"]["TGA_UCIHAR_quant4_30"]["TG4_vs_TG2"]),
        ("HAR SRAM30: TG4-TG3", summary["contrasts"]["TGA_UCIHAR_sram_30"]["TG4_vs_TG3"]),
        ("ECG Mean30: TG4-TG3", summary["contrasts"]["TGB_ECG5000_mean_fault_30"]["TG4_vs_TG3"]),
        ("ECG Stuck50: TG4-TG2", summary["contrasts"]["TGB_ECG5000_stuck_50"]["TG4_vs_TG2"]),
        ("HAR Mean30: TG5-TG3", summary["contrasts"]["TGA_UCIHAR_mean_fault_30"]["TG5_vs_TG3"]),
    ]
    yf = np.arange(len(items))
    for yi, (nm, ct) in enumerate(items):
        d = ct["mean_diff"]
        sig = ct["p_holm"] < 0.05
        col = "#2ca02c" if (sig and d > 0) else ("#d62728" if (sig and d < 0) else "#7f7f7f")
        ax.barh(yi, d, height=0.55, color=col, alpha=0.85)
        ax.text(d + (0.3 if d >= 0 else -0.3), yi, f"{d:+.1f}pt (p={ct['p_holm']:.3f})", va="center", ha="left" if d >= 0 else "right", fontsize=7.3)
    ax.axvline(0.0, color="black", lw=1.0, ls="--")
    ax.margins(x=0.36)
    ax.set_yticks(yf); ax.set_yticklabels([x[0] for x in items], fontsize=8)
    ax.set_xlabel("Paired Accuracy Difference (pt)")
    ax.set_title("(f) Paired Holm Contrasts (Fair Baseline & Q4 Fault)")
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle("Experiment 38 (TNN-VIII v2): TNN-Guard under 4 Uniform Hardware Faults (UCI-HAR & ECG5000, 24K, 10 Seeds)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = FIGURES_DIR / ("smoke_exp38_tnn_guard_sensor_faults.png" if smoke else "exp38_tnn_guard_sensor_faults.png")
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    log.log(f"[Exp38] Saved summary {out_json.name} and figure {fig_path.name}", to_stdout=True)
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
            m, _, _ = build_tnn_guard_matched("TG4_TNN_Guard_FP32", in_ch=9, n_classes=6, target_params=TARGET_PARAMS)
            m = m.to(DEV)
            x = torch.randn(128, 128, 9, device=DEV)
            y = torch.randint(0, 6, (128,), device=DEV)
            F.cross_entropy(m(x), y).backward()
            del m

        vp = probe_single_batch_vram(_probe, vram_budget_gb=12.0, hard_max_workers=2, logger=log, label="Exp38")
        seeds = [42, 137] if args.smoke else SEEDS_10
        jobs = []
        for task in TASKS:
            for v in MODELS:
                p = ckpt_path_for(task, v, smoke=args.smoke)
                done = False
                if p.exists():
                    try:
                        d = json.loads(p.read_text(encoding="utf-8"))
                        if d.get("meta", {}).get("protocol_tag") == PROTOCOL_TAG + ("_smoke" if args.smoke else ""):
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
        out_json = RESULTS_DIR / ("smoke_exp38_tnn_guard_sensor_faults.json" if args.smoke else "exp38_tnn_guard_sensor_faults.json")
        idle_prof = json.loads(out_json.read_text(encoding="utf-8")).get("idle_gpu_profile") if out_json.exists() else run_idle_gpu_profile(smoke=args.smoke, logger=log)
        aggregate_and_plot(idle_prof, smoke=args.smoke, logger=log)


if __name__ == "__main__":
    main()
