"""
Exp 25 (TNN-V): Spatial Langevin Annealing vs Deterministic & State-Noise Controls.

Protocol:
  - Budget: ~8,000 parameters (+/- 1.0%) across all 6 conditions on all 3 tasks
  - Epochs: 60 (val_every=10; cosine spatial annealing over first 75% epochs, E_anneal=45)
  - Tasks (src/tnn_v5/benchmarks_v5.py):
      1. T1_MultiLag_2_5_9        (lags {2, 5, 9}, L_buf=12, T=18, shift=9)
      2. T2_DeepLag_2_5_8_11      (lags {2, 5, 8, 11}, L_buf=14, T=22, shift=11)
      3. T3_NoisyStretched_Digits (stretched gap + noise=0.28 load_digits;
                                   stretched-noisy val acc used for inner selection!)
  - Conditions (6):
      N1_Det_Static3D, N2_Det_Dynamic3D, N3_StateNoise_Dynamic3D_Ctrl,
      N4_SpatialAnneal_Static3D, N5_SpatialAnneal_Dynamic3D, N6_SoftGaussianTap_Anneal
  - Inner 3-seed validation (VAL_SEEDS=[101, 202, 303]):
      lr in [1e-3, 3e-3, 1e-2, 3e-2] (and sigma_0 in [0.15, 0.35, 0.70] for N3..N6)
      maximizing val_mean - 0.25 * val_sd.
  - 10-seed evaluation (SEEDS_10=[42, 137, 256, 512, 777, 1024, 1337, 2026, 4096, 8192]):
      records overall acc, per-lag acc (incl. lag9, lag11), standard & stretched-noisy
      digit acc, mean delay, delay spread, val trajectory, and inter-seed SD.
  - Resumable per-condition JSON checkpoints: results/exp25_<task>_<cond>.json
  - Aggregate JSON: results/exp25_spatial_langevin_annealing.json
  - 2x3 Figure: figures/exp25_tnn_v5_spatial_langevin.png

Usage:
  python experiments/exp25_spatial_langevin_annealing.py --smoke
  python experiments/exp25_spatial_langevin_annealing.py --run --plot
"""
import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
import torch.nn.functional as F
from adjustText import adjust_text

from src.tnn.benchmarks import FastTensorDataLoader
from src.tnn_v5 import (
    CONDITIONS_V5,
    DEFAULT_EPOCHS,
    DEFAULT_VAL_EVERY,
    LR_GRID,
    SEEDS_10,
    SIGMA0_GRID,
    VAL_SEEDS,
    MarathonLogger,
    add_holm,
    atomic_write_json,
    build_tnn_v5,
    count_params,
    describe_10seed,
    get_task1_multilag3_loaders,
    get_task2_deeplag4_loaders,
    get_task3_noisy_digits_loaders,
    paired_test_v5,
    set_seed,
    train_model_v5,
)
from src.tnn_v5.benchmarks_v5 import _load_digit_splits, _scan_noisy_sequences
from src.tnn_v5.stats_v5 import run_condition_resumable
from src.tnn_v6.metrics_v6 import model_macs

torch.set_float32_matmul_precision("high")

RESULTS = PROJECT_ROOT / "results"
FIGS = PROJECT_ROOT / "figures"
LOG_PATH = RESULTS / "v5_v6_marathon.log"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BUDGET = 8000
CONDS = list(CONDITIONS_V5.keys())

TASKS: List[str] = [
    "T1_MultiLag_2_5_9",
    "T2_DeepLag_2_5_8_11",
    "T3_NoisyStretched_Digits",
]

SHORT = {
    "N1_Det_Static3D": "N1",
    "N2_Det_Dynamic3D": "N2",
    "N3_StateNoise_Dynamic3D_Ctrl": "N3",
    "N4_SpatialAnneal_Static3D": "N4",
    "N5_SpatialAnneal_Dynamic3D": "N5",
    "N6_SoftGaussianTap_Anneal": "N6",
}

FULL_LABEL = {
    "N1_Det_Static3D": "N1 Det Static",
    "N2_Det_Dynamic3D": "N2 Det Dyn",
    "N3_StateNoise_Dynamic3D_Ctrl": "N3 StateNoise",
    "N4_SpatialAnneal_Static3D": "N4 Spat Static",
    "N5_SpatialAnneal_Dynamic3D": "N5 Spat Dyn",
    "N6_SoftGaussianTap_Anneal": "N6 SoftTap",
}

COLS = {
    "N1": "#7F8C8D",
    "N2": "#2980B9",
    "N3": "#E67E22",
    "N4": "#8E44AD",
    "N5": "#C0392B",
    "N6": "#16A085",
}

CONTRASTS: List[Tuple[str, str, str]] = [
    ("N4_SpatialAnneal_Static3D", "N1_Det_Static3D", "N4 vs N1"),
    ("N5_SpatialAnneal_Dynamic3D", "N2_Det_Dynamic3D", "N5 vs N2"),
    ("N5_SpatialAnneal_Dynamic3D", "N3_StateNoise_Dynamic3D_Ctrl", "N5 vs N3"),
    ("N6_SoftGaussianTap_Anneal", "N2_Det_Dynamic3D", "N6 vs N2"),
]

_LOADER_CACHE: Dict[str, Dict[str, Any]] = {}


def free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_loaders(task_name: str) -> Dict[str, Any]:
    if task_name in _LOADER_CACHE:
        return _LOADER_CACHE[task_name]
    if task_name == "T1_MultiLag_2_5_9":
        ld = get_task1_multilag3_loaders(batch_size=512)
        ld["primary_metric"] = "overall"
    elif task_name == "T2_DeepLag_2_5_8_11":
        ld = get_task2_deeplag4_loaders(batch_size=512)
        ld["primary_metric"] = "overall"
    elif task_name == "T3_NoisyStretched_Digits":
        ld = get_task3_noisy_digits_loaders(batch_size=512, noise_std=0.28)
        _, _, Xva, yva, _, _ = _load_digit_splits()
        vs_x = torch.cat([_scan_noisy_sequences(Xva, 250 + k, True, noise_std=0.28) for k in range(2)])
        vs_y = torch.from_numpy(np.concatenate([yva] * 2))
        ld["val_stretched"] = FastTensorDataLoader(vs_x, vs_y, batch_size=1024)
        ld["primary_metric"] = "acc_stretched"
    else:
        raise ValueError(f"Unknown task: {task_name}")
    _LOADER_CACHE[task_name] = ld
    return ld


def make_model(cond: str, task_name: str, sigma_0: float) -> torch.nn.Module:
    ld = get_loaders(task_name)
    s0 = float(sigma_0) if CONDITIONS_V5[cond]["has_sigma"] else 0.0
    return build_tnn_v5(
        cond=cond,
        d_in=int(ld["d_in"]),
        d_out=int(ld["d_out"]),
        target=BUDGET,
        l_buf=int(ld["l_buf"]),
        sigma_0=s0,
    ).to(DEV)


@torch.no_grad()
def eval_stream_metrics(model: torch.nn.Module, ld: Dict[str, Any], which: str = "test", lags_key: str = "test_lags") -> Dict[str, Any]:
    model.eval()
    ok = None
    tot = 0
    preds = []
    for xb, yb in ld[which]:
        out = model(xb, return_sequence=True)
        c = (out.argmax(-1) == yb).float()
        ok = c.sum(0) if ok is None else ok + c.sum(0)
        tot += yb.size(0)
        preds.append(c)
    acc = (ok / max(1, tot) * 100.0).cpu().numpy()
    correct = torch.cat(preds, 0)
    shift = int(ld["shift"])
    lag_idx = ld[lags_key].to(correct.device)
    res: Dict[str, Any] = {
        "overall": float(acc[2:].mean()),
        "pre": float(acc[4:shift].mean()),
        "shock": float(acc[shift:shift + 2].mean()),
        "post": float(acc[shift + 2:].mean()),
    }
    for li, lag in enumerate(ld["lags"]):
        m_post = lag_idx[:, shift + 2:] == li
        res[f"lag{lag}"] = float(correct[:, shift + 2:][m_post].mean().item() * 100.0) if m_post.any() else float("nan")
        m_all = lag_idx[:, 2:] == li
        res[f"lag{lag}_all"] = float(correct[:, 2:][m_all].mean().item() * 100.0) if m_all.any() else float("nan")
    return res


@torch.no_grad()
def eval_stream_val(model: torch.nn.Module, ld: Dict[str, Any]) -> float:
    model.eval()
    ok = None
    tot = 0
    for xb, yb in ld["val"]:
        out = model(xb, return_sequence=True)
        c = (out.argmax(-1) == yb).float()
        ok = c.sum(0) if ok is None else ok + c.sum(0)
        tot += yb.size(0)
    acc = (ok / max(1, tot) * 100.0).cpu().numpy()
    return float(acc[2:].mean())


@torch.no_grad()
def eval_digits_acc(model: torch.nn.Module, loader: FastTensorDataLoader) -> float:
    model.eval()
    ok = 0
    tot = 0
    for xb, yb in loader:
        ok += int((model(xb).argmax(-1) == yb).sum().item())
        tot += int(yb.size(0))
    return float(ok / max(1, tot) * 100.0)


@torch.no_grad()
def measure_delay_stats(model: torch.nn.Module, ld: Dict[str, Any], task_name: str) -> Dict[str, float]:
    model.eval()
    loader_key = "test_stretched" if task_name == "T3_NoisyStretched_Digits" else "test"
    xb, _ = next(iter(ld[loader_key]))
    xb = xb[: min(256, xb.shape[0])]
    core = model.core
    B, T, _ = xb.shape
    st = core.init_state(B)
    ext_all = core.encode(xb)
    N = core.N
    off_mask = ~torch.eye(N, dtype=torch.bool, device=xb.device)

    mean_list = []
    spread_list = []
    span_list = []
    for t in range(T):
        st = core.step(st, ext_all[:, t], t_step=t)
        p = core.box * torch.tanh(st["rawp"] / core.box)
        _, delta = core._delays_from_p(p, st["ml"])
        delta_off = delta[:, off_mask]
        mean_list.append(float(delta_off.mean().item()))
        spread_list.append(float(delta_off.std(dim=-1).mean().item()))
        span_list.append(float((delta_off.max(dim=-1).values - delta_off.min(dim=-1).values).mean().item()))

    return {
        "mean_delay": float(np.mean(mean_list)),
        "delay_spread": float(np.mean(spread_list)),
        "delay_span": float(np.mean(span_list)),
    }


def fit_one(
    task_name: str,
    cond: str,
    lr: float,
    sigma_0: float,
    seed: int,
    epochs: int = DEFAULT_EPOCHS,
    val_every: int = DEFAULT_VAL_EVERY,
    track_traj: bool = False,
) -> Tuple[torch.nn.Module, float, List[float]]:
    ld = get_loaders(task_name)
    set_seed(seed)
    model = make_model(cond, task_name, sigma_0)

    if task_name in ("T1_MultiLag_2_5_9", "T2_DeepLag_2_5_8_11"):
        def loss_fn(m, xb, yb):
            out = m(xb, return_sequence=True)
            return F.cross_entropy(out[:, 2:].reshape(-1, 4), yb[:, 2:].reshape(-1))
        raw_val_fn = lambda m: eval_stream_val(m, ld)
    else:
        def loss_fn(m, xb, yb):
            return F.cross_entropy(m(xb), yb)
        # Task 3 inner selection uses stretched-noisy validation accuracy
        raw_val_fn = lambda m: eval_digits_acc(m, ld["val_stretched"])

    val_traj: List[float] = []
    if track_traj:
        def val_fn(m):
            s = float(raw_val_fn(m))
            val_traj.append(s)
            return s
    else:
        val_fn = raw_val_fn

    best_val = train_model_v5(
        model=model,
        loader=ld["train"],
        lr=lr,
        epochs=epochs,
        loss_fn=loss_fn,
        val_fn=val_fn,
        val_every=val_every,
    )
    return model, float(best_val), val_traj


def evaluate_seed(task_name: str, cond: str, lr: float, sigma_0: float, seed: int, epochs: int = DEFAULT_EPOCHS, val_every: int = DEFAULT_VAL_EVERY) -> Dict[str, Any]:
    ld = get_loaders(task_name)
    model, best_val, val_traj = fit_one(
        task_name=task_name,
        cond=cond,
        lr=lr,
        sigma_0=sigma_0,
        seed=seed,
        epochs=epochs,
        val_every=val_every,
        track_traj=True,
    )
    if task_name in ("T1_MultiLag_2_5_9", "T2_DeepLag_2_5_8_11"):
        rec = eval_stream_metrics(model, ld, "test", "test_lags")
    else:
        rec = {
            "acc_standard": eval_digits_acc(model, ld["test_standard"]),
            "acc_stretched": eval_digits_acc(model, ld["test_stretched"]),
            "val_standard": eval_digits_acc(model, ld["val"]),
            "val_stretched": best_val,
        }
    rec["val"] = best_val
    rec["val_traj"] = val_traj
    rec.update(measure_delay_stats(model, ld, task_name))
    del model
    free_cuda()
    return rec


def run_smoke(logger: MarathonLogger) -> None:
    logger.log("EXP25 SMOKE TEST START (2 epochs, 1 val seed, 1 test seed)", to_stdout=True)
    for task_name in TASKS:
        ld = get_loaders(task_name)
        for cond in CONDS:
            probe = make_model(cond, task_name, 0.35)
            n_params = count_params(probe)
            tol_ok = abs(n_params - BUDGET) / float(BUDGET) <= 0.01
            del probe
            assert tol_ok, f"Budget mismatch on {task_name}/{cond}: {n_params}"

        # Train N5 and N6 for 2 epochs as smoke check
        for cond in ("N1_Det_Static3D", "N5_SpatialAnneal_Dynamic3D", "N6_SoftGaussianTap_Anneal"):
            t0 = time.time()
            rec = evaluate_seed(task_name, cond, lr=3e-3, sigma_0=0.35, seed=42, epochs=2, val_every=2)
            dt = time.time() - t0
            pm_key = ld["primary_metric"]
            assert math.isfinite(rec[pm_key]) and math.isfinite(rec["delay_spread"])
            logger.log(
                f"  [smoke] {task_name} {SHORT[cond]}: {pm_key}={rec[pm_key]:.2f} "
                f"delay={rec['mean_delay']:.2f} spread={rec['delay_spread']:.2f} ({dt:.2f}s)",
                to_stdout=True,
            )
    logger.log("EXP25 SMOKE TEST PASS", to_stdout=True)


def run_all(logger: MarathonLogger) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    logger.log("=== Exp 25 START (3 tasks x 6 conds, 60 epochs, 3 val + 10 test seeds) ===", to_stdout=True)
    for task_name in TASKS:
        ld = get_loaders(task_name)
        pm = ld["primary_metric"]
        for cond in CONDS:
            ckpt = RESULTS / f"exp25_{task_name}_{cond}.json"
            probe = make_model(cond, task_name, 0.35)
            n_params = count_params(probe)
            macs = model_macs(probe, T=int(ld["T"]), per_step_readout=(task_name != "T3_NoisyStretched_Digits"))
            del probe
            free_cuda()

            has_sigma = bool(CONDITIONS_V5[cond]["has_sigma"])
            meta = {
                "task": task_name,
                "cond": cond,
                "params": int(n_params),
                "macs": float(macs),
                "epochs": DEFAULT_EPOCHS,
                "val_every": DEFAULT_VAL_EVERY,
                "l_buf": int(ld["l_buf"]),
                "T": int(ld["T"]),
                "primary_metric": pm,
                "val_selection_metric": "val_stretched" if task_name == "T3_NoisyStretched_Digits" else "val_overall",
            }
            run_condition_resumable(
                ckpt_path=ckpt,
                val_fn=lambda lr, s0, vs, tn=task_name, cd=cond: fit_one(tn, cd, lr, s0, vs, DEFAULT_EPOCHS, DEFAULT_VAL_EVERY, False)[1],
                test_fn=lambda lr, s0, sd, tn=task_name, cd=cond: evaluate_seed(tn, cd, lr, s0, sd, DEFAULT_EPOCHS, DEFAULT_VAL_EVERY),
                has_sigma=has_sigma,
                cond_name=f"{task_name}/{SHORT[cond]}",
                meta=meta,
                val_seeds=VAL_SEEDS,
                test_seeds=SEEDS_10,
                lr_grid=LR_GRID,
                sigma0_grid=SIGMA0_GRID,
                default_sigma0=0.35,
                logger=logger,
                summary_metric=pm,
            )
    logger.log("=== Exp 25 RUN COMPLETE ===", to_stdout=True)


def _task_metrics(task_name: str) -> List[str]:
    if task_name == "T1_MultiLag_2_5_9":
        return ["overall", "pre", "shock", "post", "lag2", "lag5", "lag9", "mean_delay", "delay_spread"]
    if task_name == "T2_DeepLag_2_5_8_11":
        return ["overall", "pre", "shock", "post", "lag2", "lag5", "lag8", "lag11", "mean_delay", "delay_spread"]
    return ["acc_stretched", "acc_standard", "val_stretched", "val_standard", "mean_delay", "delay_spread"]


def aggregate(logger: MarathonLogger = None) -> Dict[str, Any]:
    raw: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for task_name in TASKS:
        for cond in CONDS:
            p = RESULTS / f"exp25_{task_name}_{cond}.json"
            if not p.exists():
                raise FileNotFoundError(f"Missing checkpoint: {p}")
            with open(p, "r", encoding="utf-8") as f:
                raw[(task_name, cond)] = json.load(f)

    tasks_out: Dict[str, Any] = {}
    for task_name in TASKS:
        metrics = _task_metrics(task_name)
        per_seed: Dict[str, Dict[str, List[float]]] = {}
        desc: Dict[str, Dict[str, Dict[str, float]]] = {}
        hparams: Dict[str, Dict[str, Any]] = {}
        val_trajs: Dict[str, Dict[str, List[float]]] = {}

        for cond in CONDS:
            st = raw[(task_name, cond)]
            seeds_sorted = sorted(st["seeds"], key=lambda r: int(r["seed"]))
            per_seed[cond] = {m: [float(r[m]) for r in seeds_sorted] for m in metrics}
            desc[cond] = {m: describe_10seed(per_seed[cond][m]) for m in metrics}
            hparams[cond] = {
                "best_lr": float(st["best_lr"]),
                "best_sigma0": float(st["best_sigma0"]),
                "best_obj": float(st["best_obj"]),
                "params": int(st["meta"]["params"]),
                "macs": float(st["meta"]["macs"]),
                "val_configs": st["val_configs"],
            }
            traj_mat = np.array([r["val_traj"] for r in seeds_sorted], dtype=np.float64)
            val_trajs[cond] = {
                "epochs": list(range(DEFAULT_VAL_EVERY, DEFAULT_EPOCHS + 1, DEFAULT_VAL_EVERY)),
                "mean": traj_mat.mean(axis=0).tolist(),
                "sd": (traj_mat.std(axis=0, ddof=1) if traj_mat.shape[0] > 1 else np.zeros(traj_mat.shape[1])).tolist(),
            }

        tests: Dict[str, Dict[str, Any]] = {}
        for m in metrics:
            fam: Dict[str, Dict[str, Any]] = {}
            for a, b, label in CONTRASTS:
                res = paired_test_v5(per_seed[a][m], per_seed[b][m], tost_margin=1.0)
                res["label"] = label
                res["a"] = a
                res["b"] = b
                fam[f"{a}__vs__{b}"] = res
            add_holm(fam, key="p_t", out_key="p_holm")
            add_holm(fam, key="p_pm", out_key="p_pm_holm")
            tests[m] = fam

        tasks_out[task_name] = {
            "metrics": metrics,
            "hparams": hparams,
            "per_seed": per_seed,
            "desc": desc,
            "tests": tests,
            "val_trajs": val_trajs,
        }

    summary = {
        "experiment": "exp25_spatial_langevin_annealing",
        "budget": BUDGET,
        "epochs": DEFAULT_EPOCHS,
        "val_every": DEFAULT_VAL_EVERY,
        "e_anneal": int(0.75 * DEFAULT_EPOCHS),
        "val_seeds": VAL_SEEDS,
        "test_seeds": SEEDS_10,
        "conditions": CONDS,
        "contrasts": [{"a": a, "b": b, "label": lb} for a, b, lb in CONTRASTS],
        "tasks": tasks_out,
    }
    atomic_write_json(RESULTS / "exp25_spatial_langevin_annealing.json", summary)
    if logger is not None:
        logger.log("Saved results/exp25_spatial_langevin_annealing.json", to_stdout=True)
    return summary


def _pm_stars(sd_a: float, sd_b: float, p_pm: float) -> str:
    if sd_a < sd_b:
        if p_pm < 0.01:
            return "**"
        if p_pm < 0.05:
            return "*"
    return ""


def plot_results(summary: Dict[str, Any]) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
    })

    fig = plt.figure(figsize=(19.5, 11.2))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.33)
    x = np.arange(len(CONDS))
    w = 0.36

    t1 = summary["tasks"]["T1_MultiLag_2_5_9"]
    t2 = summary["tasks"]["T2_DeepLag_2_5_8_11"]
    t3 = summary["tasks"]["T3_NoisyStretched_Digits"]

    # (a) Task 1: overall & lag9 accuracy (mean +/- SD)
    ax = fig.add_subplot(gs[0, 0])
    m_ov = [t1["desc"][c]["overall"]["mean"] for c in CONDS]
    s_ov = [t1["desc"][c]["overall"]["sd"] for c in CONDS]
    m_l9 = [t1["desc"][c]["lag9"]["mean"] for c in CONDS]
    s_l9 = [t1["desc"][c]["lag9"]["sd"] for c in CONDS]
    colors_bar = [COLS[SHORT[c]] for c in CONDS]
    ax.bar(x - w / 2, m_ov, w, yerr=s_ov, color=colors_bar, edgecolor="k", capsize=3, alpha=0.90, label="Overall (t>=2)")
    ax.bar(x + w / 2, m_l9, w, yerr=s_l9, color=colors_bar, edgecolor="k", capsize=3, alpha=0.48, hatch="//", label="Lag 9 (post-shift)")
    ax.axhline(100.0, color="#7F8C8D", ls=":", lw=0.9)
    lo1 = min(min(t1["per_seed"][c]["overall"]) for c in CONDS)
    lo1 = min(lo1, min(min(t1["per_seed"][c]["lag9"]) for c in CONDS))
    ax.set_ylim(max(0, lo1 - 6), 118)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[c] for c in CONDS], fontweight="bold")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("(a) T1 MultiLag {2,5,9}: Overall & Lag-9 Acc", fontweight="bold")
    ax.legend(loc="upper right", ncol=2, fontsize=8, framealpha=0.95)
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (b) Task 2: overall & deep lag11 accuracy (mean +/- SD)
    ax = fig.add_subplot(gs[0, 1])
    m_ov2 = [t2["desc"][c]["overall"]["mean"] for c in CONDS]
    s_ov2 = [t2["desc"][c]["overall"]["sd"] for c in CONDS]
    m_l11 = [t2["desc"][c]["lag11"]["mean"] for c in CONDS]
    s_l11 = [t2["desc"][c]["lag11"]["sd"] for c in CONDS]
    ax.bar(x - w / 2, m_ov2, w, yerr=s_ov2, color=colors_bar, edgecolor="k", capsize=3, alpha=0.90, label="Overall (t>=2)")
    ax.bar(x + w / 2, m_l11, w, yerr=s_l11, color=colors_bar, edgecolor="k", capsize=3, alpha=0.48, hatch="//", label="Deep Lag 11 (post)")
    ax.axhline(100.0, color="#7F8C8D", ls=":", lw=0.9)
    lo2 = min(min(t2["per_seed"][c]["overall"]) for c in CONDS)
    lo2 = min(lo2, min(min(t2["per_seed"][c]["lag11"]) for c in CONDS))
    ax.set_ylim(max(0, lo2 - 6), 114)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[c] for c in CONDS], fontweight="bold")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("(b) T2 DeepLag {2,5,8,11}: Overall & Lag-11 Acc", fontweight="bold")
    ax.legend(loc="upper right", ncol=2, fontsize=8, framealpha=0.95)
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (c) Task 3: Noisy-stretched & standard load_digits accuracy
    ax = fig.add_subplot(gs[0, 2])
    m_st = [t3["desc"][c]["acc_stretched"]["mean"] for c in CONDS]
    s_st = [t3["desc"][c]["acc_stretched"]["sd"] for c in CONDS]
    m_sd = [t3["desc"][c]["acc_standard"]["mean"] for c in CONDS]
    s_sd = [t3["desc"][c]["acc_standard"]["sd"] for c in CONDS]
    ax.bar(x - w / 2, m_st, w, yerr=s_st, color=colors_bar, edgecolor="k", capsize=3, alpha=0.90, label="Stretched + Noise")
    ax.bar(x + w / 2, m_sd, w, yerr=s_sd, color=colors_bar, edgecolor="k", capsize=3, alpha=0.45, hatch="..", label="Standard + Noise")
    for i, c in enumerate(CONDS):
        vals = t3["per_seed"][c]["acc_stretched"]
        ax.scatter(np.full(len(vals), i - w / 2), vals, s=11, color="k", alpha=0.65, zorder=4)
    ax.axhline(100.0, color="#7F8C8D", ls=":", lw=0.9)
    lo3 = min(min(t3["per_seed"][c]["acc_stretched"]) for c in CONDS)
    lo3 = min(lo3, min(min(t3["per_seed"][c]["acc_standard"]) for c in CONDS))
    ax.set_ylim(max(0, lo3 - 5), 103)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[c] for c in CONDS], fontweight="bold")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("(c) T3 Noisy-Stretched Digits (std=0.28)", fontweight="bold")
    ax.legend(loc="upper right", ncol=2, fontsize=8, framealpha=0.95)
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (d) Inter-seed SD across tasks + Pitman-Morgan significance stars
    ax = fig.add_subplot(gs[1, 0])
    task_items = [
        ("T1 overall", t1, "overall", "#2C3E50"),
        ("T2 overall", t2, "overall", "#8E44AD"),
        ("T3 stretched", t3, "acc_stretched", "#16A085"),
    ]
    bw = 0.25
    pm_ref = {
        "N4_SpatialAnneal_Static3D": "N1_Det_Static3D",
        "N5_SpatialAnneal_Dynamic3D": "N2_Det_Dynamic3D",
        "N6_SoftGaussianTap_Anneal": "N2_Det_Dynamic3D",
    }
    max_sd = 0.0
    for ti, (tlabel, td, mkey, tcol) in enumerate(task_items):
        sds = [td["desc"][c][mkey]["sd"] for c in CONDS]
        max_sd = max(max_sd, max(sds))
        xpos = x + (ti - 1.0) * bw
        ax.bar(xpos, sds, bw, color=tcol, edgecolor="k", alpha=0.82, label=tlabel)
        for ci, c in enumerate(CONDS):
            if c in pm_ref:
                ref_c = pm_ref[c]
                t_res = td["tests"][mkey][f"{c}__vs__{ref_c}"]
                star = _pm_stars(t_res["sd_a"], t_res["sd_b"], t_res["p_pm"])
                if star:
                    ax.text(
                        xpos[ci],
                        sds[ci] + 0.12,
                        star,
                        ha="center",
                        va="bottom",
                        fontsize=10.0,
                        fontweight="bold",
                        color="#C0392B",
                    )
    ax.set_ylim(0, max_sd * 1.24 + 0.3)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[c] for c in CONDS], fontweight="bold")
    ax.set_ylabel("Inter-seed SD (percentage pts)")
    ax.set_title("(d) Inter-Seed SD (* p_PM<0.05, ** <0.01 vs Det)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.95)
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (e) Cosine spatial temperature kappa(e) & T2 validation crystallization trajectory
    ax = fig.add_subplot(gs[1, 1])
    e_anneal = int(0.75 * DEFAULT_EPOCHS)
    ep_grid = np.arange(0, DEFAULT_EPOCHS + 1)
    kappa = np.where(ep_grid < e_anneal, 0.5 * (1.0 + np.cos(np.pi * ep_grid / float(e_anneal))), 0.0)

    ax.axvspan(e_anneal, DEFAULT_EPOCHS + 2, color="#EAEDED", alpha=0.75, zorder=0)
    ax.axvline(e_anneal, color="#7F8C8D", ls=":", lw=1.2, zorder=1)
    for c in CONDS:
        vt = t2["val_trajs"][c]
        eps = np.array(vt["epochs"], dtype=float)
        mn = np.array(vt["mean"], dtype=float)
        se = np.array(vt["sd"], dtype=float) / math.sqrt(len(SEEDS_10))
        col = COLS[SHORT[c]]
        lw = 2.2 if SHORT[c] in ("N5", "N6", "N2") else 1.5
        ax.plot(eps, mn, "-o", ms=4, lw=lw, color=col, label=SHORT[c], zorder=3)
        ax.fill_between(eps, mn - se, mn + se, color=col, alpha=0.12, zorder=2)

    ax.set_xlim(0, DEFAULT_EPOCHS + 2)
    ax.set_ylim(26, 90)
    ax.set_xlabel("Training Epoch (e)")
    ax.set_ylabel("T2 Validation Accuracy (%)")
    ax.set_title("(e) Cosine Temperature & T2 Crystallization", fontweight="bold")
    ax.grid(ls="--", alpha=0.35)

    ax2 = ax.twinx()
    ax2.plot(ep_grid, kappa, "--", color="#1C2833", lw=1.8, label="kappa(e)")
    ax2.set_ylabel("Normalized Temp kappa(e)", color="#1C2833")
    ax2.set_ylim(-0.06, 1.15)
    ax2.text(e_anneal + 0.8, 0.34, "Crystallization\n(sigma_pos = 0)", fontsize=7.8, color="#2C3E50", fontweight="bold")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, bbox_to_anchor=(0.98, 0.02), loc="lower right", fontsize=7.4, ncol=2, framealpha=0.95)

    # (f) Paired accuracy gain & 95% CI forest plot
    ax = fig.add_subplot(gs[1, 2])
    forest_tasks = [
        ("T1 overall", t1, "overall", "#2C3E50", +0.34),
        ("T2 overall", t2, "overall", "#8E44AD", 0.0),
        ("T3 stretched", t3, "acc_stretched", "#16A085", -0.34),
    ]
    ys = (np.arange(len(CONTRASTS))[::-1] * 1.35).astype(float)
    texts = []
    for ti, (tlabel, td, mkey, tcol, yoff) in enumerate(forest_tasks):
        for ri, (a, b, clabel) in enumerate(CONTRASTS):
            t_res = td["tests"][mkey][f"{a}__vs__{b}"]
            diff = float(t_res["mean_diff"])
            lo, hi = t_res["ci95"] if t_res["ci95"] else (diff, diff)
            yy = ys[ri] + yoff
            ax.errorbar(
                diff,
                yy,
                xerr=[[max(0.0, diff - lo)], [max(0.0, hi - diff)]],
                fmt="o",
                ms=5,
                lw=1.4,
                capsize=2.5,
                color=tcol,
                label=tlabel if ri == 0 else None,
                zorder=3,
            )
            star = "*" if t_res["p_holm"] < 0.05 else ""
            texts.append(
                ax.text(
                    diff,
                    yy + 0.08,
                    f"{diff:+.2f}{star}",
                    fontsize=7.0,
                    color=tcol,
                    va="bottom",
                    ha="center",
                    fontweight="bold" if star else "normal",
                    bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.82),
                    zorder=5,
                )
            )
    ax.axvline(0.0, color="k", lw=0.9, ls="-")
    ax.set_yticks(ys)
    ax.set_yticklabels([lb for _, _, lb in CONTRASTS], fontweight="bold", fontsize=9)
    ax.set_ylim(-0.75, ys[0] + 0.85)
    ax.set_xlabel("Paired Accuracy Difference (pt, 95% CI)")
    ax.set_title("(f) Paired Gain Forest Plot (* p_holm<0.05)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.8, framealpha=0.95)
    ax.grid(axis="x", ls="--", alpha=0.35)
    adjust_text(
        texts,
        ax=ax,
        only_move={"texts": "x"},
        expand=(1.05, 1.0),
        force_text=(0.25, 0.0),
    )

    fig.suptitle(
        "Exp 25 (TNN-V): Spatial Langevin Annealing vs Deterministic & State-Noise Controls (~8.0K Params, 10 Seeds, 60 Epochs)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    out_png = FIGS / "exp25_tnn_v5_spatial_langevin.png"
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {out_png}")


def print_summary(summary: Dict[str, Any]) -> None:
    for tname in TASKS:
        td = summary["tasks"][tname]
        pm = "acc_stretched" if tname == "T3_NoisyStretched_Digits" else "overall"
        print(f"\n=== {tname} (primary={pm}) ===")
        for c in CONDS:
            hp = td["hparams"][c]
            d_pm = td["desc"][c][pm]
            d_sp = td["desc"][c]["delay_spread"]
            extra = ""
            if tname == "T1_MultiLag_2_5_9":
                extra = f" lag9={td['desc'][c]['lag9']['mean']:.2f}+/-{td['desc'][c]['lag9']['sd']:.2f}"
            elif tname == "T2_DeepLag_2_5_8_11":
                extra = f" lag11={td['desc'][c]['lag11']['mean']:.2f}+/-{td['desc'][c]['lag11']['sd']:.2f}"
            else:
                extra = f" std={td['desc'][c]['acc_standard']['mean']:.2f}+/-{td['desc'][c]['acc_standard']['sd']:.2f}"
            print(
                f"  {SHORT[c]} params={hp['params']} lr*={hp['best_lr']:.0e} s0*={hp['best_sigma0']:.2f} "
                f"{pm}={d_pm['mean']:.2f}+/-{d_pm['sd']:.2f}{extra} spread={d_sp['mean']:.3f}"
            )
        print("  Contrasts (primary):")
        for a, b, lb in CONTRASTS:
            tr = td["tests"][pm][f"{a}__vs__{b}"]
            print(
                f"    {lb:8s}: diff={tr['mean_diff']:+.2f} p_t={tr['p_t']:.4f} p_holm={tr['p_holm']:.4f} "
                f"p_w={tr['p_wilcoxon']:.4f} dz={tr['cohen_dz']:+.2f} p_tost={tr['p_tost']:.4f} "
                f"sd_ratio={tr['sd_ratio']:.3f} p_pm={tr['p_pm']:.4f}"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run 2-epoch smoke verification only")
    ap.add_argument("--run", action="store_true", help="Run full resumable 10-seed experiment")
    ap.add_argument("--plot", action="store_true", help="Aggregate JSONs and generate 2x3 figure")
    args = ap.parse_args()

    if not (args.smoke or args.run or args.plot):
        args.run = True
        args.plot = True

    logger = MarathonLogger(LOG_PATH)
    if args.smoke:
        run_smoke(logger)
        return
    if args.run:
        run_all(logger)
    if args.plot:
        summary = aggregate(logger)
        plot_results(summary)
        print_summary(summary)


if __name__ == "__main__":
    main()
