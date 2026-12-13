"""
Exp 21 (TNN-IV): 3D position (none / random / learned-static / dynamic) x coupling (distance-coupled /
myelinated) x delay line, six conditions at ~8.0K parameters, 10 seeds, two non-bilinear tasks.

  Task A: multi-lag symbolic stream (lags 2/5/9 switch mid-episode)
  Task B: real handwritten digits (sklearn load_digits) scanned with pauses; standard and stretched test

Usage:
  python experiments/exp21_geometry_delay_disentangle.py --run      (resumable; trains everything)
  python experiments/exp21_geometry_delay_disentangle.py --plot
"""
import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
from adjustText import adjust_text

from src.tnn_v4 import (CONDITIONS, SEEDS_10, count_params, free_cuda, set_seed, sweep_lr, tnn_model_macs, train_model)
from src.tnn_v4.benchmarks_v4 import get_digits_stream_loaders, get_symbol_stream_loaders
from src.tnn_v4.factory_v4 import build_tnn
from src.tnn_v4.harness_v4 import (digits_loss, final_acc, stats_block, stream_loss, symbol_metrics, symbol_val_score)

torch.set_float32_matmul_precision("high")
RESULTS = PROJECT_ROOT / "results"
FIGS = PROJECT_ROOT / "figures"
DEV = torch.device("cuda")
EPOCHS = 32
CONDS = list(CONDITIONS.keys())
SHORT = {c: c.split("_")[0] for c in CONDS}
COLS = {"C1": "#7F8C8D", "C2": "#2980B9", "C3": "#1ABC9C", "C4": "#E67E22", "C5": "#8E44AD", "C6": "#C0392B"}
PAIRS = [
    ("C5_StaticPos_MyelinatedDelay", "C2_StaticPos_CoupledDelay"),
    ("C6_DynamicPos_MyelinatedDelay", "C3_DynamicPos_CoupledDelay"),
    ("C6_DynamicPos_MyelinatedDelay", "C5_StaticPos_MyelinatedDelay"),
    ("C3_DynamicPos_CoupledDelay", "C2_StaticPos_CoupledDelay"),
    ("C5_StaticPos_MyelinatedDelay", "C4_RandomPos_MyelinatedDelay"),
    ("C5_StaticPos_MyelinatedDelay", "C1_ContentAttn_NoDelay"),
    ("C6_DynamicPos_MyelinatedDelay", "C1_ContentAttn_NoDelay"),
]
METRICS_A = ["overall", "lag2", "lag5", "lag9"]
METRICS_B = ["acc_standard", "acc_stretched"]

_LD = {}


def loaders(task):
    if task not in _LD:
        _LD[task] = get_symbol_stream_loaders(False) if task == "A" else get_digits_stream_loaders()
    return _LD[task]


def make(cond, task):
    ld = loaders(task)
    return build_tnn(cond, ld["d_in"], ld["d_out"], 8000).to(DEV)


def fit(cond, task, seed, lr):
    ld = loaders(task)
    set_seed(seed)
    model = make(cond, task)
    if task == "A":
        loss_fn = lambda m, xb, yb: stream_loss(m, xb, yb)
        val_fn = lambda m: symbol_val_score(m, ld)
    else:
        loss_fn = lambda m, xb, yb: digits_loss(m, xb, yb)
        val_fn = lambda m: final_acc(m, ld["val"])
    best = train_model(model, ld["train"], lr, EPOCHS, loss_fn, val_fn)
    return model, best


def evaluate(model, task):
    ld = loaders(task)
    if task == "A":
        r = symbol_metrics(model, ld, "test", "test_lags")
        return r
    return {"acc_standard": final_acc(model, ld["test_standard"]), "acc_stretched": final_acc(model, ld["test_stretched"])}


def run_all():
    RESULTS.mkdir(exist_ok=True)
    for task in ("A", "B"):
        for cond in CONDS:
            path = RESULTS / f"exp21_{task}_{cond}.json"
            if path.exists():
                print(f"[skip] {path.name}", flush=True)
                continue
            t0 = time.time()
            print(f"[Exp21 {task} {cond}] LR sweep (seed 0)", flush=True)
            best_lr, sweep = sweep_lr(lambda lr: fit(cond, task, 0, lr)[1])
            free_cuda()
            print(f"  best lr={best_lr:.0e} sweep={sweep}", flush=True)
            out = dict(task=task, cond=cond, lr=best_lr, sweep=sweep, seeds=[])
            probe = make(cond, task)
            out["params"] = count_params(probe)
            ld = loaders(task)
            T = ld["T"]
            out["macs"] = tnn_model_macs(probe, T, per_step_readout=(task == "A"))
            del probe
            for seed in SEEDS_10:
                model, val = fit(cond, task, seed, best_lr)
                rec = evaluate(model, task)
                rec["seed"] = seed
                rec["val"] = val
                out["seeds"].append(rec)
                key = "overall" if task == "A" else "acc_stretched"
                extra = f" lag9={rec['lag9']:.1f}" if task == "A" else f" std={rec['acc_standard']:.1f}"
                print(f"  seed {seed}: {key}={rec[key]:.2f}{extra} val={val:.2f}", flush=True)
                del model
                free_cuda()
            path.write_text(json.dumps(out, indent=2), encoding="utf-8")
            print(f"[done {task} {cond}] {time.time() - t0:.0f}s", flush=True)


def aggregate():
    R = {}
    for task in ("A", "B"):
        for cond in CONDS:
            R[(task, cond)] = json.loads((RESULTS / f"exp21_{task}_{cond}.json").read_text(encoding="utf-8"))
    per_seed_A = {c: {m: [s[m] for s in R[("A", c)]["seeds"]] for m in METRICS_A} for c in CONDS}
    per_seed_B = {c: {m: [s[m] for s in R[("B", c)]["seeds"]] for m in METRICS_B} for c in CONDS}
    descA, testsA = stats_block(per_seed_A, PAIRS, METRICS_A)
    descB, testsB = stats_block(per_seed_B, PAIRS, METRICS_B)
    composite = {}
    for c in CONDS:
        composite[c] = float(np.mean([descA[c]["overall"]["mean"], descB[c]["acc_standard"]["mean"],
                                      descB[c]["acc_stretched"]["mean"]]))
    cand = ["C5_StaticPos_MyelinatedDelay", "C6_DynamicPos_MyelinatedDelay"]
    best = max(cand, key=lambda c: composite[c])
    summary = dict(
        seeds=SEEDS_10, epochs=EPOCHS, conditions=CONDS,
        params={c: R[("A", c)]["params"] for c in CONDS}, params_B={c: R[("B", c)]["params"] for c in CONDS},
        macs_A={c: R[("A", c)]["macs"] for c in CONDS}, macs_B={c: R[("B", c)]["macs"] for c in CONDS},
        lr_A={c: R[("A", c)]["lr"] for c in CONDS}, lr_B={c: R[("B", c)]["lr"] for c in CONDS},
        sweep_A={c: R[("A", c)]["sweep"] for c in CONDS}, sweep_B={c: R[("B", c)]["sweep"] for c in CONDS},
        desc_A=descA, tests_A=testsA, desc_B=descB, tests_B=testsB,
        composite=composite, best_tnn_v4_mode=best,
        per_seed_A=per_seed_A, per_seed_B=per_seed_B,
    )
    (RESULTS / "exp21_geometry_delay_disentangle.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def forest(ax, tests, metric, title):
    names = [f"{SHORT[a]} - {SHORT[b]}" for a, b in PAIRS]
    ys = np.arange(len(PAIRS))[::-1]
    texts = []
    for y, (a, b) in zip(ys, PAIRS):
        t = tests[metric][f"{a}__vs__{b}"]
        lo, hi = t["ci95"] if t["ci95"] else (t["mean_diff"], t["mean_diff"])
        sig = t["p_holm"] < 0.05
        ax.errorbar(t["mean_diff"], y, xerr=[[t["mean_diff"] - lo], [hi - t["mean_diff"]]], fmt="o",
                    color="#C0392B" if sig else "#34495E", capsize=3, ms=6)
        texts.append(ax.text(t["mean_diff"], y + 0.22, f"{t['mean_diff']:+.1f} (p_holm={t['p_holm']:.3f}, {t['wins_a']}/10)", fontsize=6.5))
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(ys)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Paired difference (pt), 95% CI")
    ax.set_title(title, fontsize=10)
    ax.grid(axis="x", ls="--", alpha=0.35)
    adjust_text(texts, ax=ax)


def plot():
    S = aggregate()
    dA, dB = S["desc_A"], S["desc_B"]
    fig = plt.figure(figsize=(19, 10.5))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.34)
    x = np.arange(len(CONDS))

    ax = fig.add_subplot(gs[0, 0])
    for i, c in enumerate(CONDS):
        vals = S["per_seed_A"][c]["overall"]
        ax.bar(i, dA[c]["overall"]["mean"], yerr=dA[c]["overall"]["sd"], color=COLS[SHORT[c]], edgecolor="k", capsize=3, alpha=0.85)
        ax.scatter([i] * len(vals), vals, s=10, color="k", zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[c] for c in CONDS])
    lo = min(dA[c]["overall"]["min"] for c in CONDS)
    ax.set_ylim(max(0, lo - 6), 100)
    ax.set_ylabel("Task A overall accuracy (%)")
    ax.set_title("A: multi-lag symbolic stream (10 seeds)")
    ax.grid(axis="y", ls="--", alpha=0.35)

    ax = fig.add_subplot(gs[0, 1])
    w = 0.13
    for i, c in enumerate(CONDS):
        ms = [dA[c][f"lag{l}"]["mean"] for l in (2, 5, 9)]
        ss = [dA[c][f"lag{l}"]["sd"] for l in (2, 5, 9)]
        ax.bar(np.arange(3) + (i - 2.5) * w, ms, w, yerr=ss, color=COLS[SHORT[c]], edgecolor="k", capsize=2, label=SHORT[c])
    ax.set_xticks(range(3))
    ax.set_xticklabels(["lag 2", "lag 5", "lag 9"])
    ax.set_ylabel("Accuracy after shift (%)")
    ax.set_title("A: accuracy by binding lag")
    ax.legend(fontsize=7, ncol=3)
    ax.grid(axis="y", ls="--", alpha=0.35)

    ax = fig.add_subplot(gs[0, 2])
    for j, (m, lab) in enumerate([("acc_standard", "standard"), ("acc_stretched", "stretched (8-step gap)")]):
        ms = [dB[c][m]["mean"] for c in CONDS]
        ss = [dB[c][m]["sd"] for c in CONDS]
        ax.bar(x + (j - 0.5) * 0.38, ms, 0.38, yerr=ss, capsize=2, edgecolor="k", alpha=0.85 if j == 0 else 0.55,
               color=[COLS[SHORT[c]] for c in CONDS], hatch="" if j == 0 else "//")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[c] for c in CONDS])
    ax.set_ylabel("Digit accuracy (%)")
    ax.set_title("B: real digits, solid = standard, hatched = stretched")
    ax.grid(axis="y", ls="--", alpha=0.35)

    forest(fig.add_subplot(gs[1, 0]), S["tests_A"], "overall", "A overall: paired differences")
    forest(fig.add_subplot(gs[1, 1]), S["tests_A"], "lag9", "A lag 9: paired differences")
    forest(fig.add_subplot(gs[1, 2]), S["tests_B"], "acc_stretched", "B stretched: paired differences")
    fig.suptitle("Exp 21: position, coupling and delay-line disentanglement (~8.0K params, 10 seeds)", fontsize=13, fontweight="bold")
    fig.savefig(FIGS / "exp21_tnn_v4_geometry_delay_disentangle.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    for c in CONDS:
        print(f"{c:32s} params={S['params'][c]} lr_A={S['lr_A'][c]:.0e} A_overall={dA[c]['overall']['mean']:.2f}+/-{dA[c]['overall']['sd']:.2f} "
              f"lag9={dA[c]['lag9']['mean']:.2f} B_std={dB[c]['acc_standard']['mean']:.2f} B_str={dB[c]['acc_stretched']['mean']:.2f}")
    print("best_tnn_v4_mode:", S["best_tnn_v4_mode"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    if a.run:
        run_all()
    if a.plot:
        plot()
