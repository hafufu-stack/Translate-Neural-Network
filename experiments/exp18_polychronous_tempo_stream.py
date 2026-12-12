"""
Exp 18 (TNN v3): Variable-Tempo Polychronous Binding Stream (5 Seeds)
=====================================================================
Tests whether moving 3D delay lines outperform fixed-coordinate delay lines and
Static-GRU when the required coincidence/order lag Delta-T switches mid-episode
among {2, 4, 7} tokens.

Usage:
  python experiments/exp18_polychronous_tempo_stream.py --model NAME   (GRU, V3_STATIC, V3_DYN)
  python experiments/exp18_polychronous_tempo_stream.py --plot
"""
import argparse
import json
import sys
from pathlib import Path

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

from src.tnn import StaticGRU, count_trainable_parameters, estimate_model_macs
from src.tnn_v2.train_utils import set_seed, train_generic
from src.tnn_v3 import (
    PolychronousTNNModel,
    control_overhead_v3,
    estimate_v3_macs,
    get_polychronous_tempo_loaders,
    paired_stats,
)

torch.set_float32_matmul_precision("high")
RESULTS = PROJECT_ROOT / "results"
FIGS = PROJECT_ROOT / "figures"
SEEDS = [42, 137, 256, 1024, 2026]
DEV = torch.device("cuda")
T, SHIFT = 16, 8
LAGS = (2, 4, 7)
NAMES = ["GRU", "V3_STATIC", "V3_DYN"]
LABELS = {
    "GRU": "Static-GRU",
    "V3_STATIC": "TNN v3 static-coords + fixed delay",
    "V3_DYN": "TNN v3 dynamic 3D delay",
}
SHORT = {"GRU": "Static\nGRU", "V3_STATIC": "Static coords\nfixed delay", "V3_DYN": "TNN v3\ndynamic delay"}
COLS = {"GRU": "#7F8C8D", "V3_STATIC": "#2980B9", "V3_DYN": "#C0392B"}


def build(name: str):
    if name == "GRU":
        return StaticGRU(16, 4, hidden_dim=34, n_layers=1, n_steps=T), "gru"
    static = (name == "V3_STATIC")
    return PolychronousTNNModel(
        16, 4, n_elements=18, d_h=21, rank_ctrl=3, rank_ord=4, l_buf=12,
        n_steps=T, K_microsteps=1, rho_act=0.35, rho_geom=0.6, ro_hidden=17,
        static_geometry=static,
    ), "v3"


@torch.no_grad()
def evaluate(model, kind, loader, test_lags):
    model.eval()
    ok_step = torch.zeros(T, device=DEV)
    preds_all, y_all = [], []
    delay_by_lag = {0: [], 1: [], 2: []}
    tot = 0
    off = 0
    for xb, yb in loader:
        bsz = xb.size(0)
        if kind == "gru":
            out = model(xb, return_Sequence=True)
        else:
            out, dg = model(xb, tau_morph=0.5, return_Sequence=True, return_diagnostics=True)
            # Track effective final delay per active tempo regime at t=15
            reg_end = test_lags[off:off + bsz, -1].to(DEV)
            d_sample = dg["final_delta"].mean(dim=(1, 2))
            for ri in (0, 1, 2):
                mask = (reg_end == ri)
                if mask.any():
                    delay_by_lag[ri].append(float(d_sample[mask].mean().item()))
        pred = out.argmax(-1)
        ok_step += (pred == yb).float().sum(0)
        preds_all.append(pred.cpu())
        y_all.append(yb.cpu())
        tot += bsz
        off += bsz

    per_step = (ok_step / tot * 100.0).cpu().numpy()
    P = torch.cat(preds_all, dim=0)
    Yt = torch.cat(y_all, dim=0)
    # Per-lag accuracy on valid full-lag window t >= 7
    lag_acc = {}
    for ri, lv in enumerate(LAGS):
        m = (test_lags[:, 7:] == ri)
        lag_acc[f"lag{lv}"] = float((P[:, 7:][m] == Yt[:, 7:][m]).float().mean().item() * 100.0)
    lag_delay = {
        f"delay_lag{lv}": (float(np.mean(delay_by_lag[ri])) if delay_by_lag[ri] else None)
        for ri, lv in enumerate(LAGS)
    }
    return per_step, lag_acc, lag_delay


def run_model(name: str):
    ld = get_polychronous_tempo_loaders(n_train_each=2560, n_val=512, n_test=1024, seq_len=T, shift_step=SHIFT)
    out = dict(name=name, seeds=[])
    for seed in SEEDS:
        set_seed(seed)
        model, kind = build(name)
        model = model.to(DEV)

        def loss_fn(m, xb, yb, tau):
            if kind == "gru":
                o = m(xb, return_Sequence=True)
                return F.cross_entropy(o[:, 2:].reshape(-1, 4), yb[:, 2:].reshape(-1))
            o, aux = m(xb, tau_morph=tau, return_Sequence=True, return_aux_loss=True)
            return F.cross_entropy(o[:, 2:].reshape(-1, 4), yb[:, 2:].reshape(-1)) + 0.04 * aux

        def val_fn(m):
            m.eval()
            with torch.no_grad():
                ok = tot = 0
                for xb, yb in ld["val"]:
                    o = m(xb, return_Sequence=True) if kind == "gru" else m(xb, tau_morph=0.5, return_Sequence=True)
                    ok += int((o[:, SHIFT:].argmax(-1) == yb[:, SHIFT:]).sum().item())
                    tot += yb[:, SHIFT:].numel()
            return ok / tot

        train_generic(model, ld["train"], DEV, epochs=42, lr=4.5e-3, loss_fn=loss_fn, val_fn=val_fn, val_every=6)
        per_step, lag_acc, lag_delay = evaluate(model, kind, ld["test"], ld["test_lags"])
        rec = dict(
            seed=seed,
            per_step=per_step.tolist(),
            overall=float(per_step[2:].mean()),
            pre=float(per_step[4:SHIFT].mean()),
            post=float(per_step[SHIFT + 1:].mean()),
            **lag_acc,
            **lag_delay,
        )
        out["seeds"].append(rec)
        print(
            f"[Exp18 {name} seed {seed}] overall={rec['overall']:.2f} post={rec['post']:.2f} "
            f"lag2={rec['lag2']:.2f} lag4={rec['lag4']:.2f} lag7={rec['lag7']:.2f}",
            flush=True,
        )
        if seed == SEEDS[0]:
            if kind == "gru":
                out["params"] = count_trainable_parameters(model)
                out["macs"] = estimate_model_macs(model, seq_len=T)["total_macs"]
            else:
                ov = control_overhead_v3(model)
                out["params"] = ov["params"]
                out["control_pct"] = ov["control_overhead_pct"]
                out["macs"] = estimate_v3_macs(model, seq_len=T)["total_macs"]

    (RESULTS / f"exp18_{name}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def plot():
    R = {n: json.loads((RESULTS / f"exp18_{n}.json").read_text(encoding="utf-8")) for n in NAMES}
    metrics = ["overall", "pre", "post", "lag2", "lag4", "lag7"]
    summary = {"models": {}, "paired_tests": {}}
    for n, r in R.items():
        summary["models"][n] = {
            k: [float(np.mean([s[k] for s in r["seeds"]])), float(np.std([s[k] for s in r["seeds"]]))]
            for k in metrics
        }
        summary["models"][n].update(params=r["params"], macs=r["macs"])
        if r["seeds"][0].get("delay_lag2") is not None:
            for lv in LAGS:
                summary["models"][n][f"delay_lag{lv}"] = [
                    float(np.mean([s[f"delay_lag{lv}"] for s in r["seeds"]])),
                    float(np.std([s[f"delay_lag{lv}"] for s in r["seeds"]])),
                ]

    for a, b in [("V3_DYN", "GRU"), ("V3_DYN", "V3_STATIC"), ("V3_STATIC", "GRU")]:
        summary["paired_tests"][f"{a}_vs_{b}"] = {
            k: paired_stats([s[k] for s in R[a]["seeds"]], [s[k] for s in R[b]["seeds"]])
            for k in metrics
        }
    (RESULTS / "exp18_polychronous_tempo.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig = plt.figure(figsize=(19, 10.5))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.30)

    # (0, 0) Per-step accuracy curves
    ax = fig.add_subplot(gs[0, 0])
    for n in NAMES:
        curves = np.array([s["per_step"] for s in R[n]["seeds"]])
        ax.errorbar(np.arange(T), curves.mean(0), yerr=curves.std(0), fmt="o-", color=COLS[n], lw=2, ms=4,
                    capsize=2, label=LABELS[n])
    ax.axvline(SHIFT, color="k", ls="--", lw=1.2)
    ax.axvspan(SHIFT, T - 1, color="#FADBD8", alpha=0.25)
    ax.set_xlabel("Token step t (tempo/lag switches at t=8)")
    ax.set_ylabel("Per-step accuracy (%)")
    ax.set_title("Variable-tempo stream accuracy (5 seeds)")
    ax.legend(fontsize=7.8, loc="lower left")
    ax.grid(ls="--", alpha=0.35)

    # (0, 1) Accuracy by active lag Delta-T in {2, 4, 7}
    ax = fig.add_subplot(gs[0, 1])
    x = np.arange(3)
    w = 0.25
    for j, n in enumerate(NAMES):
        ms = [summary["models"][n][f"lag{lv}"][0] for lv in LAGS]
        ss = [summary["models"][n][f"lag{lv}"][1] for lv in LAGS]
        ax.bar(x + (j - 1) * w, ms, w, yerr=ss, capsize=2, color=COLS[n], edgecolor="k", alpha=0.9, label=LABELS[n])
    ax.set_xticks(x)
    ax.set_xticklabels([f"Lag DT={lv}" for lv in LAGS], fontsize=9)
    ax.set_ylim(0, 74)
    ax.set_ylabel("Accuracy on t=7..15 (%)")
    ax.set_title("Accuracy stratified by binding lag (2 / 4 / 7 tokens)")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (0, 2) Overall / Pre / Post comparison bars
    ax = fig.add_subplot(gs[0, 2])
    x = np.arange(len(NAMES))
    w = 0.26
    for j, (k, c, lb) in enumerate([("pre", "#2980B9", "pre (t=4-7)"), ("post", "#C0392B", "post (t=9-15)"), ("overall", "#2C3E50", "overall (t=2-15)")]):
        ms = [summary["models"][n][k][0] for n in NAMES]
        ss = [summary["models"][n][k][1] for n in NAMES]
        ax.bar(x + (j - 1) * w, ms, w, yerr=ss, capsize=2, color=c, edgecolor="k", alpha=0.9, label=lb)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[n] for n in NAMES], fontsize=8.5)
    ax.set_ylim(0, 72)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Pre / post-tempo-shift / overall accuracy (5 seeds)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (1, 0) Seed-by-seed paired comparison (Post-shift)
    ax = fig.add_subplot(gs[1, 0])
    sx = np.arange(len(SEEDS))
    for n in NAMES:
        vals = [s["post"] for s in R[n]["seeds"]]
        ax.plot(sx, vals, "o-", color=COLS[n], lw=2, ms=7, label=LABELS[n])
    ax.set_xticks(sx)
    ax.set_xticklabels([f"s{s}" for s in SEEDS])
    ax.set_ylabel("Post-shift accuracy (%)")
    ax.set_title("Per-seed consistency across all 5 seeds")
    ax.legend(fontsize=7.8)
    ax.grid(ls="--", alpha=0.35)

    # (1, 1) Long-lag (DT=7) accuracy vs parameters/MACs
    ax = fig.add_subplot(gs[1, 1])
    xs = [summary["models"][n]["macs"] / 1e3 for n in NAMES]
    ys = [summary["models"][n]["lag7"][0] for n in NAMES]
    for n, xx, yy in zip(NAMES, xs, ys):
        ax.scatter(xx, yy, s=150, color=COLS[n], edgecolors="k", zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(60, 1.0e4)
    ax.set_ylim(min(ys) - 4.0, max(ys) + 4.5)
    ts = [ax.text(xx, yy, f"{SHORT[n].replace(chr(10), ' ')}\n{yy:.1f}%", fontsize=8) for n, xx, yy in zip(NAMES, xs, ys)]
    adjust_text(ts, ax=ax, expand=(1.8, 2.2), arrowprops=dict(arrowstyle="-", color="gray", lw=0.6))
    ax.set_xlabel("Executed MACs / sample (K, log)")
    ax.set_ylabel("Long-lag (DT=7) accuracy (%)")
    ax.set_title("Long-lag binding accuracy vs executed MACs")
    ax.grid(ls="--", alpha=0.35)

    # (1, 2) Effective mean 3D delay across tempo regimes
    ax = fig.add_subplot(gs[1, 2])
    x = np.arange(3)
    w = 0.34
    for j, n in enumerate(["V3_STATIC", "V3_DYN"]):
        ms = [summary["models"][n][f"delay_lag{lv}"][0] for lv in LAGS]
        ss = [summary["models"][n][f"delay_lag{lv}"][1] for lv in LAGS]
        ax.bar(x + (j - 0.5) * w, ms, w, yerr=ss, capsize=2, color=COLS[n], edgecolor="k", alpha=0.9, label=LABELS[n])
    ax.set_xticks(x)
    ax.set_xticklabels([f"DT={lv}" for lv in LAGS])
    ax.set_ylim(0, 4.4)
    ax.set_ylabel("Mean pairwise delay delta_ij (microsteps)")
    ax.set_title("Effective 3D delay geometry across tempo regimes")
    ax.legend(fontsize=7.8, loc="upper left")
    ax.grid(axis="y", ls="--", alpha=0.35)

    fig.suptitle("Exp 18: Variable-tempo polychronous binding stream (5 seeds, ~8.0K params)",
                 fontsize=14, fontweight="bold")
    fig.savefig(FIGS / "exp18_tnn_v3_polychronous_tempo.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    for n in NAMES:
        s = summary["models"][n]
        print(
            f"{LABELS[n]:<35s} params={s['params']} overall={s['overall'][0]:.2f}+/-{s['overall'][1]:.2f} "
            f"post={s['post'][0]:.2f}+/-{s['post'][1]:.2f} "
            f"lag2={s['lag2'][0]:.2f} lag4={s['lag4'][0]:.2f} lag7={s['lag7'][0]:.2f}"
        )
    for k, st in summary["paired_tests"].items():
        p = st["overall"]
        p7 = st["lag7"]
        print(f"Paired {k}: overall diff={p['mean_diff']:+.2f} (p={p['p_val']:.4f}, {p['wins_a_gt_b']}/5) | "
              f"lag7 diff={p7['mean_diff']:+.2f} (p={p7['p_val']:.4f}, {p7['wins_a_gt_b']}/5)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=NAMES)
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    if a.plot:
        plot()
    else:
        run_model(a.model)
