"""
Exp 14: High-speed stream with mid-stream rule shift, "piano finger" reflex microsteps.
Usage:  python experiments/exp14_reflex_stream.py --model NAME   (NAME in GRU, V1, V2K1, V2K2, V2K4)
        python experiments/exp14_reflex_stream.py --plot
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

from src.tnn import (TNNModel, StaticGRU, FastTensorDataLoader, generate_rule_shift_episodes,
                     count_trainable_parameters, estimate_model_macs)
from src.tnn_v2 import ContinuumTNNModel, estimate_v2_macs, benchmark_callable_ms
from src.tnn_v2.train_utils import set_seed, train_generic

torch.set_float32_matmul_precision("high")
RESULTS = PROJECT_ROOT / "results"
FIGS = PROJECT_ROOT / "figures"
SEEDS = [42, 137, 2026]
DEV = torch.device("cuda")
T, SHIFT = 12, 6
NAMES = ["GRU", "V1", "V2K1", "V2K2", "V2K4", "V2K1C", "V2K4C"]
LABELS = {"GRU": "Static-GRU", "V1": "TNN v1 Full", "V2K1": "TNN v2 (K=1)", "V2K2": "TNN v2 (K=2)", "V2K4": "TNN v2 (K=4)",
          "V2K1C": "TNN v2 (K=1, coupled)", "V2K4C": "TNN v2 (K=4, coupled)"}


def build(name):
    if name == "GRU":
        return StaticGRU(16, 4, hidden_dim=34, n_layers=1, n_steps=T), "gru"
    if name == "V1":
        return TNNModel(16, 4, n_stable=5, n_mobile=15, d_h=17, n_steps=T, rho=0.5), "v1"
    if name in ("V2K4C", "V2K1C"):
        return ContinuumTNNModel(16, 4, n_elements=22, d_h=21, rank_ctrl=3, n_steps=T,
                                 K_microsteps=(4 if name == "V2K4C" else 1), rho=0.5,
                                 stream_coupled=True), "v2"
    K = {"V2K1": 1, "V2K2": 2, "V2K4": 4}[name]
    return ContinuumTNNModel(16, 4, n_elements=22, d_h=21, rank_ctrl=3, n_steps=T, K_microsteps=K, rho=0.5), "v2"


def make_loaders():
    Xs, Ys = generate_rule_shift_episodes(2048, seq_len=T, shift_step=SHIFT, seed=200, apply_shift=False)
    Xh, Yh = generate_rule_shift_episodes(2048, seq_len=T, shift_step=SHIFT, seed=201, apply_shift=True)
    Xv, Yv = generate_rule_shift_episodes(512, seq_len=T, shift_step=SHIFT, seed=203, apply_shift=True)
    Xt, Yt = generate_rule_shift_episodes(1024, seq_len=T, shift_step=SHIFT, seed=202, apply_shift=True)
    tr = FastTensorDataLoader(torch.cat([Xs, Xh]), torch.cat([Ys, Yh]), batch_size=256, shuffle=True)
    va = FastTensorDataLoader(Xv, Yv, batch_size=256)
    te = FastTensorDataLoader(Xt, Yt, batch_size=256)
    return tr, va, te


@torch.no_grad()
def step_acc(model, kind, loader):
    model.eval()
    ok = torch.zeros(T, device=DEV)
    tot = 0
    for xb, yb in loader:
        out = model(xb, return_Sequence=True) if kind == "gru" else model(xb, tau_morph=0.5, return_Sequence=True)
        ok += (out.argmax(-1) == yb).float().sum(0)
        tot += yb.size(0)
    return (ok / tot * 100).cpu().numpy()


def run_model(name):
    tr, va, te = make_loaders()
    out = dict(name=name, seeds=[])
    for seed in SEEDS:
        set_seed(seed)
        model, kind = build(name)
        model = model.to(DEV)

        def loss_fn(m, xb, yb, tau):
            if kind == "gru":
                o = m(xb, return_Sequence=True)
                return F.cross_entropy(o.reshape(-1, 4), yb.reshape(-1))
            o, aux = m(xb, tau_morph=tau, return_Sequence=True, return_aux_loss=True)
            return F.cross_entropy(o.reshape(-1, 4), yb.reshape(-1)) + 0.05 * aux

        def val_fn(m):
            return float(step_acc(m, kind, va)[SHIFT:].mean())

        train_generic(model, tr, DEV, 38, 4.8e-3, loss_fn, val_fn, val_every=6)
        acc = step_acc(model, kind, te)
        rec = dict(seed=seed, per_step=acc.tolist(), overall=float(acc.mean()), pre=float(acc[2:6].mean()),
                   shift=float(acc[6:8].mean()), post=float(acc[7:].mean()))
        if kind == "v2":
            fire, dh, gr = [], [], []
            with torch.no_grad():
                for xb, yb in te:
                    _, dg = model(xb, tau_morph=0.5, return_Sequence=True, return_diagnostics=True)
                    fire.append(dg["tier_fire"].cpu().numpy())
                    dh.append(dg["tier_dh"].cpu().numpy())
                    gr.append(dg["gate_fire_rate"])
            rec["tier_fire"] = np.mean(fire, axis=0).tolist()   # (T, K, 3)
            rec["tier_dh"] = np.mean(dh, axis=0).tolist()
            rec["gate_rate"] = float(np.mean(gr))
            rec["mass"] = [float(v) for v in model.cell.mass().detach().cpu()]
        out["seeds"].append(rec)
        print(f"[{name} seed {seed}] overall={rec['overall']:.2f} pre={rec['pre']:.2f} post={rec['post']:.2f}", flush=True)
        if seed == SEEDS[0]:
            x = torch.randn(256, T, 16, device=DEV)
            model.eval()
            with torch.no_grad():
                if kind == "gru":
                    out["macs"] = estimate_model_macs(model, seq_len=T)["total_macs"]
                    out["params"] = count_trainable_parameters(model)
                    out["lat_ms"] = benchmark_callable_ms(lambda z: model(z), x)
                elif kind == "v1":
                    out["macs"] = estimate_model_macs(model, seq_len=T, surprise_rate=0.15)["total_macs"]
                    out["params"] = count_trainable_parameters(model)
                    out["lat_ms"] = benchmark_callable_ms(lambda z: model(z), x)
                else:
                    out["macs"] = estimate_v2_macs(model, seq_len=T)["total_macs"]
                    out["params"] = sum(p.numel() for p in model.parameters())
                    out["lat_ms"] = benchmark_callable_ms(lambda z: model(z), x)
    (RESULTS / f"exp14_{name}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def plot():
    R = {n: json.loads((RESULTS / f"exp14_{n}.json").read_text(encoding="utf-8")) for n in NAMES}
    summary = {}
    for n, r in R.items():
        summary[n] = {k: (float(np.mean([s[k] for s in r["seeds"]])), float(np.std([s[k] for s in r["seeds"]])))
                      for k in ["overall", "pre", "shift", "post"]}
        summary[n].update(params=r["params"], macs=r["macs"], lat_ms=r["lat_ms"])
    (RESULTS / "exp14_reflex_stream.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    cols = {"GRU": "#7F8C8D", "V1": "#2980B9", "V2K1": "#E67E22", "V2K2": "#C0392B", "V2K4": "#8E1B1B", "V2K1C": "#1ABC9C", "V2K4C": "#27AE60"}
    fig = plt.figure(figsize=(19, 10.5))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.32)

    ax = fig.add_subplot(gs[0, 0])
    for n in NAMES:
        curves = np.array([s["per_step"] for s in R[n]["seeds"]])
        ax.errorbar(np.arange(T), curves.mean(0), yerr=curves.std(0), fmt="o-", color=cols[n], lw=2, ms=4,
                    capsize=2, label=LABELS[n])
    ax.axvline(SHIFT, color="k", ls="--", lw=1.2)
    ax.axvspan(SHIFT, T - 1, color="#FADBD8", alpha=0.3)
    ax.set_xlabel("Token step t (rule flips at t=6)")
    ax.set_ylabel("Per-step accuracy (%)")
    ax.set_title("Stream accuracy with mid-stream rule reversal")
    ax.set_ylim(40, 83)
    ax.legend(fontsize=7, loc="lower left", ncol=2)
    ax.grid(ls="--", alpha=0.35)

    ax = fig.add_subplot(gs[0, 1])
    x = np.arange(len(NAMES))
    w = 0.27
    for j, (k, c) in enumerate([("pre", "#2980B9"), ("shift", "#E67E22"), ("post", "#C0392B")]):
        ax.bar(x + (j - 1) * w, [summary[n][k][0] for n in NAMES], w, yerr=[summary[n][k][1] for n in NAMES],
               capsize=2, color=c, edgecolor="k", alpha=0.9, label={"pre": "pre (t=2-5)", "shift": "shift (t=6-7)", "post": "post (t=7-11)"}[k])
    ax.set_xticks(x)
    SHORT = {"GRU": "GRU", "V1": "v1", "V2K1": "v2\nK=1", "V2K2": "v2\nK=2", "V2K4": "v2\nK=4", "V2K1C": "v2 K=1\ncoupled", "V2K4C": "v2 K=4\ncoupled"}
    ax.set_xticklabels([SHORT[n] for n in NAMES], fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Pre-shift / shift / post-shift accuracy (3 seeds)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", ls="--", alpha=0.35)

    ax = fig.add_subplot(gs[0, 2])
    xs = [summary[n]["macs"] / 1e3 for n in NAMES]
    ys = [summary[n]["post"][0] for n in NAMES]
    for n, xx, yy in zip(NAMES, xs, ys):
        ax.scatter(xx, yy, s=120, color=cols[n], edgecolors="k", zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(40, 2.5e4)
    OFF = {"V1": (0.45, -1.8), "V2K1": (0.9, 1.6)}
    ts = [ax.text(xx * OFF.get(n, (1.0, 0.0))[0], yy + OFF.get(n, (1.0, 0.0))[1], LABELS[n], fontsize=8)
          for n, xx, yy in zip(NAMES, xs, ys)]
    adjust_text(ts, ax=ax, expand=(1.8, 2.2), force_text=(0.8, 1.4), arrowprops=dict(arrowstyle="-", color="gray", lw=0.6))
    ax.set_ylim(54, 78)
    ax.set_xlabel("Effective MACs / sample (K, log)")
    ax.set_ylabel("Post-shift accuracy (%)")
    ax.set_title("Post-shift accuracy vs effective MACs")
    ax.grid(ls="--", alpha=0.35)

    tf = np.array([s["tier_fire"] for s in R["V2K4"]["seeds"]]).mean(0)   # (T,K,3)
    td = np.array([s["tier_dh"] for s in R["V2K4"]["seeds"]]).mean(0)
    tcol = ["#E67E22", "#16A085", "#2C3E50"]
    tname = ["Fingertips (m<0.33)", "Spinal hubs (0.33<=m<0.67)", "Cerebral core (m>=0.67)"]
    ax = fig.add_subplot(gs[1, 0])
    for i in range(3):
        ax.plot(np.arange(T), tf[:, :, i].mean(1) * 100, "o-", color=tcol[i], lw=2, label=tname[i])
    ax.axvline(SHIFT, color="k", ls="--", lw=1.2)
    ax.set_xlabel("Token step t")
    ax.set_ylabel("Surprise-gate firing (%)")
    ax.set_title("TNN v2 (K=4): tier-wise surprise gate over the stream")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(ls="--", alpha=0.35)

    ax = fig.add_subplot(gs[1, 1])
    for i in range(3):
        ax.plot(np.arange(4), tf[SHIFT, :, i] * 100, "s-", color=tcol[i], lw=2, label=tname[i])
    ax.set_xlabel("Micro-step tau within shift token t=6")
    ax.set_ylabel("Surprise-gate firing (%)")
    ax.set_xticks(range(4))
    ax.set_title("Surprise wave across micro-steps at the rule shift")
    ax.legend(fontsize=7.5)
    ax.grid(ls="--", alpha=0.35)

    ax = fig.add_subplot(gs[1, 2])
    base = td[2:6].mean(axis=(0, 1))
    for i in range(3):
        ax.plot(np.arange(4), td[SHIFT, :, i] / max(base[i], 1e-6), "^-", color=tcol[i], lw=2, label=tname[i])
    ax.axhline(1.0, color="k", ls=":", lw=1)
    ax.set_xlabel("Micro-step tau within shift token t=6")
    ax.set_ylabel("State change |dh| / pre-shift baseline")
    ax.set_xticks(range(4))
    ax.set_title("State-update magnitude at the shift (normalised per tier)")
    ax.legend(fontsize=7.5)
    ax.grid(ls="--", alpha=0.35)

    fig.suptitle("Exp 14: piano-finger reflex micro-steps on a rule-shift stream (3 seeds)", fontsize=14, fontweight="bold")
    fig.savefig(FIGS / "exp14_tnn_v2_reflex_stream.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    for n in NAMES:
        s = summary[n]
        print(f"{LABELS[n]:<14s} params={s['params']} overall={s['overall'][0]:.2f} pre={s['pre'][0]:.2f} "
              f"post={s['post'][0]:.2f}+/-{s['post'][1]:.2f} lat={s['lat_ms']:.1f}ms macs={s['macs']/1e3:.0f}K")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=NAMES)
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    if a.plot:
        plot()
    else:
        run_model(a.model)
