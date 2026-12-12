"""
Exp 17 (TNN v3): 8.0K Iso-Parameter Rule-Shift Stream Challenge (5 Seeds)
=========================================================================
Compares:
  - GRU    : Static-GRU (7,926 params)
  - V2K4C  : TNN v2 Coupled K=4 (7,979 params)
  - V3K1   : TNN v3 Polychronous Delay K=1 (~7,956 params)
  - V3K4   : TNN v3 Polychronous Delay K=4 + true O(k) active-set (~7,956 params)

Usage:
  python experiments/exp17_v3_gru_stream_challenge.py --model NAME
  python experiments/exp17_v3_gru_stream_challenge.py --plot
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

from src.tnn import (
    StaticGRU,
    FastTensorDataLoader,
    generate_rule_shift_episodes,
    count_trainable_parameters,
    estimate_model_macs,
)
from src.tnn_v2 import ContinuumTNNModel, estimate_v2_macs
from src.tnn_v2.train_utils import set_seed, train_generic
from src.tnn_v3 import PolychronousTNNModel, count_params_v3, control_overhead_v3, estimate_v3_macs, paired_stats

torch.set_float32_matmul_precision("high")
RESULTS = PROJECT_ROOT / "results"
FIGS = PROJECT_ROOT / "figures"
SEEDS = [42, 137, 256, 1024, 2026]
DEV = torch.device("cuda")
T, SHIFT = 12, 6
NAMES = ["GRU", "V2K4C", "V3K1", "V3K4"]
LABELS = {
    "GRU": "Static-GRU",
    "V2K4C": "TNN v2 coupled (K=4)",
    "V3K1": "TNN v3 delay (K=1)",
    "V3K4": "TNN v3 delay (K=4)",
}
SHORT = {
    "GRU": "Static\nGRU",
    "V2K4C": "TNN v2\ncoupled K=4",
    "V3K1": "TNN v3\ndelay K=1",
    "V3K4": "TNN v3\ndelay K=4",
}
COLS = {"GRU": "#7F8C8D", "V2K4C": "#27AE60", "V3K1": "#2980B9", "V3K4": "#C0392B"}


def build(name: str):
    if name == "GRU":
        return StaticGRU(16, 4, hidden_dim=34, n_layers=1, n_steps=T), "gru"
    if name == "V2K4C":
        return ContinuumTNNModel(
            16, 4, n_elements=22, d_h=21, rank_ctrl=3, n_steps=T,
            K_microsteps=4, rho=0.5, stream_coupled=True,
        ), "v2"
    K = 1 if name == "V3K1" else 4
    return PolychronousTNNModel(
        16, 4, n_elements=18, d_h=21, rank_ctrl=3, rank_ord=4, l_buf=12,
        n_steps=T, K_microsteps=K, rho_act=0.28, rho_geom=0.5, ro_hidden=17,
    ), "v3"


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
    return (ok / tot * 100.0).cpu().numpy()


def run_model(name: str):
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

        train_generic(model, tr, DEV, epochs=38, lr=4.8e-3, loss_fn=loss_fn, val_fn=val_fn, val_every=6)
        acc = step_acc(model, kind, te)
        rec = dict(
            seed=seed,
            per_step=acc.tolist(),
            overall=float(acc.mean()),
            pre=float(acc[2:6].mean()),
            shift=float(acc[6:8].mean()),
            post=float(acc[7:].mean()),
        )
        if kind == "v3":
            fire, wave, dh, gr, md = [], [], [], [], []
            with torch.no_grad():
                for xb, _ in te:
                    _, dg = model(xb, tau_morph=0.5, return_Sequence=True, return_diagnostics=True)
                    fire.append(dg["tier_fire"].cpu().numpy())
                    wave.append(dg["tier_wave"].cpu().numpy())
                    dh.append(dg["tier_dh"].cpu().numpy())
                    gr.append(dg["gate_fire_rate"])
                    md.append(dg["mean_delay"])
            rec["tier_fire"] = np.mean(fire, axis=0).tolist()
            rec["tier_wave"] = np.mean(wave, axis=0).tolist()
            rec["tier_dh"] = np.mean(dh, axis=0).tolist()
            rec["gate_rate"] = float(np.mean(gr))
            rec["mean_delay"] = float(np.mean(md))
            rec["mass"] = [float(v) for v in model.cell.mass().detach().cpu()]
            c0 = float((0.55 + 1.65 * torch.sigmoid(model.cell.raw_speed)).item())
            rec["speed_c0"] = c0

        out["seeds"].append(rec)
        print(
            f"[Exp17 {name} seed {seed}] overall={rec['overall']:.2f} pre={rec['pre']:.2f} "
            f"shift={rec['shift']:.2f} post={rec['post']:.2f}",
            flush=True,
        )
        if seed == SEEDS[0]:
            if kind == "gru":
                out["params"] = count_trainable_parameters(model)
                out["macs"] = estimate_model_macs(model, seq_len=T)["total_macs"]
                out["control_pct"] = 0.0
            elif kind == "v2":
                out["params"] = count_params_v3(model)
                out["macs"] = estimate_v2_macs(model, seq_len=T)["total_macs"]
                out["control_pct"] = 100.0 * model.cell.control_param_count() / out["params"]
            else:
                ov = control_overhead_v3(model)
                out["params"] = ov["params"]
                out["control_pct"] = ov["control_overhead_pct"]
                m_info = estimate_v3_macs(model, seq_len=T)
                out["macs"] = m_info["total_macs"]
                out["active_elem_updates"] = m_info["active_elem_updates"]

    (RESULTS / f"exp17_{name}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def plot():
    R = {n: json.loads((RESULTS / f"exp17_{n}.json").read_text(encoding="utf-8")) for n in NAMES}
    summary = {"models": {}, "paired_tests": {}}
    for n, r in R.items():
        summary["models"][n] = {
            k: [float(np.mean([s[k] for s in r["seeds"]])), float(np.std([s[k] for s in r["seeds"]]))]
            for k in ["overall", "pre", "shift", "post"]
        }
        summary["models"][n].update(params=r["params"], macs=r["macs"], control_pct=r["control_pct"])

    for a, b in [("V3K4", "GRU"), ("V3K4", "V2K4C"), ("V3K4", "V3K1"), ("V3K1", "GRU")]:
        summary["paired_tests"][f"{a}_vs_{b}"] = {
            k: paired_stats([s[k] for s in R[a]["seeds"]], [s[k] for s in R[b]["seeds"]])
            for k in ["overall", "pre", "shift", "post"]
        }

    # Tier wave peak analysis for V3K4 at shift token t=6
    tf = np.array([s["tier_fire"] for s in R["V3K4"]["seeds"]]).mean(0)   # (T, 4, 3)
    tw = np.array([s["tier_wave"] for s in R["V3K4"]["seeds"]]).mean(0)   # (T, 4, 3)
    td = np.array([s["tier_dh"] for s in R["V3K4"]["seeds"]]).mean(0)     # (T, 4, 3)
    summary["v3k4_wave_t6"] = {
        "tier_fire_t6": (tf[SHIFT] * 100.0).tolist(),
        "tier_wave_t6": tw[SHIFT].tolist(),
        "tier_dh_t6": td[SHIFT].tolist(),
        "fire_peak_tau": [int(np.argmax(tf[SHIFT, :, i])) for i in range(3)],
        "wave_peak_tau": [int(np.argmax(tw[SHIFT, :, i])) for i in range(3)],
        "mean_delay": float(np.mean([s["mean_delay"] for s in R["V3K4"]["seeds"]])),
        "speed_c0": float(np.mean([s["speed_c0"] for s in R["V3K4"]["seeds"]])),
    }
    (RESULTS / "exp17_v3_gru_stream.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig = plt.figure(figsize=(19, 10.5))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.30)

    # (0, 0) Per-step accuracy curves
    ax = fig.add_subplot(gs[0, 0])
    for n in NAMES:
        curves = np.array([s["per_step"] for s in R[n]["seeds"]])
        ax.errorbar(
            np.arange(T), curves.mean(0), yerr=curves.std(0),
            fmt="o-", color=COLS[n], lw=2.0, ms=4, capsize=2, label=LABELS[n],
        )
    ax.axvline(SHIFT, color="k", ls="--", lw=1.2)
    ax.axvspan(SHIFT, T - 1, color="#FADBD8", alpha=0.28)
    ax.set_xlabel("Token step t (rule flips at t=6)")
    ax.set_ylabel("Per-step accuracy (%)")
    ax.set_title("5-seed stream accuracy with rule reversal")
    ax.legend(fontsize=7.8, loc="lower left")
    ax.grid(ls="--", alpha=0.35)

    # (0, 1) Pre / Shift / Post bars
    ax = fig.add_subplot(gs[0, 1])
    x = np.arange(len(NAMES))
    w = 0.27
    for j, (k, c, lb) in enumerate([
        ("pre", "#2980B9", "pre (t=2-5)"),
        ("shift", "#E67E22", "shift (t=6-7)"),
        ("post", "#C0392B", "post (t=7-11)"),
    ]):
        means = [summary["models"][n][k][0] for n in NAMES]
        stds = [summary["models"][n][k][1] for n in NAMES]
        ax.bar(x + (j - 1) * w, means, w, yerr=stds, capsize=2, color=c, edgecolor="k", alpha=0.9, label=lb)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[n] for n in NAMES], fontsize=8.5)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(50, 92)
    ax.set_title("Pre / shift / post accuracy (5 seeds, ~8.0K params)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (0, 2) Post-shift accuracy vs honest Executed MACs
    ax = fig.add_subplot(gs[0, 2])
    xs = [summary["models"][n]["macs"] / 1e3 for n in NAMES]
    ys = [summary["models"][n]["post"][0] for n in NAMES]
    for n, xx, yy in zip(NAMES, xs, ys):
        ax.scatter(xx, yy, s=140, color=COLS[n], edgecolors="k", zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(50, 1.5e4)
    y_lo, y_hi = min(ys) - 3.0, max(ys) + 3.5
    ax.set_ylim(y_lo, y_hi)
    ts = [
        ax.text(xx, yy, f"{LABELS[n]}\n{yy:.2f}% ({xx:.0f}K)", fontsize=8)
        for n, xx, yy in zip(NAMES, xs, ys)
    ]
    adjust_text(ts, ax=ax, expand=(1.8, 2.2), arrowprops=dict(arrowstyle="-", color="gray", lw=0.6))
    ax.set_xlabel("Honest Executed MACs / sample (K, log)")
    ax.set_ylabel("Post-shift accuracy (%)")
    ax.set_title("Post-shift accuracy vs executed MACs")
    ax.grid(ls="--", alpha=0.35)

    # (1, 0) Tier-wise surprise firing over stream
    tcol = ["#E67E22", "#16A085", "#2C3E50"]
    tname = ["Fingertips (m<0.33)", "Spinal hubs (0.33<=m<0.67)", "Cerebral core (m>=0.67)"]
    ax = fig.add_subplot(gs[1, 0])
    for i in range(3):
        ax.plot(np.arange(T), tf[:, :, i].mean(1) * 100.0, "o-", color=tcol[i], lw=2.0, label=tname[i])
    ax.axvline(SHIFT, color="k", ls="--", lw=1.2)
    ax.set_xlabel("Token step t")
    ax.set_ylabel("Surprise-gate firing (%)")
    ax.set_ylim(-0.8, 23.0)
    ax.set_title("TNN v3 (K=4): tier-wise surprise firing over stream")
    ax.legend(fontsize=7.8, loc="upper right")
    ax.grid(ls="--", alpha=0.35)

    # (1, 1) Micro-step surprise firing at shift token t=6
    ax = fig.add_subplot(gs[1, 1])
    for i in range(3):
        ax.plot(np.arange(4), tf[SHIFT, :, i] * 100.0, "s-", color=tcol[i], lw=2.2, label=tname[i])
    ax.set_xticks(range(4))
    ax.set_xlabel("Micro-step tau within shift token t=6")
    ax.set_ylabel("Surprise-gate firing (%)")
    ax.set_title("Radial surprise wave across micro-steps at shift t=6")
    ax.legend(fontsize=7.8, loc="best")
    ax.grid(ls="--", alpha=0.35)

    # (1, 2) Arriving delayed-wave energy across micro-steps at t=6 (normalised to tier max)
    ax = fig.add_subplot(gs[1, 2])
    base_w = tw[2:6].mean(axis=(0, 1))
    for i in range(3):
        ax.plot(np.arange(4), tw[SHIFT, :, i] / max(base_w[i], 1e-6), "^-", color=tcol[i], lw=2.2, label=tname[i])
    ax.axhline(1.0, color="k", ls=":", lw=1.0)
    ax.set_xticks(range(4))
    ax.set_xlabel("Micro-step tau within shift token t=6")
    ax.set_ylabel("Arriving wave energy / pre-shift baseline")
    ax.set_title("Delayed wavefront arrival surge per tier at t=6")
    ax.legend(fontsize=7.8, loc="best")
    ax.grid(ls="--", alpha=0.35)

    fig.suptitle("Exp 17: TNN v3 polychronous delay vs Static-GRU & TNN v2 (5 seeds, ~8.0K params)",
                 fontsize=14, fontweight="bold")
    fig.savefig(FIGS / "exp17_tnn_v3_gru_stream.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    for n in NAMES:
        s = summary["models"][n]
        print(
            f"{LABELS[n]:<22s} params={s['params']} ctrl={s['control_pct']:.2f}% "
            f"overall={s['overall'][0]:.2f}+/-{s['overall'][1]:.2f} "
            f"pre={s['pre'][0]:.2f} post={s['post'][0]:.2f}+/-{s['post'][1]:.2f} "
            f"macs={s['macs']/1e3:.0f}K"
        )
    for k, st in summary["paired_tests"].items():
        p = st["post"]
        print(f"Paired {k} (post): diff={p['mean_diff']:+.2f} t={p['t_stat']:.2f} p={p['p_val']:.4f} wins={p['wins_a_gt_b']}/5")
    print("V3K4 wave t=6 peaks (fire / wave):", summary["v3k4_wave_t6"]["fire_peak_tau"], summary["v3k4_wave_t6"]["wave_peak_tau"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=NAMES)
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    if a.plot:
        plot()
    else:
        run_model(a.model)
