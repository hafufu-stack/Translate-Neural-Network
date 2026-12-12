"""
Exp 13: TNN v2 vs v1 at the ~8.1K micro budget (+ 32K / 128K scaling).
Usage:  python experiments/exp13_v2_8k_revenge.py --part A | B | plot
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
from adjustText import adjust_text

from src.tnn import (TNNModel, StaticMLP, get_routing_dataloaders, count_trainable_parameters,
                     estimate_model_macs, benchmark_latency_ms)
from src.tnn_v2 import (ContinuumTNNModel, CUDAGraphTNNWrapper, control_overhead, estimate_v2_macs,
                        benchmark_callable_ms)
from src.tnn_v2.train_utils import set_seed, train_generic, cls_loss_tnn, cls_loss_plain, accuracy

torch.set_float32_matmul_precision("high")
RESULTS = PROJECT_ROOT / "results"
FIGS = PROJECT_ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGS.mkdir(exist_ok=True)
SEEDS = [42, 137, 2026]
DEV = torch.device("cuda")


def lesion_acc(model, loader, tnn, seed, frac=0.30, n_masks=3):
    accs = []
    for k in range(n_masks):
        kw = dict(lesion_frac=frac, lesion_seed=seed + 11 * (k + 1))
        if tnn:
            kw["lesion_step"] = 1
        accs.append(accuracy(model, loader, tnn=tnn, **kw))
    return float(np.mean(accs))


def build(name):
    if name == "B0_Static_ANN":
        return StaticMLP(36, 8, hidden_dim=52, n_layers=3), False
    if name == "TNN_v1_Full":
        return TNNModel(36, 8, n_stable=5, n_mobile=15, d_h=17, n_steps=5, rho=0.5), True
    if name == "TNN_v1_Homogeneous":
        return TNNModel(36, 8, n_stable=5, n_mobile=15, d_h=21, n_steps=5, rho=0.5, homogeneous=True,
                        enable_topdown=False, enable_surprise=False), True
    if name == "TNN_v2_Continuum":
        return ContinuumTNNModel(36, 8, n_elements=22, d_h=21, rank_ctrl=3, n_steps=5, rho=0.5), True
    raise ValueError(name)


def run_part_a():
    ld_t = get_routing_dataloaders(12288, 2048, 2048, batch_size=512, seed=42)
    ld_b = get_routing_dataloaders(12288, 2048, 2048, batch_size=256, seed=42)
    names = ["B0_Static_ANN", "TNN_v1_Full", "TNN_v1_Homogeneous", "TNN_v2_Continuum"]
    rows = []
    for name in names:
        accs, les, lat_e, lat_g = [], [], [], []
        info = {}
        for seed in SEEDS:
            set_seed(seed)
            model, tnn = build(name)
            model = model.to(DEV)
            ld = ld_t if tnn else ld_b
            if tnn:
                train_generic(model, ld["train"], DEV, 42, 4.8e-3, cls_loss_tnn(0.10),
                              lambda m: accuracy(m, ld["val"], True), val_every=6)
            else:
                train_generic(model, ld["train"], DEV, 65, 3.5e-3, cls_loss_plain,
                              lambda m: accuracy(m, ld["val"], False), val_every=1)
            a = accuracy(model, ld["test"], tnn)
            l = lesion_acc(model, ld["test"], tnn, seed)
            accs.append(a * 100)
            les.append(l * 100)
            print(f"  [{name} seed {seed}] test={a*100:.2f}% lesion30={l*100:.2f}%", flush=True)
            if seed == SEEDS[0]:
                x = torch.randn(256, 36, device=DEV)
                model.eval()
                with torch.no_grad():
                    lat_e = benchmark_callable_ms(lambda z: model(z), x)
                    if name == "TNN_v2_Continuum":
                        w = CUDAGraphTNNWrapper(model, x)
                        lat_g = benchmark_callable_ms(w, x)
                        info.update(control_overhead(model))
                        mc = estimate_v2_macs(model)
                    elif isinstance(model, TNNModel):
                        mc = estimate_model_macs(model, surprise_rate=0.15)
                        info["params"] = count_trainable_parameters(model)
                    else:
                        mc = estimate_model_macs(model)
                        info["params"] = count_trainable_parameters(model)
                info["macs"] = mc
                if name == "TNN_v2_Continuum":
                    info["mass_sorted"] = [float(v) for v in model.cell.mass().detach().cpu()]
        row = dict(name=name, params=info["params"], test_mean=float(np.mean(accs)), test_std=float(np.std(accs)),
                   lesion_mean=float(np.mean(les)), lesion_std=float(np.std(les)),
                   total_macs=info["macs"]["total_macs"], lat_eager_ms=float(lat_e),
                   lat_graph_ms=float(lat_g) if lat_g != [] else None,
                   control_overhead_pct=info.get("control_overhead_pct", 0.0 if name == "B0_Static_ANN" else None),
                   seeds_test=accs, seeds_lesion=les, mass=info.get("mass_sorted"))
        rows.append(row)
        print(f"== {name}: params={row['params']} test={row['test_mean']:.2f}+/-{row['test_std']:.2f} "
              f"lesion30={row['lesion_mean']:.2f} lat_eager={row['lat_eager_ms']:.2f}ms graph={row['lat_graph_ms']}", flush=True)
    (RESULTS / "exp13_partA.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


def pick_dh(n, rank, target):
    best, bd = None, 10 ** 9
    for dh in range(20, 140):
        p = sum(q.numel() for q in ContinuumTNNModel(36, 8, n_elements=n, d_h=dh, rank_ctrl=rank).parameters())
        if abs(p - target) < bd:
            best, bd = (dh, p), abs(p - target)
    return best


def run_part_b():
    ld_t = get_routing_dataloaders(12288, 2048, 2048, batch_size=512, seed=42)
    tiers = {"32K": dict(n=40, rank=4, target=31800), "128K": dict(n=64, rank=6, target=127500)}
    rows = []
    for tier, c in tiers.items():
        dh, params = pick_dh(c["n"], c["rank"], c["target"])
        accs, les = [], []
        for seed in SEEDS:
            set_seed(seed)
            model = ContinuumTNNModel(36, 8, n_elements=c["n"], d_h=dh, rank_ctrl=c["rank"], n_steps=5, rho=0.5).to(DEV)
            train_generic(model, ld_t["train"], DEV, 42, 3.6e-3, cls_loss_tnn(0.10),
                          lambda m: accuracy(m, ld_t["val"], True), val_every=6)
            a = accuracy(model, ld_t["test"], True)
            l = lesion_acc(model, ld_t["test"], True, seed)
            accs.append(a * 100)
            les.append(l * 100)
            print(f"  [v2 {tier} seed {seed}] d_h={dh} params={params} test={a*100:.2f}% lesion30={l*100:.2f}%", flush=True)
        rows.append(dict(tier=tier, n=c["n"], d_h=dh, params=params, test_mean=float(np.mean(accs)),
                         test_std=float(np.std(accs)), lesion_mean=float(np.mean(les)), lesion_std=float(np.std(les)),
                         seeds_test=accs))
    (RESULTS / "exp13_partB.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


def plot():
    A = json.loads((RESULTS / "exp13_partA.json").read_text(encoding="utf-8"))
    B = json.loads((RESULTS / "exp13_partB.json").read_text(encoding="utf-8"))
    p2 = json.loads((RESULTS / "phase2_capacity_sweep.json").read_text(encoding="utf-8"))
    (RESULTS / "exp13_v2_8k_revenge.json").write_text(json.dumps({"part_A": A, "part_B": B}, indent=2), encoding="utf-8")
    cols = ["#7F8C8D", "#2980B9", "#8E44AD", "#C0392B"]
    lbl = ["B0\nStatic ANN", "TNN v1\nFull", "TNN v1\nHomogeneous", "TNN v2\nContinuum"]
    fig = plt.figure(figsize=(19, 10.5))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.32)

    ax = fig.add_subplot(gs[0, 0])
    bars = ax.bar(lbl, [r["test_mean"] for r in A], yerr=[r["test_std"] for r in A], capsize=3, color=cols,
                  edgecolor="k", alpha=0.9)
    ax.set_ylabel("Test Accuracy (%) [3 seeds]")
    ax.set_title("Exp13-A: ~8.1K iso-parameter routing accuracy")
    ax.set_ylim(0, max(r["test_mean"] + r["test_std"] for r in A) * 1.2)
    ts = [ax.text(b.get_x() + b.get_width() / 2, b.get_height() + A[i]["test_std"] + 0.8, f"{b.get_height():.1f}%",
                  ha="center", fontsize=8, fontweight="bold") for i, b in enumerate(bars)]
    adjust_text(ts, ax=ax)
    ax.grid(axis="y", ls="--", alpha=0.35)

    ax = fig.add_subplot(gs[0, 1])
    bars = ax.bar(lbl, [r["lesion_mean"] for r in A], yerr=[r["lesion_std"] for r in A], capsize=3, color=cols,
                  edgecolor="k", alpha=0.9)
    ax.set_ylabel("Accuracy under 30% lesion (%)")
    ax.set_title("Zero-retraining 30% element/unit destruction")
    ax.set_ylim(0, max(r["lesion_mean"] + r["lesion_std"] for r in A) * 1.2)
    ts = [ax.text(b.get_x() + b.get_width() / 2, b.get_height() + A[i]["lesion_std"] + 0.8, f"{b.get_height():.1f}%",
                  ha="center", fontsize=8, fontweight="bold") for i, b in enumerate(bars)]
    adjust_text(ts, ax=ax)
    ax.grid(axis="y", ls="--", alpha=0.35)

    ax = fig.add_subplot(gs[0, 2])
    ov = [r["control_overhead_pct"] if r["control_overhead_pct"] is not None else 29.0 for r in A]
    ov[1] = 29.0  # v1 Full: measured/analysed control share of the 8K budget (Phase 4 report)
    ov[2] = 0.0
    bars = ax.bar(lbl, ov, color=cols, edgecolor="k", alpha=0.9)
    ax.set_ylabel("Control-layer share of parameters (%)")
    ax.set_title("Control overhead (v1 Full ~29% vs v2 <5%)")
    ts = [ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.1f}%", ha="center",
                  fontsize=8, fontweight="bold") for b in bars]
    adjust_text(ts, ax=ax)
    ax.grid(axis="y", ls="--", alpha=0.35)

    ax = fig.add_subplot(gs[1, 0])
    tiers = ["8K", "32K", "128K"]
    v2 = [A[3]["test_mean"]] + [r["test_mean"] for r in B]
    v2e = [A[3]["test_std"]] + [r["test_std"] for r in B]
    v1 = [A[1]["test_mean"], p2["results"]["TNN"]["32K"]["test_acc_mean"], p2["results"]["TNN"]["128K"]["test_acc_mean"]]
    gru = [p2["results"]["Static-GRU"][t]["test_acc_mean"] for t in tiers]
    mlp = [p2["results"]["Static-MLP"][t]["test_acc_mean"] for t in tiers]
    x = np.arange(3)
    ax.errorbar(x, v2, yerr=v2e, fmt="o-", color="#C0392B", lw=2.4, capsize=3, label="TNN v2 Continuum")
    ax.plot(x, v1, "s--", color="#2980B9", lw=2, label="TNN v1 (Phase 2)")
    ax.plot(x, gru, "^-.", color="#16A085", lw=1.8, label="Static-GRU")
    ax.plot(x, mlp, "d:", color="#7F8C8D", lw=1.8, label="Static-MLP")
    ax.set_xticks(x)
    ax.set_xticklabels(tiers)
    ax.set_xlabel("Parameter tier")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Scaling 8K -> 128K (v2 vs v1 vs static)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(ls="--", alpha=0.35)

    ax = fig.add_subplot(gs[1, 1])
    m = np.array(A[3]["mass"])
    ax.bar(np.arange(len(m)), m, color=plt.cm.viridis_r(m), edgecolor="k")
    ax.axhline(0.67, color="#C0392B", ls=":", lw=1)
    ax.axhline(0.33, color="#2980B9", ls=":", lw=1)
    ax.set_xlabel("Element index (0 = core ... N-1 = fingertip)")
    ax.set_ylabel("Learned inertia m_i")
    ax.set_title("Learned continuous inertia spectrum (v2, seed 42)")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", ls="--", alpha=0.35)

    ax = fig.add_subplot(gs[1, 2])
    lat_lbl = ["MLP\neager", "v1 Full\neager", "v1 Homog.\neager", "v2\neager", "v2\nCUDA Graph"]
    lat = [A[0]["lat_eager_ms"], A[1]["lat_eager_ms"], A[2]["lat_eager_ms"], A[3]["lat_eager_ms"], A[3]["lat_graph_ms"]]
    bars = ax.bar(lat_lbl, lat, color=cols + ["#E67E22"], edgecolor="k", alpha=0.9)
    ax.set_yscale("log")
    ax.set_ylabel("GPU latency (ms / batch=256)")
    ax.set_title("Latency under 10 concurrent GPU jobs (N~20-22)\n(idle-GPU values: see Exp 16)", fontsize=10)
    ts = [ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.1, f"{b.get_height():.2f}", ha="center",
                  fontsize=8, fontweight="bold") for b in bars]
    adjust_text(ts, ax=ax)
    ax.grid(axis="y", which="both", ls="--", alpha=0.3)

    fig.suptitle("Exp 13: TNN v2 (Embodied Continuum) vs v1 at ~8.1K micro budget and scaling", fontsize=14, fontweight="bold")
    fig.savefig(FIGS / "exp13_tnn_v2_8k_revenge.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved exp13 figure")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["A", "B", "plot"], required=True)
    a = ap.parse_args()
    {"A": run_part_a, "B": run_part_b, "plot": plot}[a.part]()
