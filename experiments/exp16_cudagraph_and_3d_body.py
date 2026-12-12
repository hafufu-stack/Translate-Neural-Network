"""
Exp 16: CUDA-graph / fused-kernel latency benchmark + 3D brain-spinal-finger body visualisation.
Run on an otherwise idle GPU:  python experiments/exp16_cudagraph_and_3d_body.py
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import torch
from adjustText import adjust_text

from src.tnn import TNNModel, StaticMLP, StaticGRU
from src.tnn_v2 import ContinuumTNNModel, CUDAGraphTNNWrapper, benchmark_callable_ms

torch.set_float32_matmul_precision("high")
RESULTS = PROJECT_ROOT / "results"
FIGS = PROJECT_ROOT / "figures"
DEV = torch.device("cuda")


def cuboid(center, half):
    cx, cy, cz = center
    rx, ry, rz = half
    v = np.array([[cx - rx, cy - ry, cz - rz], [cx + rx, cy - ry, cz - rz], [cx + rx, cy + ry, cz - rz], [cx - rx, cy + ry, cz - rz],
                  [cx - rx, cy - ry, cz + rz], [cx + rx, cy - ry, cz + rz], [cx + rx, cy + ry, cz + rz], [cx - rx, cy + ry, cz + rz]])
    return [[v[0], v[1], v[2], v[3]], [v[4], v[5], v[6], v[7]], [v[0], v[1], v[5], v[4]],
            [v[2], v[3], v[7], v[6]], [v[1], v[2], v[6], v[5]], [v[4], v[7], v[3], v[0]]]


def bench():
    rows = []
    for N in (32, 128, 512):
        ns = N // 4
        x = torch.randn(256, 36, device=DEV)
        entry = dict(N=N)
        v1 = TNNModel(36, 8, n_stable=ns, n_mobile=N - ns, d_h=24, n_steps=6, rho=0.25).to(DEV).eval()
        v2 = ContinuumTNNModel(36, 8, n_elements=N, d_h=24, rank_ctrl=4, n_steps=6, rho=0.25).to(DEV).eval()
        with torch.no_grad():
            entry["v1_eager"] = benchmark_callable_ms(lambda z: v1(z), x, n_iters=20)
            entry["v2_eager"] = benchmark_callable_ms(lambda z: v2(z), x, n_iters=20)
            try:
                comp = torch.compile(v2, backend="cudagraphs")
                entry["v2_compile_cudagraphs"] = benchmark_callable_ms(lambda z: comp(z), x, n_iters=20)
            except Exception as e:
                entry["v2_compile_cudagraphs"] = None
                entry["compile_error"] = str(e)[:100]
            w = CUDAGraphTNNWrapper(v2, x)
            entry["v2_cudagraph"] = benchmark_callable_ms(w, x, n_iters=50)
            ref = v2(x)
            entry["graph_max_abs_diff"] = float((w(x) - ref).abs().max())
            v1w = CUDAGraphTNNWrapper(v1, x)
            entry["v1_cudagraph"] = benchmark_callable_ms(v1w, x, n_iters=50)
        mlp = StaticMLP(36, 8, hidden_dim=96, n_layers=3).to(DEV).eval()
        gru = StaticGRU(36, 8, hidden_dim=69, n_layers=1, n_steps=6).to(DEV).eval()
        with torch.no_grad():
            entry["mlp"] = benchmark_callable_ms(lambda z: mlp(z), x)
            entry["gru"] = benchmark_callable_ms(lambda z: gru(z), x)
        print(entry, flush=True)
        rows.append(entry)
        del v1, v2, w, v1w
        torch.cuda.empty_cache()
    return rows


def draw_body(ax, pos, rad, adj, mass, alive, title, scale=0.22, traj=None):
    N = pos.shape[0]
    for i in range(N):
        if alive[i] < 0.5:
            continue
        for j in range(i + 1, N):
            if alive[j] > 0.5 and adj[i, j] > 0.40:
                ax.plot(*zip(pos[i], pos[j]), color="#7FB3D5", alpha=min(0.55, float(adj[i, j]) * 0.6), lw=0.8)
    for i in range(N):
        m = mass[i]
        if alive[i] < 0.5:
            ax.scatter(*pos[i], marker="x", s=55, color="#C0392B", lw=1.8)
            continue
        if m >= 0.67:
            fc, ec = "#2C3E50", "#F1C40F"
        elif m >= 0.33:
            fc, ec = "#16A085", "#0B5345"
        else:
            fc, ec = "#E67E22", "#935116"
        vol = float(np.prod(rad[i]))
        if m >= 0.33 or vol >= 2.6:
            ax.add_collection3d(Poly3DCollection(cuboid(pos[i], rad[i] * scale), alpha=0.32, facecolor=fc, edgecolor=ec, linewidths=0.7))
        ax.scatter(*pos[i], s=18 + 9 * vol, color=fc, edgecolors="k", lw=0.4, alpha=0.9)
        if traj is not None and m < 0.33:
            ax.plot(traj[:, i, 0], traj[:, i, 1], traj[:, i, 2], color="#E67E22", alpha=0.5, lw=1.0)
    lim = 3.2
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.set_xlabel("X", fontsize=7, labelpad=-4); ax.set_ylabel("Y", fontsize=7, labelpad=-4); ax.set_zlabel("Z", fontsize=7, labelpad=-4)
    ax.tick_params(labelsize=6)
    ax.view_init(elev=22, azim=36)
    ax.set_title(title, fontsize=9.5, fontweight="bold")


def main():
    if "--plot" in sys.argv:
        rows = json.loads((RESULTS / "exp16_cudagraph_benchmark.json").read_text(encoding="utf-8"))
    else:
        rows = bench()
        (RESULTS / "exp16_cudagraph_benchmark.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    S = np.load(RESULTS / "exp15_v2_3d_snapshots.npz")
    mass = S["mass"]
    fig = plt.figure(figsize=(19, 11))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.32, wspace=0.22)
    T = S["intact_pos"].shape[0] - 1
    ones = np.ones(len(mass))
    ax = fig.add_subplot(gs[0, 0], projection="3d")
    draw_body(ax, S["intact_pos"][-1], S["intact_rad"][-1], S["intact_adj"], mass, ones,
              "Intact body: core (navy) / spinal hubs (teal) / fingertips (orange)", traj=S["intact_pos"])
    ax = fig.add_subplot(gs[0, 1], projection="3d")
    alive = S["lesion_alive"]
    draw_body(ax, S["lesion_pos"][1], S["lesion_rad"][1], S["intact_adj"] * alive[:, None] * alive[None, :], mass, alive,
              "30% lesion strike (t=1): red x = destroyed")
    ax = fig.add_subplot(gs[0, 2], projection="3d")
    draw_body(ax, S["lesion_pos"][-1], S["lesion_rad"][-1], S["lesion_adj"], mass, alive,
              "Autonomous reconfiguration (t=8, no retraining)", traj=S["lesion_pos"])

    ax = fig.add_subplot(gs[1, 0])
    N_lbl = [str(r["N"]) for r in rows]
    x = np.arange(len(rows))
    w = 0.15
    series = [("mlp", "Static-MLP", "#7F8C8D"), ("v1_eager", "TNN v1 eager", "#2980B9"), ("v2_eager", "TNN v2 eager", "#E67E22"),
              ("v2_compile_cudagraphs", "v2 torch.compile(cudagraphs)", "#8E44AD"), ("v2_cudagraph", "v2 CUDA Graph", "#C0392B")]
    for j, (k, lbl, c) in enumerate(series):
        vals = [r[k] if r[k] is not None else np.nan for r in rows]
        ax.bar(x + (j - 2) * w, vals, w, color=c, edgecolor="k", label=lbl)
    ax.set_yscale("log")
    ax.set_ylim(0.12, 2500)
    ax.set_xticks(x)
    ax.set_xticklabels([f"N={n}" for n in N_lbl])
    ax.set_ylabel("GPU latency (ms / batch=256)")
    ax.set_title("Latency vs element count N (T=6, rho=0.25)")
    ax.legend(fontsize=7, loc="upper left", ncol=2)
    ax.grid(axis="y", which="both", ls="--", alpha=0.3)

    ax = fig.add_subplot(gs[1, 1])
    r0 = rows[0]
    labs = ["MLP", "GRU", "v1\neager", "v1\ngraph", "v2\neager", "v2\ngraph"]
    vals = [r0["mlp"], r0["gru"], r0["v1_eager"], r0["v1_cudagraph"], r0["v2_eager"], r0["v2_cudagraph"]]
    cs = ["#7F8C8D", "#16A085", "#2980B9", "#85C1E9", "#E67E22", "#C0392B"]
    bs = ax.bar(labs, vals, color=cs, edgecolor="k")
    ax.set_yscale("log")
    ax.axhline(5.0, color="k", ls=":", lw=1)
    ax.axhline(2.5, color="k", ls="--", lw=1)
    ax.set_ylabel("ms / batch (N=32)")
    ax.set_title("N=32: eager vs CUDA Graph (dotted 5 ms, dashed 2.5 ms)", fontsize=10)
    ts = [ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.1, f"{b.get_height():.2f}", ha="center", fontsize=8, fontweight="bold") for b in bs]
    adjust_text(ts, ax=ax)
    ax.grid(axis="y", which="both", ls="--", alpha=0.3)

    ax = fig.add_subplot(gs[1, 2])
    vol_i = np.prod(S["intact_rad"][-1], axis=1)
    vol_l = np.prod(S["lesion_rad"][-1], axis=1)
    ax.scatter(mass, vol_i, s=60, color="#2C3E50", edgecolors="k", label="intact")
    am = alive > 0.5
    ax.scatter(mass[am], vol_l[am], s=60, marker="s", color="#27AE60", edgecolors="k", label="self-healed survivors")
    ax.set_xlabel("Learned inertia m_i")
    ax.set_ylabel("3D cell volume r_x r_y r_z")
    ax.set_title("Inertia vs final cell volume (intact vs survivors)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(ls="--", alpha=0.35)
    fig.suptitle("Exp 16: CUDA Graph speed-up and learned brain-spinal-finger body (TNN v2)", fontsize=14, fontweight="bold")
    fig.savefig(FIGS / "exp16_tnn_v2_speed_and_body.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved exp16 figure")


if __name__ == "__main__":
    main()
