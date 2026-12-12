"""
Exp 20 (TNN v3): Idle-GPU CUDA Graph Speed Benchmark (N=32, 128, 512) &
4D Spatiotemporal Radial Delay-Wave Visualization
=======================================================================
Run STRICTLY on an otherwise idle GPU:
  python experiments/exp20_v3_cudagraph_and_4d_wave.py
  python experiments/exp20_v3_cudagraph_and_4d_wave.py --plot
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

from src.tnn import TNNModel, StaticGRU, estimate_model_macs
from src.tnn_v2 import ContinuumTNNModel, CUDAGraphTNNWrapper, estimate_v2_macs, benchmark_callable_ms
from src.tnn_v3 import PolychronousTNNModel, CUDAGraphV3Wrapper, estimate_v3_macs

torch.set_float32_matmul_precision("high")
RESULTS = PROJECT_ROOT / "results"
FIGS = PROJECT_ROOT / "figures"
DEV = torch.device("cuda")


def cuboid(center, half):
    cx, cy, cz = center
    rx, ry, rz = half
    v = np.array([
        [cx - rx, cy - ry, cz - rz], [cx + rx, cy - ry, cz - rz],
        [cx + rx, cy + ry, cz - rz], [cx - rx, cy + ry, cz - rz],
        [cx - rx, cy - ry, cz + rz], [cx + rx, cy - ry, cz + rz],
        [cx + rx, cy + ry, cz + rz], [cx - rx, cy + ry, cz + rz],
    ])
    return [
        [v[0], v[1], v[2], v[3]], [v[4], v[5], v[6], v[7]],
        [v[0], v[1], v[5], v[4]], [v[2], v[3], v[7], v[6]],
        [v[1], v[2], v[6], v[5]], [v[4], v[7], v[3], v[0]],
    ]


def bench():
    rows = []
    # Warm up CUDA context before timing N=32 so N=32 eager isn't biased by one-time CUDA init
    _w = torch.randn(256, 256, device=DEV)
    for _ in range(10):
        _w = _w @ _w.T
    torch.cuda.synchronize()
    del _w

    for N in (32, 128, 512):
        ns = N // 4
        x = torch.randn(256, 36, device=DEV)
        entry = dict(N=N)
        v1 = TNNModel(36, 8, n_stable=ns, n_mobile=N - ns, d_h=24, n_steps=6, rho=0.25).to(DEV).eval()
        v2 = ContinuumTNNModel(36, 8, n_elements=N, d_h=24, rank_ctrl=4, n_steps=6, rho=0.25).to(DEV).eval()
        v3 = PolychronousTNNModel(
            36, 8, n_elements=N, d_h=24, rank_ctrl=4, rank_ord=4, l_buf=12,
            n_steps=6, K_microsteps=1, rho_act=0.35, rho_geom=0.25, ro_hidden=16,
        ).to(DEV).eval()
        gru = StaticGRU(36, 8, hidden_dim=69, n_layers=1, n_steps=6).to(DEV).eval()

        with torch.no_grad():
            entry["gru"] = benchmark_callable_ms(lambda z: gru(z), x, n_warmup=6, n_iters=30)
            entry["v1_eager"] = benchmark_callable_ms(lambda z: v1(z), x, n_warmup=5, n_iters=20)
            entry["v2_eager"] = benchmark_callable_ms(lambda z: v2(z), x, n_warmup=5, n_iters=20)
            entry["v3_eager"] = benchmark_callable_ms(lambda z: v3(z), x, n_warmup=5, n_iters=20)

            v1g = CUDAGraphTNNWrapper(v1, x)
            v2g = CUDAGraphTNNWrapper(v2, x)
            v3g = CUDAGraphV3Wrapper(v3, x)
            entry["v1_graph"] = benchmark_callable_ms(v1g, x, n_warmup=8, n_iters=40)
            entry["v2_graph"] = benchmark_callable_ms(v2g, x, n_warmup=8, n_iters=40)
            entry["v3_graph"] = benchmark_callable_ms(v3g, x, n_warmup=8, n_iters=40)
            entry["v3_graph_max_diff"] = float((v3g(x) - v3(x)).abs().max().item())

            try:
                comp = torch.compile(v3, backend="cudagraphs")
                entry["v3_compile_cudagraphs"] = benchmark_callable_ms(lambda z: comp(z), x, n_warmup=5, n_iters=20)
            except Exception as e:
                entry["v3_compile_cudagraphs"] = None
                entry["compile_err"] = str(e)[:100]

            entry["v2_macs"] = estimate_v2_macs(v2)["total_macs"]
            entry["v3_macs"] = estimate_v3_macs(v3)["total_macs"]

        print(entry, flush=True)
        rows.append(entry)
        del v1, v2, v3, gru, v1g, v2g, v3g
        torch.cuda.empty_cache()

    # Stream benchmark (T=12, K=4, ~8.0K params: v2c vs v3 vs GRU)
    x_s = torch.randn(256, 12, 16, device=DEV)
    gru_s = StaticGRU(16, 4, hidden_dim=34, n_layers=1, n_steps=12).to(DEV).eval()
    v2c_s = ContinuumTNNModel(
        16, 4, n_elements=22, d_h=21, rank_ctrl=3, n_steps=12, K_microsteps=4, rho=0.5, stream_coupled=True,
    ).to(DEV).eval()
    v3_s = PolychronousTNNModel(
        16, 4, n_elements=18, d_h=21, rank_ctrl=3, rank_ord=4, l_buf=12,
        n_steps=12, K_microsteps=4, rho_act=0.28, rho_geom=0.5, ro_hidden=17,
    ).to(DEV).eval()
    with torch.no_grad():
        v2cg = CUDAGraphTNNWrapper(v2c_s, x_s, return_Sequence=True)
        v3sg = CUDAGraphV3Wrapper(v3_s, x_s, return_Sequence=True)
        stream_row = dict(
            gru_ms=benchmark_callable_ms(lambda z: gru_s(z, return_Sequence=True), x_s, n_warmup=6, n_iters=30),
            v2c_eager_ms=benchmark_callable_ms(lambda z: v2c_s(z, return_Sequence=True), x_s, n_warmup=3, n_iters=10),
            v2c_graph_ms=benchmark_callable_ms(v2cg, x_s, n_warmup=6, n_iters=25),
            v3_eager_ms=benchmark_callable_ms(lambda z: v3_s(z, return_Sequence=True), x_s, n_warmup=3, n_iters=10),
            v3_graph_ms=benchmark_callable_ms(v3sg, x_s, n_warmup=6, n_iters=25),
            v3_stream_graph_max_diff=float((v3sg(x_s) - v3_s(x_s, return_Sequence=True)).abs().max().item()),
            gru_macs=estimate_model_macs(gru_s, seq_len=12)["total_macs"],
            v2c_macs=estimate_v2_macs(v2c_s, seq_len=12)["total_macs"],
            v3_macs=estimate_v3_macs(v3_s, seq_len=12)["total_macs"],
        )
    print("STREAM_BENCH:", stream_row, flush=True)
    return dict(routing_scaling=rows, stream_8k=stream_row)


def draw_4d_snapshot(ax, pos, rad, fire, wave, adj, mass, title):
    N = pos.shape[0]
    w_max = max(float(wave.max()), 1e-4)
    w_norm = wave / w_max
    # Draw strong active edges
    for i in range(N):
        for j in range(i + 1, N):
            if adj[i, j] > 0.35:
                active_edge = (fire[i] > 0.5) or (fire[j] > 0.5) or (w_norm[i] > 0.55)
                col = "#F39C12" if active_edge else "#AED6F1"
                alp = 0.55 if active_edge else 0.18
                ax.plot(*zip(pos[i], pos[j]), color=col, alpha=alp, lw=(1.2 if active_edge else 0.6))

    for i in range(N):
        m = mass[i]
        firing = fire[i] > 0.5
        if m >= 0.67:
            fc, ec = ("#F1C40F", "#C0392B") if firing else ("#2C3E50", "#85929E")
        elif m >= 0.33:
            fc, ec = ("#2ECC71", "#145A32") if firing else ("#16A085", "#0E6251")
        else:
            fc, ec = ("#FF5733", "#900C3F") if firing else ("#E67E22", "#935116")
        vol = float(np.prod(rad[i]))
        alp = 0.58 if firing else 0.24
        ax.add_collection3d(Poly3DCollection(
            cuboid(pos[i], rad[i] * 0.18), alpha=alp, facecolor=fc, edgecolor=ec, linewidths=(1.2 if firing else 0.5)
        ))
        sz = 35 + 90 * float(w_norm[i]) + (55 if firing else 0)
        ax.scatter(*pos[i], s=sz, color=fc, edgecolors="k", lw=0.6, alpha=0.95)

    lim = 3.1
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.set_xlabel("X", fontsize=7, labelpad=-4)
    ax.set_ylabel("Y", fontsize=7, labelpad=-4)
    ax.set_zlabel("Z", fontsize=7, labelpad=-4)
    ax.tick_params(labelsize=6)
    ax.view_init(elev=22, azim=38)
    ax.set_title(title, fontsize=9.5, fontweight="bold")


def main():
    if "--plot" in sys.argv:
        data = json.loads((RESULTS / "exp20_v3_cudagraph_benchmark.json").read_text(encoding="utf-8"))
    else:
        data = bench()
        (RESULTS / "exp20_v3_cudagraph_benchmark.json").write_text(json.dumps(data, indent=2), encoding="utf-8")

    rows = data["routing_scaling"]
    st = data["stream_8k"]
    S = np.load(RESULTS / "exp19_v3_4d_wave_snapshots.npz")
    mass = S["mass"]
    pos_m, rad_m, fire_m, wave_m = S["pos_micro"], S["rad_micro"], S["fire_micro"], S["wave_micro"]
    adj = S["final_adj"]
    t_shift = 6

    fig = plt.figure(figsize=(19, 11))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.34, wspace=0.25)

    # Top row: 4D wave across tau=0, tau=1, tau=3 at rule-shift token t=6
    ax = fig.add_subplot(gs[0, 0], projection="3d")
    draw_4d_snapshot(ax, pos_m[t_shift, 0], rad_m[t_shift, 0], fire_m[t_shift, 0], wave_m[t_shift, 0], adj, mass,
                     "4D wave at t=6, tau=0 (outer fingertip shell)")

    ax = fig.add_subplot(gs[0, 1], projection="3d")
    draw_4d_snapshot(ax, pos_m[t_shift, 1], rad_m[t_shift, 1], fire_m[t_shift, 1], wave_m[t_shift, 1], adj, mass,
                     "4D wave at t=6, tau=1 (spinal relay hubs)")

    ax = fig.add_subplot(gs[0, 2], projection="3d")
    draw_4d_snapshot(ax, pos_m[t_shift, 3], rad_m[t_shift, 3], fire_m[t_shift, 3], wave_m[t_shift, 3], adj, mass,
                     "4D wave at t=6, tau=3 (inner cerebral core)")

    # Bottom-Left: Latency scaling N=32, 128, 512
    ax = fig.add_subplot(gs[1, 0])
    x = np.arange(len(rows))
    w = 0.14
    series = [
        ("gru", "Static-GRU", "#7F8C8D"),
        ("v2_eager", "TNN v2 eager", "#E67E22"),
        ("v2_graph", "TNN v2 graph", "#2980B9"),
        ("v3_eager", "TNN v3 eager", "#8E44AD"),
        ("v3_graph", "TNN v3 graph", "#C0392B"),
    ]
    for j, (k, lb, c) in enumerate(series):
        ax.bar(x + (j - 2) * w, [r[k] for r in rows], w, color=c, edgecolor="k", label=lb)
    ax.set_yscale("log")
    ax.set_ylim(0.2, 2500)
    ax.set_xticks(x)
    ax.set_xticklabels([f"N={r['N']}" for r in rows])
    ax.set_ylabel("Idle-GPU latency (ms / batch=256)")
    ax.set_title("Latency scaling across N (T=6, rho=0.25)")
    ax.legend(fontsize=7.2, loc="upper left", ncol=2)
    ax.grid(axis="y", which="both", ls="--", alpha=0.3)

    # Bottom-Center: 8K Stream (T=12, K=4) Latency & MAC comparison
    ax = fig.add_subplot(gs[1, 1])
    labs = ["GRU\n(90K)", "v2c eager\n(5.3M)", "v2c graph\n(5.3M)", "v3 eager\n(2.4M)", "v3 graph\n(2.4M)"]
    vals = [st["gru_ms"], st["v2c_eager_ms"], st["v2c_graph_ms"], st["v3_eager_ms"], st["v3_graph_ms"]]
    cs = ["#7F8C8D", "#E67E22", "#2980B9", "#8E44AD", "#C0392B"]
    bs = ax.bar(labs, vals, color=cs, edgecolor="k")
    ax.set_yscale("log")
    ax.set_ylim(0.5, max(vals) * 2.5)
    ts = [ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.15, f"{v:.1f}ms",
                  ha="center", fontsize=8, fontweight="bold") for b, v in zip(bs, vals)]
    adjust_text(ts, ax=ax)
    ax.set_ylabel("Idle-GPU latency (ms / batch=256)")
    ax.set_title("8K stream (T=12, K=4): eager vs CUDA Graph & MACs")
    ax.grid(axis="y", which="both", ls="--", alpha=0.3)

    # Bottom-Right: Learned 3D pairwise distance vs conduction delay (colored by sender volume)
    ax = fig.add_subplot(gs[1, 2])
    dist = S["final_dist"]
    delt = S["final_delta"]
    r_fin = S["final_r"]
    vol_j = np.broadcast_to(np.prod(r_fin, axis=-1)[None, :], dist.shape)
    mask = dist > 0.05
    sc = ax.scatter(dist[mask], delt[mask], c=vol_j[mask], cmap="viridis", s=26, alpha=0.75, edgecolors="none")
    cb = plt.colorbar(sc, ax=ax)
    cb.set_label("Sender 3D cell volume (myelination)", fontsize=8)
    ax.set_xlabel("Pairwise 3D Euclidean distance d_ij")
    ax.set_ylabel("Conduction delay delta_ij (microsteps)")
    ax.set_title("3D distance-to-delay mapping (volume-modulated speed)")
    ax.grid(ls="--", alpha=0.35)

    fig.suptitle("Exp 20: TNN v3 CUDA Graph latency (idle GPU) and 4D radial conduction wave",
                 fontsize=14, fontweight="bold")
    fig.savefig(FIGS / "exp20_tnn_v3_speed_and_4d_wave.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved exp20 figure", flush=True)


if __name__ == "__main__":
    main()
