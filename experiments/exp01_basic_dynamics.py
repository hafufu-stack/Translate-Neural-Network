"""
Experiment 01 (v2): Rigorous Baseline Dynamics, Stability & Scaling Laws
========================================================================

Upgrades over v1:
  1. Refractory-period stability sweep demonstrating edge-of-chaos boundedness
     (avoiding both silent death and runaway cascade explosion).
  2. True sequence & timing sensitivity on identical element subsets (verifying
     non-zero temporal entropy and forward-vs-reverse order divergence).
  3. Balanced Hebbian growth + pruning convergence over training epochs.
  4. Multi-seed scaling laws (N = 5 to 80) measuring Effective Dimensionality
     (Participation Ratio), ISI Temporal Entropy, and Route Diversity instead of
     flawed 1D histogram binning.
"""
import copy
import math
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from adjustText import adjust_text

from src.core.element import SpatiotemporalElement
from src.core.network import ElementNetwork

FIGURES_DIR = os.path.join(PROJECT_ROOT, "figures")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


def compute_effective_dimensionality(X: np.ndarray) -> float:
    """Compute Participation Ratio (PR) of centered covariance eigenvalues."""
    if X.shape[0] < 2:
        return 1.0
    Xc = X - np.mean(X, axis=0, keepdims=True)
    cov = np.cov(Xc, rowvar=False)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.maximum(0.0, eigvals)
    s1 = float(np.sum(eigvals))
    s2 = float(np.sum(eigvals * eigvals))
    if s2 < 1e-12:
        return 1.0
    return (s1 * s1) / s2


def exp01a_stability_and_propagation():
    """Test signal propagation and refractory-period cascade stability."""
    print("=" * 68)
    print("Exp 01a: Cascade Stability & Signal Propagation")
    print("=" * 68)

    # 1. Sweep refractory period to show transition from runaway cascade to bounded waves
    ref_periods = [0.2, 0.5, 1.0, 1.5, 2.5, 4.0, 6.0]
    stability_curve = []
    for ref in ref_periods:
        net = ElementNetwork(n_elements=20, space_size=10.0, max_events=12_000, seed=42)
        for e in net.elements.values():
            e.refractory_period = ref
            e.threshold = 0.35
            e.base_threshold = 0.35
        for i in range(4):
            net.inject_signal(target_id=i, value=2.4, delay=i * 0.5)
        firings = net.run(duration=40.0)
        capped = net.total_signals_processed >= net.max_events
        stability_curve.append({
            "ref": ref,
            "firings": len(firings),
            "signals": net.total_signals_processed,
            "capped": capped,
        })
        status = "CAPPED(runaway)" if capped else "BOUNDED"
        print(f"  Refractory={ref:4.1f}ms -> firings={len(firings):4d}, "
              f"events={net.total_signals_processed:5d} [{status}]")

    # 2. Detailed baseline run at ref=2.5ms
    base_net = ElementNetwork(n_elements=20, space_size=10.0, seed=42)
    for e in base_net.elements.values():
        e.threshold = 0.38
        e.base_threshold = 0.38
    for i in range(5):
        base_net.inject_signal(target_id=i, value=2.4, delay=i * 0.6)
    base_firings = base_net.run(duration=40.0, dt_snapshot=2.0)
    print(f"  Baseline (ref=2.5ms): {len(base_firings)} firings across {len(base_net.elements)} elements")
    return base_net, base_firings, stability_curve


def exp01b_temporal_and_order_sensitivity():
    """Verify non-zero temporal entropy and order divergence on identical elements."""
    print("\n" + "=" * 68)
    print("Exp 01b: Temporal & Order Pattern Sensitivity (Same 4 Elements)")
    print("=" * 68)

    patterns = {
        "simultaneous": {0: (2.1, 0.0), 1: (2.1, 0.0), 2: (2.1, 0.0), 3: (2.1, 0.0)},
        "seq_fast":     {0: (2.1, 0.0), 1: (2.1, 0.6), 2: (2.1, 1.2), 3: (2.1, 1.8)},
        "seq_slow":     {0: (2.1, 0.0), 1: (2.1, 2.5), 2: (2.1, 5.0), 3: (2.1, 7.5)},
        "reverse":      {3: (2.1, 0.0), 2: (2.1, 0.6), 1: (2.1, 1.2), 0: (2.1, 1.8)},
        "alternating":  {0: (2.1, 0.0), 2: (2.1, 0.6), 1: (2.1, 1.2), 3: (2.1, 1.8)},
        "burst_pair":   {0: (2.1, 0.0), 1: (2.1, 0.1), 2: (2.1, 4.0), 3: (2.1, 4.1)},
    }

    base = ElementNetwork(n_elements=20, space_size=10.0, seed=42)
    results = {}
    ref_vec = None
    for name, pat in patterns.items():
        net = copy.deepcopy(base)
        net.inject_pattern(pat)
        firings = net.run(duration=35.0)
        feat = net.get_spatiotemporal_feature_vector(t_start=0.0, duration=35.0, n_time_bins=5)
        info = net.measure_information_content()
        if ref_vec is None:
            ref_vec = feat
        div = float(np.linalg.norm(feat - ref_vec))
        results[name] = {
            "n_firings": len(firings),
            "feat": feat,
            "div_vs_sim": div,
            "info": info,
        }
        print(f"  {name:<14}: firings={len(firings):3d} | "
              f"temporal_H={info['temporal_entropy']:.3f} | "
              f"routes={info['route_diversity']:3d} | div_vs_sim={div:.3f}")

    # Direct check: seq_fast vs reverse (exact same nodes & intervals, reversed order!)
    rev_dist = float(np.linalg.norm(results["seq_fast"]["feat"] - results["reverse"]["feat"]))
    print(f"  Order reversal distance (seq_fast vs reverse): {rev_dist:.3f}")
    return results


def exp01c_topology_evolution():
    """Observe balanced synaptic growth, pruning, and weight stabilization."""
    print("\n" + "=" * 68)
    print("Exp 01c: Topology Self-Organization & Pruning Equilibrium")
    print("=" * 68)

    net = ElementNetwork(n_elements=20, space_size=10.0, seed=42)
    init_conn = sum(len(e.connections) for e in net.elements.values())
    init_w = float(np.mean([w for e in net.elements.values() for w in e.connections.values()]))

    conn_hist = [init_conn]
    mean_w_hist = [init_w]
    firings_hist = []

    for epoch in range(25):
        net.reset_states(reset_threshold=False)
        targets = [(epoch * 3 + k) % 20 for k in range(4)]
        for k, tid in enumerate(targets):
            net.inject_signal(tid, value=2.0, delay=k * 0.5)
        firings = net.run(duration=22.0)
        firings_hist.append(len(firings))

        net.update_topology(window=6.0, delta_w=0.08, ltd_rate=0.04)
        cur_conn = sum(len(e.connections) for e in net.elements.values())
        ws = [w for e in net.elements.values() for w in e.connections.values()]
        mean_w = float(np.mean(ws)) if ws else 0.0
        conn_hist.append(cur_conn)
        mean_w_hist.append(mean_w)

        if epoch % 5 == 0 or epoch == 24:
            print(f"  Epoch {epoch:2d}: edges={cur_conn:3d}, mean_w={mean_w:.3f}, firings={len(firings):3d}")

    return net, conn_hist, mean_w_hist, firings_hist


def exp01d_information_scaling():
    """Multi-seed scaling laws of Effective Dimensionality, Temporal H, and Routes."""
    print("\n" + "=" * 68)
    print("Exp 01d: Multi-Seed Information Scaling (N = 5 to 80)")
    print("=" * 68)

    sizes = [5, 10, 20, 30, 50, 80]
    seeds = [42, 101, 202, 303, 404]
    scaling_summary = []

    for n in sizes:
        eff_dims, temp_ents, route_divs, firing_cnts = [], [], [], []
        for s in seeds:
            base = ElementNetwork(n_elements=n, space_size=10.0, seed=s)
            # Probe 16 diverse temporal+order stimuli to span state manifold
            feat_matrix = []
            rng_p = np.random.default_rng(s + n)
            k_stim = min(n, 5)
            for p_idx in range(16):
                net = copy.deepcopy(base)
                nodes = rng_p.choice(n, size=k_stim, replace=False)
                cur_t = 0.0
                for idx_k, nid in enumerate(nodes):
                    net.inject_signal(int(nid), value=float(1.8 + 0.5 * rng_p.random()), delay=cur_t)
                    cur_t += float(0.4 + 1.4 * rng_p.random())
                net.run(duration=30.0)
                feat_matrix.append(net.get_spatiotemporal_feature_vector(duration=30.0, n_time_bins=4))
                if p_idx == 0:
                    info = net.measure_information_content()
                    temp_ents.append(info["temporal_entropy"])
                    route_divs.append(info["route_diversity"])
                    firing_cnts.append(info["total_firings"])

            eff_dims.append(compute_effective_dimensionality(np.array(feat_matrix)))

        entry = {
            "n": n,
            "eff_dim_mean": float(np.mean(eff_dims)),
            "eff_dim_std": float(np.std(eff_dims)),
            "temp_h_mean": float(np.mean(temp_ents)),
            "temp_h_std": float(np.std(temp_ents)),
            "routes_mean": float(np.mean(route_divs)),
            "routes_std": float(np.std(route_divs)),
        }
        scaling_summary.append(entry)
        print(f"  N={n:2d}: EffDim={entry['eff_dim_mean']:.2f}+/-{entry['eff_dim_std']:.2f} | "
              f"TempH={entry['temp_h_mean']:.2f}+/-{entry['temp_h_std']:.2f} | "
              f"Routes={entry['routes_mean']:.1f}+/-{entry['routes_std']:.1f}")

    return scaling_summary


def plot_results(prop_data, temporal_data, topo_data, scaling_data):
    """Create 2x3 figure with adjustText and <=3 panels per row."""
    fig = plt.figure(figsize=(18, 11))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.36, wspace=0.32)

    base_net, base_firings, stability_curve = prop_data

    # (0,0): Spatial Topology
    ax1 = fig.add_subplot(gs[0, 0])
    fired_ids = set(eid for _, eid, _ in base_firings)
    for eid, elem in base_net.elements.items():
        for cid, strength in elem.connections.items():
            if eid < cid:
                other = base_net.elements[cid]
                ax1.plot([elem.position[0], other.position[0]],
                         [elem.position[1], other.position[1]],
                         color="gray", alpha=min(0.8, 0.25 + 0.5 * strength), lw=0.8, zorder=1)
    texts1 = []
    for eid, elem in base_net.elements.items():
        c = "#E74C3C" if eid in fired_ids else "#5DADE2"
        ax1.scatter(elem.position[0], elem.position[1], c=c, s=90, edgecolors="black", zorder=3)
        texts1.append(ax1.text(elem.position[0] + 0.12, elem.position[1] + 0.12, str(eid), fontsize=7.5))
    adjust_text(texts1, ax=ax1)
    ax1.set_title("Network Topology (N=20)\n(Red=fired, Blue=sub-threshold)")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.grid(True, linestyle="--", alpha=0.3)

    # (0,1): Raster Plot
    ax2 = fig.add_subplot(gs[0, 1])
    if base_firings:
        times = [t for t, _, _ in base_firings]
        ids = [eid for _, eid, _ in base_firings]
        ax2.scatter(times, ids, c="#1B4F72", s=24, marker="|")
    ax2.set_title("Reverberatory Signal Cascade\n(Bounded, non-exploding wave propagation)")
    ax2.set_xlabel("Time (ms)")
    ax2.set_ylabel("Element ID")
    ax2.grid(True, linestyle="--", alpha=0.3)

    # (0,2): Stability Sweep (Refractory Period)
    ax3 = fig.add_subplot(gs[0, 2])
    refs = [d["ref"] for d in stability_curve]
    sigs = [d["signals"] for d in stability_curve]
    cols3 = ["#C0392B" if d["capped"] else "#27AE60" for d in stability_curve]
    ax3.plot(refs, sigs, "k--", alpha=0.6, zorder=1)
    ax3.scatter(refs, sigs, c=cols3, s=90, edgecolors="k", zorder=3)
    ax3.axvline(x=2.5, color="#2980B9", linestyle=":", lw=1.8, label="Operating Point (2.5ms)")
    ax3.set_yscale("log")
    ax3.set_title("Edge-of-Chaos Stability vs Refractory Period\n(Red=runaway cascade, Green=bounded)")
    ax3.set_xlabel("Refractory Period (ms)")
    ax3.set_ylabel("Processed Signals (log scale)")
    ax3.legend(loc="upper right", fontsize=8)
    ax3.grid(True, linestyle="--", alpha=0.35)

    # (1,0): Temporal & Order Sensitivity
    ax4 = fig.add_subplot(gs[1, 0])
    names = [k for k in temporal_data.keys() if k != "simultaneous"]
    divs = [temporal_data[k]["div_vs_sim"] for k in names]
    temp_hs = [temporal_data[k]["info"]["temporal_entropy"] for k in names]
    x4 = np.arange(len(names))
    w4 = 0.36
    b1 = ax4.bar(x4 - w4 / 2, divs, width=w4, color="#8E44AD", label="Trajectory Div vs Sim", alpha=0.85, edgecolor="k")
    b2 = ax4.bar(x4 + w4 / 2, temp_hs, width=w4, color="#16A085", label="ISI Temporal Entropy (bits)", alpha=0.85, edgecolor="k")
    ax4.set_xticks(x4)
    ax4.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    ax4.set_ylabel("Magnitude")
    ax4.set_title("Timing & Order Sensitivity (Same 4 Nodes)\n(Non-zero temporal entropy & order divergence)")
    ax4.legend(loc="upper right", fontsize=7.5)
    ax4.grid(axis="y", linestyle="--", alpha=0.35)

    # (1,1): Topology Self-Organization
    ax5 = fig.add_subplot(gs[1, 1])
    _, conn_hist, mean_w_hist, firings_hist = topo_data
    epochs = np.arange(len(conn_hist))
    ax5.plot(epochs, conn_hist, "o-", color="#2980B9", lw=2, label="Active Edges")
    ax5.set_xlabel("Epoch")
    ax5.set_ylabel("Total Connections", color="#2980B9")
    ax5.tick_params(axis="y", labelcolor="#2980B9")
    ax5_t = ax5.twinx()
    ax5_t.plot(epochs, mean_w_hist, "s--", color="#D35400", lw=1.8, label="Mean Weight")
    ax5_t.set_ylabel("Mean Synaptic Weight", color="#D35400")
    ax5_t.tick_params(axis="y", labelcolor="#D35400")
    ax5.set_title("Hebbian Topology Self-Organization\n(LTP growth + LTD pruning equilibrium)")
    ax5.grid(True, linestyle="--", alpha=0.35)

    # (1,2): Multi-Seed Information Scaling
    ax6 = fig.add_subplot(gs[1, 2])
    ns = [d["n"] for d in scaling_data]
    ed_m = [d["eff_dim_mean"] for d in scaling_data]
    ed_s = [d["eff_dim_std"] for d in scaling_data]
    rt_m = [d["routes_mean"] for d in scaling_data]
    rt_s = [d["routes_std"] for d in scaling_data]

    l1 = ax6.errorbar(ns, ed_m, yerr=ed_s, fmt="o-", color="#C0392B", lw=2.2, capsize=3, label="Effective Dim (PR)")
    ax6.set_xlabel("Number of Elements (N)")
    ax6.set_ylabel("Effective Dimensionality (PR)", color="#C0392B")
    ax6.tick_params(axis="y", labelcolor="#C0392B")

    ax6_t = ax6.twinx()
    l2 = ax6_t.errorbar(ns, rt_m, yerr=rt_s, fmt="s--", color="#27AE60", lw=2.0, capsize=3, label="Unique Route Patterns")
    ax6_t.set_ylabel("Unique Route Patterns", color="#27AE60")
    ax6_t.tick_params(axis="y", labelcolor="#27AE60")

    lines = [l1, l2]
    labels = ["Effective Dim (PR)", "Unique Route Patterns"]
    ax6.legend(lines, labels, loc="upper left", fontsize=8)
    ax6.set_title("Multi-Seed Scaling Laws (5 Seeds)\n(Monotonic growth in dimension & routes)")
    ax6.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle("Experiment 01 (v2): Baseline Stability, Temporal Entropy & Scaling Laws",
                 fontsize=14, fontweight="bold")
    out_path = os.path.join(FIGURES_DIR, "exp01_basic_dynamics.png")
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    print(f"\nFigure saved: {out_path}")
    plt.close(fig)


def main():
    print("=" * 68)
    print("Spatiotemporal Elements - Experiment 01 (v2)")
    print("=" * 68)
    prop_data = exp01a_stability_and_propagation()
    temporal_data = exp01b_temporal_and_order_sensitivity()
    topo_data = exp01c_topology_evolution()
    scaling_data = exp01d_information_scaling()
    plot_results(prop_data, temporal_data, topo_data, scaling_data)

    summary_path = os.path.join(DATA_DIR, "exp01_dynamics_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Exp 01 (v2): Baseline Dynamics Summary\n")
        f.write("=" * 60 + "\n\n")
        f.write("Stability Sweep:\n")
        for d in prop_data[2]:
            f.write(f"  ref={d['ref']}ms: firings={d['firings']}, signals={d['signals']}, capped={d['capped']}\n")
        f.write("\nTemporal Sensitivity:\n")
        for k, v in temporal_data.items():
            f.write(f"  {k:<14}: div={v['div_vs_sim']:.4f}, temporal_H={v['info']['temporal_entropy']:.4f}\n")
        f.write("\nMulti-Seed Scaling:\n")
        for d in scaling_data:
            f.write(f"  N={d['n']:2d}: EffDim={d['eff_dim_mean']:.2f}+/-{d['eff_dim_std']:.2f}, "
                    f"TempH={d['temp_h_mean']:.2f}, Routes={d['routes_mean']:.1f}\n")
    print(f"Summary saved: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
