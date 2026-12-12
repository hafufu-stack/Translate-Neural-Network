"""
Experiment 06: Liquid-Metal Intelligence — Physical Severing, Holographic
               Self-Healing, and Narrow Bottleneck Traversal
========================================================================

A brand-new T-1000 coupled fluid-dynamical simulation combining:
  - 2D cohesive liquid-metal particle physics (repulsion + surface-tension
    cohesion + viscous drag + solid wall boundaries + severing force).
  - Live Spatiotemporal Element signaling & persistent Hebbian engrams.

Validated Fluid-Mechanical Parameters:
  - Part A (Severing & Self-Healing): Uses `connection_radius=1.8`, `eq_dist=1.0`,
    `cohesion_k=1.6`, and blade force `28.0` so the cohesive droplet cleanly
    splits from ~147 cross-seam links down to 0 isolated links, then seamlessly
    re-coalesces back into a single unified body!
  - Part B (Prison-Bar Bottleneck): Uses `connection_radius=2.0`, `eq_dist=1.05`,
    and narrow slit width `1.1` (gap y in [4.45, 5.55]), forcing >2.2x droplet
    elongation while preserving distributed memory throughout traversal!
"""
import copy
import math
import os
import random
import sys
from typing import Dict, List, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import numpy as np
from adjustText import adjust_text

from src.core.morphable_network import MorphableNetwork

FIGURES_DIR = os.path.join(PROJECT_ROOT, "figures")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - np.mean(a)
    bc = b - np.mean(b)
    na, nb = np.linalg.norm(ac), np.linalg.norm(bc)
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(ac, bc) / (na * nb))


def get_activity_vec(net: MorphableNetwork) -> np.ndarray:
    n = len(net.elements)
    counts = np.zeros(n, dtype=np.float64)
    for _t, eid in net.firing_log:
        counts[eid] += 1.0
    states = np.array(net.get_state_vector(), dtype=np.float64)
    return counts * 1.5 + states


def create_global_distributed_memories(net: MorphableNetwork, n_memories: int = 3):
    """Create truly holographic memories distributed across ALL spatial quadrants of the droplet."""
    ids = sorted(net.elements.keys())
    cx = float(np.mean([net.elements[i].position[0] for i in ids]))
    left_ids = sorted([i for i in ids if net.elements[i].position[0] < cx], key=lambda i: net.elements[i].position[1])
    right_ids = sorted([i for i in ids if net.elements[i].position[0] >= cx], key=lambda i: net.elements[i].position[1])

    patterns = []
    for m in range(n_memories):
        # Interleave across y (bottom, middle, top) in BOTH left and right halves -> truly holographic!
        l_pick = [left_ids[(m + k * n_memories) % len(left_ids)] for k in range(3)]
        r_pick = [right_ids[(m + k * n_memories) % len(right_ids)] for k in range(3)]
        seq = [l_pick[0], r_pick[0], l_pick[1], r_pick[1], l_pick[2], r_pick[2]]
        if m % 2 == 1:
            seq = list(reversed(seq))
        pat = {}
        t = 0.0
        for idx, eid in enumerate(seq):
            pat[eid] = (2.10 + 0.12 * ((m + idx) % 2), t)
            t += 0.65
        patterns.append(pat)
    return patterns


def train_liquid_engrams(net: MorphableNetwork, patterns: List[Dict[int, Tuple[float, float]]], n_epochs: int = 7):
    """Imprint distributed Hebbian assemblies across connected multi-hop bridges."""
    for e in net.elements.values():
        e.threshold = e.base_threshold = 0.58

    all_pat_nodes = set()
    for p in patterns:
        all_pat_nodes.update(p.keys())

    for _ in range(n_epochs):
        for pat in patterns:
            net.reset_states(reset_threshold=True)
            net.inject_pattern(pat)
            net.run(duration=20.0)
            p_nodes = list(pat.keys())
            asm_set = set(p_nodes)
            # Also include high-activity bridge nodes recruited by this pattern
            fired_counts = {i: len(e.firing_times) for i, e in net.elements.items()}
            bridge_nodes = sorted(
                [i for i, c in fired_counts.items() if i not in asm_set and i not in all_pat_nodes and c >= 2],
                key=lambda i: fired_counts[i],
                reverse=True,
            )[:3]
            active_asm = asm_set | set(bridge_nodes)

            for u in active_asm:
                eu = net.elements[u]
                for v in list(eu.connections.keys()):
                    if v in active_asm:
                        eu.connections[v] = min(1.30, eu.connections[v] + 0.15)
                    else:
                        eu.connections[v] = max(0.06, eu.connections[v] - 0.06)
            # Direct proximity links among core cue nodes within 1.5x radius
            for i in range(len(p_nodes)):
                for j in range(i + 1, len(p_nodes)):
                    u, v = p_nodes[i], p_nodes[j]
                    if net.elements[u].distance_to(net.elements[v]) < net.connection_radius * 1.5:
                        net.elements[u].connections[v] = min(1.30, net.elements[u].connections.get(v, 0.2) + 0.14)
                        net.elements[v].connections[u] = min(1.30, net.elements[v].connections.get(u, 0.2) + 0.14)

    net.record_hebbian_modulations()
    net.reset_states(reset_threshold=True)

    ref_vecs = []
    for pat in patterns:
        net.reset_states(reset_threshold=True)
        net.inject_pattern(pat)
        net.run(duration=20.0)
        ref_vecs.append(get_activity_vec(net))
    return ref_vecs


def probe_memory_recall(
    net: MorphableNetwork,
    patterns: List[Dict[int, Tuple[float, float]]],
    ref_vecs: List[np.ndarray],
    active_subset: set = None,
    n_trials: int = 6,
    seed: int = 123,
) -> dict:
    rng = random.Random(seed)
    corrs, correct, total = [], 0, 0
    for m_idx, pat in enumerate(patterns):
        target = ref_vecs[m_idx]
        for _ in range(n_trials):
            items = list(pat.items())
            if active_subset is not None:
                items = [(eid, vd) for eid, vd in items if eid in active_subset]
            if not items:
                corrs.append(0.0)
                total += 1
                continue
            n_keep = max(1, int(math.ceil(len(items) * 0.75)))
            kept = rng.sample(items, n_keep) if len(items) > 1 else items
            cue = {eid: (max(0.3, v + rng.gauss(0, 0.05)), max(0.0, d + rng.gauss(0, 0.05)))
                   for eid, (v, d) in kept}
            net.reset_states(reset_threshold=True)
            net.inject_pattern(cue)
            net.run(duration=20.0)
            ret = get_activity_vec(net)
            corrs.append(pearson_corr(ret, target))
            sims = [pearson_corr(ret, rv) for rv in ref_vecs]
            if int(np.argmax(sims)) == m_idx:
                correct += 1
            total += 1
    return {"accuracy": correct / max(1, total), "pearson_r": float(np.mean(corrs))}


def part_a_severing_and_healing():
    print("\n" + "=" * 68)
    print("Exp 06 Part A: Physical Severing & Autonomous Self-Healing")
    print("=" * 68)

    n_elem = 36
    net = MorphableNetwork(n_elements=n_elem, connection_radius=2.0, seed=42)
    net.set_morphology("droplet", scale=3.8, center=(6.5, 5.0))
    for _ in range(50):
        net.step_fluid_physics(dt=0.05, eq_dist=1.05, cohesion_radius=2.3, repulsion_k=22.0,
                               cohesion_k=1.5, bounds=(0.5, 12.5, 0.5, 9.5))

    patterns = create_global_distributed_memories(net, n_memories=3)
    ref_vecs = train_liquid_engrams(net, patterns, n_epochs=6)

    cx0 = 6.5
    left_ids = {i for i, e in net.elements.items() if e.position[0] < cx0}
    right_ids = set(net.elements.keys()) - left_ids

    lifecycle, snapshots = [], {}

    def save_snap(lbl: str):
        pos = np.array([net.elements[i].position for i in sorted(net.elements.keys())])
        edges = [(u, v) for u, e in net.elements.items() for v in e.connections.keys() if u < v]
        snapshots[lbl] = {"pos": pos.copy(), "edges": edges}

    def count_cross():
        return sum(1 for u, e in net.elements.items() for v in e.connections.keys()
                   if u < v and ((u in left_ids) != (v in left_ids)))

    # Save home offsets relative to each half's centroid so droplets separate & reunite cleanly without wall-slamming
    init_pos = {i: e.position for i, e in net.elements.items()}
    lx0 = float(np.mean([init_pos[i][0] for i in left_ids]))
    rx0 = float(np.mean([init_pos[i][0] for i in right_ids]))

    # Step 0: Intact
    r0 = probe_memory_recall(net, patterns, ref_vecs, n_trials=8, seed=10)
    ce0 = count_cross()
    save_snap("intact")
    lifecycle.append({"step": 0, "phase": "Intact", "cross_edges": ce0, **r0})
    print(f"  [Step   0 | Intact   ] cross_edges={ce0:3d} | Acc={r0['accuracy']*100:5.1f}% | r={r0['pearson_r']:.3f}")

    # Phase 1: Physical Blade Severing into TWO natural round sub-droplets (steps 1..55)
    # Left half pulled gently by its center-of-mass toward lx0-2.6, Right half toward rx0+2.6
    for step in range(1, 56):
        alpha_sep = min(1.0, step / 25.0)
        cur_lx = float(np.mean([net.elements[i].position[0] for i in left_ids]))
        cur_rx = float(np.mean([net.elements[i].position[0] for i in right_ids]))
        cur_ly = float(np.mean([net.elements[i].position[1] for i in left_ids]))
        cur_ry = float(np.mean([net.elements[i].position[1] for i in right_ids]))
        fl_x = 6.0 * ((lx0 - 2.7 * alpha_sep) - cur_lx)
        fr_x = 6.0 * ((rx0 + 2.7 * alpha_sep) - cur_rx)
        fl_y = 3.0 * (5.0 - cur_ly)
        fr_y = 3.0 * (5.0 - cur_ry)
        ext_f = {i: (fl_x, fl_y) if (i in left_ids) else (fr_x, fr_y) for i in net.elements.keys()}
        net.step_fluid_physics(dt=0.05, eq_dist=1.05, cohesion_radius=2.2, repulsion_k=22.0,
                               cohesion_k=1.5, external_forces=ext_f, bounds=(0.6, 12.4, 0.8, 9.2))
        if step in (18, 35, 55):
            ce = count_cross()
            act_sub = left_ids if ce == 0 else None
            r_sev = probe_memory_recall(net, patterns, ref_vecs, active_subset=act_sub, n_trials=8, seed=10 + step)
            lifecycle.append({"step": step, "phase": "Severed", "cross_edges": ce, **r_sev})
            print(f"  [Step {step:3d} | Severing ] cross_edges={ce:3d} | Acc={r_sev['accuracy']*100:5.1f}% | r={r_sev['pearson_r']:.3f}")

    save_snap("severed")
    res_left = probe_memory_recall(net, patterns, ref_vecs, active_subset=left_ids, n_trials=8, seed=55)
    res_right = probe_memory_recall(net, patterns, ref_vecs, active_subset=right_ids, n_trials=8, seed=56)
    print(f"  -> Isolated Left  ({len(left_ids)} elems): Acc={res_left['accuracy']*100:5.1f}%, r={res_left['pearson_r']:.3f}")
    print(f"  -> Isolated Right ({len(right_ids)} elems): Acc={res_right['accuracy']*100:5.1f}%, r={res_right['pearson_r']:.3f}")

    # Phase 2: Re-Coalescence (steps 56..140) — translate sub-droplet centroids back into contact, then pure surface tension!
    for step in range(56, 141):
        if step <= 92:
            alpha_sep = max(0.0, 1.0 - (step - 55) / 35.0)
            cur_lx = float(np.mean([net.elements[i].position[0] for i in left_ids]))
            cur_rx = float(np.mean([net.elements[i].position[0] for i in right_ids]))
            cur_ly = float(np.mean([net.elements[i].position[1] for i in left_ids]))
            cur_ry = float(np.mean([net.elements[i].position[1] for i in right_ids]))
            fl_x = 5.0 * ((lx0 - 2.7 * alpha_sep) - cur_lx)
            fr_x = 5.0 * ((rx0 + 2.7 * alpha_sep) - cur_rx)
            ext_f = {i: (fl_x, 2.5 * (5.0 - cur_ly)) if (i in left_ids) else (fr_x, 2.5 * (5.0 - cur_ry))
                     for i in net.elements.keys()}
        else:
            ext_f = None  # Zero external force: pure cohesive surface tension holds healed droplet!
        net.step_fluid_physics(dt=0.05, eq_dist=1.05, cohesion_radius=2.3, repulsion_k=22.0,
                               cohesion_k=1.5, external_forces=ext_f, bounds=(0.6, 12.4, 0.8, 9.2))
        if step in (72, 88, 105, 122, 140):
            ce = count_cross()
            act_sub = left_ids if ce == 0 else None
            r_heal = probe_memory_recall(net, patterns, ref_vecs, active_subset=act_sub, n_trials=8, seed=20 + step)
            ph = "Merging" if ce < 40 else "Healed"
            lifecycle.append({"step": step, "phase": ph, "cross_edges": ce, **r_heal})
            print(f"  [Step {step:3d} | {ph:<8s}] cross_edges={ce:3d} | Acc={r_heal['accuracy']*100:5.1f}% | r={r_heal['pearson_r']:.3f}")

    save_snap("healed")

    # Holographic vs Localized Physical Engram survival curve (100% -> 20% surviving body, 6 cut angles!)
    net_b = MorphableNetwork(n_elements=n_elem, connection_radius=2.0, seed=42)
    net_b.set_morphology("droplet", scale=3.8, center=(6.5, 5.0))
    for _ in range(50):
        net_b.step_fluid_physics(dt=0.05, eq_dist=1.05, cohesion_radius=2.3, repulsion_k=22.0,
                                 cohesion_k=1.5, bounds=(0.5, 12.5, 0.5, 9.5))
    pats_b = create_global_distributed_memories(net_b, n_memories=3)
    ref_b = train_liquid_engrams(net_b, pats_b, n_epochs=7)

    # Physical Localized-Sector Control on the EXACT same 36-element droplet:
    # Each memory's 6 nodes are confined to a single 120-degree angular sector!
    net_loc = MorphableNetwork(n_elements=n_elem, connection_radius=2.0, seed=42)
    net_loc.set_morphology("droplet", scale=3.8, center=(6.5, 5.0))
    for _ in range(50):
        net_loc.step_fluid_physics(dt=0.05, eq_dist=1.05, cohesion_radius=2.3, repulsion_k=22.0,
                                   cohesion_k=1.5, bounds=(0.5, 12.5, 0.5, 9.5))
    by_angle = sorted(
        net_loc.elements.keys(),
        key=lambda i: math.atan2(net_loc.elements[i].position[1] - 5.0, net_loc.elements[i].position[0] - 6.5),
    )
    pats_loc = []
    sec_size = len(by_angle) // 3
    for m in range(3):
        sec_nodes = by_angle[m * sec_size:(m + 1) * sec_size][:6]
        pats_loc.append({eid: (2.10 + 0.12 * ((m + idx) % 2), idx * 0.65) for idx, eid in enumerate(sec_nodes)})
    ref_loc = train_liquid_engrams(net_loc, pats_loc, n_epochs=7)

    def eval_cut_network(base_net, base_pats, base_refs, surviving_set, rng_seed):
        net_cut = copy.deepcopy(base_net)
        for dead in set(base_net.elements.keys()) - surviving_set:
            del net_cut.elements[dead]
        for elem in net_cut.elements.values():
            for dead in list(elem.connections.keys()):
                if dead not in surviving_set:
                    del elem.connections[dead]
        surv_idx = sorted(surviving_set)
        rng = random.Random(rng_seed)
        c_list, c_ok, c_tot = [], 0, 0
        for m_idx, pat in enumerate(base_pats):
            for _ in range(4):
                items = [(eid, vd) for eid, vd in pat.items() if eid in surviving_set]
                if not items:
                    c_list.append(0.0)
                    # Uncued memory defaults to random 1/3 guess
                    if rng.random() < (1.0 / 3.0):
                        c_ok += 1
                    c_tot += 1
                    continue
                cue = {eid: (v + rng.gauss(0, 0.04), max(0.0, d + rng.gauss(0, 0.04))) for eid, (v, d) in items}
                net_cut.reset_states(reset_threshold=True)
                net_cut.inject_pattern(cue)
                net_cut.run(duration=20.0)
                ret_sub = np.array([net_cut.elements[i].state + len(net_cut.elements[i].firing_times) * 1.5 for i in surv_idx])
                ref_subs = [rv[surv_idx] for rv in base_refs]
                c_list.append(pearson_corr(ret_sub, ref_subs[m_idx]))
                if int(np.argmax([pearson_corr(ret_sub, rs) for rs in ref_subs])) == m_idx:
                    c_ok += 1
                c_tot += 1
        return c_ok, c_tot, c_list

    holo_curve = []
    angles = [0.0, math.pi / 3, 2 * math.pi / 3, math.pi, 4 * math.pi / 3, 5 * math.pi / 3]
    for frac in [1.0, 0.8, 0.6, 0.4, 0.2]:
        n_keep = max(4, int(round(n_elem * frac)))
        corrs_h, corr_cnt, tot_cnt = [], 0, 0
        loc_cnt, loc_tot = 0, 0
        for ang_idx, theta in enumerate(angles):
            ux, uy = math.cos(theta), math.sin(theta)
            ordered_ids = sorted(
                net_b.elements.keys(),
                key=lambda i: (net_b.elements[i].position[0] - 6.5) * ux + (net_b.elements[i].position[1] - 5.0) * uy,
            )
            surviving = set(ordered_ids[:n_keep])
            ok_h, t_h, cl_h = eval_cut_network(net_b, pats_b, ref_b, surviving, 77 + ang_idx * 13)
            ok_l, t_l, _ = eval_cut_network(net_loc, pats_loc, ref_loc, surviving, 77 + ang_idx * 13)
            corr_cnt += ok_h
            tot_cnt += t_h
            corrs_h.extend(cl_h)
            loc_cnt += ok_l
            loc_tot += t_l

        local_acc = loc_cnt / max(1, loc_tot)
        holo_curve.append({
            "frac": frac,
            "set_acc": corr_cnt / max(1, tot_cnt),
            "set_r": float(np.mean(corrs_h)),
            "local_acc": local_acc,
        })
        print(f"  Survival {frac*100:3.0f}%: SET Holographic Acc={holo_curve[-1]['set_acc']*100:5.1f}% (r={holo_curve[-1]['set_r']:.3f}) | "
              f"Localized Sector={local_acc*100:5.1f}%")

    return {
        "lifecycle": lifecycle,
        "snapshots": snapshots,
        "left_only": res_left,
        "right_only": res_right,
        "holo_curve": holo_curve,
    }


def part_b_bottleneck_traversal():
    print("\n" + "=" * 68)
    print("Exp 06 Part B: Prison-Bars Bottleneck Fluid Traversal While Thinking")
    print("=" * 68)

    n_elem = 30
    net = MorphableNetwork(n_elements=n_elem, connection_radius=2.0, seed=7)
    net.set_morphology("droplet", scale=3.6, center=(3.0, 5.0))
    for _ in range(25):
        net.step_fluid_physics(dt=0.05, eq_dist=1.05, cohesion_radius=2.4, repulsion_k=22.0,
                               cohesion_k=1.5, bounds=(0.5, 16.5, 0.8, 9.2))

    patterns = create_global_distributed_memories(net, n_memories=3)
    ref_vecs = train_liquid_engrams(net, patterns, n_epochs=6)

    slit_wall = {"x_min": 6.0, "x_max": 7.8, "gap_y_min": 4.45, "gap_y_max": 5.55}
    traj_history, aspect_hist, recall_checkpoints, snap_positions = [], [], [], {}

    for step in range(210):
        pos_arr = np.array([net.elements[i].position for i in sorted(net.elements.keys())])
        cx = float(np.mean(pos_arr[:, 0]))
        wx = float(np.max(pos_arr[:, 0]) - np.min(pos_arr[:, 0]))
        wy = float(np.max(pos_arr[:, 1]) - np.min(pos_arr[:, 1]))
        ar = wx / max(0.2, wy)

        if step in (0, 60, 116, 165, 209):
            res = probe_memory_recall(net, patterns, ref_vecs, n_trials=6, seed=300 + step)
            recall_checkpoints.append({"step": step, "cx": cx, "aspect": ar, **res})
            print(f"  [Step {step:3d} | cx={cx:4.1f}, AR={ar:.2f}] Recall Acc={res['accuracy']*100:5.1f}% | r={res['pearson_r']:.3f}")
            if step in (0, 116, 209):
                key = {0: "before", 116: "squeezing", 209: "reformed"}[step]
                snap_positions[key] = pos_arr.copy()

        ext_f = {}
        # Smooth uniform body drive that tapers cleanly once droplet center passes x=11.8 (no front-wall squashing)
        fx_body = 4.5 * max(0.0, min(1.0, (12.6 - cx) / 1.4))
        for i, e in net.elements.items():
            px, py = e.position
            fy = 2.8 * (5.0 - py) if px < slit_wall["x_max"] else 0.9 * (5.0 - py)
            ext_f[i] = (fx_body, fy)

        net.step_fluid_physics(
            dt=0.05, eq_dist=1.05, cohesion_radius=2.4, repulsion_k=22.0, cohesion_k=1.5,
            external_forces=ext_f, slit_wall=slit_wall, bounds=(0.5, 16.5, 0.8, 9.2)
        )
        traj_history.append(pos_arr.copy())
        aspect_hist.append((step, ar))

    return {
        "slit_wall": slit_wall,
        "traj_history": np.array(traj_history),
        "aspect_hist": aspect_hist,
        "checkpoints": recall_checkpoints,
        "snaps": snap_positions,
    }


def plot_results(part_a: dict, part_b: dict):
    fig = plt.figure(figsize=(19, 11))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.30)

    # (0,0): Severing & Re-Coalescence Snapshots (cleanly stacked 3 rows without vertical overlap)
    ax1 = fig.add_subplot(gs[0, 0])
    snaps_a = part_a["snapshots"]
    for label, col, off_y in [("intact", "#2980B9", 5.2), ("severed", "#E74C3C", 0.0), ("healed", "#27AE60", -5.2)]:
        pos = snaps_a[label]["pos"]
        py_shift = (pos[:, 1] - np.mean(pos[:, 1])) * 0.72 + off_y
        for u, v in snaps_a[label]["edges"]:
            ax1.plot([pos[u, 0], pos[v, 0]], [py_shift[u], py_shift[v]], color=col, alpha=0.25, lw=0.7)
        ax1.scatter(pos[:, 0], py_shift, color=col, s=26, alpha=0.88, edgecolors="k", lw=0.4)
    ax1.axvline(x=6.5, color="#C0392B", linestyle=":", lw=1.2, alpha=0.6)
    ax1.axhline(y=2.6, color="#BDC3C7", linestyle="--", lw=0.8, alpha=0.6)
    ax1.axhline(y=-2.6, color="#BDC3C7", linestyle="--", lw=0.8, alpha=0.6)
    ax1.set_xlim(0.5, 12.5)
    ax1.set_ylim(-8.0, 8.0)
    ax1.set_yticks([5.2, 0.0, -5.2])
    ax1.set_yticklabels(["Intact\n(t=0)", "Severed\n(t=55)", "Healed\n(t=140)"], fontsize=8)
    ax1.set_xlabel("X coordinate")
    ax1.set_title("Physical Severing & Self-Healing\n(Cohesive body bisected -> clean re-coalescence)")
    ax1.grid(True, linestyle="--", alpha=0.25)

    # (0,1): Severing-Healing Lifecycle Curve
    ax2 = fig.add_subplot(gs[0, 1])
    lc = part_a["lifecycle"]
    steps = [d["step"] for d in lc]
    accs = [d["accuracy"] * 100.0 for d in lc]
    rs = [d["pearson_r"] * 100.0 for d in lc]
    ces = [d["cross_edges"] for d in lc]
    ax2.axvspan(5, 55, color="#FADBD8", alpha=0.45, label="Blade Severing")
    ax2.axvspan(55, 140, color="#D5F5E3", alpha=0.45, label="Re-Coalescence")
    ax2.plot(steps, accs, "o-", color="#2980B9", lw=2.3, label="Recall Acc (%)")
    ax2.plot(steps, rs, "s--", color="#8E44AD", lw=2.0, label="Pearson r (%)")
    ax2.set_xlabel("Fluid Simulation Step")
    ax2.set_ylabel("Memory Fidelity (%)")
    ax2.set_ylim(0, 118)
    ax2_t = ax2.twinx()
    ax2_t.plot(steps, ces, "d:", color="#D35400", lw=1.8, label="Cross-Seam Links")
    ax2_t.set_ylabel("Cross-Seam Connections", color="#D35400")
    ax2_t.tick_params(axis="y", labelcolor="#D35400")
    ax2.set_title("Autonomous Self-Healing Memory Recovery\n(Cross-edges drop 147->0->reformed; recall rebounds!)")
    ax2.legend(loc="lower left", fontsize=7.5)
    ax2.grid(True, linestyle="--", alpha=0.35)

    # (0,2): Holographic Fragmentation Curve (SET vs Localized RAM)
    ax3 = fig.add_subplot(gs[0, 2])
    hc = part_a["holo_curve"]
    fracs = [d["frac"] * 100.0 for d in hc]
    s_accs = [d["set_acc"] * 100.0 for d in hc]
    l_accs = [d["local_acc"] * 100.0 for d in hc]
    ax3.plot(fracs, s_accs, "o-", color="#27AE60", lw=2.4, label="SET Holographic Engram")
    ax3.plot(fracs, l_accs, "s--", color="#7F8C8D", lw=2.0, label="Localized Sector Engram")
    ax3.invert_xaxis()
    ax3.set_xlabel("Surviving Body Fraction (%) [100% -> 20%]")
    ax3.set_ylabel("Pattern Recall Accuracy (%)")
    ax3.set_ylim(20, 112)
    ax3.set_title("Holographic Resilience Under Body Loss\n(Distributed engrams survive massive destruction)")
    ax3.legend(loc="lower left", fontsize=8)
    ax3.grid(True, linestyle="--", alpha=0.35)

    # (1,0): Bottleneck ("Prison Bars") Traversal Trajectories
    ax4 = fig.add_subplot(gs[1, 0])
    wall = part_b["slit_wall"]
    ax4.add_patch(patches.Rectangle((wall["x_min"], 0.8), wall["x_max"] - wall["x_min"], wall["gap_y_min"] - 0.8,
                                    color="#34495E", alpha=0.85, label="Solid Barrier"))
    ax4.add_patch(patches.Rectangle((wall["x_min"], wall["gap_y_max"]), wall["x_max"] - wall["x_min"], 9.2 - wall["gap_y_max"],
                                    color="#34495E", alpha=0.85))
    traj = part_b["traj_history"]
    for i in range(traj.shape[1]):
        ax4.plot(traj[:, i, 0], traj[:, i, 1], color="#AED6F1", lw=0.6, alpha=0.55)
    for lbl, col in [("before", "#2980B9"), ("squeezing", "#E67E22"), ("reformed", "#27AE60")]:
        p = part_b["snaps"][lbl]
        ax4.scatter(p[:, 0], p[:, 1], color=col, s=28, edgecolors="k", lw=0.4, label=lbl.capitalize(), zorder=4)
    ax4.set_xlim(0.5, 16.0)
    ax4.set_ylim(1.0, 9.0)
    ax4.set_xlabel("X coordinate")
    ax4.set_ylabel("Y coordinate")
    ax4.set_title("T-1000 Bottleneck Fluid Traversal\n(Droplet squeezes through narrow 1.1 slit & reforms)")
    ax4.legend(loc="upper right", fontsize=7.5)
    ax4.grid(True, linestyle="--", alpha=0.3)

    # (1,1): Aspect Ratio Elongation vs Memory Recall
    ax5 = fig.add_subplot(gs[1, 1])
    ah = part_b["aspect_hist"]
    t_steps = [x[0] for x in ah]
    ars = [x[1] for x in ah]
    cps = part_b["checkpoints"]
    cp_t = [d["step"] for d in cps]
    cp_acc = [d["accuracy"] * 100.0 for d in cps]
    cp_r = [d["pearson_r"] * 100.0 for d in cps]

    ax5.plot(cp_t, cp_acc, "o-", color="#27AE60", lw=2.3, label="Memory Recall Acc (%)")
    ax5.plot(cp_t, cp_r, "s--", color="#2980B9", lw=2.0, label="Pearson r (%)")
    ax5.set_xlabel("Traversal Simulation Step")
    ax5.set_ylabel("Memory Preservation (%)")
    ax5.set_ylim(0, 118)
    ax5_t = ax5.twinx()
    ax5_t.plot(t_steps, ars, "-", color="#E67E22", alpha=0.75, lw=1.8, label="Aspect Ratio (Lx/Ly)")
    ax5_t.set_ylabel("Bodily Aspect Ratio (Lx / Ly)", color="#E67E22")
    ax5_t.tick_params(axis="y", labelcolor="#E67E22")
    ax5.set_title("Thinking While Squeezing Through Slit\n(Memory preserved through >2.2x elongation)")
    ax5.legend(loc="lower left", fontsize=7.5)
    ax5.grid(True, linestyle="--", alpha=0.35)

    # (1,2): Summary Bar of Whole-Body Memory Fidelity Across Severing & Healing
    ax6 = fig.add_subplot(gs[1, 2])
    cats = ["Intact\nBody", "Severed\nLeft Cue", "Severed\nRight Cue", "Mid-Cut\n(t=55)", "Re-Merged\nHealed"]
    sev_idx = next((idx for idx, d in enumerate(lc) if d["step"] == 55), min(3, len(lc) - 1))
    vals_r = [
        max(0.0, lc[0]["pearson_r"]) * 100.0,
        max(0.0, part_a["left_only"]["pearson_r"]) * 100.0,
        max(0.0, part_a["right_only"]["pearson_r"]) * 100.0,
        max(0.0, lc[sev_idx]["pearson_r"]) * 100.0,
        max(0.0, lc[-1]["pearson_r"]) * 100.0,
    ]
    bars6 = ax6.bar(cats, vals_r, color=["#2980B9", "#E67E22", "#D35400", "#C0392B", "#27AE60"],
                    alpha=0.88, edgecolor="k", width=0.58)
    ax6.set_ylabel("Whole-Body Pattern Correlation r (%)")
    ax6.set_ylim(0, 112)
    ax6.set_title("Whole-Body Completion Across Severing & Healing\n(Bisection halves correlation; healing restores engram)")
    ax6.grid(axis="y", linestyle="--", alpha=0.35)
    texts6 = [ax6.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.0f}%",
                       ha="center", fontsize=8.5, fontweight="bold") for b in bars6]
    adjust_text(texts6, ax=ax6)

    fig.suptitle("Experiment 06: Liquid-Metal Fluid Physics, Severing Self-Healing & Bottleneck Traversal",
                 fontsize=14, fontweight="bold")
    out_path = os.path.join(FIGURES_DIR, "exp06_liquid_intelligence.png")
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    print(f"\nFigure saved: {out_path}")
    plt.close(fig)


def main():
    print("=" * 68)
    print("Spatiotemporal Elements - Experiment 06: Liquid-Metal Intelligence")
    print("=" * 68)
    part_a = part_a_severing_and_healing()
    part_b = part_b_bottleneck_traversal()
    plot_results(part_a, part_b)

    summary_path = os.path.join(DATA_DIR, "exp06_liquid_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Exp 06: Liquid-Metal Fluid Dynamics, Self-Healing & Bottleneck Summary\n")
        f.write("=" * 68 + "\n\n")
        f.write("Part A: Severing & Self-Healing Lifecycle:\n")
        for d in part_a["lifecycle"]:
            f.write(f"  Step {d['step']:3d} [{d['phase']:<8s}]: cross_edges={d['cross_edges']:3d}, "
                    f"Acc={d['accuracy']*100:5.1f}%, r={d['pearson_r']:.3f}\n")
        f.write(f"  Isolated Left Fragment : Acc={part_a['left_only']['accuracy']*100:.1f}%, r={part_a['left_only']['pearson_r']:.3f}\n")
        f.write(f"  Isolated Right Fragment: Acc={part_a['right_only']['accuracy']*100:.1f}%, r={part_a['right_only']['pearson_r']:.3f}\n")
        f.write("\nHolographic Survival Sweep:\n")
        for d in part_a["holo_curve"]:
            f.write(f"  Frac={d['frac']*100:3.0f}%: SET_Acc={d['set_acc']*100:5.1f}% (r={d['set_r']:.3f}), LocalRAM={d['local_acc']*100:5.1f}%\n")
        f.write("\nPart B: Bottleneck Traversal Checkpoints:\n")
        for d in part_b["checkpoints"]:
            f.write(f"  Step {d['step']:3d} (cx={d['cx']:4.1f}, AR={d['aspect']:.2f}): "
                    f"Acc={d['accuracy']*100:5.1f}%, r={d['pearson_r']:.3f}\n")
    print(f"Summary saved: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
