"""
Phase 2: Fair Coupling-Budget & Sparsity Showdown (CPU-only, ProcessPoolExecutor max_workers=2).
  - Phase 2A: Dev-10 screening (dev_init_seeds = 220..229, task_seed = 2026) of 3 symmetric sparse
              GeoNet candidates (S1, S2, S3) -> automatic winner selection `GeoNet-Sparse*`
              (ZERO reference to test seeds 200..209).
  - Phase 2B: Test-10 showdown (test_init_seeds = 200..209, task_seed = 2026) comparing 4 models:
              (1) GeoNet-Base (165 coupling params, reused read-only)
              (2) GeoNet-Sparse* (165 or 168 coupling params, newly trained)
              (3) LowRankGRU-Matched (168 coupling params, newly trained, non-metric inner product)
              (4) DenseGRU-2592 (2,592 active / 2,640 raw coupling params, reused read-only)

All checkpoints and outputs saved & fsynced strictly under sonnet_geonet/results_plan12_fair_showdown/.
"""
from concurrent.futures import ProcessPoolExecutor
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from models_plan12 import (
    PLANAB_DIR,
    SPARSE_CANDIDATES,
    GeoNetMultiPort,
    GeoNetSparse,
    LowRankGRUMatched,
    DenseGRU,
    make_data_83b,
    train_geonet_sparse,
    train_lowrank_gru,
    count_model_params,
    run_net_masked,
    iia_decomposed,
    func_cka_auto_partition,
    make_stratified_pair_split,
    evaluate_cross_network_transplant,
    sample_disjoint_mask,
    adjusted_rand_index,
    fsync_write_json,
    fsync_save_state,
    mean_sd,
    paired_wilcoxon,
)

TASK_SEED = 2026
DEV_SEEDS = list(range(220, 230))
TEST_SEEDS = list(range(200, 210))
RING_PAIRS = [(200 + i, 200 + ((i + 1) % 10)) for i in range(10)]
STEPS = 3500


# ---------------------------------------------------------------------
# Phase 2A: Dev-10 Screening Workers
# ---------------------------------------------------------------------

def _train_eval_dev_candidate(task: Tuple[str, int]) -> Dict[str, Any]:
    cname, seed = task
    cfg = SPARSE_CANDIDATES[cname]
    t0 = time.perf_counter()
    x, y = make_data_83b("bridge", TASK_SEED)
    torch.manual_seed(seed)
    net = GeoNetSparse(cfg, n_elem=48, d_hidden=20, t_mp=6, n_in=4, n_out=3)

    ckpt = OUT_DIR / "ckpts" / f"dev_{cname}_s{seed}.pt"
    loaded = False
    if ckpt.exists():
        net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        loaded = True
    else:
        train_geonet_sparse(net, x, y, steps=STEPS)
        fsync_save_state(ckpt, net.state_dict())

    with torch.no_grad():
        lg_r, states = run_net_masked(net, x)
        lg_f = net(x)
        assert torch.allclose(lg_r, lg_f, atol=1e-5)
        acc = (lg_f.argmax(-1) == y).float().mean(0).tolist()
        min_acc = float(min(acc))
        solved = bool(min_acc >= 0.95)

        K, Kin, Kout = net.couplings()
        Kin_norm = Kin / (Kin.sum(0, keepdim=True) + 1e-6)
        pos = net.pos.detach()
        vor = torch.cdist(pos, net.qout).argmin(1)
        nearest = torch.cdist(pos, torch.cat([net.qin, net.qout])).argmin(1)
        allp = torch.tensor([0, 0, 1, 1, 0, 1, 2])[nearest]

        p4 = func_cka_auto_partition(net, x, states=states)
        auto_lbl = p4["role_labels"]

        vor_iia = iia_decomposed(net, x, y, [vor == r for r in range(3)], seed=0)["macro"]
        allp_iia = iia_decomposed(net, x, y, [allp == r for r in range(3)], seed=0)["macro"]
        auto_iia = iia_decomposed(net, x, y, [auto_lbl == r for r in range(3)], seed=0)["macro"]
        ari_fv = adjusted_rand_index(auto_lbl.numpy(), vor.numpy())

        sK, sIn, sOut = [round(float(s.item()), 4) for s in net.sigmas()]
        k_per_n = float(K.sum().item() / net.N)
        k_zero_frac = float(((K == 0.0).float().sum().item() - net.N) / (net.N * (net.N - 1)))
        leak_vor_max = float(max(Kin_norm[vor == 2, k].sum().item() for k in range(4)))
        combo = 0.5 * (vor_iia + auto_iia)

    el = time.perf_counter() - t0
    print(
        f"[DEV {cname:25s} s{seed}] ({el:.1f}s, ld={loaded}) acc={min_acc:.3f} | "
        f"vor={vor_iia:.3f} allp={allp_iia:.3f} auto={auto_iia:.3f} combo={combo:.3f} | "
        f"K/N={k_per_n:.2f} zero={k_zero_frac:.2f} sig=({sK:.2f},{sIn:.2f},{sOut:.2f}) leakC={leak_vor_max:.2f} ARI={ari_fv:.2f}",
        flush=True,
    )
    return {
        "candidate": cname,
        "seed": seed,
        "elapsed_sec": round(el, 2),
        "acc": acc,
        "min_acc": min_acc,
        "solved_gate": solved,
        "voronoi_macro": vor_iia,
        "allport_macro": allp_iia,
        "func_cka_auto_macro": auto_iia,
        "combo_score": combo,
        "ari_func_vor": round(ari_fv, 4),
        "K_sum_per_N": round(k_per_n, 4),
        "K_exact_zero_frac": round(k_zero_frac, 4),
        "sigmas_K_in_out": [sK, sIn, sOut],
        "leak_vorC_max": round(leak_vor_max, 4),
    }


# ---------------------------------------------------------------------
# Phase 2B: Test-10 Training Workers (GeoNet-Sparse* & LowRankGRU-Matched)
# ---------------------------------------------------------------------

def _train_test_model(task: Tuple[str, str, int]) -> Dict[str, Any]:
    arch_tag, winner_cname, seed = task
    t0 = time.perf_counter()
    x, y = make_data_83b("bridge", TASK_SEED)
    torch.manual_seed(seed)

    if arch_tag == "geonet_sparse":
        cfg = SPARSE_CANDIDATES[winner_cname]
        net = GeoNetSparse(cfg, n_elem=48, d_hidden=20, t_mp=6, n_in=4, n_out=3)
        ckpt = OUT_DIR / "ckpts" / f"test_geonet_sparse_{winner_cname}_s{seed}.pt"
    elif arch_tag == "lowrank_gru":
        net = LowRankGRUMatched(n_elem=48, d_hidden=20, t_mp=6, n_in=4, n_out=3, rank=3)
        ckpt = OUT_DIR / "ckpts" / f"test_lowrank_gru_s{seed}.pt"
    else:
        raise ValueError(arch_tag)

    loaded = False
    if ckpt.exists():
        net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        loaded = True
    else:
        if arch_tag == "geonet_sparse":
            train_geonet_sparse(net, x, y, steps=STEPS)
        else:
            train_lowrank_gru(net, x, y, steps=STEPS)
        fsync_save_state(ckpt, net.state_dict())

    with torch.no_grad():
        lg_r, _ = run_net_masked(net, x)
        lg_f = net(x)
        assert torch.allclose(lg_r, lg_f, atol=1e-5)
        acc = (lg_f.argmax(-1) == y).float().mean(0).tolist()
        k_per_n = float(net.couplings()[0].sum().item() / net.N)

    el = time.perf_counter() - t0
    print(
        f"[TEST-TRAIN {arch_tag:13s} s{seed}] ({el:.1f}s, ld={loaded}) "
        f"acc={acc[0]:.3f}/{acc[1]:.3f}/{acc[2]:.3f} (min={min(acc):.3f}) K/N={k_per_n:.3f}",
        flush=True,
    )
    return {
        "arch": arch_tag,
        "seed": seed,
        "loaded": loaded,
        "elapsed_sec": round(el, 2),
        "acc": acc,
        "min_acc": float(min(acc)),
        "solved_gate": bool(min(acc) >= 0.95),
        "K_sum_per_N": round(k_per_n, 4),
    }


def load_test_model(arch_key: str, winner_cname: str, seed: int) -> torch.nn.Module:
    if arch_key == "GeoNet-Base":
        net = GeoNetMultiPort(48, 20, 6, 4, 3)
        ckpt = PLANAB_DIR / "ckpts" / f"geonet_t{TASK_SEED}_s{seed}.pt"
    elif arch_key == "GeoNet-Sparse*":
        net = GeoNetSparse(SPARSE_CANDIDATES[winner_cname], 48, 20, 6, 4, 3)
        ckpt = OUT_DIR / "ckpts" / f"test_geonet_sparse_{winner_cname}_s{seed}.pt"
    elif arch_key == "LowRankGRU-Matched":
        net = LowRankGRUMatched(48, 20, 6, 4, 3, rank=3)
        ckpt = OUT_DIR / "ckpts" / f"test_lowrank_gru_s{seed}.pt"
    elif arch_key == "DenseGRU-2592":
        net = DenseGRU(48, 20, 6, 4, 3)
        ckpt = PLANAB_DIR / "ckpts" / f"densegru_t{TASK_SEED}_s{seed}.pt"
    else:
        raise ValueError(arch_key)
    assert ckpt.exists(), f"Missing checkpoint: {ckpt}"
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return net


@torch.no_grad()
def evaluate_test_architecture(
    arch_key: str,
    winner_cname: str,
    x: torch.Tensor,
    y: torch.Tensor,
    split_A: Dict[str, Any],
    split_B: Dict[str, Any],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n=== Evaluating Test-10 Architecture: {arch_key} ===", flush=True)

    models, states_map, auto_map = {}, {}, {}
    indiv_recs = []
    param_info = None

    for s in TEST_SEEDS:
        net = load_test_model(arch_key, winner_cname, s)
        if param_info is None:
            param_info = count_model_params(net)
        logits, states = run_net_masked(net, x)
        acc = (logits.argmax(-1) == y).float().mean(0).tolist()
        min_acc = float(min(acc))
        solved = bool(min_acc >= 0.95)

        K, Kin, Kout = net.couplings()
        Kin_norm = Kin / (Kin.sum(0, keepdim=True) + 1e-6)
        k_per_n = float(K.sum().item() / net.N)
        k_zero_frac = float(((K == 0.0).float().sum().item() - net.N) / (net.N * (net.N - 1)))

        p4 = func_cka_auto_partition(net, x, states=states)
        auto_lbl = p4["role_labels"]
        models[s] = net
        states_map[s] = states
        auto_map[s] = p4

        auto_full = iia_decomposed(net, x, y, [auto_lbl == r for r in range(3)], seed=0)
        auto_self_A = iia_decomposed(net, x, y, [auto_lbl == r for r in range(3)], subset_indices=split_A["test_idx"], seed=10)["joint"][0]
        auto_self_B = iia_decomposed(net, x, y, [auto_lbl == r for r in range(3)], subset_indices=split_B["test_idx"], seed=11)["joint"][1]
        leak_auto_max = float(max(Kin_norm[auto_lbl == 2, k].sum().item() for k in range(4)))
        leak_auto_mean = float(np.mean([Kin_norm[auto_lbl == 2, k].sum().item() for k in range(4)]))

        entry: Dict[str, Any] = {
            "seed": s,
            "acc": acc,
            "min_acc": min_acc,
            "solved_gate": solved,
            "K_sum_per_N": round(k_per_n, 4),
            "K_exact_zero_frac": round(k_zero_frac, 4),
            "leak_autoC_max": round(leak_auto_max, 4),
            "leak_autoC_mean": round(leak_auto_mean, 4),
            "func_cka_auto_macro": auto_full["macro"],
            "func_cka_auto_joint": auto_full["joint"],
            "func_cka_auto_heldout_AB": 0.5 * (auto_self_A + auto_self_B),
            "sizes_auto": p4["sizes_ABC"],
            "voronoi_macro": float("nan"),
            "allport_macro": float("nan"),
            "ari_func_vor": float("nan"),
            "leak_vorC_max": float("nan"),
        }

        # Spatial / formal 3D-embedding Voronoi & Allport evaluation
        if isinstance(net, (GeoNetMultiPort, GeoNetSparse)):
            pos = net.pos.detach()
            vor = torch.cdist(pos, net.qout.detach()).argmin(1)
            nearest = torch.cdist(pos, torch.cat([net.qin.detach(), net.qout.detach()])).argmin(1)
            allp = torch.tensor([0, 0, 1, 1, 0, 1, 2])[nearest]
            entry["voronoi_macro"] = iia_decomposed(net, x, y, [vor == r for r in range(3)], seed=0)["macro"]
            entry["allport_macro"] = iia_decomposed(net, x, y, [allp == r for r in range(3)], seed=0)["macro"]
            entry["ari_func_vor"] = round(adjusted_rand_index(auto_lbl.numpy(), vor.numpy()), 4)
            entry["leak_vorC_max"] = round(float(max(Kin_norm[vor == 2, k].sum().item() for k in range(4))), 4)
            if isinstance(net, GeoNetSparse):
                entry["sigmas_K_in_out"] = [round(float(sg.item()), 4) for sg in net.sigmas()]
        elif isinstance(net, LowRankGRUMatched):
            # Formal Voronoi / Allport on 3D inner-product vectors U, W_in, W_out (tests metric vs non-metric!)
            U = net.U.detach()
            W_out = net.W_out.detach()
            W_in = net.W_in.detach()
            vor_u = torch.cdist(U, W_out).argmin(1)
            near_u = torch.cdist(U, torch.cat([W_in, W_out])).argmin(1)
            allp_u = torch.tensor([0, 0, 1, 1, 0, 1, 2])[near_u]
            entry["voronoi_macro"] = iia_decomposed(net, x, y, [vor_u == r for r in range(3)], seed=0)["macro"]
            entry["allport_macro"] = iia_decomposed(net, x, y, [allp_u == r for r in range(3)], seed=0)["macro"]
            entry["ari_func_vor"] = round(adjusted_rand_index(auto_lbl.numpy(), vor_u.numpy()), 4)
            entry["leak_vorC_max"] = round(float(max(Kin_norm[vor_u == 2, k].sum().item() for k in range(4))), 4)

        indiv_recs.append(entry)

    # Ring-10 Held-Out Transplantation: Main vs Disjoint-Donor vs Disjoint-Recipient
    splits = {0: split_A, 1: split_B}
    rnames = {0: "A", 1: "B"}
    pair_recs = []
    for idx, (s_don, s_rec) in enumerate(RING_PAIRS):
        don, rec = models[s_don], models[s_rec]
        d_lbl = auto_map[s_don]["role_labels"]
        r_lbl = auto_map[s_rec]["role_labels"]

        roles_tr = {}
        for r in (0, 1):
            sp = splits[r]
            m_dc = (d_lbl == r)
            m_rc = (r_lbl == r)
            m_dd = sample_disjoint_mask(m_dc, seed=2100 + idx * 10 + r)
            m_rd = sample_disjoint_mask(m_rc, seed=2300 + idx * 10 + r)
            assert int((m_dd & m_dc).sum()) == 0 and int((m_rd & m_rc).sum()) == 0

            ev_main = evaluate_cross_network_transplant(
                don, rec, x, y, m_dc, m_rc, r, sp,
                donor_states_all=states_map[s_don], recip_states_all=states_map[s_rec],
                eval_seed=100 + idx * 10 + r,
            )
            ev_dd = evaluate_cross_network_transplant(
                don, rec, x, y, m_dd, m_rc, r, sp,
                donor_states_all=states_map[s_don], recip_states_all=states_map[s_rec],
                eval_seed=100 + idx * 10 + r,
            )
            ev_rd = evaluate_cross_network_transplant(
                don, rec, x, y, m_dc, m_rd, r, sp,
                donor_states_all=states_map[s_don], recip_states_all=states_map[s_rec],
                eval_seed=100 + idx * 10 + r,
            )
            roles_tr[rnames[r]] = {
                "D_corr_to_R_corr": ev_main["heldout_test"]["joint"],
                "D_disjoint_to_R_corr": ev_dd["heldout_test"]["joint"],
                "D_corr_to_R_disjoint": ev_rd["heldout_test"]["joint"],
                "D_corr_to_R_corr_cal": ev_main["calibration"]["joint"],
            }

        m_ab = 0.5 * (roles_tr["A"]["D_corr_to_R_corr"] + roles_tr["B"]["D_corr_to_R_corr"])
        dd_ab = 0.5 * (roles_tr["A"]["D_disjoint_to_R_corr"] + roles_tr["B"]["D_disjoint_to_R_corr"])
        rd_ab = 0.5 * (roles_tr["A"]["D_corr_to_R_disjoint"] + roles_tr["B"]["D_corr_to_R_disjoint"])
        pair_recs.append({
            "pair_idx": idx,
            "donor_seed": s_don,
            "recipient_seed": s_rec,
            "roles": roles_tr,
            "ab_main": m_ab,
            "ab_donor_disjoint": dd_ab,
            "ab_recip_disjoint": rd_ab,
            "donor_specificity_gap": m_ab - dd_ab,
            "recip_specificity_gap": m_ab - rd_ab,
        })

    n_solved = sum(1 for r in indiv_recs if r["solved_gate"])
    agg = {
        "arch": arch_key,
        "params": param_info,
        "n_solved": n_solved,
        "min_acc": mean_sd([r["min_acc"] for r in indiv_recs]),
        "K_sum_per_N": mean_sd([r["K_sum_per_N"] for r in indiv_recs]),
        "K_exact_zero_frac": mean_sd([r["K_exact_zero_frac"] for r in indiv_recs]),
        "leak_autoC_max": mean_sd([r["leak_autoC_max"] for r in indiv_recs]),
        "leak_vorC_max": mean_sd([r["leak_vorC_max"] for r in indiv_recs]),
        "func_cka_auto_macro": mean_sd([r["func_cka_auto_macro"] for r in indiv_recs]),
        "func_cka_auto_heldout_AB": mean_sd([r["func_cka_auto_heldout_AB"] for r in indiv_recs]),
        "voronoi_macro": mean_sd([r["voronoi_macro"] for r in indiv_recs]),
        "allport_macro": mean_sd([r["allport_macro"] for r in indiv_recs]),
        "ari_func_vor": mean_sd([r["ari_func_vor"] for r in indiv_recs]),
        "transplant_main_AB": mean_sd([p["ab_main"] for p in pair_recs]),
        "transplant_donor_disjoint_AB": mean_sd([p["ab_donor_disjoint"] for p in pair_recs]),
        "transplant_recip_disjoint_AB": mean_sd([p["ab_recip_disjoint"] for p in pair_recs]),
        "donor_specificity_gap": mean_sd([p["donor_specificity_gap"] for p in pair_recs]),
        "recip_specificity_gap": mean_sd([p["recip_specificity_gap"] for p in pair_recs]),
        "wilcoxon_main_vs_donor_disjoint": paired_wilcoxon(
            [p["ab_main"] for p in pair_recs], [p["ab_donor_disjoint"] for p in pair_recs]
        ),
        "wilcoxon_main_vs_recip_disjoint": paired_wilcoxon(
            [p["ab_main"] for p in pair_recs], [p["ab_recip_disjoint"] for p in pair_recs]
        ),
    }
    print(
        f"  [{arch_key:18s}] params={param_info['coupling_params_active']} ({param_info['total_params']} tot) | "
        f"solved={n_solved}/10 | K/N={agg['K_sum_per_N']['mean']:.2f} | "
        f"autoIIA={agg['func_cka_auto_macro']['mean']:.3f} vorIIA={agg['voronoi_macro']['mean']:.3f} "
        f"ARI={agg['ari_func_vor']['mean']:.3f} | "
        f"Transplant: Main={agg['transplant_main_AB']['mean']:.3f}, D_disj={agg['transplant_donor_disjoint_AB']['mean']:.3f} (gap={agg['donor_specificity_gap']['mean']:+.3f}), "
        f"R_disj={agg['transplant_recip_disjoint_AB']['mean']:.3f} (gap={agg['recip_specificity_gap']['mean']:+.3f}) ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return {"summary": agg, "individuals": indiv_recs, "pair_records": pair_recs}


def main():
    t0 = time.perf_counter()
    x, y = make_data_83b("bridge", TASK_SEED)
    split_A = make_stratified_pair_split(x, y, role=0, split_seed=777, n_cal_per_class=3)
    split_B = make_stratified_pair_split(x, y, role=1, split_seed=778, n_cal_per_class=3)

    # ---- Phase 2A: Dev-10 Screening (3 candidates x 10 dev seeds = 30 CPU models, max_workers=2) ----
    dev_tasks = [(c, s) for c in SPARSE_CANDIDATES for s in DEV_SEEDS]
    print(f"=== Phase 2A: Dev-10 Screening ({len(dev_tasks)} CPU runs, dev_seeds=220..229, max_workers=2) ===", flush=True)
    with ProcessPoolExecutor(max_workers=2) as ex:
        dev_recs = list(ex.map(_train_eval_dev_candidate, dev_tasks))

    dev_summary = {}
    for cname in SPARSE_CANDIDATES:
        sub = [r for r in dev_recs if r["candidate"] == cname]
        n_sol = sum(1 for r in sub if r["solved_gate"])
        dev_summary[cname] = {
            "cfg": SPARSE_CANDIDATES[cname],
            "n_solved": n_sol,
            "min_acc": mean_sd([r["min_acc"] for r in sub]),
            "voronoi_macro": mean_sd([r["voronoi_macro"] for r in sub]),
            "allport_macro": mean_sd([r["allport_macro"] for r in sub]),
            "func_cka_auto_macro": mean_sd([r["func_cka_auto_macro"] for r in sub]),
            "combo_score": mean_sd([r["combo_score"] for r in sub]),
            "ari_func_vor": mean_sd([r["ari_func_vor"] for r in sub]),
            "K_sum_per_N": mean_sd([r["K_sum_per_N"] for r in sub]),
            "K_exact_zero_frac": mean_sd([r["K_exact_zero_frac"] for r in sub]),
            "leak_vorC_max": mean_sd([r["leak_vorC_max"] for r in sub]),
            "records": sub,
        }

    # Automatic pre-registered Dev-10 winner selection (ZERO test-seed access)
    passing = [c for c in SPARSE_CANDIDATES if dev_summary[c]["n_solved"] >= 9]
    if passing:
        winner = max(passing, key=lambda c: dev_summary[c]["combo_score"]["mean"])
        sel_reason = f"Highest 0.5*(vor+auto) among >=9/10 solved candidates ({passing})"
    else:
        winner = max(
            SPARSE_CANDIDATES.keys(),
            key=lambda c: (dev_summary[c]["n_solved"], dev_summary[c]["combo_score"]["mean"]),
        )
        sel_reason = "Fallback: no candidate reached 9/10 solved; picked highest n_solved then combo_score"

    print(f"\n=== Dev-10 Frozen Winner: {winner} ({sel_reason}) ===", flush=True)
    for c in SPARSE_CANDIDATES:
        ds = dev_summary[c]
        print(
            f"  {c:26s} | solved={ds['n_solved']:2d}/10 | vor={ds['voronoi_macro']['mean']:.3f} "
            f"auto={ds['func_cka_auto_macro']['mean']:.3f} combo={ds['combo_score']['mean']:.3f} | "
            f"K/N={ds['K_sum_per_N']['mean']:.2f} ARI={ds['ari_func_vor']['mean']:.3f}"
        )

    # Save intermediate Dev-10 results immediately
    fsync_write_json(OUT_DIR / "phase2A_dev10_screening.json", {"winner": winner, "selection_reason": sel_reason, "dev_summary": dev_summary})

    # ---- Phase 2B: Train New Test-10 Models (GeoNet-Sparse* & LowRankGRU-Matched, 20 runs, max_workers=2) ----
    test_train_tasks = [("geonet_sparse", winner, s) for s in TEST_SEEDS] + [("lowrank_gru", winner, s) for s in TEST_SEEDS]
    print(f"\n=== Phase 2B: Training Test-10 GeoNet-Sparse* ({winner}) & LowRankGRU-Matched ({len(test_train_tasks)} CPU runs) ===", flush=True)
    with ProcessPoolExecutor(max_workers=2) as ex:
        test_train_logs = list(ex.map(_train_test_model, test_train_tasks))

    # ---- Phase 2C: Full 4-Model Showdown Evaluation on Test-10 (200..209) ----
    arch_order = ("GeoNet-Base", "GeoNet-Sparse*", "LowRankGRU-Matched", "DenseGRU-2592")
    test_results = {}
    for ak in arch_order:
        test_results[ak] = evaluate_test_architecture(ak, winner, x, y, split_A, split_B)

    # Pairwise Wilcoxon comparisons across the 4 models
    def compare_pair(a1: str, a2: str) -> Dict[str, Any]:
        r1, r2 = test_results[a1], test_results[a2]
        out = {
            "func_cka_auto_macro": paired_wilcoxon(
                [e["func_cka_auto_macro"] for e in r1["individuals"]],
                [e["func_cka_auto_macro"] for e in r2["individuals"]],
            ),
            "func_cka_auto_heldout_AB": paired_wilcoxon(
                [e["func_cka_auto_heldout_AB"] for e in r1["individuals"]],
                [e["func_cka_auto_heldout_AB"] for e in r2["individuals"]],
            ),
            "K_sum_per_N": paired_wilcoxon(
                [e["K_sum_per_N"] for e in r1["individuals"]],
                [e["K_sum_per_N"] for e in r2["individuals"]],
            ),
            "leak_autoC_max": paired_wilcoxon(
                [e["leak_autoC_max"] for e in r1["individuals"]],
                [e["leak_autoC_max"] for e in r2["individuals"]],
            ),
            "transplant_main_AB": paired_wilcoxon(
                [p["ab_main"] for p in r1["pair_records"]],
                [p["ab_main"] for p in r2["pair_records"]],
            ),
            "donor_specificity_gap": paired_wilcoxon(
                [p["donor_specificity_gap"] for p in r1["pair_records"]],
                [p["donor_specificity_gap"] for p in r2["pair_records"]],
            ),
            "recip_specificity_gap": paired_wilcoxon(
                [p["recip_specificity_gap"] for p in r1["pair_records"]],
                [p["recip_specificity_gap"] for p in r2["pair_records"]],
            ),
        }
        if a1 != "DenseGRU-2592" and a2 != "DenseGRU-2592":
            out["voronoi_macro"] = paired_wilcoxon(
                [e["voronoi_macro"] for e in r1["individuals"]],
                [e["voronoi_macro"] for e in r2["individuals"]],
            )
            out["allport_macro"] = paired_wilcoxon(
                [e["allport_macro"] for e in r1["individuals"]],
                [e["allport_macro"] for e in r2["individuals"]],
            )
            out["ari_func_vor"] = paired_wilcoxon(
                [e["ari_func_vor"] for e in r1["individuals"]],
                [e["ari_func_vor"] for e in r2["individuals"]],
            )
        return out

    pairwise_tests = {
        "Sparse_vs_Base": compare_pair("GeoNet-Sparse*", "GeoNet-Base"),
        "Sparse_vs_LowRank": compare_pair("GeoNet-Sparse*", "LowRankGRU-Matched"),
        "Sparse_vs_Dense": compare_pair("GeoNet-Sparse*", "DenseGRU-2592"),
        "Base_vs_LowRank": compare_pair("GeoNet-Base", "LowRankGRU-Matched"),
        "LowRank_vs_Dense": compare_pair("LowRankGRU-Matched", "DenseGRU-2592"),
    }

    payload = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "dev10_winner": winner,
        "dev10_selection_reason": sel_reason,
        "dev10_summary": dev_summary,
        "test10_train_logs": test_train_logs,
        "test10_architectures": test_results,
        "test10_pairwise_wilcoxon": pairwise_tests,
    }
    out_path = OUT_DIR / "phase2_results.json"
    fsync_write_json(out_path, payload)
    print(f"\n=== Phase 2 COMPLETED in {payload['elapsed_sec']:.1f}s -> {out_path} ({out_path.stat().st_size} B) ===", flush=True)


if __name__ == "__main__":
    main()
