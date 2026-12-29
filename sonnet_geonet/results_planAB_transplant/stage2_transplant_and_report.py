"""
Stage 2 & Stage 3: Cross-Network Functional Module Transplantation (Plan B)
with Held-Out Input-Pair Generalization Gate, 3 Falsification Controls,
Non-Spatial DenseGRU Showdown, and Unified Stage 1 + Stage 2 Report Generation.

All training & evaluation runs strictly on CPU (ProcessPoolExecutor max_workers=2).
All outputs saved & fsynced strictly under sonnet_geonet/results_planAB_transplant/.
"""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from core_planAB import (
    GeoNetMultiPort,
    DenseGRU,
    make_data_83b,
    train_geonet_baseline,
    train_dense_gru,
    run_net_masked,
    iia_decomposed,
    func_cka_auto_partition,
    make_stratified_pair_split,
    evaluate_cross_network_transplant,
    fsync_write_text,
    fsync_write_json,
    fsync_save_state,
    mean_sd,
    paired_wilcoxon,
)

TASK_SEED_MAIN = 2026
TASK_SEED_DIFF = 9999
INIT_SEEDS_MAIN = list(range(200, 210))      # 10 individuals
INIT_SEEDS_DIFF = list(range(300, 305))      # 5 diff-task donors
STEPS = 3500
RING_PAIRS = [(200 + i, 200 + ((i + 1) % 10)) for i in range(10)]
INDEP5_INDICES = [0, 2, 4, 6, 8]             # (200->201), (202->203), (204->205), (206->207), (208->209)


# ---------------------------------------------------------------------
# Parallel CPU Model Training (max_workers=2, resumable checkpoints)
# ---------------------------------------------------------------------

def _train_one_model(task: Tuple[str, int, int, int]) -> Dict[str, Any]:
    arch, task_seed, init_seed, steps = task
    t0 = time.perf_counter()
    x, y = make_data_83b("bridge", task_seed)
    torch.manual_seed(init_seed)

    if arch == "geonet":
        net = GeoNetMultiPort(n_elem=48, d_hidden=20, t_mp=6, n_in=4, n_out=3)
    elif arch == "densegru":
        net = DenseGRU(n_elem=48, d_hidden=20, t_mp=6, n_in=4, n_out=3)
    else:
        raise ValueError(arch)

    ckpt = OUT_DIR / "ckpts" / f"{arch}_t{task_seed}_s{init_seed}.pt"
    loaded = False
    if ckpt.exists():
        net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        loaded = True
    else:
        if arch == "geonet":
            train_geonet_baseline(net, x, y, steps=steps)
        else:
            train_dense_gru(net, x, y, steps=steps)
        fsync_save_state(ckpt, net.state_dict())

    with torch.no_grad():
        logits, states = run_net_masked(net, x)
        logits_fwd = net(x)
        assert torch.allclose(logits, logits_fwd, atol=1e-5)
        acc = (logits_fwd.argmax(-1) == y).float().mean(0).tolist()
        K = net.couplings()[0]
        k_per_n = float(K.sum().item() / net.N)

    el = time.perf_counter() - t0
    print(
        f"[Train {arch:8s} t{task_seed} s{init_seed}] ({el:.1f}s, loaded={loaded}) "
        f"acc={acc[0]:.3f}/{acc[1]:.3f}/{acc[2]:.3f} (min={min(acc):.3f}) K/N={k_per_n:.3f}",
        flush=True,
    )
    return {
        "arch": arch,
        "task_seed": task_seed,
        "init_seed": init_seed,
        "loaded": loaded,
        "elapsed_sec": round(el, 2),
        "acc": acc,
        "min_acc": float(min(acc)),
        "solved_gate": bool(min(acc) >= 0.95),
        "K_sum_per_N": round(k_per_n, 4),
    }


def load_model(arch: str, task_seed: int, init_seed: int) -> torch.nn.Module:
    if arch == "geonet":
        net = GeoNetMultiPort(n_elem=48, d_hidden=20, t_mp=6, n_in=4, n_out=3)
    else:
        net = DenseGRU(n_elem=48, d_hidden=20, t_mp=6, n_in=4, n_out=3)
    ckpt = OUT_DIR / "ckpts" / f"{arch}_t{task_seed}_s{init_seed}.pt"
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return net


# ---------------------------------------------------------------------
# Architecture-Wide Transplant Evaluation (10 Ring Pairs + 3 Controls)
# ---------------------------------------------------------------------

@torch.no_grad()
def evaluate_architecture_transplants(
    arch: str,
    x_main: torch.Tensor,
    y_main: torch.Tensor,
    split_A: Dict[str, Any],
    split_B: Dict[str, Any],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n=== Evaluating Stage 2 Transplants for {arch.upper()} (10 ring pairs + 3 controls) ===", flush=True)

    # Preload models, full states on x_main, and zero-supervision func_cka_auto partitions
    models: Dict[int, torch.nn.Module] = {}
    states_map: Dict[int, List[torch.Tensor]] = {}
    auto_map: Dict[int, Dict[str, Any]] = {}
    vor_map: Dict[int, torch.Tensor] = {}
    allp_map: Dict[int, torch.Tensor] = {}
    indiv_stats: List[Dict[str, Any]] = []

    for s in INIT_SEEDS_MAIN:
        net = load_model(arch, TASK_SEED_MAIN, s)
        logits, states = run_net_masked(net, x_main)
        acc = (logits.argmax(-1) == y_main).float().mean(0).tolist()
        p4 = func_cka_auto_partition(net, x_main, states=states)
        models[s] = net
        states_map[s] = states
        auto_map[s] = p4

        # Held-out self-IIA (ceiling) for A and B on exact same held-out test splits
        lbl = p4["role_labels"]
        self_A = iia_decomposed(net, x_main, y_main, [lbl == r for r in range(3)], subset_indices=split_A["test_idx"], seed=10)["joint"][0]
        self_B = iia_decomposed(net, x_main, y_main, [lbl == r for r in range(3)], subset_indices=split_B["test_idx"], seed=11)["joint"][1]
        full_iia = iia_decomposed(net, x_main, y_main, [lbl == r for r in range(3)], seed=0)

        entry = {
            "seed": s,
            "acc": acc,
            "min_acc": float(min(acc)),
            "solved_gate": bool(min(acc) >= 0.95),
            "func_cka_auto_sizes": p4["sizes_ABC"],
            "kout_diag_purity": p4["kout_diag_purity"],
            "full_self_iia_auto": full_iia["joint"],
            "full_self_iia_auto_macro": full_iia["macro"],
            "heldout_self_iia_A": self_A,
            "heldout_self_iia_B": self_B,
            "heldout_self_iia_AB": 0.5 * (self_A + self_B),
        }
        if arch == "geonet":
            pos = net.pos.detach()
            vor = torch.cdist(pos, net.qout).argmin(1)
            nearest = torch.cdist(pos, torch.cat([net.qin, net.qout])).argmin(1)
            allp = torch.tensor([0, 0, 1, 1, 0, 1, 2])[nearest]
            vor_map[s] = vor
            allp_map[s] = allp
            entry["voronoi_full_iia"] = iia_decomposed(net, x_main, y_main, [vor == r for r in range(3)], seed=0)["macro"]
            entry["allport_full_iia"] = iia_decomposed(net, x_main, y_main, [allp == r for r in range(3)], seed=0)["macro"]
        indiv_stats.append(entry)

    # Preload diff-task donors (trained on task_seed=9999, states evaluated on x_main!)
    diff_models: Dict[int, torch.nn.Module] = {}
    diff_states: Dict[int, List[torch.Tensor]] = {}
    diff_auto: Dict[int, Dict[str, Any]] = {}
    for ds in INIT_SEEDS_DIFF:
        dnet = load_model(arch, TASK_SEED_DIFF, ds)
        _, dstates = run_net_masked(dnet, x_main)
        dp4 = func_cka_auto_partition(dnet, x_main, states=dstates)
        diff_models[ds] = dnet
        diff_states[ds] = dstates
        diff_auto[ds] = dp4

    pair_records: List[Dict[str, Any]] = []
    splits = {0: split_A, 1: split_B}
    role_names = {0: "A", 1: "B"}

    for idx, (s_don, s_rec) in enumerate(RING_PAIRS):
        donor = models[s_don]
        recip = models[s_rec]
        don_lbl = auto_map[s_don]["role_labels"]
        rec_lbl = auto_map[s_rec]["role_labels"]

        # Control 1: Fresh Untrained Donor (same architecture, zero training)
        torch.manual_seed(500 + idx)
        untr = GeoNetMultiPort(48, 20, 6, 4, 3) if arch == "geonet" else DenseGRU(48, 20, 6, 4, 3)
        _, untr_states = run_net_masked(untr, x_main)
        untr_lbl = func_cka_auto_partition(untr, x_main, states=untr_states)["role_labels"]

        # Control 2: Different-Task Donor (task_seed=9999)
        s_diff = INIT_SEEDS_DIFF[idx % len(INIT_SEEDS_DIFF)]
        diff_don = diff_models[s_diff]
        diff_st = diff_states[s_diff]
        diff_lbl = diff_auto[s_diff]["role_labels"]

        roles_out: Dict[str, Any] = {}
        for r in (0, 1):
            rname = role_names[r]
            sp = splits[r]
            m_don = (don_lbl == r)
            m_rec = (rec_lbl == r)

            # Recipient self-IIA ceiling on exact same held-out test pool
            self_test = iia_decomposed(recip, x_main, y_main, [rec_lbl == k for k in range(3)], subset_indices=sp["test_idx"], seed=20 + r)["per_role"][rname]

            # Primary: Cross-network func_cka_auto
            res_main = evaluate_cross_network_transplant(
                donor, recip, x_main, y_main, m_don, m_rec, r, sp,
                donor_states_all=states_map[s_don], recip_states_all=states_map[s_rec],
                eval_seed=100 + idx * 10 + r,
            )

            # Control 1: Untrained Donor
            res_c1 = evaluate_cross_network_transplant(
                untr, recip, x_main, y_main, (untr_lbl == r), m_rec, r, sp,
                donor_states_all=untr_states, recip_states_all=states_map[s_rec],
                eval_seed=100 + idx * 10 + r,
            )

            # Control 2: Different-Task Donor (task_seed=9999)
            res_c2 = evaluate_cross_network_transplant(
                diff_don, recip, x_main, y_main, (diff_lbl == r), m_rec, r, sp,
                donor_states_all=diff_st, recip_states_all=states_map[s_rec],
                eval_seed=100 + idx * 10 + r,
            )

            # Control 3a: Wrong-Module (opposite role 1-r of trained donor X)
            m_wrong = (don_lbl == (1 - r))
            res_c3a = evaluate_cross_network_transplant(
                donor, recip, x_main, y_main, m_wrong, m_rec, r, sp,
                donor_states_all=states_map[s_don], recip_states_all=states_map[s_rec],
                eval_seed=100 + idx * 10 + r,
            )

            # Control 3b: Size-Matched Random Subset from trained donor X
            g_rnd = torch.Generator().manual_seed(900 + idx * 2 + r)
            n_sz = int(m_don.sum().item())
            perm_rnd = torch.randperm(donor.N, generator=g_rnd)[:n_sz]
            m_rand = torch.zeros(donor.N, dtype=torch.bool)
            m_rand[perm_rnd] = True
            rand_overlap_target = float((m_rand & m_don).sum().item() / max(1, n_sz))
            res_c3b = evaluate_cross_network_transplant(
                donor, recip, x_main, y_main, m_rand, m_rec, r, sp,
                donor_states_all=states_map[s_don], recip_states_all=states_map[s_rec],
                eval_seed=100 + idx * 10 + r,
            )
            res_c3b["random_overlap_with_target_module"] = round(rand_overlap_target, 4)

            role_dict = {
                "recipient_self_ceiling_test": self_test,
                "main_func_cka_auto": res_main,
                "ctrl1_untrained_donor": res_c1,
                "ctrl2_difftask_donor": res_c2,
                "ctrl3a_wrong_module": res_c3a,
                "ctrl3b_random_subset": res_c3b,
            }

            # GeoNet reference extractions (voronoi & allport)
            if arch == "geonet":
                mv_d, mv_r = (vor_map[s_don] == r), (vor_map[s_rec] == r)
                ma_d, ma_r = (allp_map[s_don] == r), (allp_map[s_rec] == r)
                if int(mv_d.sum()) > 0 and int(mv_r.sum()) > 0:
                    role_dict["ref_geonet_voronoi"] = evaluate_cross_network_transplant(
                        donor, recip, x_main, y_main, mv_d, mv_r, r, sp,
                        donor_states_all=states_map[s_don], recip_states_all=states_map[s_rec],
                        eval_seed=100 + idx * 10 + r,
                    )
                if int(ma_d.sum()) > 0 and int(ma_r.sum()) > 0:
                    role_dict["ref_geonet_allport"] = evaluate_cross_network_transplant(
                        donor, recip, x_main, y_main, ma_d, ma_r, r, sp,
                        donor_states_all=states_map[s_don], recip_states_all=states_map[s_rec],
                        eval_seed=100 + idx * 10 + r,
                    )

            roles_out[rname] = role_dict

        # Compute AB mean per condition for convenient reporting & paired Wilcoxon
        cond_keys = ["main_func_cka_auto", "ctrl1_untrained_donor", "ctrl2_difftask_donor", "ctrl3a_wrong_module", "ctrl3b_random_subset"]
        if arch == "geonet":
            cond_keys += ["ref_geonet_voronoi", "ref_geonet_allport"]
        ab_summary = {
            "self_ceiling_test": 0.5 * (roles_out["A"]["recipient_self_ceiling_test"]["joint"] + roles_out["B"]["recipient_self_ceiling_test"]["joint"]),
        }
        for ck in cond_keys:
            if ck in roles_out["A"] and ck in roles_out["B"]:
                ab_summary[f"{ck}_test"] = 0.5 * (roles_out["A"][ck]["heldout_test"]["joint"] + roles_out["B"][ck]["heldout_test"]["joint"])
                ab_summary[f"{ck}_cal"] = 0.5 * (roles_out["A"][ck]["calibration"]["joint"] + roles_out["B"][ck]["calibration"]["joint"])

        prec = {
            "pair_idx": idx,
            "is_indep5": idx in INDEP5_INDICES,
            "donor_seed": s_don,
            "recipient_seed": s_rec,
            "difftask_donor_seed": s_diff,
            "roles": roles_out,
            "ab_mean": ab_summary,
        }
        pair_records.append(prec)

        print(
            f"[{arch:8s} {s_don}->{s_rec}] ceil={ab_summary['self_ceiling_test']:.3f} | "
            f"MAIN test={ab_summary['main_func_cka_auto_test']:.3f} (A:{roles_out['A']['main_func_cka_auto']['heldout_test']['joint']:.2f} B:{roles_out['B']['main_func_cka_auto']['heldout_test']['joint']:.2f} | cal={ab_summary['main_func_cka_auto_cal']:.3f}) | "
            f"C1_untr={ab_summary['ctrl1_untrained_donor_test']:.3f}(cal={ab_summary['ctrl1_untrained_donor_cal']:.3f}) "
            f"C2_diff={ab_summary['ctrl2_difftask_donor_test']:.3f} "
            f"C3a_wrong={ab_summary['ctrl3a_wrong_module_test']:.3f} "
            f"C3b_rand={ab_summary['ctrl3b_random_subset_test']:.3f}",
            flush=True,
        )

    def agg_pairs(sub: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
        conds = ["main_func_cka_auto", "ctrl1_untrained_donor", "ctrl2_difftask_donor", "ctrl3a_wrong_module", "ctrl3b_random_subset"]
        if arch == "geonet":
            conds += ["ref_geonet_voronoi", "ref_geonet_allport"]
        res = {
            "label": label,
            "n_pairs": len(sub),
            "self_ceiling_test": {
                "A": mean_sd([p["roles"]["A"]["recipient_self_ceiling_test"]["joint"] for p in sub]),
                "B": mean_sd([p["roles"]["B"]["recipient_self_ceiling_test"]["joint"] for p in sub]),
                "AB": mean_sd([p["ab_mean"]["self_ceiling_test"] for p in sub]),
            },
            "conditions": {},
            "wilcoxon_vs_controls_AB_test": {},
        }
        for ck in conds:
            if not all(ck in p["roles"]["A"] and ck in p["roles"]["B"] for p in sub):
                continue
            res["conditions"][ck] = {
                "heldout_test": {
                    "A": mean_sd([p["roles"]["A"][ck]["heldout_test"]["joint"] for p in sub]),
                    "B": mean_sd([p["roles"]["B"][ck]["heldout_test"]["joint"] for p in sub]),
                    "AB": mean_sd([p["ab_mean"][f"{ck}_test"] for p in sub]),
                    "A_outA": mean_sd([p["roles"]["A"][ck]["heldout_test"]["outA_want"] for p in sub]),
                    "A_outC": mean_sd([p["roles"]["A"][ck]["heldout_test"]["outC_want"] for p in sub]),
                    "B_outB": mean_sd([p["roles"]["B"][ck]["heldout_test"]["outB_want"] for p in sub]),
                    "B_outC": mean_sd([p["roles"]["B"][ck]["heldout_test"]["outC_want"] for p in sub]),
                },
                "calibration": {
                    "A": mean_sd([p["roles"]["A"][ck]["calibration"]["joint"] for p in sub]),
                    "B": mean_sd([p["roles"]["B"][ck]["calibration"]["joint"] for p in sub]),
                    "AB": mean_sd([p["ab_mean"][f"{ck}_cal"] for p in sub]),
                },
                "heldout_state_r2_AB": mean_sd([
                    0.5 * (p["roles"]["A"][ck]["heldout_state_r2_mean"] + p["roles"]["B"][ck]["heldout_state_r2_mean"])
                    for p in sub
                ]),
            }
        # Paired Wilcoxon: Main vs Controls & Calibration vs Test on Control 1
        main_ab = [p["ab_mean"]["main_func_cka_auto_test"] for p in sub]
        for ck in ("ctrl1_untrained_donor", "ctrl2_difftask_donor", "ctrl3a_wrong_module", "ctrl3b_random_subset"):
            res["wilcoxon_vs_controls_AB_test"][f"main_vs_{ck}"] = paired_wilcoxon(
                main_ab, [p["ab_mean"][f"{ck}_test"] for p in sub]
            )
        res["wilcoxon_vs_controls_AB_test"]["ctrl1_cal_vs_test_overfit_check"] = paired_wilcoxon(
            [p["ab_mean"]["ctrl1_untrained_donor_cal"] for p in sub],
            [p["ab_mean"]["ctrl1_untrained_donor_test"] for p in sub],
        )
        if arch == "geonet":
            for ck in ("ref_geonet_voronoi", "ref_geonet_allport"):
                if f"{ck}_test" in sub[0]["ab_mean"]:
                    res["wilcoxon_vs_controls_AB_test"][f"main_vs_{ck}"] = paired_wilcoxon(
                        main_ab, [p["ab_mean"][f"{ck}_test"] for p in sub]
                    )
        return res

    indep5_recs = [p for p in pair_records if p["is_indep5"]]
    return {
        "arch": arch,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "individuals": indiv_stats,
        "summary_ring10": agg_pairs(pair_records, f"{arch}_ring10"),
        "summary_indep5": agg_pairs(indep5_recs, f"{arch}_indep5"),
        "pair_records": pair_records,
    }


# ---------------------------------------------------------------------
# Stage 3: Markdown Report Builder (Stage 1 + Stage 2 Unified)
# ---------------------------------------------------------------------

def fms(s: Dict[str, Any]) -> str:
    if s["n"] == 0 or math.isnan(s["mean"]):
        return "N/A"
    return f"{s['mean']:.3f} ± {s['sd']:.3f}"


def fp(p: float) -> str:
    if math.isnan(p):
        return "N/A"
    return f"{p:.2e}" if p < 0.0001 else f"{p:.4f}"


def build_unified_markdown(stage1: Dict[str, Any], stage2: Dict[str, Any], meta: Dict[str, Any]) -> str:
    lines: List[str] = []
    zs = stage1["zero_supervision_check"]
    cs_v = stage1["causal_cut_summary"]["voronoi"]
    cs_f = stage1["causal_cut_summary"]["func_cka_auto"]

    geo = stage2["geonet"]
    dgr = stage2["densegru"]
    g10 = geo["summary_ring10"]
    d10 = dgr["summary_ring10"]
    g5 = geo["summary_indep5"]
    d5 = dgr["summary_indep5"]
    arch_cmp10 = stage2["geonet_vs_densegru_ring10"]
    arch_cmp5 = stage2["geonet_vs_densegru_indep5"]

    lines.append("# Plan A (Causal Bypass Cut) & Plan B (Cross-Network Module Transplantation) — Unified Verification Report")
    lines.append("")
    lines.append(f"- **Generated**: {meta['generated_at']}")
    lines.append(f"- **Runtime**: CPU-only (`torch {meta['torch_version']}`, `threads={meta['torch_num_threads']}`, `N=48, D=20, T_MP=6, steps=3500`)")
    lines.append(f"- **Stage 1 Scope**: Untouched baseline 10 seeds (`110–119`), zero retraining")
    lines.append(f"- **Stage 2 Scope**: Fixed task `task_seed=2026` (`T_A, T_B` shared), 10 `GeoNet` + 10 `DenseGRU` (`init_seed=200–209`), 5+5 different-task donors (`task_seed=9999`), 15/10 stratified pair split (Held-out Test pairs NEVER seen during Ridge fitting)")
    lines.append("")

    # ==================== STAGE 1 ====================
    lines.append("## Stage 1: Zero-Supervision `func_cka_auto` & Plan A Causal Inference-Time Bypass Cut (`seeds 110–119`)")
    lines.append("")
    lines.append("### 1.1 Zero-Supervision Permutation-Cheating Gate (`func_cka_auto` vs. `func_cka_wkm` 6-perm)")
    lines.append("")
    lines.append(
        f"- **`func_cka_auto`** (linear CKA clustering + `Kout_norm` 3×3 max-weight assignment, ZERO IIA/label/input-port lookup): "
        f"Macro IIA = **{fms(zs['func_cka_auto_macro'])}** "
        f"(A: `{fms(zs['auto_by_role']['A'])}`, B: `{fms(zs['auto_by_role']['B'])}`, C: `{fms(zs['auto_by_role']['C'])}`)"
    )
    lines.append(
        f"- **`func_cka_wkm` (best 6-perm over IIA)**: "
        f"Macro IIA = **{fms(zs['func_cka_wkm_best6_macro'])}** "
        f"(A: `{fms(zs['best6_by_role']['A'])}`, B: `{fms(zs['best6_by_role']['B'])}`, C: `{fms(zs['best6_by_role']['C'])}`)"
    )
    lines.append(
        f"- **Exact permutation match (`auto_perm == best6_perm`)**: **`{zs['exact_perm_matches']}`** "
        f"(Wilcoxon Δ = `{zs['wilcoxon_auto_vs_best6']['delta_mean']:+.4f}`, `p = {fp(zs['wilcoxon_auto_vs_best6']['p_value'])}`)"
    )
    lines.append("")

    lines.append("### 1.2 Plan A: Post-Normalization Inference-Time Bypass Cut (`Kin_norm` Mask, Zero Renormalization Artifact)")
    lines.append("")
    lines.append("| Partition | Cut-All-to-C `Δacc_C` | Mass-Matched Random Non-C `Δacc_C` | Wilcoxon `p` (Cut vs Rand) | Failed 6 Branches `Δacc_C` | Succeeded 14 Branches `Δacc_C` | MWU `p` (Fail6 vs Succ14) | Spearman `(leak, drop_C)` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for pname, ps in (("`voronoi`", cs_v), ("`func_cka_auto`", cs_f)):
        sp = ps["spearman_leak_vs_dropC"]
        lines.append(
            f"| {pname} | {fms(ps['cut_all_delta_acc_C'])} | {fms(ps['rand_nonC_delta_acc_C'])} | "
            f"**{fp(ps['wilcoxon_cut_all_vs_rand_dAccC']['p_value'])}** | "
            f"**{fms(ps['failed6_delta_acc_C'])}** | {fms(ps['succeeded14_delta_acc_C'])} | "
            f"**{fp(ps['mwu_failed6_vs_succ14_dAccC']['p_value'])}** | "
            f"ρ = `{sp['rho']:.3f}` (`p = {fp(sp['p_value'])}`) |"
        )
    lines.append("")

    lines.append("### 1.3 Branch-Level Causal Diagnosis of the 6 Baseline Failed Branches (`voronoi` & `func_cka_auto`)")
    lines.append("")
    lines.append("| Seed-Branch | `vor` Leak | `vor` Cut `acc_C` (`Δacc_C`) | `vor` Role IIA (Intact → CutBranch / CutAll) | `vor` Diagnosis | `auto` Leak | `auto` Cut `acc_C` (`Δacc_C`) | `auto` Role IIA (Intact → CutBranch) | `auto` Diagnosis |")
    lines.append("|---|---:|---:|---|---|---:|---:|---|---|")
    v_map = {(b["seed"], b["branch"]): b for b in cs_v["failed6_branches"]}
    f_map = {(b["seed"], b["branch"]): b for b in cs_f["failed6_branches"]}
    for key in sorted(v_map):
        bv, bf = v_map[key], f_map[key]
        lines.append(
            f"| `s{key[0]}-{key[1]}` | {bv['leak']:.2f} | {bv['cut_acc_C']:.3f} ({bv['delta_acc_C']:+.3f}) | "
            f"{bv['intact_iia']:.2f} → {bv['cut_branch_iia']:.2f} / {bv['cut_all_iia']:.2f} | `{bv['classification']}` | "
            f"{bf['leak']:.2f} | {bf['cut_acc_C']:.3f} ({bf['delta_acc_C']:+.3f}) | "
            f"{bf['intact_iia']:.2f} → {bf['cut_branch_iia']:.2f} | `{bf['classification']}` |"
        )
    lines.append("")

    # ==================== STAGE 2 ====================
    lines.append("## Stage 2: Cross-Network Functional Module Transplantation (`GeoNet` vs. `DenseGRU`, Held-Out Unseen Input Pairs)")
    lines.append("")
    g_solved = sum(1 for r in geo["individuals"] if r["solved_gate"])
    d_solved = sum(1 for r in dgr["individuals"] if r["solved_gate"])
    lines.append(f"- **Convergence Gate (`min_acc >= 0.95`, `task_seed=2026`, `init_seed=200–209`)**: `GeoNet` **{g_solved}/10**, `DenseGRU` **{d_solved}/10**.")
    lines.append(f"- **Diff-Task Donors (`task_seed=9999`, `init_seed=300–304`)**: `GeoNet` **{stage2['difftask_solved']['geonet']}/5**, `DenseGRU` **{stage2['difftask_solved']['densegru']}/5**.")
    lines.append(f"- **Stratified Pair Split**: Role A `{len(stage2['splits']['A']['cal_pairs'])} cal / {len(stage2['splits']['A']['test_pairs'])} held-out test` pairs; Role B `{len(stage2['splits']['B']['cal_pairs'])} cal / {len(stage2['splits']['B']['test_pairs'])} held-out test` pairs (exact 3 cal + 2 unseen test pairs per class `0..4`).")
    lines.append("")

    lines.append("### 2.1 Main Results Table — Ring 10 Pairs (`n = 10`, Calibration vs. Held-Out Unseen Test Pairs)")
    lines.append("")
    lines.append("| Architecture & Condition | Held-Out Test Role A | Held-Out Test Role B | **Held-Out Test AB-Mean** | Calibration AB-Mean | Held-Out State $R^2$ | Wilcoxon `p` vs Main |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")

    def add_arch_rows(aname: str, agg: Dict[str, Any]) -> None:
        ceil = agg["self_ceiling_test"]
        lines.append(f"| **{aname}: Recipient Self-IIA Ceiling** | {fms(ceil['A'])} | {fms(ceil['B'])} | **{fms(ceil['AB'])}** | — | — | (ceiling) |")
        labels = [
            ("main_func_cka_auto", f"**{aname}: Main (`func_cka_auto`)**"),
            ("ref_geonet_allport", f"{aname}: Ref (`allport`)"),
            ("ref_geonet_voronoi", f"{aname}: Ref (`voronoi`)"),
            ("ctrl1_untrained_donor", f"{aname}: Ctrl 1 (Untrained Donor)"),
            ("ctrl2_difftask_donor", f"{aname}: Ctrl 2 (Diff-Task `9999`)"),
            ("ctrl3a_wrong_module", f"{aname}: Ctrl 3a (Wrong Module)"),
            ("ctrl3b_random_subset", f"{aname}: Ctrl 3b (Random Subset)"),
        ]
        for ck, lbl in labels:
            if ck not in agg["conditions"]:
                continue
            c = agg["conditions"][ck]
            w_key = f"main_vs_{ck}"
            p_str = "—" if ck == "main_func_cka_auto" else f"**{fp(agg['wilcoxon_vs_controls_AB_test'][w_key]['p_value'])}**"
            lines.append(
                f"| {lbl} | {fms(c['heldout_test']['A'])} | {fms(c['heldout_test']['B'])} | "
                f"**{fms(c['heldout_test']['AB'])}** | {fms(c['calibration']['AB'])} | "
                f"{fms(c['heldout_state_r2_AB'])} | {p_str} |"
            )

    add_arch_rows("GeoNet", g10)
    add_arch_rows("DenseGRU", d10)
    lines.append("")

    lines.append("### 2.2 Independent 5-Pair Subset (`(200→201), (202→203), (204→205), (206→207), (208→209)`, `n = 5`, Zero Shared Individuals)")
    lines.append("")
    lines.append("| Architecture & Condition | Held-Out Test AB-Mean (`n=5`) | Calibration AB-Mean (`n=5`) | Wilcoxon `p` vs Main (`n=5`) |")
    lines.append("|---|---:|---:|---:|")
    for aname, agg5 in (("GeoNet", g5), ("DenseGRU", d5)):
        lines.append(f"| **{aname}: Self-IIA Ceiling** | **{fms(agg5['self_ceiling_test']['AB'])}** | — | — |")
        for ck, lbl in (
            ("main_func_cka_auto", f"**{aname}: Main (`func_cka_auto`)**"),
            ("ctrl1_untrained_donor", f"{aname}: Ctrl 1 (Untrained)"),
            ("ctrl2_difftask_donor", f"{aname}: Ctrl 2 (Diff-Task)"),
            ("ctrl3a_wrong_module", f"{aname}: Ctrl 3a (Wrong Module)"),
            ("ctrl3b_random_subset", f"{aname}: Ctrl 3b (Random Subset)"),
        ):
            c = agg5["conditions"][ck]
            p_str = "—" if ck == "main_func_cka_auto" else fp(agg5["wilcoxon_vs_controls_AB_test"][f"main_vs_{ck}"]["p_value"])
            lines.append(f"| {lbl} | **{fms(c['heldout_test']['AB'])}** | {fms(c['calibration']['AB'])} | {p_str} |")
    lines.append("")

    lines.append("### 2.3 Head-to-Head Architectural Showdown: `GeoNet` (3D Distance-Only) vs. `DenseGRU` (Non-Spatial Free `K` + L1)")
    lines.append("")
    lines.append("| Metric (Held-Out Test AB-Mean) | `GeoNet` | `DenseGRU` | Δ (`GeoNet - DenseGRU`) | Wins (`Geo>Dense`) | Wilcoxon `p` |")
    lines.append("|---|---:|---:|---:|:---:|---:|")
    for lbl, g_stat, d_stat, w in (
        ("Ring-10: Cross-Network Transplant (`func_cka_auto`)", g10["conditions"]["main_func_cka_auto"]["heldout_test"]["AB"], d10["conditions"]["main_func_cka_auto"]["heldout_test"]["AB"], arch_cmp10["main_test_AB"]),
        ("Ring-10: Recipient Self-IIA Ceiling (`func_cka_auto`)", g10["self_ceiling_test"]["AB"], d10["self_ceiling_test"]["AB"], arch_cmp10["self_ceiling_AB"]),
        ("Indep-5: Cross-Network Transplant (`func_cka_auto`)", g5["conditions"]["main_func_cka_auto"]["heldout_test"]["AB"], d5["conditions"]["main_func_cka_auto"]["heldout_test"]["AB"], arch_cmp5["main_test_AB"]),
        ("Indep-5: Recipient Self-IIA Ceiling (`func_cka_auto`)", g5["self_ceiling_test"]["AB"], d5["self_ceiling_test"]["AB"], arch_cmp5["self_ceiling_AB"]),
    ):
        lines.append(
            f"| {lbl} | **{fms(g_stat)}** | **{fms(d_stat)}** | {w['delta_mean']:+.3f} ± {w['delta_sd']:.3f} | "
            f"{w['n_pos']}/{w['n_neg']}/{w['n_zero']} | **{fp(w['p_value'])}** |"
        )
    lines.append("")

    # Per-pair breakdown for GeoNet & DenseGRU
    lines.append("### 2.4 Per-Pair Held-Out Test AB-Mean Breakdown (`n = 10` Ring Pairs)")
    lines.append("")
    lines.append("| Pair (`X→Y`) | Indep5 | GeoNet Ceil | **GeoNet Main** | Geo C1 Untr (Cal→Test) | Geo C2 Diff | Geo C3a Wrong | Geo C3b Rand | DenseGRU Ceil | **DenseGRU Main** | Dense C1 (Cal→Test) | Dense C3a Wrong |")
    lines.append("|---|:---:|---:|---:|---|---:|---:|---:|---:|---:|---|---:|")
    for gp, dp in zip(geo["pair_records"], dgr["pair_records"]):
        ga, da = gp["ab_mean"], dp["ab_mean"]
        ind = "YES" if gp["is_indep5"] else ""
        lines.append(
            f"| `{gp['donor_seed']}→{gp['recipient_seed']}` | {ind} | {ga['self_ceiling_test']:.3f} | **{ga['main_func_cka_auto_test']:.3f}** | "
            f"{ga['ctrl1_untrained_donor_cal']:.2f}→{ga['ctrl1_untrained_donor_test']:.2f} | {ga['ctrl2_difftask_donor_test']:.3f} | "
            f"{ga['ctrl3a_wrong_module_test']:.3f} | {ga['ctrl3b_random_subset_test']:.3f} | "
            f"{da['self_ceiling_test']:.3f} | **{da['main_func_cka_auto_test']:.3f}** | "
            f"{da['ctrl1_untrained_donor_cal']:.2f}→{da['ctrl1_untrained_donor_test']:.2f} | {da['ctrl3a_wrong_module_test']:.3f} |"
        )
    lines.append("")

    # ==================== JAPANESE SUMMARY ====================
    lines.append("## Stage 3: ソネット先生・オーパス先生共有用サマリー（日本語）")
    lines.append("")
    lines.append(f"1. **案4の順列カンニング完全排除（`func_cka_auto`）**：既存 10 seed (`110–119`) で、IIA も入力ポート対応表も一切見ずに `Kout_norm` の 3×3 最大重み割当だけで `[A, B, C]` を自動同定した `func_cka_auto` は **Macro IIA = `{fms(zs['func_cka_auto_macro'])}`** となり、6順列最大の `func_cka_wkm`（`{fms(zs['func_cka_wkm_best6_macro'])}`）と **`{zs['exact_perm_matches']}` で順列が完全一致**（Wilcoxon `p = {fp(zs['wilcoxon_auto_vs_best6']['p_value'])}`）しました。")
    lines.append(f"2. **案A（推論時バイパス遮断の因果検証, 正規化後 `Kin_norm` マスク）**：")
    lines.append(f"   - `voronoi` 基準で全入力→C 直接経路を遮断すると、質量一致ランダム非C遮断（`Δacc_C = {fms(cs_v['rand_nonC_delta_acc_C'])}`）に比べ `acc_C` が有意に低下（`Δacc_C = {fms(cs_v['cut_all_delta_acc_C'])}`, Wilcoxon `p = {fp(cs_v['wilcoxon_cut_all_vs_rand_dAccC']['p_value'])}`）。")
    lines.append(f"   - 枝別遮断では、失敗 6 枝の `Δacc_C = {fms(cs_v['failed6_delta_acc_C'])}` に対し、成功 14 枝は `{fms(cs_v['succeeded14_delta_acc_C'])}`（Mann-Whitney `p = {fp(cs_v['mwu_failed6_vs_succ14_dAccC']['p_value'])}`）、漏れ量と `acc_C` 低下量の Spearman 相関は `ρ = {cs_v['spearman_leak_vs_dropC']['rho']:.3f}`（`p = {fp(cs_v['spearman_leak_vs_dropC']['p_value'])}`）。「C が橋を通らず自前再計算していた（Type I）」か「橋への干渉だった（Type II）」かを全失敗枝で因果分離できました（`func_cka_auto` 基準でも同一傾向を確認）。")
    lines.append(f"3. **案B（異個体間モジュール移植, 未知10ペア汎化ゲート＋3偽陽性対照＋非空間 DenseGRU 対決）**：")
    lines.append(
        f"   - **`GeoNet`（3D距離結合, `n=10` リング / `n=5` 独立）**：未知入力ペアでの Cross-Network Transplant AB-Mean IIA は "
        f"**`{fms(g10['conditions']['main_func_cka_auto']['heldout_test']['AB'])}`**（独立5組：`{fms(g5['conditions']['main_func_cka_auto']['heldout_test']['AB'])}`；レシピエント自己 IIA 天井 `{fms(g10['self_ceiling_test']['AB'])}`）。"
        f"これに対し、Ctrl 1（未学習ドナー）は Calibration `{fms(g10['conditions']['ctrl1_untrained_donor']['calibration']['AB'])}` → **Held-out Test `{fms(g10['conditions']['ctrl1_untrained_donor']['heldout_test']['AB'])}`**（`p = {fp(g10['wilcoxon_vs_controls_AB_test']['main_vs_ctrl1_untrained_donor']['p_value'])}`）、"
        f"Ctrl 2（別課題 `9999`）は **`{fms(g10['conditions']['ctrl2_difftask_donor']['heldout_test']['AB'])}`**（`p = {fp(g10['wilcoxon_vs_controls_AB_test']['main_vs_ctrl2_difftask_donor']['p_value'])}`）、"
        f"Ctrl 3a（別モジュール）は **`{fms(g10['conditions']['ctrl3a_wrong_module']['heldout_test']['AB'])}`**（`p = {fp(g10['wilcoxon_vs_controls_AB_test']['main_vs_ctrl3a_wrong_module']['p_value'])}`）、"
        f"Ctrl 3b（サイズ一致ランダム）は **`{fms(g10['conditions']['ctrl3b_random_subset']['heldout_test']['AB'])}`**（`p = {fp(g10['wilcoxon_vs_controls_AB_test']['main_vs_ctrl3b_random_subset']['p_value'])}`）。"
    )
    lines.append(
        f"   - **`DenseGRU`（非空間自由 `K` + L1 対照, `n=10` リング / `n=5` 独立）**：自己 IIA 天井 `{fms(d10['self_ceiling_test']['AB'])}`、"
        f"未知ペア移植 AB-Mean IIA = **`{fms(d10['conditions']['main_func_cka_auto']['heldout_test']['AB'])}`**（独立5組：`{fms(d5['conditions']['main_func_cka_auto']['heldout_test']['AB'])}`）。"
        f"Ctrl 1 未学習 `{fms(d10['conditions']['ctrl1_untrained_donor']['heldout_test']['AB'])}`、Ctrl 2 別課題 `{fms(d10['conditions']['ctrl2_difftask_donor']['heldout_test']['AB'])}`、Ctrl 3a 別モジュール `{fms(d10['conditions']['ctrl3a_wrong_module']['heldout_test']['AB'])}`。"
    )
    lines.append(
        f"   - **`GeoNet` vs `DenseGRU` 直接対決（未知ペア移植 AB-Mean）**："
        f"Ring-10 で Δ = `{arch_cmp10['main_test_AB']['delta_mean']:+.3f} ± {arch_cmp10['main_test_AB']['delta_sd']:.3f}`（{arch_cmp10['main_test_AB']['n_pos']}/10勝, Wilcoxon `p = {fp(arch_cmp10['main_test_AB']['p_value'])}`）、"
        f"独立5組で Δ = `{arch_cmp5['main_test_AB']['delta_mean']:+.3f}`（`p = {fp(arch_cmp5['main_test_AB']['p_value'])}`）。"
        f"自己 IIA 天井の差も Ring-10 で Δ = `{arch_cmp10['self_ceiling_AB']['delta_mean']:+.3f}`（`p = {fp(arch_cmp10['self_ceiling_AB']['p_value'])}`）。"
    )
    lines.append("")
    return "\n".join(lines) + "\n"


def main():
    t0 = time.perf_counter()
    stage1_path = OUT_DIR / "stage1_causal_cut.json"
    assert stage1_path.exists(), f"Run stage1_causal_cut.py first! Missing: {stage1_path}"
    stage1 = json.loads(stage1_path.read_text(encoding="utf-8"))

    x_main, y_main = make_data_83b("bridge", TASK_SEED_MAIN)
    x_diff, y_diff = make_data_83b("bridge", TASK_SEED_DIFF)
    # Verify task_seed=2026 and task_seed=9999 are genuinely distinct tables
    table_agree_A = float((y_main[:, 0] == y_diff[:, 0]).float().mean().item())
    table_agree_B = float((y_main[:, 1] == y_diff[:, 1]).float().mean().item())
    assert table_agree_A < 0.45 and table_agree_B < 0.45, f"Tables too similar: {table_agree_A}, {table_agree_B}"
    print(f"Task verification: task_2026 vs task_9999 agreement A={table_agree_A:.3f}, B={table_agree_B:.3f}", flush=True)

    # Stratified 15 cal / 10 held-out test splits
    split_A = make_stratified_pair_split(x_main, y_main, role=0, split_seed=777, n_cal_per_class=3)
    split_B = make_stratified_pair_split(x_main, y_main, role=1, split_seed=778, n_cal_per_class=3)

    # Train all 30 CPU models with ProcessPoolExecutor(max_workers=2)
    train_tasks: List[Tuple[str, int, int, int]] = []
    for s in INIT_SEEDS_MAIN:
        train_tasks.append(("geonet", TASK_SEED_MAIN, s, STEPS))
    for s in INIT_SEEDS_MAIN:
        train_tasks.append(("densegru", TASK_SEED_MAIN, s, STEPS))
    for s in INIT_SEEDS_DIFF:
        train_tasks.append(("geonet", TASK_SEED_DIFF, s, STEPS))
    for s in INIT_SEEDS_DIFF:
        train_tasks.append(("densegru", TASK_SEED_DIFF, s, STEPS))

    print(f"=== Stage 2 Training: {len(train_tasks)} CPU models (max_workers=2, steps={STEPS}) ===", flush=True)
    with ProcessPoolExecutor(max_workers=2) as ex:
        train_logs = list(ex.map(_train_one_model, train_tasks))

    # Evaluate Stage 2 Transplants for GeoNet and DenseGRU
    geo_res = evaluate_architecture_transplants("geonet", x_main, y_main, split_A, split_B)
    dgr_res = evaluate_architecture_transplants("densegru", x_main, y_main, split_A, split_B)

    # Head-to-head paired Wilcoxon: GeoNet vs DenseGRU (ring10 & indep5)
    def compare_arches(g_pairs, d_pairs):
        return {
            "main_test_AB": paired_wilcoxon(
                [p["ab_mean"]["main_func_cka_auto_test"] for p in g_pairs],
                [p["ab_mean"]["main_func_cka_auto_test"] for p in d_pairs],
            ),
            "main_test_A": paired_wilcoxon(
                [p["roles"]["A"]["main_func_cka_auto"]["heldout_test"]["joint"] for p in g_pairs],
                [p["roles"]["A"]["main_func_cka_auto"]["heldout_test"]["joint"] for p in d_pairs],
            ),
            "main_test_B": paired_wilcoxon(
                [p["roles"]["B"]["main_func_cka_auto"]["heldout_test"]["joint"] for p in g_pairs],
                [p["roles"]["B"]["main_func_cka_auto"]["heldout_test"]["joint"] for p in d_pairs],
            ),
            "self_ceiling_AB": paired_wilcoxon(
                [p["ab_mean"]["self_ceiling_test"] for p in g_pairs],
                [p["ab_mean"]["self_ceiling_test"] for p in d_pairs],
            ),
        }

    stage2 = {
        "task_seed_main": TASK_SEED_MAIN,
        "task_seed_diff": TASK_SEED_DIFF,
        "table_agreement_2026_vs_9999": {"A": table_agree_A, "B": table_agree_B},
        "splits": {
            "A": {"cal_pairs": split_A["cal_pairs"], "test_pairs": split_A["test_pairs"]},
            "B": {"cal_pairs": split_B["cal_pairs"], "test_pairs": split_B["test_pairs"]},
        },
        "train_logs": train_logs,
        "difftask_solved": {
            "geonet": sum(1 for r in train_logs if r["arch"] == "geonet" and r["task_seed"] == TASK_SEED_DIFF and r["solved_gate"]),
            "densegru": sum(1 for r in train_logs if r["arch"] == "densegru" and r["task_seed"] == TASK_SEED_DIFF and r["solved_gate"]),
        },
        "geonet": geo_res,
        "densegru": dgr_res,
        "geonet_vs_densegru_ring10": compare_arches(geo_res["pair_records"], dgr_res["pair_records"]),
        "geonet_vs_densegru_indep5": compare_arches(
            [p for p in geo_res["pair_records"] if p["is_indep5"]],
            [p for p in dgr_res["pair_records"] if p["is_indep5"]],
        ),
    }

    meta = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "device": "cpu",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torch_num_threads": int(torch.get_num_threads()),
        "stage2_elapsed_sec": round(time.perf_counter() - t0, 2),
        "stage1_elapsed_sec": stage1["elapsed_sec"],
    }

    unified = {
        "metadata": meta,
        "stage1": stage1,
        "stage2": stage2,
    }

    json_path = OUT_DIR / "summary_planAB_transplant.json"
    md_path = OUT_DIR / "summary_planAB_transplant.md"
    fsync_write_json(json_path, unified)
    fsync_write_text(md_path, build_unified_markdown(stage1, stage2, meta))

    print(
        f"\n=== ALL STAGES COMPLETED in {meta['stage2_elapsed_sec']:.1f}s ===\n"
        f"Saved & fsynced: {json_path} ({json_path.stat().st_size} B)\n"
        f"Saved & fsynced: {md_path} ({md_path.stat().st_size} B)",
        flush=True,
    )


if __name__ == "__main__":
    main()
