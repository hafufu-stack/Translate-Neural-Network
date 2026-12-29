"""
Phase 1: Plan 1 Recipient Causal Localization Matrix, Per-Timestep Linear Decoding Probes,
and Stage 1 Continuous Dual-Pathway Re-Aggregation (Zero Retraining).

Strictly read-only on results_planAB_transplant/ckpts/ and results_planAB_transplant/stage1_causal_cut.json.
Writes sonnet_geonet/results_plan12_fair_showdown/phase1_results.json with flush + os.fsync.
"""
import json
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from models_plan12 import (
    PLANAB_DIR,
    GeoNetMultiPort,
    DenseGRU,
    make_data_83b,
    run_net_masked,
    func_cka_auto_partition,
    make_stratified_pair_split,
    evaluate_cross_network_transplant,
    evaluate_transplant_bottleneck,
    sample_disjoint_mask,
    sample_any_mask,
    linear_probe_heldout_acc,
    fsync_write_json,
    mean_sd,
    paired_wilcoxon,
)

TASK_SEED = 2026
SEEDS_MAIN = list(range(200, 210))
RING_PAIRS = [(200 + i, 200 + ((i + 1) % 10)) for i in range(10)]


def load_existing_model(arch: str, seed: int) -> torch.nn.Module:
    net = GeoNetMultiPort(48, 20, 6, 4, 3) if arch == "geonet" else DenseGRU(48, 20, 6, 4, 3)
    ckpt = PLANAB_DIR / "ckpts" / f"{arch}_t{TASK_SEED}_s{seed}.pt"
    assert ckpt.exists(), f"Missing read-only checkpoint: {ckpt}"
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return net


@torch.no_grad()
def run_phase1_localization_and_probes(x: torch.Tensor, y: torch.Tensor) -> Dict[str, Any]:
    split_A = make_stratified_pair_split(x, y, role=0, split_seed=777, n_cal_per_class=3)
    split_B = make_stratified_pair_split(x, y, role=1, split_seed=778, n_cal_per_class=3)
    splits = {0: split_A, 1: split_B}
    rnames = {0: "A", 1: "B"}

    arch_out: Dict[str, Any] = {}
    for arch in ("geonet", "densegru"):
        t_a = time.perf_counter()
        print(f"\n=== Phase 1 [{arch.upper()}]: 7-Condition Donor x Recipient Matrix + Bottlenecks + t=0..5 Probes ===", flush=True)

        models, states_map, auto_map = {}, {}, {}
        for s in SEEDS_MAIN:
            net = load_existing_model(arch, s)
            _, st = run_net_masked(net, x)
            p4 = func_cka_auto_partition(net, x, states=st)
            models[s] = net
            states_map[s] = st
            auto_map[s] = p4

        # 1. Per-timestep (t=0..5) linear probes from Module A, B, C -> yA and yB (Held-out Test)
        probe_records = []
        for s in SEEDS_MAIN:
            lbl = auto_map[s]["role_labels"]
            st = states_map[s]
            p_s = {"seed": s, "yA_from": {"A": [], "B": [], "C": []}, "yB_from": {"A": [], "B": [], "C": []}}
            for m_idx, m_name in enumerate(("A", "B", "C")):
                mask_m = (lbl == m_idx)
                for t in range(6):
                    Ht = st[t][:, mask_m, :].reshape(len(x), -1)
                    acc_a = linear_probe_heldout_acc(Ht, y[:, 0], split_A)
                    acc_b = linear_probe_heldout_acc(Ht, y[:, 1], split_B)
                    p_s["yA_from"][m_name].append(round(acc_a, 4))
                    p_s["yB_from"][m_name].append(round(acc_b, 4))
            probe_records.append(p_s)

        # Aggregate per-timestep probes (mean +/- sd across 10 individuals)
        probe_agg = {}
        for tgt in ("yA_from", "yB_from"):
            probe_agg[tgt] = {}
            for m_name in ("A", "B", "C"):
                probe_agg[tgt][m_name] = [
                    mean_sd([pr[tgt][m_name][t] for pr in probe_records]) for t in range(6)
                ]

        # Print quick probe trajectory summary (on-target vs off-target)
        yA_A = [f"{probe_agg['yA_from']['A'][t]['mean']:.2f}" for t in range(6)]
        yA_B = [f"{probe_agg['yA_from']['B'][t]['mean']:.2f}" for t in range(6)]
        yA_C = [f"{probe_agg['yA_from']['C'][t]['mean']:.2f}" for t in range(6)]
        print(f"  [Probe yA t=0..5] from A={yA_A} | from B={yA_B} | from C={yA_C}", flush=True)

        # 2. Symmetric 7-Condition Donor x Recipient Matrix + Bottlenecks across Ring 10 Pairs
        COND_NAMES = (
            "D_corr_to_R_corr",
            "D_wrong_to_R_corr",
            "D_disjoint_rand_to_R_corr",
            "D_any_rand_to_R_corr",
            "D_corr_to_R_wrong",
            "D_corr_to_R_disjoint_rand",
            "D_corr_to_R_any_rand",
        )
        pair_recs = []
        for idx, (s_don, s_rec) in enumerate(RING_PAIRS):
            don, rec = models[s_don], models[s_rec]
            d_lbl = auto_map[s_don]["role_labels"]
            r_lbl = auto_map[s_rec]["role_labels"]

            roles_data = {}
            for r in (0, 1):
                sp = splits[r]
                m_dc = (d_lbl == r)
                m_dw = (d_lbl == (1 - r))
                m_dd = sample_disjoint_mask(m_dc, seed=1100 + idx * 10 + r)
                m_da = sample_any_mask(m_dc, seed=1200 + idx * 10 + r)

                m_rc = (r_lbl == r)
                m_rw = (r_lbl == (1 - r))
                m_rd = sample_disjoint_mask(m_rc, seed=1300 + idx * 10 + r)
                m_ra = sample_any_mask(m_rc, seed=1400 + idx * 10 + r)

                # Verify 0% overlap on all disjoint / wrong masks
                assert int((m_dw & m_dc).sum()) == 0 and int((m_dd & m_dc).sum()) == 0
                assert int((m_rw & m_rc).sum()) == 0 and int((m_rd & m_rc).sum()) == 0

                cond_masks = {
                    "D_corr_to_R_corr": (m_dc, m_rc),
                    "D_wrong_to_R_corr": (m_dw, m_rc),
                    "D_disjoint_rand_to_R_corr": (m_dd, m_rc),
                    "D_any_rand_to_R_corr": (m_da, m_rc),
                    "D_corr_to_R_wrong": (m_dc, m_rw),
                    "D_corr_to_R_disjoint_rand": (m_dc, m_rd),
                    "D_corr_to_R_any_rand": (m_dc, m_ra),
                }

                r_dict = {
                    "overlaps": {
                        "D_any_with_D_corr": round(float((m_da & m_dc).sum().item() / max(1, int(m_dc.sum()))), 4),
                        "R_any_with_R_corr": round(float((m_ra & m_rc).sum().item() / max(1, int(m_rc.sum()))), 4),
                    },
                    "conditions": {},
                    "bottlenecks": {},
                }
                for cn, (md, mr) in cond_masks.items():
                    ev = evaluate_cross_network_transplant(
                        don, rec, x, y, md, mr, r, sp,
                        donor_states_all=states_map[s_don], recip_states_all=states_map[s_rec],
                        eval_seed=100 + idx * 10 + r,
                    )
                    r_dict["conditions"][cn] = {
                        "heldout_test": ev["heldout_test"]["joint"],
                        "calibration": ev["calibration"]["joint"],
                        "outA": ev["heldout_test"]["outA_want"],
                        "outB": ev["heldout_test"]["outB_want"],
                        "outC": ev["heldout_test"]["outC_want"],
                    }

                # Bottleneck DOF-restricted diagnostics (rank-5 RRR & time-shared Ridge)
                for bmode in ("rank5_rrr", "time_shared"):
                    r_dict["bottlenecks"][bmode] = {}
                    for cn in ("D_corr_to_R_corr", "D_wrong_to_R_corr", "D_disjoint_rand_to_R_corr"):
                        md, mr = cond_masks[cn]
                        r_dict["bottlenecks"][bmode][cn] = evaluate_transplant_bottleneck(
                            don, rec, x, y, md, mr, r, sp, mode=bmode,
                            donor_states_all=states_map[s_don], recip_states_all=states_map[s_rec],
                            eval_seed=100 + idx * 10 + r,
                        )

                roles_data[rnames[r]] = r_dict

            ab_test = {
                cn: 0.5 * (roles_data["A"]["conditions"][cn]["heldout_test"] + roles_data["B"]["conditions"][cn]["heldout_test"])
                for cn in COND_NAMES
            }
            ab_bn = {
                bm: {
                    cn: 0.5 * (roles_data["A"]["bottlenecks"][bm][cn]["heldout_test"] + roles_data["B"]["bottlenecks"][bm][cn]["heldout_test"])
                    for cn in ("D_corr_to_R_corr", "D_wrong_to_R_corr", "D_disjoint_rand_to_R_corr")
                }
                for bm in ("rank5_rrr", "time_shared")
            }
            pair_recs.append({
                "pair_idx": idx,
                "donor_seed": s_don,
                "recipient_seed": s_rec,
                "roles": roles_data,
                "ab_test": ab_test,
                "ab_bottlenecks_test": ab_bn,
            })

        # Aggregate 7 conditions & Wilcoxon comparisons vs Main
        cond_agg = {}
        wilcoxon_vs_main = {}
        main_vals = [p["ab_test"]["D_corr_to_R_corr"] for p in pair_recs]
        for cn in COND_NAMES:
            vals = [p["ab_test"][cn] for p in pair_recs]
            cond_agg[cn] = {
                "AB": mean_sd(vals),
                "A": mean_sd([p["roles"]["A"]["conditions"][cn]["heldout_test"] for p in pair_recs]),
                "B": mean_sd([p["roles"]["B"]["conditions"][cn]["heldout_test"] for p in pair_recs]),
            }
            if cn != "D_corr_to_R_corr":
                wilcoxon_vs_main[f"Main_vs_{cn}"] = paired_wilcoxon(main_vals, vals)

        # Direct asymmetry test: Recipient localization drop vs Donor localization drop
        # Compare (D_disjoint_rand -> R_corr) vs (D_corr -> R_disjoint_rand) AND (D_any_rand -> R_corr) vs (D_corr -> R_any_rand)
        wilcoxon_asymmetry = {
            "D_disjoint_vs_R_disjoint": paired_wilcoxon(
                [p["ab_test"]["D_disjoint_rand_to_R_corr"] for p in pair_recs],
                [p["ab_test"]["D_corr_to_R_disjoint_rand"] for p in pair_recs],
            ),
            "D_wrong_vs_R_wrong": paired_wilcoxon(
                [p["ab_test"]["D_wrong_to_R_corr"] for p in pair_recs],
                [p["ab_test"]["D_corr_to_R_wrong"] for p in pair_recs],
            ),
            "D_any_vs_R_any": paired_wilcoxon(
                [p["ab_test"]["D_any_rand_to_R_corr"] for p in pair_recs],
                [p["ab_test"]["D_corr_to_R_any_rand"] for p in pair_recs],
            ),
        }

        bn_agg = {}
        for bm in ("rank5_rrr", "time_shared"):
            mc = [p["ab_bottlenecks_test"][bm]["D_corr_to_R_corr"] for p in pair_recs]
            mw = [p["ab_bottlenecks_test"][bm]["D_wrong_to_R_corr"] for p in pair_recs]
            md = [p["ab_bottlenecks_test"][bm]["D_disjoint_rand_to_R_corr"] for p in pair_recs]
            bn_agg[bm] = {
                "D_corr_to_R_corr": mean_sd(mc),
                "D_wrong_to_R_corr": mean_sd(mw),
                "D_disjoint_rand_to_R_corr": mean_sd(md),
                "wilcoxon_corr_vs_wrong": paired_wilcoxon(mc, mw),
                "wilcoxon_corr_vs_disjoint": paired_wilcoxon(mc, md),
            }

        print(
            f"  [{arch}] Main={cond_agg['D_corr_to_R_corr']['AB']['mean']:.3f} | "
            f"Donor(wrong={cond_agg['D_wrong_to_R_corr']['AB']['mean']:.3f}, disj={cond_agg['D_disjoint_rand_to_R_corr']['AB']['mean']:.3f}, any={cond_agg['D_any_rand_to_R_corr']['AB']['mean']:.3f}) | "
            f"Recip(wrong={cond_agg['D_corr_to_R_wrong']['AB']['mean']:.3f}, disj={cond_agg['D_corr_to_R_disjoint_rand']['AB']['mean']:.3f}, any={cond_agg['D_corr_to_R_any_rand']['AB']['mean']:.3f}) | "
            f"RRR5(corr={bn_agg['rank5_rrr']['D_corr_to_R_corr']['mean']:.3f} vs wrong={bn_agg['rank5_rrr']['D_wrong_to_R_corr']['mean']:.3f}) "
            f"SharedT(corr={bn_agg['time_shared']['D_corr_to_R_corr']['mean']:.3f} vs wrong={bn_agg['time_shared']['D_wrong_to_R_corr']['mean']:.3f}) "
            f"({time.perf_counter() - t_a:.1f}s)",
            flush=True,
        )

        arch_out[arch] = {
            "cond_agg": cond_agg,
            "wilcoxon_vs_main": wilcoxon_vs_main,
            "wilcoxon_asymmetry": wilcoxon_asymmetry,
            "bottlenecks_agg": bn_agg,
            "probes_agg": probe_agg,
            "probe_records": probe_records,
            "pair_records": pair_recs,
        }
    return arch_out


def build_stage1_dual_pathway_reanalysis() -> Dict[str, Any]:
    """
    Re-aggregates Stage 1 (seeds 110-119) with continuous Redundant Dual-Pathway metrics:
      - Bridge_Retention = max(0, (cut_acc_C - 0.20) / 0.80)
      - Bypass_Drop      = intact_acc_C - cut_acc_C
      - IIA_Recovery     = cut_branch_iia - intact_iia
    """
    s1_path = PLANAB_DIR / "stage1_causal_cut.json"
    assert s1_path.exists(), f"Missing read-only Stage 1 JSON: {s1_path}"
    s1 = json.loads(s1_path.read_text(encoding="utf-8"))
    failed_keys = {(110, "B"), (112, "A"), (117, "A"), (118, "A"), (118, "B"), (119, "A")}

    def continuous_label(intact_iia: float, bypass_drop: float, bridge_ret: float, iia_rec: float) -> str:
        if intact_iia >= 0.85 and bypass_drop < 0.05:
            return "Clean_Bridge"
        if bypass_drop < 0.10 and bridge_ret >= 0.875 and iia_rec >= 0.15:
            return "Bypass_Masked_Bridge"
        if bypass_drop >= 0.10 and bridge_ret > 0.10:
            return "Redundant_Dual_Pathway"
        if bypass_drop >= 0.50 and bridge_ret <= 0.10:
            return "Bypass_Dominated"
        return "Weak_Dual_Pathway"

    out = {}
    for pname in ("voronoi", "func_cka_auto"):
        branches = []
        for b in s1["causal_cut_summary"][pname]["all20_branches"]:
            intact_acc_c = b["cut_acc_C"] - b["delta_acc_C"]
            bypass_drop = float(intact_acc_c - b["cut_acc_C"])
            bridge_ret = float(max(0.0, (b["cut_acc_C"] - 0.20) / 0.80))
            iia_rec = float(b["cut_branch_iia"] - b["intact_iia"])
            lbl = continuous_label(b["intact_iia"], bypass_drop, bridge_ret, iia_rec)
            branches.append({
                "seed": b["seed"],
                "branch": b["branch"],
                "is_baseline_failed6": (b["seed"], b["branch"]) in failed_keys,
                "leak": b["leak"],
                "intact_acc_C": round(intact_acc_c, 4),
                "cut_acc_C": round(b["cut_acc_C"], 4),
                "bypass_drop": round(bypass_drop, 4),
                "bridge_retention": round(bridge_ret, 4),
                "intact_iia": round(b["intact_iia"], 4),
                "cut_branch_iia": round(b["cut_branch_iia"], 4),
                "iia_recovery": round(iia_rec, 4),
                "refined_class": lbl,
            })
        f6 = [b for b in branches if b["is_baseline_failed6"]]
        s14 = [b for b in branches if not b["is_baseline_failed6"]]
        out[pname] = {
            "failed6_summary": {
                "bypass_drop": mean_sd([b["bypass_drop"] for b in f6]),
                "bridge_retention": mean_sd([b["bridge_retention"] for b in f6]),
                "iia_recovery": mean_sd([b["iia_recovery"] for b in f6]),
            },
            "succeeded14_summary": {
                "bypass_drop": mean_sd([b["bypass_drop"] for b in s14]),
                "bridge_retention": mean_sd([b["bridge_retention"] for b in s14]),
                "iia_recovery": mean_sd([b["iia_recovery"] for b in s14]),
            },
            "class_counts": {
                c: sum(1 for b in branches if b["refined_class"] == c)
                for c in sorted({b["refined_class"] for b in branches})
            },
            "all20_branches": branches,
        }
    return out


def main():
    t0 = time.perf_counter()
    x, y = make_data_83b("bridge", TASK_SEED)
    loc_probes = run_phase1_localization_and_probes(x, y)
    dual_path = build_stage1_dual_pathway_reanalysis()

    payload = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "localization_and_probes": loc_probes,
        "stage1_dual_pathway": dual_path,
    }
    out_path = OUT_DIR / "phase1_results.json"
    fsync_write_json(out_path, payload)
    print(f"\n=== Phase 1 COMPLETED in {payload['elapsed_sec']:.1f}s -> {out_path} ({out_path.stat().st_size} B) ===", flush=True)


if __name__ == "__main__":
    main()
