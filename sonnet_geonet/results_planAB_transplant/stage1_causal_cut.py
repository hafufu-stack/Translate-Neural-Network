"""
Stage 1: Zero-Supervision Functional Identification (`func_cka_auto`) +
Plan A Causal Inference-Time Bypass Cut on untouched baseline 10 seeds (110-119).

Strictly read-only on sonnet_geonet/results_10seed/; outputs saved & fsynced to
sonnet_geonet/results_planAB_transplant/stage1_causal_cut.json.
"""
from concurrent.futures import ProcessPoolExecutor
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from core_planAB import (
    BASE_DIR,
    GeoNetMultiPort,
    make_data_83b,
    run_net_masked,
    iia_decomposed,
    best_assignment_decomposed,
    func_cka_auto_partition,
    fsync_write_json,
    mean_sd,
    paired_wilcoxon,
    mannwhitney_test,
    spearman_corr,
)

SEEDS_10 = list(range(110, 120))


@torch.no_grad()
def eval_acc(net, x, y, kin_mask=None) -> List[float]:
    logits, _ = run_net_masked(net, x, kin_mask=kin_mask)
    return (logits.argmax(-1) == y).float().mean(0).tolist()


@torch.no_grad()
def build_mass_matched_random_nonC_mask(
    Kin_norm: torch.Tensor,
    mask_C: torch.Tensor,
    trial_seed: int,
) -> Tuple[torch.Tensor, float, float]:
    """
    Creates a (N, n_in) kin_mask that zeroes/attenuates non-C elements randomly so that
    for EVERY input port k, the removed Kin_norm mass matches Kin_norm[mask_C, k].sum()
    to ~1e-6 (zero gain-renormalization confound, exact mass matching per port).
    """
    N, n_in = Kin_norm.shape
    mask = torch.ones((N, n_in), dtype=torch.float32)
    non_c_idx = torch.where(~mask_C)[0]
    g = torch.Generator().manual_seed(trial_seed)

    target_total = 0.0
    actual_total = 0.0
    for k in range(n_in):
        target_m = float(Kin_norm[mask_C, k].sum().item())
        target_total += target_m
        if target_m <= 1e-9 or len(non_c_idx) == 0:
            continue
        perm = non_c_idx[torch.randperm(len(non_c_idx), generator=g)]
        rem = target_m
        for idx in perm.tolist():
            w = float(Kin_norm[idx, k].item())
            if w <= 1e-12:
                continue
            if w <= rem + 1e-9:
                mask[idx, k] = 0.0
                actual_total += w
                rem -= w
                if rem <= 1e-9:
                    break
            else:
                # Exact fractional cut on the single boundary element for exact mass match
                frac_keep = max(0.0, 1.0 - rem / w)
                mask[idx, k] = frac_keep
                actual_total += rem
                rem = 0.0
                break
    return mask, target_total, actual_total


def classify_branch(intact_iia: float, delta_acc_c: float, cut_acc_c: float, delta_iia: float) -> str:
    if intact_iia >= 0.85:
        return "Already_Clean_Bridge"
    if delta_acc_c <= -0.10 or cut_acc_c < 0.90:
        return "Type_I_NoBridge_DirectRecompute"
    if cut_acc_c >= 0.90 and delta_iia >= 0.15:
        return "Type_II_LatentBridge_BypassInterference"
    return "Type_III_Partial_or_Mixed"


def _eval_one_seed(seed: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    ckpt = BASE_DIR / f"bridge_s{seed}.pt"
    assert ckpt.exists(), f"Missing baseline checkpoint: {ckpt}"
    x, y = make_data_83b("bridge", seed)
    net = GeoNetMultiPort(n_elem=48, d_hidden=20, t_mp=6, n_in=4, n_out=3)
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))

    # Gate 2: identity verification (kin_mask=ones == net(x))
    with torch.no_grad():
        lg_raw = net(x)
        lg_m, states = run_net_masked(net, x, kin_mask=torch.ones(net.N, net.n_in))
        id_diff = float((lg_raw - lg_m).abs().max().item())
        assert id_diff < 1e-5, f"Identity gate failed: {id_diff}"

        K, Kin, Kout = net.couplings()
        Kin_norm = Kin / (Kin.sum(0, keepdim=True) + 1e-6)
        pos = net.pos.detach()
        vor_lbl = torch.cdist(pos, net.qout).argmin(1)

    # 1. Zero-Supervision Functional Identification (`func_cka_auto`) vs 6-perm `func_cka_wkm`
    p4_auto = func_cka_auto_partition(net, x, states=states)
    raw_c = p4_auto["raw_clusters"]
    auto_lbl = p4_auto["role_labels"]

    iia_auto = iia_decomposed(net, x, y, [auto_lbl == r for r in range(3)])
    iia_wkm_best, best_perm = best_assignment_decomposed(net, x, y, [raw_c == r for r in range(3)])
    exact_perm_match = (p4_auto["auto_perm"] == best_perm)

    # 2. Plan A: Inference-Time Bypass Cut for BOTH `voronoi` and `func_cka_auto`
    part_results = {}
    for pname, plbl in (("voronoi", vor_lbl), ("func_cka_auto", auto_lbl)):
        masks = [plbl == r for r in range(3)]
        mask_C = masks[2]

        # Cond 0: Intact
        acc_intact = eval_acc(net, x, y, kin_mask=None)
        iia_intact = iia_decomposed(net, x, y, masks, kin_mask=None)

        # Branch leakage mass into C
        leak_A = float(Kin_norm[mask_C, 0:2].sum().item()) / 2.0  # mean per A input port
        leak_B = float(Kin_norm[mask_C, 2:4].sum().item()) / 2.0  # mean per B input port
        leak_all = float(Kin_norm[mask_C, :].sum().item())        # total across 4 ports (max 4.0)

        # Cond 1: Cut-All-to-C (u[:, mask_C, :] = 0)
        km_all = torch.ones((net.N, net.n_in), dtype=torch.float32)
        km_all[mask_C, :] = 0.0
        acc_cut_all = eval_acc(net, x, y, kin_mask=km_all)
        iia_cut_all = iia_decomposed(net, x, y, masks, kin_mask=km_all)

        # Cond 2A: Cut-A-to-C (ports 0, 1)
        km_A = torch.ones((net.N, net.n_in), dtype=torch.float32)
        km_A[mask_C, 0:2] = 0.0
        acc_cut_A = eval_acc(net, x, y, kin_mask=km_A)
        iia_cut_A = iia_decomposed(net, x, y, masks, kin_mask=km_A)

        # Cond 2B: Cut-B-to-C (ports 2, 3)
        km_B = torch.ones((net.N, net.n_in), dtype=torch.float32)
        km_B[mask_C, 2:4] = 0.0
        acc_cut_B = eval_acc(net, x, y, kin_mask=km_B)
        iia_cut_B = iia_decomposed(net, x, y, masks, kin_mask=km_B)

        # Cond 3: Mass-Matched Random Non-C Cut (10 trials)
        rand_accs = []
        max_mass_err = 0.0
        for tr in range(10):
            km_r, tgt_m, act_m = build_mass_matched_random_nonC_mask(Kin_norm, mask_C, trial_seed=300 + tr)
            max_mass_err = max(max_mass_err, abs(tgt_m - act_m))
            rand_accs.append(eval_acc(net, x, y, kin_mask=km_r))
        acc_rand_mean = [float(np.mean([a[o] for a in rand_accs])) for o in range(3)]

        # Branch-level causal classification (Role A under Cut-A-to-C & Cut-All-to-C; Role B under Cut-B-to-C & Cut-All-to-C)
        bA_intact = iia_intact["joint"][0]
        bA_cutA_iia = iia_cut_A["joint"][0]
        bA_cutAll_iia = iia_cut_all["joint"][0]
        bA_dAccC = acc_cut_A[2] - acc_intact[2]
        bA_class = classify_branch(bA_intact, bA_dAccC, acc_cut_A[2], bA_cutA_iia - bA_intact)

        bB_intact = iia_intact["joint"][1]
        bB_cutB_iia = iia_cut_B["joint"][1]
        bB_cutAll_iia = iia_cut_all["joint"][1]
        bB_dAccC = acc_cut_B[2] - acc_intact[2]
        bB_class = classify_branch(bB_intact, bB_dAccC, acc_cut_B[2], bB_cutB_iia - bB_intact)

        part_results[pname] = {
            "sizes_ABC": [int(m.sum().item()) for m in masks],
            "leak_A_mean_port": round(leak_A, 4),
            "leak_B_mean_port": round(leak_B, 4),
            "leak_all_total_mass": round(leak_all, 4),
            "mass_match_max_err": round(max_mass_err, 7),
            "intact": {"acc": acc_intact, "iia": iia_intact},
            "cut_all_to_C": {
                "acc": acc_cut_all,
                "delta_acc_C": round(acc_cut_all[2] - acc_intact[2], 5),
                "iia": iia_cut_all,
            },
            "cut_A_to_C": {
                "acc": acc_cut_A,
                "delta_acc_C": round(bA_dAccC, 5),
                "roleA_iia_intact": round(bA_intact, 5),
                "roleA_iia_cutA": round(bA_cutA_iia, 5),
                "roleA_iia_cutAll": round(bA_cutAll_iia, 5),
                "delta_roleA_iia_cutA": round(bA_cutA_iia - bA_intact, 5),
                "delta_roleA_iia_cutAll": round(bA_cutAll_iia - bA_intact, 5),
                "classification": bA_class,
            },
            "cut_B_to_C": {
                "acc": acc_cut_B,
                "delta_acc_C": round(bB_dAccC, 5),
                "roleB_iia_intact": round(bB_intact, 5),
                "roleB_iia_cutB": round(bB_cutB_iia, 5),
                "roleB_iia_cutAll": round(bB_cutAll_iia, 5),
                "delta_roleB_iia_cutB": round(bB_cutB_iia - bB_intact, 5),
                "delta_roleB_iia_cutAll": round(bB_cutAll_iia - bB_intact, 5),
                "classification": bB_class,
            },
            "random_nonC_mass_matched": {
                "acc_mean": acc_rand_mean,
                "delta_acc_C": round(acc_rand_mean[2] - acc_intact[2], 5),
            },
        }

    el = time.perf_counter() - t0
    v = part_results["voronoi"]
    print(
        f"[Stage1 s{seed}] ({el:.1f}s) auto={iia_auto['macro']:.3f} vs best6={iia_wkm_best['macro']:.3f} (permMatch={exact_perm_match}) | "
        f"VOR CutAll dAccC={v['cut_all_to_C']['delta_acc_C']:+.3f} vs Rand={v['random_nonC_mass_matched']['delta_acc_C']:+.3f} | "
        f"A(leak={v['leak_A_mean_port']:.2f} dAccC={v['cut_A_to_C']['delta_acc_C']:+.2f} IIA:{v['cut_A_to_C']['roleA_iia_intact']:.2f}->{v['cut_A_to_C']['roleA_iia_cutA']:.2f} [{v['cut_A_to_C']['classification']}]) | "
        f"B(leak={v['leak_B_mean_port']:.2f} dAccC={v['cut_B_to_C']['delta_acc_C']:+.2f} IIA:{v['cut_B_to_C']['roleB_iia_intact']:.2f}->{v['cut_B_to_C']['roleB_iia_cutB']:.2f} [{v['cut_B_to_C']['classification']}])",
        flush=True,
    )
    return {
        "seed": seed,
        "identity_max_diff": id_diff,
        "func_cka_auto_meta": {
            "auto_perm": p4_auto["auto_perm"],
            "best6_perm": best_perm,
            "exact_perm_match": exact_perm_match,
            "kout_diag_purity": p4_auto["kout_diag_purity"],
            "kout_mass_matrix": p4_auto["kout_mass_matrix"],
            "sizes_ABC": p4_auto["sizes_ABC"],
        },
        "func_cka_auto_iia": iia_auto,
        "func_cka_wkm_best6_iia": iia_wkm_best,
        "partitions": part_results,
    }


def main():
    t0 = time.perf_counter()
    print("=== Stage 1: Zero-Supervision func_cka_auto + Plan A Causal Bypass Cut (10 seeds 110-119) ===", flush=True)
    with ProcessPoolExecutor(max_workers=2) as ex:
        recs = list(ex.map(_eval_one_seed, SEEDS_10))

    # Aggregate Zero-Supervision check
    auto_macro = [r["func_cka_auto_iia"]["macro"] for r in recs]
    best6_macro = [r["func_cka_wkm_best6_iia"]["macro"] for r in recs]
    n_perm_match = sum(1 for r in recs if r["func_cka_auto_meta"]["exact_perm_match"])

    # Aggregate causal bypass cut across voronoi and func_cka_auto
    part_summary = {}
    for pname in ("voronoi", "func_cka_auto"):
        cut_all_dC = [r["partitions"][pname]["cut_all_to_C"]["delta_acc_C"] for r in recs]
        rand_dC = [r["partitions"][pname]["random_nonC_mass_matched"]["delta_acc_C"] for r in recs]
        cut_all_macro_iia = [r["partitions"][pname]["cut_all_to_C"]["iia"]["macro"] for r in recs]
        intact_macro_iia = [r["partitions"][pname]["intact"]["iia"]["macro"] for r in recs]

        # Collect all 20 branches (10 seeds x {A, B})
        branches = []
        for r in recs:
            p = r["partitions"][pname]
            branches.append({
                "seed": r["seed"], "branch": "A",
                "leak": p["leak_A_mean_port"],
                "intact_iia": p["cut_A_to_C"]["roleA_iia_intact"],
                "cut_branch_iia": p["cut_A_to_C"]["roleA_iia_cutA"],
                "cut_all_iia": p["cut_A_to_C"]["roleA_iia_cutAll"],
                "delta_acc_C": p["cut_A_to_C"]["delta_acc_C"],
                "cut_acc_C": p["cut_A_to_C"]["acc"][2],
                "classification": p["cut_A_to_C"]["classification"],
            })
            branches.append({
                "seed": r["seed"], "branch": "B",
                "leak": p["leak_B_mean_port"],
                "intact_iia": p["cut_B_to_C"]["roleB_iia_intact"],
                "cut_branch_iia": p["cut_B_to_C"]["roleB_iia_cutB"],
                "cut_all_iia": p["cut_B_to_C"]["roleB_iia_cutAll"],
                "delta_acc_C": p["cut_B_to_C"]["delta_acc_C"],
                "cut_acc_C": p["cut_B_to_C"]["acc"][2],
                "classification": p["cut_B_to_C"]["classification"],
            })

        # Baseline failed 6 branches (defined by voronoi intact IIA < 0.85 on baseline)
        failed_keys = {(110, "B"), (112, "A"), (117, "A"), (118, "A"), (118, "B"), (119, "A")}
        b_fail = [b for b in branches if (b["seed"], b["branch"]) in failed_keys]
        b_succ = [b for b in branches if (b["seed"], b["branch"]) not in failed_keys]

        leaks = [b["leak"] for b in branches]
        abs_drop_c = [-b["delta_acc_C"] for b in branches]

        part_summary[pname] = {
            "cut_all_delta_acc_C": mean_sd(cut_all_dC),
            "rand_nonC_delta_acc_C": mean_sd(rand_dC),
            "wilcoxon_cut_all_vs_rand_dAccC": paired_wilcoxon(cut_all_dC, rand_dC),
            "intact_macro_iia": mean_sd(intact_macro_iia),
            "cut_all_macro_iia": mean_sd(cut_all_macro_iia),
            "wilcoxon_cut_all_vs_intact_iia": paired_wilcoxon(cut_all_macro_iia, intact_macro_iia),
            "failed6_delta_acc_C": mean_sd([b["delta_acc_C"] for b in b_fail]),
            "succeeded14_delta_acc_C": mean_sd([b["delta_acc_C"] for b in b_succ]),
            "mwu_failed6_vs_succ14_dAccC": mannwhitney_test(
                [b["delta_acc_C"] for b in b_fail],
                [b["delta_acc_C"] for b in b_succ],
            ),
            "spearman_leak_vs_dropC": spearman_corr(leaks, abs_drop_c),
            "failed6_branches": b_fail,
            "all20_branches": branches,
        }

    out = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "zero_supervision_check": {
            "func_cka_auto_macro": mean_sd(auto_macro),
            "func_cka_wkm_best6_macro": mean_sd(best6_macro),
            "exact_perm_matches": f"{n_perm_match}/10",
            "wilcoxon_auto_vs_best6": paired_wilcoxon(auto_macro, best6_macro),
            "auto_by_role": {
                rname: mean_sd([r["func_cka_auto_iia"]["joint"][idx] for r in recs])
                for idx, rname in enumerate(("A", "B", "C"))
            },
            "best6_by_role": {
                rname: mean_sd([r["func_cka_wkm_best6_iia"]["joint"][idx] for r in recs])
                for idx, rname in enumerate(("A", "B", "C"))
            },
        },
        "causal_cut_summary": part_summary,
        "records": recs,
    }
    fsync_write_json(OUT_DIR / "stage1_causal_cut.json", out)
    print(f"\n=== Stage 1 DONE in {out['elapsed_sec']:.1f}s ===", flush=True)
    print(f"func_cka_auto = {out['zero_supervision_check']['func_cka_auto_macro']['mean']:.3f} vs best6 = {out['zero_supervision_check']['func_cka_wkm_best6_macro']['mean']:.3f} (exact perm match: {n_perm_match}/10)")
    for pn in ("voronoi", "func_cka_auto"):
        ps = part_summary[pn]
        print(
            f"[{pn}] CutAll dAccC={ps['cut_all_delta_acc_C']['mean']:+.3f} vs Rand={ps['rand_nonC_delta_acc_C']['mean']:+.3f} (p={ps['wilcoxon_cut_all_vs_rand_dAccC']['p_value']:.4f}) | "
            f"Failed6 dAccC={ps['failed6_delta_acc_C']['mean']:+.3f} vs Succ14={ps['succeeded14_delta_acc_C']['mean']:+.3f} (MWU p={ps['mwu_failed6_vs_succ14_dAccC']['p_value']:.5f}) | "
            f"Spearman(leak, dropC) rho={ps['spearman_leak_vs_dropC']['rho']:.3f} p={ps['spearman_leak_vs_dropC']['p_value']:.5f}"
        )


if __name__ == "__main__":
    main()
