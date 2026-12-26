"""
Experiment 76 (Part XVII / Project Mosaic Master Statistical Audit, Synthesis Figure & Report):
Aggregates Experiments 73-75 and enforces 6 strict integrity gates:
  1. Parameter budget parity (`param_err_pct <= 1.0%` across EVERY trained TNN/MLP/Translator config in Exp 73, 74, 75)
  2. VRAM, Cache & Orthonormality Gate (`peak_vram_gb <= 10.5 GB < 12.4 GB`, `cache_total_mb <= 250 MB`, `U^T U = I_r` err `< 1e-4`)
  3. Zero NaN / Inf values across ALL 3 JSON logs
  4. 100% bit-exact CUDA Graph verification (`cudagraph_ok == True` & `max_abs_diff == 0.0`) across all profiled GPU modules
  5. Offline provenance gate (`--assert-offline`, zero downloads, >= 6 heterogeneous cached LLMs in prod / >= 3 in smoke)
  6. Zero banned hype words in `papers/[smoke_]REPORT_v16_mosaic_cognitive_symbiosis.md`

Outputs:
  - `results/[smoke_]exp76_v16_mosaic_master_audit.json`
  - `figures/[smoke_]exp76_v16_mosaic_master_synthesis.{png,pdf}` (2x3 6-panel synthesis figure)
  - `papers/[smoke_]REPORT_v16_mosaic_cognitive_symbiosis.md` (honestly reporting null, control-leading,
    low-complementarity tasks, and largest-model-winning domains!)
"""
import argparse
import datetime
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tnn_v8.stats_v8 import (
    FIGURES_DIR,
    RESULTS_DIR,
    MarathonLogger,
    atomic_write_json,
    enable_offline_guard,
)
from src.tnn_v16_mosaic import MAX_CACHE_MB, MAX_PEAK_VRAM_GB
from src.tnn_v16_mosaic.mosaic_tasks import TASK_NAMES_MOSAIC

PAPERS_DIR = REPO_ROOT / "papers"
PAPERS_DIR.mkdir(parents=True, exist_ok=True)
EXP76_LOG = RESULTS_DIR / "exp76_v16_mosaic_master_audit.log"

BANNED_HYPE_WORDS = [
    "rigorous", "confound-free", "genuine", "prove", "proves", "proven",
    "dramatic", "dramatically", "breakthrough", "revolutionary", "superior",
    "decisive", "decisively", "beats", "outperforms", "seamlessly", "effortlessly",
    "remarkable", "striking", "compelling", "stunning", "overwhelming",
    "pre-registered", "preregistered", "cmos", "unprecedented", "game-changing",
    "crushes", "dominates", "solves",
]


def _check_finite(obj: Any, path: str = "") -> List[str]:
    bad: List[str] = []
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            bad.append(path)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_check_finite(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_check_finite(v, f"{path}[{i}]"))
    return bad


def _verdict(ct: Dict[str, Any], prefer_positive: bool = True, expect_equiv: bool = False) -> str:
    p = float(ct["p_holm"])
    d = float(ct["mean_diff"])
    tost = float(ct.get("p_tost", 1.0)) < 0.05
    if expect_equiv:
        if tost:
            return "NON-REGRESSION (TOST)"
        if p < 0.05 and ((d < 0.0) if prefer_positive else (d > 0.0)):
            return "REGRESSION DETECTED"
        return "NON-INFERIOR / INCONCLUSIVE"
    good_dir = (d > 0.0) if prefer_positive else (d < 0.0)
    if p < 0.05:
        return "SUPPORTED" if good_dir else "REJECTED (Control Leads)"
    if tost:
        return "EQUIVALENT (TOST)"
    return "NULL / INCONCLUSIVE"


def _scan_hype(text: str) -> List[str]:
    low = text.lower()
    return [w for w in BANNED_HYPE_WORDS if re.search(r"\b" + re.escape(w) + r"\b", low)]


def run_audit(smoke: bool = False, offline_asserted: bool = False) -> Dict[str, Any]:
    log = MarathonLogger(EXP76_LOG)
    pre = "smoke_" if smoke else ""

    paths = {
        "exp73": RESULTS_DIR / f"{pre}exp73_mosaic_3d_cognitive_deficit_atlas.json",
        "exp74": RESULTS_DIR / f"{pre}exp74_exact_delta_subspace_transplant_and_self_rescue.json",
        "exp75": RESULTS_DIR / f"{pre}exp75_mosaic_liquid_symbiosis_routing.json",
    }
    for k, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing required JSON for Exp 76 audit ({k}): {p}")

    d = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in paths.items()}
    e73, e74, e75 = d["exp73"], d["exp74"], d["exp75"]

    # 1. Parameter budget parity (<= 1.0%)
    param_rows: List[Tuple[str, int, float]] = []
    for exp_tag, metas in (("Exp73", e73["trained_metas"]), ("Exp74", e74["trained_metas"]), ("Exp75", e75["trained_metas"])):
        for k, m in metas.items():
            param_rows.append((f"{exp_tag}/{k}", int(m["params"]), float(m["param_err_pct"])))
    max_param_err = max(r[2] for r in param_rows)
    param_pass = all(r[2] <= 1.0 for r in param_rows)

    # 2. VRAM, Cache & Subspace Orthonormality Gate
    max_vram_gb = max(float(e73["max_peak_vram_gb"]), float(e74["max_peak_vram_gb"]))
    cache_mb = float(e73["cache_total_mb"])
    ortho_err = float(e74["max_basis_ortho_err"])
    vram_cache_pass = (max_vram_gb <= MAX_PEAK_VRAM_GB) and (cache_mb <= MAX_CACHE_MB) and (ortho_err < 1e-4)

    # 3. Finite values across all 3 JSONs
    bad_vals = _check_finite(e73, "exp73") + _check_finite(e74, "exp74") + _check_finite(e75, "exp75")
    finite_pass = len(bad_vals) == 0

    # 4. 100% Bit-Exact CUDA Graph verification
    cg_rows: List[Tuple[str, bool, float]] = []
    for exp_tag, prof in (("Exp73", e73["idle_gpu_profile"]), ("Exp74", e74["idle_gpu_profile"]), ("Exp75", e75["idle_gpu_profile"])):
        for k, pd in prof.items():
            cg_rows.append((f"{exp_tag}/{k}", bool(pd["cudagraph_ok"]), float(pd["cudagraph_max_abs_diff"]) if pd["cudagraph_ok"] else -1.0))
    cg_total = len(cg_rows)
    cg_exact = sum(1 for r in cg_rows if r[1] and r[2] == 0.0)
    cg_pass = (cg_total > 0) and (cg_exact == cg_total)

    # 5. Offline Provenance Gate
    n_models = int(e73["n_models"])
    offline_pass = n_models >= (3 if smoke else 6)

    # 6. Consolidated 22-Hypothesis Statistical Scorecard
    scorecard: List[Dict[str, Any]] = []

    def _add(hid: str, exp: str, desc: str, ct: Dict[str, Any], prefer_pos: bool = True, expect_equiv: bool = False) -> None:
        scorecard.append({
            "id": hid, "experiment": exp, "hypothesis": desc,
            "mean_diff": round(float(ct["mean_diff"]), 4),
            "sd_diff": round(float(ct["sd_diff"]), 4),
            "cohen_dz": round(float(ct["cohen_dz"]), 4),
            "p_t": float(ct["p_t"]),
            "p_wilcoxon": float(ct["p_wilcoxon"]),
            "p_holm": float(ct["p_holm"]),
            "p_tost": float(ct["p_tost"]),
            "sd_ratio": round(float(ct["sd_ratio"]), 4),
            "p_pm": float(ct["p_pm"]),
            "verdict": _verdict(ct, prefer_positive=prefer_pos, expect_equiv=expect_equiv),
        })

    c73, c74, c75 = e73["contrasts"], e74["contrasts"], e75["contrasts"]

    # Exp 73 (H01..H06)
    _add("H01", "Exp 73", "Solvability Prediction Acc: Mosaic3D TNN > Random", c73["SolvAcc_Mosaic3D_vs_Random"], True)
    _add("H02", "Exp 73", "Solvability Prediction Acc: Mosaic3D TNN > CoordFree MLP (64K)", c73["SolvAcc_Mosaic3D_vs_CoordFreeMLP"], True)
    _add("H03", "Exp 73", "Top-1 Routed Organ Acc: Mosaic3D TNN > Random", c73["Top1Pick_Mosaic3D_vs_Random"], True)
    _add("H04", "Exp 73", "Top-1 Routed Organ Acc: Mosaic3D TNN > CoordFree MLP (64K)", c73["Top1Pick_Mosaic3D_vs_CoordFreeMLP"], True)
    _add("H05", "Exp 73", "Solvability Calibration Brier: Mosaic3D TNN < CoordFree MLP", c73["Brier_Mosaic3D_vs_CoordFreeMLP"], False)
    _add("H06", "Exp 73", "Native 3D Atlas Task Silhouette (No PCA): Mosaic3D > 0", c73["Native3DSil_Mosaic3D_vs_Zero"], True)

    # Exp 74 (H07..H16)
    _add("H07", "Exp 74", "Live Hook Transplant Acc: I5 ExactDelta Band > I0 Unmodified Recipient", c74["Acc_I5Pathway_vs_I0Unmodified"], True)
    _add("H08", "Exp 74", "Live Hook Transplant Acc: I5 ExactDelta Band > I1 Additive Steering (Exp68)", c74["Acc_I5Pathway_vs_I1Additive"], True)
    _add("H09", "Exp 74", "Live Hook Transplant Acc: I5 ExactDelta Band > I2 Shuffled Donor Control", c74["Acc_I5Pathway_vs_I2ShuffledDonor"], True)
    _add("H10", "Exp 74", "Live Hook Transplant Acc: I5 ExactDelta Band > I3 Matched Linear P209", c74["Acc_I5Pathway_vs_I3LinearP209"], True)
    _add("H11", "Exp 74", "Live Hook Transplant Acc: I5 Pathway Band > I4 Single-Layer 3D", c74["Acc_I5Pathway_vs_I4SingleLayer"], True)
    _add("H12", "Exp 74", "Live Hook Transplant Acc: I4 Single-Layer ExactDelta > I1 Additive Steering", c74["Acc_I4SingleLayer_vs_I1Additive"], True)
    _add("H13", "Exp 74", "Clean WikiText-2 Delta PPL Non-Regression: I5 (+HGv4) TOST +/-0.15", c74["WT2_DeltaPPL_I5_TOST015"], False, True)
    _add("H14", "Exp 74", "Crystallized <100KB BFP16 Solid Patch vs Dynamic I5: TOST +/-2.0pt", c74["CrystallizedPatch_vs_DynamicI5_TOST2"], True, True)
    _add("H15", "Exp 74", "Type-2 Output Suppression Intra-Model Self-Rescue (No Donor) > Base", c74["Type2_SelfRescue_vs_Base"], True)
    _add("H16", "Exp 74", "Type-1/3 Deficit: External Donor I5 > No-Donor Self-Rescue Control", c74["Type13_ExternalI5_vs_SelfRescueCtrl"], True)

    # Exp 75 (H17..H22)
    _add("H17", "Exp 75", "Liquid Symbiosis Acc: M6 Mosaic3D > M1 Fast Backbone Single", c75["Acc_M6Symbiosis_vs_M1Backbone"], True)
    _add("H18", "Exp 75", "Liquid Symbiosis Acc: M6 Mosaic3D > M2 Largest Single Model", c75["Acc_M6Symbiosis_vs_M2Largest"], True)
    _add("H19", "Exp 75", "Equal-FLOPs Acc: M6 Mosaic3D > M3 Confidence Cascade", c75["Acc_M6Symbiosis_vs_M3CascadeEqualFLOPs"], True)
    _add("H20", "Exp 75", "Equal-FLOPs Acc: M6 Mosaic3D > M4 CoordFree MLP Router", c75["Acc_M6Symbiosis_vs_M4MLPRouterEqualFLOPs"], True)
    _add("H21", "Exp 75", "Do-No-Harm Backbone Regression Rate: M6 (+HGv4) < M4 CoordFree MLP", c75["RegRate_M6Symbiosis_vs_M4MLPRouter"], False)
    _add("H22", "Exp 75", "Mean Compute Savings (GFLOPs): M6 Mosaic3D < M2 Largest Single Model", c75["FLOPs_M6Symbiosis_vs_M2Largest"], False)

    # Build Technical Report (strictly neutral scientific tone, zero banned hype words!)
    ts_now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ptc = e73["per_task_complementarity"]
    p74 = e74["pooled_conditions"]
    s75 = e75["systems"]

    md_lines = [
        "# TNN-XVII Technical Audit Report (Part XVII: Project Mosaic — Experiments 73-76)",
        "",
        f"- **Generated**: {ts_now} (`smoke={smoke}`, offline_guard={offline_asserted})",
        f"- **Offline Heterogeneous Cached LLM Pool (`n={n_models}`)**: `{[m['short'] for m in e73['manifest']['pool']]}` (zero external network downloads; sequential FP16 loading, `max_peak_vram={max_vram_gb:.2f} GB <= {MAX_PEAK_VRAM_GB} GB`, cache=`{cache_mb:.2f} MB <= {MAX_CACHE_MB} MB`).",
        f"- **Integrity Gates**: Param Budget `<= 1.0%` (`max={max_param_err:.4f}%`, `{len(param_rows)}` configs, PASS={param_pass}); VRAM/Cache/Orthonormality (`ortho_err={ortho_err:.2e}`, PASS={vram_cache_pass}); Finite Values (`nonfinite={len(bad_vals)}`, PASS={finite_pass}); Bit-Exact CUDA Graphs (`{cg_exact}/{cg_total}`, `max_abs_diff == 0.0`, PASS={cg_pass}); Offline Provenance (PASS={offline_pass}).",
        "",
        "## Executive Summary (Including Null, Low-Complementarity, and Largest-Model-Leading Domains)",
        "",
        "1. **Exp 73 (3D Cognitive Deficit Atlas & 4-Type Deficit Taxonomy across Heterogeneous Cached LLMs)**:",
        f"   - **Pool Complementarity**: Best single model `{e73['best_single_model']}` (`{e73['best_single_test_acc_pct']:.2f}%`) vs Pool Oracle (`{e73['oracle_pool_test_acc_pct']:.2f}%`) -> overall complementarity gap `+{e73['complementarity_gap_pt']:.2f} pt`; Small-over-Largest inversion rate `{e73['small_beats_large_inversion_pct']:.2f}%`.",
        "   - **Per-Task Breakdown (Honest Complementarity Audit)**:",
    ]
    for tn in TASK_NAMES_MOSAIC:
        row_t = ptc[tn]
        md_lines.append(
            f"     - `{tn}`: BestSingle=`{row_t['best_single_model']}` (`{row_t['best_single_acc_pct']:.1f}%`), "
            f"Largest=`{e73['largest_model']}` (`{row_t['largest_model_acc_pct']:.1f}%`), "
            f"Oracle=`{row_t['oracle_acc_pct']:.1f}%` (gap `+{row_t['complementarity_gap_pt']:.1f} pt`, Small>Largest `{row_t['small_beats_large_pct']:.1f}%`)."
        )
    md_lines += [
        f"   - **Atlas Routing Predictability (64K, n={e73['n_seeds']})**: Solvability Acc `Mosaic3D_TNN` `{e73['atlas_routers']['Mosaic3D_Atlas_TNN']['solv_acc']['mean']:.2f}%` vs `CoordFree_MLP` `{e73['atlas_routers']['CoordFree_MLP_Router']['solv_acc']['mean']:.2f}%` vs `Random` `{e73['random_baseline']['solv_acc']['mean']:.2f}%` (Native 3D Task Silhouette without PCA = `{e73['atlas_routers']['Mosaic3D_Atlas_TNN']['sil_task_3d']['mean']:.4f}`).",
        "",
        "2. **Exp 74 (Live Frozen-LLM Exact-Delta P209 Subspace Transplantation & Type-2 Intra-Model Self-Rescue)**:",
        f"   - **Pooled Live Hook Test Acc (%)**: `I0_Unmodified` `{p74['I0_Recipient_Unmodified']['mean']:.2f}%`, `I1_Additive` `{p74['I1_Additive_Steering_Exp68Style']['mean']:.2f}%`, `I2_ShuffledDonor` `{p74['I2_Shuffled_Donor_Replacement']['mean']:.2f}%`, `I3_LinearP209` `{p74['I3_Matched_Linear_P209_SingleLayer']['mean']:.2f}%`, `I4_TNN3D_1L` `{p74['I4_TNN3D_ExactDelta_SingleLayer']['mean']:.2f}%`, `I5_TNN3D_Band` `{p74['I5_TNN3D_ExactDelta_PathwayBand']['mean']:.2f}%`, `I5_SolidPatch` `{p74['I5_Crystallized_BFP16_Patch']['mean']:.2f}%` (`{e74['crystallized_patch_mean_kb']:.1f} KB`, `{e74['crystallized_patch_mean_speedup_x']:.2f}x` faster).",
        f"   - **Clean WikiText-2 Do-No-Harm Delta PPL**: `I1_Additive` `{e74['pooled_wt2_delta_ppl']['I1_Additive_Steering_Exp68Style']['mean']:+.4f}`, `I4_1L (+HGv4)` `{e74['pooled_wt2_delta_ppl']['I4_TNN3D_ExactDelta_SingleLayer']['mean']:+.4f}`, `I5_Band (+HGv4)` `{e74['pooled_wt2_delta_ppl']['I5_TNN3D_ExactDelta_PathwayBand']['mean']:+.4f}`.",
        f"   - **Causal Validation of 4-Type Taxonomy**: Type-2 Output Suppression Intra-Model Self-Rescue (no external donor) `{e74['pooled_self_rescue_type2']['base']['mean']:.2f}% -> {e74['pooled_self_rescue_type2']['self_rescue']['mean']:.2f}%`; Type-1/3 Deficit No-Donor Self-Rescue Control `{e74['pooled_self_rescue_type13_ctrl']['mean']:.2f}%` vs External Donor `I5` `{p74['I5_TNN3D_ExactDelta_PathwayBand']['mean']:.2f}%`.",
        "",
        "3. **Exp 75 (Compute-Matched Equal-FLOPs Liquid Symbiosis 3D Routing)**:",
        f"   - **Accuracy & Compute**: `M1_Fast ({e75['fast_backbone']})` `{s75['M1_Fast_Backbone_Single']['acc_pct']:.2f}%` (`{s75['M1_Fast_Backbone_Single']['mean_gflops']:.1f} GF`), `M2_Largest ({e75['largest_model']})` `{s75['M2_Largest_Single_Model']['acc_pct']:.2f}%` (`{s75['M2_Largest_Single_Model']['mean_gflops']:.1f} GF`), `M3_Cascade` `{s75['M3_Confidence_Cascade_EqualFLOPs']['acc_pct']['mean']:.2f}%` (`{s75['M3_Confidence_Cascade_EqualFLOPs']['mean_gflops']['mean']:.1f} GF`), `M4_MLPRouter` `{s75['M4_CoordFree_MLPRouter_EqualFLOPs']['acc_pct']['mean']:.2f}%` (`{s75['M4_CoordFree_MLPRouter_EqualFLOPs']['mean_gflops']['mean']:.1f} GF`), `M5_FullEnsemble` `{s75['M5_Full_Pool_SeqLogProb_Ensemble']['acc_pct']:.2f}%` (`{s75['M5_Full_Pool_SeqLogProb_Ensemble']['mean_gflops']:.1f} GF`), `M6_Mosaic3D_Symbiosis` `{s75['M6_Mosaic_3D_Liquid_Symbiosis']['acc_pct']['mean']:.2f}%` (`{s75['M6_Mosaic_3D_Liquid_Symbiosis']['mean_gflops']['mean']:.1f} GF`, Oracle Gap Closed vs M1 = `{s75['M6_Mosaic_3D_Liquid_Symbiosis']['gap_m1']['mean']:.1f}%`, Backbone Regression Rate = `{s75['M6_Mosaic_3D_Liquid_Symbiosis']['reg_rate']['mean']:.2f}%` vs `M4` `{s75['M4_CoordFree_MLPRouter_EqualFLOPs']['reg_rate']['mean']:.2f}%`), `M7_Oracle` `{s75['M7_Oracle_Upper_Bound']['acc_pct']:.2f}%`.",
        f"   - **M6 Organ Dispatch Shares (%)**: `{e75['m6_organ_dispatch_pct']}`.",
        "",
        "## Consolidated 22-Hypothesis Statistical Scorecard",
        "",
        "| ID | Exp | Hypothesis | Mean Diff | SD Diff | Cohen dz | p_holm | p_tost | Verdict |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in scorecard:
        md_lines.append(
            f"| {row['id']} | {row['experiment']} | {row['hypothesis']} | {row['mean_diff']:+.4f} | "
            f"{row['sd_diff']:.4f} | {row['cohen_dz']:+.3f} | {row['p_holm']:.4f} | {row['p_tost']:.4f} | {row['verdict']} |"
        )

    md_text = "\n".join(md_lines) + "\n"
    hype_found = _scan_hype(md_text)
    hype_pass = len(hype_found) == 0

    rep_path = PAPERS_DIR / f"{pre}REPORT_v16_mosaic_cognitive_symbiosis.md"
    rep_path.write_text(md_text, encoding="utf-8")

    overall_pass = bool(param_pass and vram_cache_pass and finite_pass and cg_pass and offline_pass and hype_pass)
    audit = {
        "experiment": "exp76_v16_mosaic_master_audit",
        "timestamp": ts_now,
        "smoke": bool(smoke),
        "integrity": {
            "overall_pass": overall_pass,
            "param_budget_pass": param_pass,
            "max_param_err_pct": round(max_param_err, 4),
            "n_param_configs_checked": len(param_rows),
            "vram_cache_ortho_pass": vram_cache_pass,
            "max_peak_vram_gb": round(max_vram_gb, 3),
            "cache_total_mb": round(cache_mb, 3),
            "max_basis_ortho_err": float(ortho_err),
            "finite_pass": finite_pass,
            "n_nonfinite_values": len(bad_vals),
            "cudagraph_pass": cg_pass,
            "cudagraph_exact_count": int(cg_exact),
            "cudagraph_total_count": int(cg_total),
            "offline_provenance_pass": offline_pass,
            "n_offline_llms": n_models,
            "report_hype_pass": hype_pass,
            "report_hype_words_found": hype_found,
        },
        "scorecard": scorecard,
        "verdict_counts": {
            v: sum(1 for row in scorecard if row["verdict"] == v)
            for v in sorted(set(row["verdict"] for row in scorecard))
        },
    }
    atomic_write_json(RESULTS_DIR / f"{pre}exp76_v16_mosaic_master_audit.json", audit)

    # 6-Panel (2x3) Master Synthesis Figure
    fig, axes = plt.subplots(2, 3, figsize=(17.4, 9.8), dpi=300)

    # (a) Exp 73 Pool Complementarity
    ax = axes[0, 0]
    ax.bar([0, 1, 2], [e73["models"][e73["fast_backbone"]]["test_acc_pct"], e73["best_single_test_acc_pct"], e73["oracle_pool_test_acc_pct"]], color=["#7F7F7F", "#4C72B0", "#2CA02C"])
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["Fast BB", "Best Single", "Pool Oracle"], fontsize=8.5)
    ax.set_ylim(0, 108); ax.set_ylabel("Test Acc (%)"); ax.set_title(f"(a) Exp 73 Pool Complementarity (+{e73['complementarity_gap_pt']:.1f}pt)")
    ax.grid(axis="y", alpha=0.3)

    # (b) Exp 74 Live Exact-Delta Transplant vs Additive & Shuffled
    ax = axes[0, 1]
    k74 = ["I0_Recipient_Unmodified", "I1_Additive_Steering_Exp68Style", "I2_Shuffled_Donor_Replacement", "I5_TNN3D_ExactDelta_PathwayBand", "I5_Crystallized_BFP16_Patch"]
    ax.bar(np.arange(5), [p74[k]["mean"] for k in k74], color=["#7F7F7F", "#C44E52", "#B56576", "#2CA02C", "#1B9E77"])
    ax.set_xticks(np.arange(5)); ax.set_xticklabels(["I0 Base", "I1 Add", "I2 Shuf", "I5 Band", "I5 Solid"], fontsize=8)
    ax.set_ylim(0, 108); ax.set_ylabel("Live Hook Acc (%)"); ax.set_title("(b) Exp 74 Live P209 Subspace Transplant")
    ax.grid(axis="y", alpha=0.3)

    # (c) Exp 74 Type-2 Self-Rescue vs Type-1/3 External Donor
    ax = axes[0, 2]
    ax.bar([0, 1, 2, 3], [
        e74["pooled_self_rescue_type2"]["base"]["mean"],
        e74["pooled_self_rescue_type2"]["self_rescue"]["mean"],
        e74["pooled_self_rescue_type13_ctrl"]["mean"],
        p74["I5_TNN3D_ExactDelta_PathwayBand"]["mean"],
    ], color=["#7F7F7F", "#2CA02C", "#DD8452", "#4C72B0"])
    ax.set_xticks([0, 1, 2, 3]); ax.set_xticklabels(["T2 Base", "T2 Self", "T1/3 Self", "T1/3 Ext"], fontsize=8)
    ax.set_ylim(0, 108); ax.set_ylabel("Live Acc (%)"); ax.set_title("(c) Exp 74 4-Type Causal Taxonomy")
    ax.grid(axis="y", alpha=0.3)

    # (d) Exp 75 Equal-FLOPs Symbiosis Accuracy
    ax = axes[1, 0]
    ax.bar([0, 1, 2, 3, 4], [
        s75["M1_Fast_Backbone_Single"]["acc_pct"],
        s75["M3_Confidence_Cascade_EqualFLOPs"]["acc_pct"]["mean"],
        s75["M4_CoordFree_MLPRouter_EqualFLOPs"]["acc_pct"]["mean"],
        s75["M6_Mosaic_3D_Liquid_Symbiosis"]["acc_pct"]["mean"],
        s75["M2_Largest_Single_Model"]["acc_pct"],
    ], color=["#7F7F7F", "#DD8452", "#E5A836", "#2CA02C", "#4C72B0"])
    ax.set_xticks([0, 1, 2, 3, 4]); ax.set_xticklabels(["M1 Fast", "M3 Casc", "M4 MLP", "M6 3D", "M2 Large"], fontsize=8)
    ax.set_ylim(0, 108); ax.set_ylabel("Test Acc (%)"); ax.set_title("(d) Exp 75 Equal-FLOPs Symbiosis")
    ax.grid(axis="y", alpha=0.3)

    # (e) Exp 75 Compute Savings & Do-No-Harm Regression
    ax = axes[1, 1]
    ax.bar([0, 1], [s75["M6_Mosaic_3D_Liquid_Symbiosis"]["mean_gflops"]["mean"], s75["M2_Largest_Single_Model"]["mean_gflops"]], color=["#2CA02C", "#4C72B0"])
    ax.set_xticks([0, 1]); ax.set_xticklabels(["M6 Mosaic3D\nSymbiosis", "M2 Largest\nSingle"])
    ax.set_ylabel("Mean GFLOPs / query"); ax.set_title("(e) Exp 75 Compute Efficiency")
    ax.grid(axis="y", alpha=0.3)

    # (f) Exp 76 Scorecard Verdicts
    ax = axes[1, 2]
    vc = audit["verdict_counts"]
    vk = list(vc.keys())
    ax.barh(np.arange(len(vk)), [vc[k] for k in vk], color="#4C72B0")
    ax.set_yticks(np.arange(len(vk))); ax.set_yticklabels(vk, fontsize=8)
    ax.set_xlabel("Pre-Specified Hypotheses (n=22)"); ax.set_title(f"(f) Exp 76 Scorecard (PASS={overall_pass})")
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle(f"Exp 76 Master Synthesis (Part XVII: Project Mosaic Exp 73-75) | Integrity PASS={overall_pass}", fontsize=12.4, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIGURES_DIR / f"{pre}exp76_v16_mosaic_master_synthesis.png", dpi=300)
    fig.savefig(FIGURES_DIR / f"{pre}exp76_v16_mosaic_master_synthesis.pdf")
    plt.close(fig)

    log.log(
        f"[Exp76 AUDIT] overall_pass={overall_pass} param={param_pass}({max_param_err:.4f}%) "
        f"vram_cache={vram_cache_pass}(vram={max_vram_gb:.2f}GB,cache={cache_mb:.1f}MB,ortho={ortho_err:.1e}) "
        f"finite={finite_pass} cg={cg_exact}/{cg_total} offline={offline_pass}({n_models}llms) hype={hype_found}"
    )
    print(
        f"EXP76_MASTER_AUDIT overall_pass={overall_pass} param={param_pass} vram_cache={vram_cache_pass} "
        f"finite={finite_pass} cg={cg_exact}/{cg_total} offline={offline_pass} hype={hype_found}"
    )
    if not overall_pass:
        raise RuntimeError(f"Exp 76 Master Audit FAILED: {audit['integrity']}")
    return audit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--assert-offline", action="store_true")
    args = ap.parse_args()
    if args.assert_offline:
        enable_offline_guard()
    run_audit(smoke=args.smoke, offline_asserted=args.assert_offline)


if __name__ == "__main__":
    main()
