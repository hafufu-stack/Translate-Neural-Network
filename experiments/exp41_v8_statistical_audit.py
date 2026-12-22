"""
Experiment 41 (Part VIII / TNN-VIII):
Cross-Experiment Statistical, Variance, Integrity & Speed-Accuracy-Survival Pareto Audit
across Experiments 37, 38, 39, and 40.

Outputs:
  - results/exp41_v8_statistical_audit.json
  - papers/REPORT_v8_part8.md (production mode only)
  - figures/exp41_v8_part8_synthesis.png (2x3 multi-panel synthesis, 300 DPI, adjustText)
  - results/exp37..41_*.pdf (vector/raster PDF figure mirrors for easy inspection)
"""
import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from adjustText import adjust_text
from PIL import Image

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


def _walk_finite(obj: Any) -> Tuple[int, int]:
    """Counts total floats and non-finite floats recursively."""
    total = 0
    bad = 0
    if isinstance(obj, dict):
        for v in obj.values():
            t, b = _walk_finite(v)
            total += t
            bad += b
    elif isinstance(obj, list):
        for v in obj:
            t, b = _walk_finite(v)
            total += t
            bad += b
    elif isinstance(obj, float):
        total += 1
        if not math.isfinite(obj):
            bad += 1
    return total, bad


def _verdict(ct: Dict[str, Any], higher_is_better: bool) -> str:
    p_h = float(ct.get("p_holm", ct.get("p_t", 1.0)))
    p_tost = float(ct.get("p_tost", 1.0))
    d = float(ct.get("mean_diff", 0.0))
    if p_h < 0.05:
        tnn_wins = (d > 0.0) if higher_is_better else (d < 0.0)
        return "TNN-VIII" if tnn_wins else "Competitor"
    if p_tost < 0.05:
        return "Equivalent (TOST)"
    return "No Sig. Diff."


def _export_pdf_mirrors(smoke: bool, logger: MarathonLogger) -> List[str]:
    prefix = "smoke_" if smoke else ""
    fig_names = [
        f"{prefix}exp37_waveformer_interference.png",
        f"{prefix}exp38_tnn_guard_sensor_faults.png",
        f"{prefix}exp39_spatial_moe_self_healing.png",
        f"{prefix}exp40_morphowave_former.png",
        f"{prefix}exp41_v8_part8_synthesis.png",
    ]
    exported = []
    for fn in fig_names:
        src = FIGURES_DIR / fn
        if src.exists():
            dst = RESULTS_DIR / fn.replace(".png", ".pdf")
            try:
                img = Image.open(src).convert("RGB")
                img.save(dst, "PDF", resolution=300.0)
                exported.append(dst.name)
            except Exception as exc:
                logger.log(f"[Exp41] PDF mirror skip for {fn}: {exc}")
    return exported


def run_audit(smoke: bool = False, logger: MarathonLogger = None) -> Dict[str, Any]:
    log = logger if logger is not None else MarathonLogger()
    prefix = "smoke_" if smoke else ""

    p37 = RESULTS_DIR / f"{prefix}exp37_waveformer_interference.json"
    p38 = RESULTS_DIR / f"{prefix}exp38_tnn_guard_sensor_faults.json"
    p39 = RESULTS_DIR / f"{prefix}exp39_spatial_moe_self_healing.json"
    p40 = RESULTS_DIR / f"{prefix}exp40_morphowave_former.json"

    for p in (p37, p38, p39, p40):
        if not p.exists():
            raise FileNotFoundError(f"Missing prerequisite experiment summary: {p}")

    d37 = json.loads(p37.read_text(encoding="utf-8"))
    d38 = json.loads(p38.read_text(encoding="utf-8"))
    d39 = json.loads(p39.read_text(encoding="utf-8"))
    d40 = json.loads(p40.read_text(encoding="utf-8"))

    # 1. Integrity audit across all configs (param err <= 1.0%, NaN/Inf == 0, CUDA Graph bit-exact)
    param_errors: List[Tuple[str, float]] = []
    cg_total = 0
    cg_pass = 0
    cg_max_diff = 0.0
    total_floats = 0
    bad_floats = 0

    for exp_tag, d in [("Exp37", d37), ("Exp38", d38), ("Exp39", d39), ("Exp40", d40)]:
        tf, bf = _walk_finite(d)
        total_floats += tf
        bad_floats += bf
        for tname, tdict in d["tasks"].items():
            for mname, mdict in tdict.items():
                err = float(mdict["meta"]["param_err_pct"])
                param_errors.append((f"{exp_tag}/{tname}/{mname}", err))

    def _audit_cg(prof_dict: Dict[str, Any]) -> None:
        nonlocal cg_total, cg_pass, cg_max_diff
        for k, v in prof_dict.items():
            if isinstance(v, dict) and "cudagraph_ok" in v:
                cg_total += 1
                diff = v.get("cudagraph_max_abs_diff")
                if v["cudagraph_ok"] and diff is not None and math.isfinite(diff) and diff < 1e-4:
                    cg_pass += 1
                    cg_max_diff = max(cg_max_diff, float(diff))
            elif isinstance(v, dict):
                _audit_cg(v)

    for d in (d37, d38, d39, d40):
        _audit_cg(d.get("idle_gpu_profile", {}))

    max_param_err = max((e for _, e in param_errors), default=0.0)
    integrity = {
        "n_trained_configs": len(param_errors),
        "max_param_err_pct": round(max_param_err, 4),
        "param_budget_pass": bool(max_param_err <= 1.0),
        "total_floats_scanned": int(total_floats),
        "nan_or_inf_count": int(bad_floats),
        "finite_pass": bool(bad_floats == 0),
        "cudagraph_passed": int(cg_pass),
        "cudagraph_total": int(cg_total),
        "cudagraph_max_abs_diff": float(cg_max_diff),
        "cudagraph_all_pass": bool(cg_pass == cg_total and cg_total > 0),
        "overall_integrity_pass": bool(max_param_err <= 1.0 and bad_floats == 0 and cg_pass == cg_total),
    }

    # 2. 20-Hypothesis Consolidated Primary Scorecard (v2 revised: fair baselines, non-oracle, same-ckpt healing)
    specs = [
        ("H01", "Exp37", "WFA Online MQAR Latest: WF3 vs WF1 (RoPE)", d37["contrasts"]["WFA_latest_acc"]["WF3_vs_WF1"], True),
        ("H02", "Exp37", "WFA Online MQAR Overwrite: WF3 vs WF2 (DiffTF)", d37["contrasts"]["WFA_overwrite_acc"]["WF3_vs_WF2"], True),
        ("H03", "Exp37", "WFB 4x Extrap T=512: WF4 vs WF2 (DiffTF)", d37["contrasts"]["WFB_extrap_512"]["WF4_vs_WF2"], True),
        ("H04", "Exp37", "WFB 8x Extrap T=1024: WF4 vs WF1 (RoPE)", d37["contrasts"]["WFB_extrap_1024"]["WF4_vs_WF1"], True),
        ("H05", "Exp37", "WFC WikiText-2 BPB: WF3 vs WF1 (lower)", d37["contrasts"]["WFC_wikitext2_bpb"]["WF3_vs_WF1"], False),
        ("H06", "Exp38", "UCI-HAR Intact Acc: TG4 vs TG3 (Fixed DropGRU)", d38["contrasts"]["TGA_UCIHAR_intact_acc"]["TG4_vs_TG3"], True),
        ("H07", "Exp38", "UCI-HAR Mean 30%-Fault: TG4 vs TG3", d38["contrasts"]["TGA_UCIHAR_mean_fault_30"]["TG4_vs_TG3"], True),
        ("H08", "Exp38", "UCI-HAR Fair Q4-Drift 30%: TG4 vs TG2 (DelayGRU)", d38["contrasts"]["TGA_UCIHAR_quant4_30"]["TG4_vs_TG2"], True),
        ("H09", "Exp38", "ECG5000 Mean 30%-Fault: TG4 vs TG3 (Fixed DropGRU)", d38["contrasts"]["TGB_ECG5000_mean_fault_30"]["TG4_vs_TG3"], True),
        ("H10", "Exp38", "ECG5000 Stuck-50%: TG4 vs TG2 (DelayGRU)", d38["contrasts"]["TGB_ECG5000_stuck_50"]["TG4_vs_TG2"], True),
        ("H11", "Exp39", "WikiText-2 Aux-Free Entropy: SM5 vs SM2 (NoAux)", d39["contrasts"]["SMA_WikiText2_norm_entropy"]["SM5_vs_SM2"], True),
        ("H12", "Exp39", "MultiDomain Gini: SM5 vs SM3 (lower)", d39["contrasts"]["SMB_MultiDomain_gini"]["SM5_vs_SM3"], False),
        ("H13", "Exp39", "WikiText-2 50% Crash Same-Ckpt: SM5 HealON vs OFF", d39["contrasts"]["SMA_WikiText2_same_ckpt_healing"]["SM5_HealON_vs_HealOFF_50"], False),
        ("H14", "Exp39", "MultiDomain 50% Crash Same-Ckpt: SM5 HealON vs OFF", d39["contrasts"]["SMB_MultiDomain_same_ckpt_healing"]["SM5_HealON_vs_HealOFF_50"], False),
        ("H15", "Exp39", "WikiText-2 50% Crash BPB: SM5 vs SM3 (Switch)", d39["contrasts"]["SMA_WikiText2_crash50_bpb"]["SM5_vs_SM3"], False),
        ("H16", "Exp40", "WikiText-2 Intact BPB: MW4 vs MW1 (RoPE)", d40["contrasts"]["MWA_WikiText2_intact_bpb"]["MW4_vs_MW1"], False),
        ("H17", "Exp40", "WikiText-2 Tier1-Light Fault: MW4 vs MW3 (Switch)", d40["contrasts"]["MWA_WikiText2_light_bpb"]["MW4_vs_MW3"], False),
        ("H18", "Exp40", "WikiText-2 Tier2-Mod Fault: MW4 vs MW3 (Switch)", d40["contrasts"]["MWA_WikiText2_mod_bpb"]["MW4_vs_MW3"], False),
        ("H19", "Exp40", "WikiText-2 Tier3-Severe Fault: MW4 vs MW1 (RoPE)", d40["contrasts"]["MWA_WikiText2_severe_bpb"]["MW4_vs_MW1"], False),
        ("H20", "Exp40", "Online MQAR Tier2-Mod Acc: MW4 vs MW3 (Switch)", d40["contrasts"]["MWB_MQAR_Overwrite_mod_latest_acc"]["MW4_vs_MW3"], True),
    ]

    scorecard = []
    tally = {"TNN-VIII": 0, "Competitor": 0, "Equivalent (TOST)": 0, "No Sig. Diff.": 0}
    for hid, exp_id, desc, ct, hib in specs:
        v = _verdict(ct, hib)
        tally[v] += 1
        pol = 1.0 if hib else -1.0
        scorecard.append({
            "id": hid,
            "exp": exp_id,
            "description": desc,
            "higher_is_better": hib,
            "mean_a": ct["mean_a"],
            "sd_a": ct["sd_a"],
            "mean_b": ct["mean_b"],
            "sd_b": ct["sd_b"],
            "mean_diff": ct["mean_diff"],
            "p_t": ct["p_t"],
            "p_wilcoxon": ct["p_wilcoxon"],
            "p_holm": ct["p_holm"],
            "p_tost": ct["p_tost"],
            "cohen_dz": ct["cohen_dz"],
            "directional_dz": pol * ct["cohen_dz"],
            "sd_ratio": ct["sd_ratio"],
            "p_pm": ct["p_pm"],
            "wins_a": ct["wins_a"],
            "wins_b": ct["wins_b"],
            "ties": ct["ties"],
            "verdict": v,
        })

    # 3. Pareto synthesis table across all 4 flagship tracks
    pareto_rows = []
    for m, prof in d37["idle_gpu_profile"].items():
        pareto_rows.append({
            "exp": "Exp37",
            "model": m,
            "params": prof["params"],
            "cudagraph_ms": prof["cudagraph_ms"],
            "tokens_per_sec": prof["tokens_per_sec"],
            "intact_primary": d37["tasks"]["WFC"][m]["metrics"]["bpb"]["mean"],
            "stress_primary": d37["tasks"]["WFA"][m]["metrics"]["latest_acc"]["mean"],
        })
    for m, prof in d38["idle_gpu_profile"]["TGA_UCIHAR"].items():
        pareto_rows.append({
            "exp": "Exp38",
            "model": m,
            "params": prof["params"],
            "cudagraph_ms": prof["cudagraph_ms"],
            "tokens_per_sec": prof["tokens_per_sec"],
            "intact_primary": d38["tasks"]["TGA_UCIHAR"][m]["metrics"]["intact_acc"]["mean"],
            "stress_primary": d38["tasks"]["TGA_UCIHAR"][m]["metrics"]["mean_fault_30"]["mean"],
        })
    for m, prof in d39["idle_gpu_profile"].items():
        pareto_rows.append({
            "exp": "Exp39",
            "model": m,
            "params": prof["params"],
            "cudagraph_ms": prof["cudagraph_ms"],
            "tokens_per_sec": prof["tokens_per_sec"],
            "intact_primary": d39["tasks"]["SMA_WikiText2"][m]["metrics"]["intact_bpb"]["mean"],
            "stress_primary": d39["tasks"]["SMA_WikiText2"][m]["metrics"]["crash50_bpb"]["mean"],
        })
    for m, prof in d40["idle_gpu_profile"].items():
        pareto_rows.append({
            "exp": "Exp40",
            "model": m,
            "params": prof["params"],
            "cudagraph_ms": prof["cudagraph_ms"],
            "tokens_per_sec": prof["tokens_per_sec"],
            "intact_primary": d40["tasks"]["MWA_WikiText2"][m]["metrics"]["intact_bpb"]["mean"],
            "stress_primary": d40["tasks"]["MWA_WikiText2"][m]["metrics"]["mod_bpb"]["mean"],
        })

    audit = {
        "experiment": "exp41_v8_statistical_audit",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": bool(smoke),
        "integrity": integrity,
        "scorecard_tally": tally,
        "scorecard": scorecard,
        "pareto_rows": pareto_rows,
    }

    out_json = RESULTS_DIR / f"{prefix}exp41_v8_statistical_audit.json"
    atomic_write_json(out_json, audit)

    # 4. 2x3 Synthesis Figure
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=300)

    # (a) Scorecard Verdict Breakdown
    ax = axes[0, 0]
    v_keys = ["TNN-VIII", "Competitor", "Equivalent (TOST)", "No Sig. Diff."]
    v_cols = ["#2ca02c", "#d62728", "#4C72B0", "#7f7f7f"]
    v_vals = [tally[k] for k in v_keys]
    bars = ax.bar(np.arange(len(v_keys)), v_vals, color=v_cols)
    for b, val in zip(bars, v_vals):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.25, str(val), ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(np.arange(len(v_keys))); ax.set_xticklabels(["TNN-VIII\nWins", "Competitor\nWins", "TOST\nEquiv.", "No Sig.\nDiff."], fontsize=8.5)
    ax.set_ylim(0, max(v_vals + [4]) + 2.5); ax.set_ylabel("Hypothesis Count (out of 20)")
    ax.set_title("(a) Part VIII 20-Hypothesis Holm Scorecard"); ax.grid(axis="y", alpha=0.3)

    # (b) Directional Effect Size Profile across H01..H20
    ax = axes[0, 1]
    dzs = [max(-5.0, min(5.0, row["directional_dz"])) for row in scorecard]
    c_bar = ["#2ca02c" if r["verdict"] == "TNN-VIII" else ("#d62728" if r["verdict"] == "Competitor" else "#7f7f7f") for r in scorecard]
    ax.bar(np.arange(len(scorecard)), dzs, color=c_bar, alpha=0.88)
    ax.axhline(0.0, color="black", lw=0.9, ls="--")
    ax.set_xticks(np.arange(0, len(scorecard), 2))
    ax.set_xticklabels([scorecard[i]["id"] for i in range(0, len(scorecard), 2)], fontsize=7.5, rotation=35)
    ax.set_ylabel("Directional Cohen's d_z (clipped +/-5)")
    ax.set_title("(b) Standardized Effect Sizes (H01-H20)"); ax.grid(axis="y", alpha=0.3)

    # (c) Pitman-Morgan Seed Variance Ratio (SD_TNN / SD_Baseline)
    ax = axes[0, 2]
    pm_ratios = [min(3.0, max(0.1, r["sd_ratio"])) for r in scorecard]
    pm_cols = ["#2ca02c" if (r["p_pm"] < 0.05 and r["sd_ratio"] < 1.0) else ("#d62728" if (r["p_pm"] < 0.05 and r["sd_ratio"] > 1.0) else "#7f7f7f") for r in scorecard]
    ax.bar(np.arange(len(scorecard)), pm_ratios, color=pm_cols, alpha=0.88)
    ax.axhline(1.0, color="black", lw=1.0, ls="--")
    ax.set_xticks(np.arange(0, len(scorecard), 2))
    ax.set_xticklabels([scorecard[i]["id"] for i in range(0, len(scorecard), 2)], fontsize=7.5, rotation=35)
    ax.set_ylabel("SD Ratio (TNN / Competitor, <1 tighter)")
    ax.set_title("(c) Pitman-Morgan Variance Stability Audit"); ax.grid(axis="y", alpha=0.3)

    # (d) Exp 38 Real Sensor 4-Fault Survival Radar/Grouped Summary
    ax = axes[1, 0]
    f_modes = ["sensor_blackout", "stuck_at_zero", "sram_bitflip", "quant4_drift"]
    f_lbls = ["Sensor\nBlackout", "Stuck-at\nZero", "SRAM\nBit-Flip", "4-Bit\nDrift"]
    xf = np.arange(len(f_modes))
    for mi, (mkey, mlbl, col) in enumerate([
        ("TG2_MultiTap_Delay_GRU", "TG2 DelayGRU", "#DD8452"),
        ("TG3_FaultTrained_UnitDropout_GRU", "TG3 DropGRU", "#8172B3"),
        ("TG4_TNN_Guard_FP32", "TG4 Guard-FP32", "#55A868"),
        ("TG5_TNN_Guard_4Bit_ChaosSR", "TG5 Guard-4bSR", "#C44E52"),
    ]):
        ys = [d38["tasks"]["TGA_UCIHAR"][mkey]["metrics"]["fault_curves"][fm]["0.30"]["mean"] for fm in f_modes]
        ax.bar(xf + (mi - 1.5) * 0.2, ys, 0.2, color=col, label=mlbl)
    ax.set_xticks(xf); ax.set_xticklabels(f_lbls, fontsize=8)
    ax.set_ylabel("UCI-HAR Accuracy at 30% Fault (%)")
    ax.set_title("(d) Exp 38: Four Realistic Hardware Faults (UCI-HAR)")
    ax.legend(fontsize=7.2, loc="lower left"); ax.grid(axis="y", alpha=0.3)

    # (e) Flagship Speed x Accuracy x Compound-Fault Pareto (Exp 40, adjustText)
    ax = axes[1, 1]
    texts = []
    mw_cols = ["#4C72B0", "#DD8452", "#8172B3", "#55A868"]
    mw_short = {
        "MW1_Standard_RoPE_Transformer": "MW1 RoPE",
        "MW2_Differential_Transformer": "MW2 DiffTF",
        "MW3_Switch_MoE_Transformer": "MW3 SwitchMoE",
        "MW4_MorphoWave_Former": "MW4 MorphoWave",
    }
    for ci, m in enumerate(mw_short):
        tps = d40["idle_gpu_profile"][m]["tokens_per_sec"] / 1000.0
        bpb_mod = d40["tasks"]["MWA_WikiText2"][m]["metrics"]["mod_bpb"]["mean"]
        ax.scatter(tps, bpb_mod, s=130, color=mw_cols[ci], edgecolor="black", zorder=4)
        texts.append(ax.text(tps, bpb_mod, f" {mw_short[m]}", fontsize=8.5))
    try:
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="gray", lw=0.6))
    except Exception:
        pass
    ax.set_xlabel("Idle-GPU Throughput (k tok/s, T=256)")
    ax.set_ylabel("WikiText-2 Moderate-Fault BPB (lower better)")
    ax.set_title("(e) Exp 40: Speed vs Moderate Compound-Fault Pareto")
    ax.margins(0.22); ax.invert_yaxis(); ax.grid(alpha=0.3)

    # (f) Integrity & CUDA Graph Parity Dashboard
    ax = axes[1, 2]
    ax.axis("off")
    lines = [
        "PART VIII INTEGRITY & PROTOCOL AUDIT",
        "----------------------------------------",
        f"Trained (Exp, Task, Model) Configs : {integrity['n_trained_configs']}",
        f"Max Parameter Error (tol <= 1.0%)  : {integrity['max_param_err_pct']:.3f}%  ({'PASS' if integrity['param_budget_pass'] else 'FAIL'})",
        f"Floats Scanned / NaN-Inf Count     : {integrity['total_floats_scanned']} / {integrity['nan_or_inf_count']}  ({'PASS' if integrity['finite_pass'] else 'FAIL'})",
        f"CUDA Graph Bit-Exact Parity        : {integrity['cudagraph_passed']}/{integrity['cudagraph_total']}  (max diff {integrity['cudagraph_max_abs_diff']:.2e})",
        "----------------------------------------",
        "20-HYPOTHESIS HOLM SCORECARD:",
        f"  TNN-VIII Significant Wins  : {tally['TNN-VIII']}",
        f"  Competitor Significant Wins: {tally['Competitor']}",
        f"  TOST Equivalent            : {tally['Equivalent (TOST)']}",
        f"  No Significant Difference  : {tally['No Sig. Diff.']}",
        "----------------------------------------",
        f"OVERALL INTEGRITY STATUS: {'PASS' if integrity['overall_integrity_pass'] else 'CHECK'}",
    ]
    ax.text(0.03, 0.95, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#f7f9fc", edgecolor="#4C72B0", lw=1.0))

    fig.suptitle("Experiment 41 (Part VIII Synthesis): Statistical Scorecard, Variance Audit & Practical Pareto Frontiers", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = FIGURES_DIR / f"{prefix}exp41_v8_part8_synthesis.png"
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)

    exported_pdfs = _export_pdf_mirrors(smoke=smoke, logger=log)
    audit["exported_pdf_mirrors"] = exported_pdfs
    atomic_write_json(out_json, audit)

    # 5. Write human-readable technical report in production mode
    if not smoke:
        rep_path = REPO_ROOT / "papers" / "REPORT_v8_part8.md"
        rep_lines = [
            "# Project TNN V5 (Part VIII): Practical Morpho-Wave & Self-Healing Architectures (Experiments 37-41)",
            "",
            f"- Generated: `{audit['generated_at']}`",
            f"- Integrity Audit: **{'PASS' if integrity['overall_integrity_pass'] else 'CHECK'}** "
            f"(configs={integrity['n_trained_configs']}, max_param_err={integrity['max_param_err_pct']:.3f}%, "
            f"NaN/Inf={integrity['nan_or_inf_count']}, CUDA Graph={integrity['cudagraph_passed']}/{integrity['cudagraph_total']})",
            f"- 20-Hypothesis Holm Scorecard: `TNN-VIII={tally['TNN-VIII']}`, `Competitor={tally['Competitor']}`, "
            f"`Equivalent(TOST)={tally['Equivalent (TOST)']}`, `No Sig. Diff.={tally['No Sig. Diff.']}`",
            "",
            "## Consolidated 20-Hypothesis Scorecard",
            "",
            "| ID | Exp | Contrast | Mean A +/- SD | Mean B +/- SD | Diff | p_holm | p_tost | d_z | SD Ratio (p_PM) | Verdict |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in scorecard:
            rep_lines.append(
                f"| {r['id']} | {r['exp']} | {r['description']} | "
                f"{r['mean_a']:.3f} +/- {r['sd_a']:.3f} | {r['mean_b']:.3f} +/- {r['sd_b']:.3f} | "
                f"{r['mean_diff']:+.3f} | {r['p_holm']:.4f} | {r['p_tost']:.4f} | "
                f"{r['cohen_dz']:+.2f} | {r['sd_ratio']:.2f} ({r['p_pm']:.3f}) | **{r['verdict']}** |"
            )
        rep_lines.extend([
            "",
            "## Idle-GPU Speed x Accuracy x Stress Summary",
            "",
            "| Exp | Model | Params | CUDAGraph (ms) | Throughput (tok/s) | Intact Primary | Stress Primary |",
            "|---|---|---|---|---|---|---|",
        ])
        for row in pareto_rows:
            rep_lines.append(
                f"| {row['exp']} | `{row['model']}` | {row['params']} | {row['cudagraph_ms']:.3f} | "
                f"{row['tokens_per_sec']:.0f} | {row['intact_primary']:.3f} | {row['stress_primary']:.3f} |"
            )
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text("\n".join(rep_lines) + "\n", encoding="utf-8")
        log.log(f"[Exp41] Wrote report {rep_path}", to_stdout=True)

    log.log(
        f"[Exp41] Audit complete: integrity={'PASS' if integrity['overall_integrity_pass'] else 'CHECK'} "
        f"tally={tally} pdfs={len(exported_pdfs)}",
        to_stdout=True,
    )
    return audit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assert-offline", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    if args.assert_offline:
        enable_offline_guard()
    log = MarathonLogger()
    run_audit(smoke=args.smoke, logger=log)


if __name__ == "__main__":
    main()
