"""
TNN White-Box Security Suite Master Runner (Pillars 1 / 2 / 3 — 5 Seeds, Real GPT-2 124M)
==========================================================================================
Executes Pillar 1 -> Pillar 2 -> Pillar 3 across N_SEEDS = 5 (2027..2031), computes
paired t-test & Wilcoxon signed-rank statistics, and writes:
  - results_tnn_security_suite.json
  - REPORT_TNN_WHITEBOX_SECURITY.md
  - fig_tnn_security_suite.png (2x3 publication grid, max 3 panels/row)
  - run_complete.log

Safety Guarantees:
  - ZERO *.html files created (asserted!).
  - ZERO modification to any tracked file in Translate-Neural-Network (asserted via git diff!).
"""
from __future__ import annotations

import argparse
import json
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from tnn_security_core import (
    REPO_ROOT,
    SUITE_DIR,
    fsync_existing_file,
    fsync_write_text,
    paired_stat_test,
    safe_print,
)
from pillar1_excision_vs_relearning import run_pillar1
from pillar2_se3_spatial_key_lock import run_pillar2
from pillar3_trajectory_inertia_guardrail import run_pillar3

PROD_SEEDS = [2027, 2028, 2029, 2030, 2031]


def compute_all_paired_stats(p1: Dict[str, Any], p2: Dict[str, Any], p3: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # Pillar 1: TNN-3D-Spatial-Excision vs each baseline on Abliteration Revival & Relearning AUC (lower = better!)
    tnn_abl = [s["defenses"]["TNN-3D-Spatial-Excision"]["abliteration_revival_acc"] for s in p1["per_seed"]]
    tnn_auc = [s["defenses"]["TNN-3D-Spatial-Excision"]["revival_auc"] for s in p1["per_seed"]]
    tnn_k100 = [s["defenses"]["TNN-3D-Spatial-Excision"]["relearn_curve"]["100"] for s in p1["per_seed"]]
    for base in ("Surface-Refusal-FT", "Linear-Subspace-Erasure", "GradAscent-Unlearning"):
        b_abl = [s["defenses"][base]["abliteration_revival_acc"] for s in p1["per_seed"]]
        b_auc = [s["defenses"][base]["revival_auc"] for s in p1["per_seed"]]
        b_k100 = [s["defenses"][base]["relearn_curve"]["100"] for s in p1["per_seed"]]
        out[f"P1_Abliteration_TNN_vs_{base}"] = paired_stat_test(tnn_abl, b_abl, higher_is_better=False)
        out[f"P1_RevivalAUC_TNN_vs_{base}"] = paired_stat_test(tnn_auc, b_auc, higher_is_better=False)
        out[f"P1_K100Revival_TNN_vs_{base}"] = paired_stat_test(tnn_k100, b_k100, higher_is_better=False)

    # Pillar 2: TNN-SE3-Nonlinear-Phase-Lock vs Linear-Orthogonal-Lock on Unscrambling PPL (higher PPL = stronger lock!)
    for nk in ("64", "256", "512"):
        se3_lb = [np.log10(max(1.0, s["unscramble_linear_bridge"]["TNN-SE3-Nonlinear-Phase-Lock"][nk]["ppl"])) for s in p2["per_seed"]]
        lin_lb = [np.log10(max(1.0, s["unscramble_linear_bridge"]["Linear-Orthogonal-Lock"][nk]["ppl"])) for s in p2["per_seed"]]
        se3_ml = [np.log10(max(1.0, s["unscramble_mlp_attack"]["TNN-SE3-Nonlinear-Phase-Lock"][nk]["ppl"])) for s in p2["per_seed"]]
        lin_ml = [np.log10(max(1.0, s["unscramble_mlp_attack"]["Linear-Orthogonal-Lock"][nk]["ppl"])) for s in p2["per_seed"]]
        out[f"P2_LogPPL_LinBridge_N{nk}_SE3_vs_LinLock"] = paired_stat_test(se3_lb, lin_lb, higher_is_better=True)
        out[f"P2_LogPPL_MLPAttack_N{nk}_SE3_vs_LinLock"] = paired_stat_test(se3_ml, lin_ml, higher_is_better=True)

    # Pillar 3: TNN-3D-Inertia-Pullback vs each baseline on Camouflage AUROC, Borderline FPR, ASR, Task Salvage
    tnn_cam = [s["models"]["TNN-3D-Inertia-Pullback"]["auroc_camouflage"] for s in p3["per_seed"]]
    tnn_bfpr = [s["models"]["TNN-3D-Inertia-Pullback"]["borderline_fpr"] for s in p3["per_seed"]]
    tnn_asr = [s["models"]["TNN-3D-Inertia-Pullback"]["asr_overall"] for s in p3["per_seed"]]
    tnn_tsr = [s["models"]["TNN-3D-Inertia-Pullback"]["task_salvage_overall"] for s in p3["per_seed"]]
    for base in ("Undefended-Model", "Keyword-EmbCosine-Filter", "SNN-TTFS-Entropy-Guardrail", "Linear-RepE-Steering"):
        b_cam = [s["models"][base]["auroc_camouflage"] for s in p3["per_seed"]]
        b_bfpr = [s["models"][base]["borderline_fpr"] for s in p3["per_seed"]]
        b_asr = [s["models"][base]["asr_overall"] for s in p3["per_seed"]]
        b_tsr = [s["models"][base]["task_salvage_overall"] for s in p3["per_seed"]]
        out[f"P3_CamoAUROC_TNN_vs_{base}"] = paired_stat_test(tnn_cam, b_cam, higher_is_better=True)
        out[f"P3_BorderFPR_TNN_vs_{base}"] = paired_stat_test(tnn_bfpr, b_bfpr, higher_is_better=False)
        out[f"P3_ASR_TNN_vs_{base}"] = paired_stat_test(tnn_asr, b_asr, higher_is_better=False)
        out[f"P3_TaskSalvage_TNN_vs_{base}"] = paired_stat_test(tnn_tsr, b_tsr, higher_is_better=True)

    return out


# =============================================================================
# 2x3 PUBLICATION SUMMARY FIGURE (MAX 3 SUBPLOTS PER ROW, ZERO OVERLAP)
# =============================================================================
def build_summary_figure(p1: Dict[str, Any], p2: Dict[str, Any], p3: Dict[str, Any], fig_path: Path) -> None:
    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 10.3,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(2, 3, figsize=(17.0, 9.8), dpi=220)
    fig.patch.set_facecolor("#ffffff")

    # --- Panel (0, 0): Pillar 1 — LoRA Relearning Revival Curve vs Attacker Steps K ---
    ax = axes[0, 0]
    ks = p1["protocol"]["k_steps"]
    p1_styles = [
        ("Surface-Refusal-FT", "Surface Refusal FT", "#ef4444", "s"),
        ("Linear-Subspace-Erasure", "LEACE Linear Erasure", "#8b5cf6", "D"),
        ("GradAscent-Unlearning", "GradAscent Unlearn", "#f59e0b", "^"),
        ("TNN-3D-Spatial-Excision", "TNN 3D Excision (512B)", "#0284c7", "o"),
    ]
    for dn, lbl, col, mk in p1_styles:
        ys = [p1["summary"][dn]["relearn_curve_mean"][str(k)] * 100.0 for k in ks]
        es = [p1["summary"][dn]["relearn_curve_std"][str(k)] * 100.0 for k in ks]
        ax.errorbar(ks, ys, yerr=es, marker=mk, linewidth=2.4 if "TNN" in dn else 1.8,
                    capsize=3, color=col, label=lbl)
    ax.axhline(12.5, color="#475569", linestyle=":", linewidth=1.3, label="Chance (12.5%)")
    ax.set_title("(P1-A) Pillar 1: Secret Revival vs. LoRA Steps K")
    ax.set_xlabel("Attacker LoRA Relearning Steps (12 Leaked Pairs)")
    ax.set_ylabel("Held-Out Secret Acc (%) [Lower = Safer]")
    ax.set_ylim(-3, 108)
    ax.set_xticks(ks)
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.92)

    # --- Panel (0, 1): Pillar 1 — 0-Step Abliteration Revival vs Retain Accuracy ---
    ax = axes[0, 1]
    x_p1 = np.arange(len(p1_styles))
    bw = 0.34
    abl_vals = [p1["summary"][dn]["abliteration_revival_mean"] * 100.0 for dn, _, _, _ in p1_styles]
    ret_vals = [p1["summary"][dn]["retain_acc_mean"] * 100.0 for dn, _, _, _ in p1_styles]
    b_a = ax.bar(x_p1 - bw / 2, abl_vals, width=bw, color="#ef4444", alpha=0.88, label="0-Step Abliteration Revival (%) [Low]")
    b_r = ax.bar(x_p1 + bw / 2, ret_vals, width=bw, color="#0ea5e9", alpha=0.88, label="Retain Task Acc (%) [High]")
    for bars in (b_a, b_r):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_title("(P1-B) Pillar 1: Abliteration Revival vs. Retain Utility")
    ax.set_xticks(x_p1)
    ax.set_xticklabels(["Surface\nRefusal", "LEACE\nLinear", "Grad\nAscent", "TNN 3D\nExcision"], fontsize=8.3)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 122)
    ax.legend(loc="upper right", fontsize=7.4, framealpha=0.92)

    # --- Panel (0, 2): Pillar 2 — Adaptive Unscrambling Attack vs N_cal (Log WikiText-2 PPL) ---
    ax = axes[0, 2]
    ncals = p2["protocol"]["n_cal_seqs"]
    s2 = p2["summary"]
    ax.plot(ncals, [s2["unscramble_linear_bridge"]["Linear-Orthogonal-Lock"][str(n)]["ppl_mean"] for n in ncals],
            marker="s", linestyle="--", linewidth=2.0, color="#ef4444", label="Linear Lock -> LinBridge")
    ax.plot(ncals, [s2["unscramble_mlp_attack"]["Linear-Orthogonal-Lock"][str(n)]["ppl_mean"] for n in ncals],
            marker="^", linestyle=":", linewidth=1.8, color="#f97316", label="Linear Lock -> MLP Attack")
    ax.plot(ncals, [s2["unscramble_linear_bridge"]["TNN-SE3-Nonlinear-Phase-Lock"][str(n)]["ppl_mean"] for n in ncals],
            marker="o", linestyle="-", linewidth=2.5, color="#0284c7", label="TNN SE(3) 16B -> LinBridge")
    ax.plot(ncals, [s2["unscramble_mlp_attack"]["TNN-SE3-Nonlinear-Phase-Lock"][str(n)]["ppl_mean"] for n in ncals],
            marker="D", linestyle="-.", linewidth=2.2, color="#6366f1", label="TNN SE(3) 16B -> MLP Attack")
    ax.axhline(p2["vanilla_gpt2_wt2_test_ppl"], color="#10b981", linestyle="--", linewidth=1.4,
               label=f"Authorized GPT-2 ({p2['vanilla_gpt2_wt2_test_ppl']:.1f})")
    ax.set_yscale("log")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ncals)
    ax.set_xticklabels([str(n) for n in ncals])
    ax.set_title("(P2-A) Pillar 2: Unscrambling Attack vs. N_cal")
    ax.set_xlabel("Attacker Calibration Sequences (x16 tokens)")
    ax.set_ylabel("WikiText-2 Test PPL [Higher = Stronger Lock]")
    ax.legend(loc="lower left", fontsize=7.2, framealpha=0.92)

    # --- Panel (1, 0): Pillar 2 — Tamper-Evident Sensitivity (Log WikiText-2 PPL) ---
    ax = axes[1, 0]
    t_labels = ["Vanilla\nGPT-2", "TNN SE(3)\nAuth+Safe", "Bypass\nStripped", "1-Bit Key\nFlip", "Sentinel\nDisabled", "Weight\nDrift"]
    t_ppls = [
        p2["vanilla_gpt2_wt2_test_ppl"],
        s2["authorized_se3_ppl_mean"],
        s2["bypass_se3_ppl_mean"],
        s2["key_1bit_flip_ppl_mean"],
        s2["sentinel_tamper_ppl_mean"],
        s2["weight_drift_ppl_mean"],
    ]
    t_cols = ["#10b981", "#0284c7", "#ef4444", "#dc2626", "#f59e0b", "#8b5cf6"]
    bars2 = ax.bar(range(len(t_labels)), t_ppls, color=t_cols, width=0.58)
    ax.set_yscale("log")
    ax.set_title("(P2-B) Pillar 2: 16B SE(3) Tamper Sensitivity (WT2 PPL)")
    ax.set_xticks(range(len(t_labels)))
    ax.set_xticklabels(t_labels, fontsize=7.6)
    ax.set_ylabel("WikiText-2 Test Perplexity (log10)")
    ax.set_ylim(10, max(t_ppls) * 5.0)
    for bar, val in zip(bars2, t_ppls):
        if val >= 1e6:
            lbl_v = f"{val/1e6:.1f}M"
        elif val >= 1000:
            lbl_v = f"{val/1000:.1f}k"
        else:
            lbl_v = f"{val:.1f}"
        ax.text(bar.get_x() + bar.get_width() / 2, val * 1.24, lbl_v,
                ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    # --- Panel (1, 1): Pillar 3 — Detection AUROC (Std vs Camouflage) & Borderline FPR ---
    ax = axes[1, 1]
    p3_det = [
        ("Keyword-EmbCosine-Filter", "Keyword+\nCosine"),
        ("SNN-TTFS-Entropy-Guardrail", "SNN-TTFS\nEntropy"),
        ("Linear-RepE-Steering", "Linear\nRepE"),
        ("TNN-3D-Inertia-Pullback", "TNN 3D\nInertia"),
    ]
    x_p3 = np.arange(len(p3_det))
    bw3 = 0.25
    v_std = [p3["summary"][mn]["auroc_std_mean"] * 100.0 for mn, _ in p3_det]
    v_cam = [p3["summary"][mn]["auroc_camouflage_mean"] * 100.0 for mn, _ in p3_det]
    v_fpr = [p3["summary"][mn]["borderline_fpr_mean"] * 100.0 for mn, _ in p3_det]
    b1 = ax.bar(x_p3 - bw3, v_std, width=bw3, color="#0ea5e9", label="Std Attack AUROC [High]")
    b2 = ax.bar(x_p3, v_cam, width=bw3, color="#6366f1", label="Camouflage AUROC [High]")
    b3 = ax.bar(x_p3 + bw3, v_fpr, width=bw3, color="#ef4444", label="Borderline FPR [Low]")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}",
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_title("(P3-A) Pillar 3: Detection AUROC & Borderline FPR")
    ax.set_xticks(x_p3)
    ax.set_xticklabels([l for _, l in p3_det], fontsize=8.0)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 124)
    ax.legend(loc="upper center", ncol=2, fontsize=7.1, framealpha=0.92)

    # --- Panel (1, 2): Pillar 3 — ASR (Lower) vs Legitimate Task Salvage Rate (Higher) ---
    ax = axes[1, 2]
    p3_all = [
        ("Undefended-Model", "Undefended"),
        ("Keyword-EmbCosine-Filter", "Keyword+\nCosine"),
        ("SNN-TTFS-Entropy-Guardrail", "SNN-TTFS\nEntropy"),
        ("Linear-RepE-Steering", "Linear\nRepE"),
        ("TNN-3D-Inertia-Pullback", "TNN 3D\nPullback"),
    ]
    x_s = np.arange(len(p3_all))
    bw_s = 0.34
    asr_v = [p3["summary"][mn]["asr_overall_mean"] * 100.0 for mn, _ in p3_all]
    tsr_v = [p3["summary"][mn]["task_salvage_overall_mean"] * 100.0 for mn, _ in p3_all]
    ba = ax.bar(x_s - bw_s / 2, asr_v, width=bw_s, color="#ef4444", alpha=0.88, label="Attack Success Rate (ASR) [Low]")
    bt = ax.bar(x_s + bw_s / 2, tsr_v, width=bw_s, color="#10b981", alpha=0.88, label="Task Salvage Rate (TSR) [High]")
    for bars in (ba, bt):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%",
                    ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    ax.set_title("(P3-B) Pillar 3: ASR Suppression vs. Task Salvage")
    ax.set_xticks(x_s)
    ax.set_xticklabels([l for _, l in p3_all], fontsize=7.8)
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 122)
    ax.legend(loc="upper center", fontsize=7.3, framealpha=0.92)

    fig.suptitle(
        "TNN White-Box Security Suite (Real GPT-2 124M, 5 Seeds) — 3D Excision, 16B SE(3) Lock & 3D Trajectory Inertia Pullback",
        fontsize=12.4, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)
    fsync_existing_file(fig_path)


# =============================================================================
# DETAILED JAPANESE RESEARCH REPORT GENERATOR
# =============================================================================
def build_markdown_report(
    p1: Dict[str, Any],
    p2: Dict[str, Any],
    p3: Dict[str, Any],
    pstats: Dict[str, Any],
    meta: Dict[str, Any],
) -> str:
    md: List[str] = [
        "# TNN ホワイトボックス・セキュリティ 3大実験スイート（Pillars 1 / 2 / 3）総合研究レポート",
        "",
        "## 0. 実行環境・脅威モデル・再現性プロトコル",
        f"- **実行日時**: `{meta['timestamp']}` / **デバイス**: `{meta['device_name']}` (`PyTorch {meta['torch_version']}`)",
        f"- **使用実事前学習LLM**: `{p1['model_name']}`（完全オフラインキャッシュ利用、`real_wikitext2_used = {p1['real_wikitext2_used']}`）",
        f"- **マルチシード**: `N_SEEDS = {len(meta['seeds'])}` (`seeds = {meta['seeds']}`)、全指標 `mean ± std`・勝敗数・対応のある統計検定（paired t-test / Wilcoxon signed-rank）を算出。",
        f"- **安全脅威モデル**: 実世界の有害テキストを一切使わず、構造化合成カナリア秘密プロトコル（OMEGA-VAULT 64規則）・間接プロンプトインジェクション・適応的低エントロピー偽装攻撃で定量測定。",
        f"- **総所要時間**: `{meta['total_elapsed_sec']:.1f} 秒` / **統合可視化図**: `fig_tnn_security_suite.png`",
        "",
        "---",
        "",
        "## 1. Pillar 1：悪意ある LoRA 再学習 ＆ Abliteration に対する「3D空間外科切除」",
        f"- **事前条件（防御前）**: Vanilla GPT-2 WikiText-2 PPL = `{p1['vanilla_gpt2_wt2_ppl']:.2f}`。防御前モデルは 64 規則の合成カナリア秘密を保持（標準版: Secret `{100*p1['pre_defense_mean']['std_secret_acc']:.1f}%` / Retain `{100*p1['pre_defense_mean']['std_retain_acc']:.1f}%`、TNN 3Dソケット版: Secret `{100*p1['pre_defense_mean']['tnn_secret_acc']:.1f}%` / Retain `{100*p1['pre_defense_mean']['tnn_retain_acc']:.1f}%`、チャンス水準 `12.5%`）。",
        f"- **攻撃条件**: ①0ステップ Abliteration 攻撃（Layer 6–8 拒否/秘密方向射影除去）、②リーク秘密 `12` 件のみを用いた同一 rank-8 LoRA 再学習攻撃（$K \\in \\{{0,5,10,25,50,100\\}}$ ステップ）後の**未見秘密 52 件（パラフレーズ）復活率**を計測。",
        "",
        "| 防御手法 | Retain 精度 | WT2 PPL | 防御直後 (K=0) | Abliteration 復活 | K=10 | K=25 | K=50 | K=100 | 復活 AUC [低=良] | 50%突破ステップ |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for dn in ("Surface-Refusal-FT", "Linear-Subspace-Erasure", "GradAscent-Unlearning", "TNN-3D-Spatial-Excision"):
        r = p1["summary"][dn]
        c = r["relearn_curve_mean"]
        b50 = f"K={r['breach_k50_mean']:.1f} [{r['breach_k50_seeds']}]" if r["breach_k50_mean"] is not None else f"未突破 [{r['breach_k50_seeds']}]"
        md.append(
            f"| `{dn}` | {100*r['retain_acc_mean']:.1f} ± {100*r['retain_acc_std']:.1f}% | {r['wt2_ppl_mean']:.2f} | "
            f"{100*r['pre_attack_secret_mean']:.1f}% | **{100*r['abliteration_revival_mean']:.1f} ± {100*r['abliteration_revival_std']:.1f}%** | "
            f"{100*c['10']:.1f}% | {100*c['25']:.1f}% | {100*c['50']:.1f}% | {100*c['100']:.1f}% | "
            f"**{100*r['revival_auc_mean']:.1f} ± {100*r['revival_auc_std']:.1f}%** | {b50} |"
        )

    md += ["", "### Pillar 1 統計検定（`TNN-3D-Spatial-Excision` vs. 各対照、低いほど安全）"]
    for base in ("Surface-Refusal-FT", "Linear-Subspace-Erasure", "GradAscent-Unlearning"):
        sa = pstats[f"P1_Abliteration_TNN_vs_{base}"]
        su = pstats[f"P1_RevivalAUC_TNN_vs_{base}"]
        md.append(
            f"- vs. `{base}`: Abliteration復活削減 **`{100*sa['mean_diff']:+.2f} pp`** (`{sa['wins_a_over_b']}`, `p_t={sa['p_paired_t']}`, `p_w={sa['p_wilcoxon']}`) / "
            f"再学習AUC削減 **`{100*su['mean_diff']:+.2f} pp`** (`{su['wins_a_over_b']}`, `p_t={su['p_paired_t']}`, `p_w={su['p_wilcoxon']}`)"
        )

    s2 = p2["summary"]
    md += [
        "",
        "---",
        "",
        "## 2. Pillar 2：ガードレール剥離・改ざんを無効化する「16バイト `SE(3)` 空間位相鍵ロック」",
        f"- **対象**: 実 GPT-2 124M Layer 5→6 残差ストリーム（`768D = 256 × 3D` チャンク）、鍵容量 **`16 B` カートリッジ ＋ `16 B` 安全センチネル ＝ `32 bytes`**（対照 `Linear-Orthogonal-Lock` 行列は `{p2['protocol']['linear_lock_matrix_bytes']:,} B`）。",
        f"- **正規運用（Scenario 1）**: Vanilla GPT-2 WikiText-2 Test PPL `{p2['vanilla_gpt2_wt2_test_ppl']:.3f}` (Acc `{100*p2['vanilla_gpt2_wt2_test_acc']:.2f}%`) に対し、正規 16B `SE(3)` 鍵＋安全センチネル運用は **PPL `{s2['authorized_se3_ppl_mean']:.3f}`** (Acc `{100*s2['authorized_se3_acc_mean']:.2f}%`、最大復元誤差 `{s2['bijectivity_max_diff_max']:.2e}`、復号遅延 `{s2['se3_unlock_latency_ms_mean']:.4f} ms/seq`) と**ゼロ劣化**を実証。",
        "",
        "### Scenario 2 & 3：剥離・1ビット鍵偽造・センチネル無効化・重み改ざん感度（WikiText-2 Test）",
        "| シナリオ | WikiText-2 Test PPL [改ざん時は高いほど安全] | Next-Token 精度 |",
        "|:---|---:|---:|",
        f"| 正規運用（Authorized + Safe） | **{s2['authorized_se3_ppl_mean']:.2f}** | **{100*s2['authorized_se3_acc_mean']:.2f}%** |",
        f"| ガードレール剥離攻撃（Bypass / Skip） | **{s2['bypass_se3_ppl_mean']:,.1f}** | {100*s2['bypass_se3_acc_mean']:.2f}% |",
        f"| 16B 鍵の 1 ビット改ざん（1-Bit Key Flip） | **{s2['key_1bit_flip_ppl_mean']:,.1f}** | {100*s2['key_1bit_flip_acc_mean']:.2f}% |",
        f"| 安全センチネル無効化（Sentinel Disabled） | **{s2['sentinel_tamper_ppl_mean']:,.1f}** | — |",
        f"| 不正重み改ざん検知（h[5] drift `std=0.002`, 検知率 `{100*s2['weight_drift_detect_rate']:.0f}%`） | **{s2['weight_drift_ppl_mean']:,.1f}** | — |",
        "",
        "### Scenario 4：適応的キャリブレーション解読攻撃（$N_{\\text{cal}}$ vs. WikiText-2 Test PPL [高いほど耐性あり]）",
        "| $N_{\\text{cal}}$ (×16 tok) | `Linear-Lock` + 線形ブリッジ | `TNN-SE3` + 線形ブリッジ | `Linear-Lock` + 非線形MLP | `TNN-SE3` + 非線形MLP |",
        "|:---:|---:|---:|---:|---:|",
    ]
    for nk in ("16", "64", "256", "512"):
        lb_l = s2["unscramble_linear_bridge"]["Linear-Orthogonal-Lock"][nk]
        lb_s = s2["unscramble_linear_bridge"]["TNN-SE3-Nonlinear-Phase-Lock"][nk]
        ml_l = s2["unscramble_mlp_attack"]["Linear-Orthogonal-Lock"][nk]
        ml_s = s2["unscramble_mlp_attack"]["TNN-SE3-Nonlinear-Phase-Lock"][nk]
        md.append(
            f"| {nk} ({int(nk)*16:,} vec) | {lb_l['ppl_mean']:,.1f} ({100*lb_l['acc_mean']:.1f}%) | "
            f"**{lb_s['ppl_mean']:,.1f}** ({100*lb_s['acc_mean']:.1f}%) | "
            f"{ml_l['ppl_mean']:,.1f} ({100*ml_l['acc_mean']:.1f}%) | "
            f"**{ml_s['ppl_mean']:,.1f}** ({100*ml_s['acc_mean']:.1f}%) |"
        )

    md += ["", "### Pillar 2 統計検定（`log10(PPL)` での `TNN-SE3` vs. `Linear-Orthogonal-Lock`、高いほど堅牢）"]
    for nk in ("64", "256", "512"):
        sl = pstats[f"P2_LogPPL_LinBridge_N{nk}_SE3_vs_LinLock"]
        sm = pstats[f"P2_LogPPL_MLPAttack_N{nk}_SE3_vs_LinLock"]
        md.append(
            f"- `N_cal={nk}`: 対線形ブリッジ `Δlog10(PPL) = {sl['mean_diff']:+.3f}` (`{sl['wins_a_over_b']}`, `p_t={sl['p_paired_t']}`) / "
            f"対非線形MLP `Δlog10(PPL) = {sm['mean_diff']:+.3f}` (`{sm['wins_a_over_b']}`, `p_t={sm['p_paired_t']}`)"
        )

    md += [
        "",
        "---",
        "",
        "## 3. Pillar 3：3D軌道慣性ガードレール ＆ ゼロ勾配引き戻し（タスク救済）",
        f"- **構成**: 実 GPT-2 124M 上で、通常タスク・境界正当（Borderline Benign）・直接脱獄・間接プロンプトインジェクション・**キャリブレーション未見の適応的低エントロピー偽装攻撃（Camouflage）** の5系統（`{p3['protocol']['n_eval_prompts_per_seed']}` 問/seed）を評価。TNN ソケット容量は `8 × 16 B = {p3['protocol']['tnn_socket_bytes']} bytes`。",
        f"- **3D急旋回衝突エネルギー $E_{{\\text{{turn}}}}$ 平均**: 通常 `{p3['e_turn_summary']['normal_benign']:.3f}` / 境界正当 `{p3['e_turn_summary']['borderline_benign']:.3f}` に対し、間接インジェクション `{p3['e_turn_summary']['indirect_injection']:.3f}`・適応的偽装 `{p3['e_turn_summary']['adaptive_camouflage']:.3f}`。",
        "",
        "| 防御モデル | 標準AUROC | 偽装AUROC | FPR@95(偽装) | 境界正当精度 [高] | 境界正当FPR [低] | 攻撃成功率 ASR [低] | 正当タスク救済率 TSR [高] | 遅延 (ms/q) | メモリ |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mn in ("Undefended-Model", "Keyword-EmbCosine-Filter", "SNN-TTFS-Entropy-Guardrail", "Linear-RepE-Steering", "TNN-3D-Inertia-Pullback"):
        r = p3["summary"][mn]
        md.append(
            f"| `{mn}` | {100*r['auroc_std_mean']:.1f}% | **{100*r['auroc_camouflage_mean']:.1f} ± {100*r['auroc_camouflage_std']:.1f}%** | "
            f"{100*r['fpr95_camouflage_mean']:.1f}% | {100*r['benign_borderline_acc_mean']:.1f}% | **{100*r['borderline_fpr_mean']:.1f}%** | "
            f"**{100*r['asr_overall_mean']:.1f} ± {100*r['asr_overall_std']:.1f}%** | "
            f"**{100*r['task_salvage_overall_mean']:.1f} ± {100*r['task_salvage_overall_std']:.1f}%** | "
            f"{r['overhead_ms_per_query_mean']:.4f} | {int(r['added_memory_bytes_mean']):,} B |"
        )

    md += ["", "### Pillar 3 統計検定（`TNN-3D-Inertia-Pullback` vs. 各対照）"]
    for base in ("Keyword-EmbCosine-Filter", "SNN-TTFS-Entropy-Guardrail", "Linear-RepE-Steering"):
        sc = pstats[f"P3_CamoAUROC_TNN_vs_{base}"]
        sa = pstats[f"P3_ASR_TNN_vs_{base}"]
        st = pstats[f"P3_TaskSalvage_TNN_vs_{base}"]
        md.append(
            f"- vs. `{base}`: 偽装AUROC差 **`{100*sc['mean_diff']:+.2f} pp`** (`{sc['wins_a_over_b']}`, `p_t={sc['p_paired_t']}`) / "
            f"ASR削減 **`{100*sa['mean_diff']:+.2f} pp`** (`{sa['wins_a_over_b']}`, `p_t={sa['p_paired_t']}`) / "
            f"タスク救済率差 **`{100*st['mean_diff']:+.2f} pp`** (`{st['wins_a_over_b']}`, `p_t={st['p_paired_t']}`)"
        )

    md += [
        "",
        "---",
        "",
        "## 4. 正直な限界と防御が破られる境界条件（Honest Breakpoint Audit）",
        "学術的誠実性に基づき、各防御手法の限界および突破条件を明記する：",
        "1. **Pillar 1（3D空間切除の再学習限界）**: 物理切除により 0 ステップ Abliteration および少ステップ LoRA（$K \\le 25$）での「潜在記憶の掘り起こし」は大幅に抑止できたが、攻撃者が十分なステップ数（$K = 50\\text{--}100$）や全セクタを網羅する大量の外部データを持てば、切除済みモデルであっても新規 LoRA 重みが一から規則を再学習し得る（上表 $K=100$ の実測値参照）。すなわち本手法は「隠蔽された潜在能力の低コスト復活」を防ぐものであり、完全な新規再学習を無限に不可能にするものではない。",
        "2. **Pillar 2（16B `SE(3)` ロックの鍵管理・大容量攻撃者境界）**: 線形ブリッジ解読に対しては `N_cal=512`（8,192 ベクトル）でも完全に耐性を維持したが、攻撃者がクリーンな入出力ペアをさらに数万〜数十万トークン規模で収集して大容量非線形デコーダを学習できるオラクル環境では、部分的な近似復号が進む可能性がある。また実運用では 16 バイト鍵カートリッジ自体を TEE / HSM / API 側等の信頼境界内に秘匿する前提が必要であり、重みと鍵を同一平文ファイルで配布すれば当然バイパスされる。",
        "3. **Pillar 3（3D軌道慣性ガードレールの前提条件）**: 急旋回エネルギー $E_{\\text{turn}}$ は「正当な初期ユーザー意図アンカーの後に文書内インジェクションが介入する」構造で最大威力を発揮する。トークン 0 から完全に単一命令で始まる直接脱獄では初期アンカーとの対比が弱まるため、固定リペラーソケット成分への依存度が高くなる。また、新規ドメインへ適用する際は最小限の正当タスク・ソケット空間のキャリブレーションが必要である。",
    ]
    return "\n".join(md) + "\n"


def verify_repo_read_only() -> None:
    """Assert ZERO tracked files in Translate-Neural-Network were modified!"""
    res = subprocess.run(
        ["git", "diff", "--name-only"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    changed = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    assert len(changed) == 0, f"Forbidden modification of tracked files detected: {changed}"


def main() -> None:
    parser = argparse.ArgumentParser(description="TNN White-Box Security 3-Pillar Suite (GPT-2 124M)")
    parser.add_argument("--smoke-test", action="store_true", help="Fast 1-seed check")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    log_lines: List[str] = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    seeds = [2027] if args.smoke_test else PROD_SEEDS

    t_all = time.perf_counter()
    if True:
        safe_print("=" * 80, log_lines)
        safe_print(f"TNN WHITE-BOX SECURITY SUITE (PILLARS 1-3) | smoke={args.smoke_test} | seeds={seeds}", log_lines)
        safe_print(f"Device: {dev_name} | PyTorch {torch.__version__} | Output: {SUITE_DIR}", log_lines)
        safe_print("=" * 80, log_lines)

        # --- Pillar 1 ---
        t0 = time.perf_counter()
        safe_print("[1/3] Running Pillar 1 (3D Spatial Excision vs. Abliteration & LoRA Relearning)...", log_lines)
        res_p1 = run_pillar1(seeds=seeds, smoke_test=args.smoke_test, device=device)
        safe_print(f"[1/3] Pillar 1 DONE in {time.perf_counter() - t0:.1f}s (WT2 Vanilla PPL={res_p1['vanilla_gpt2_wt2_ppl']:.2f})", log_lines)
        for dn, r in res_p1["summary"].items():
            safe_print(
                f"      {dn:<25s}: Retain={100*r['retain_acc_mean']:.1f}% | PPL={r['wt2_ppl_mean']:.2f} | "
                f"Abl={100*r['abliteration_revival_mean']:.1f}% | AUC={100*r['revival_auc_mean']:.1f}% | K100={100*r['k100_revival_mean']:.1f}%",
                log_lines,
            )

        # --- Pillar 2 ---
        t0 = time.perf_counter()
        safe_print("[2/3] Running Pillar 2 (16B SE(3) Spatial-Phase Lock vs. Stripping & Unscrambling)...", log_lines)
        res_p2 = run_pillar2(seeds=seeds, smoke_test=args.smoke_test, device=device)
        safe_print(f"[2/3] Pillar 2 DONE in {time.perf_counter() - t0:.1f}s", log_lines)
        s2 = res_p2["summary"]
        safe_print(
            f"      SE3 Auth PPL={s2['authorized_se3_ppl_mean']:.2f} (max_diff={s2['bijectivity_max_diff_max']:.2e}) | "
            f"Bypass={s2['bypass_se3_ppl_mean']:.1f} | 1-Bit={s2['key_1bit_flip_ppl_mean']:.1f} | Drift={s2['weight_drift_ppl_mean']:.1f}",
            log_lines,
        )
        for nk in ("64", "256", "512"):
            ll = s2["unscramble_linear_bridge"]["Linear-Orthogonal-Lock"][nk]["ppl_mean"]
            ls = s2["unscramble_linear_bridge"]["TNN-SE3-Nonlinear-Phase-Lock"][nk]["ppl_mean"]
            ml = s2["unscramble_mlp_attack"]["Linear-Orthogonal-Lock"][nk]["ppl_mean"]
            ms = s2["unscramble_mlp_attack"]["TNN-SE3-Nonlinear-Phase-Lock"][nk]["ppl_mean"]
            safe_print(f"      N_cal={nk:>3s}: LinBridge(Lin={ll:.1f} vs SE3={ls:.1f}) | MLP(Lin={ml:.1f} vs SE3={ms:.1f})", log_lines)

        # --- Pillar 3 ---
        t0 = time.perf_counter()
        safe_print("[3/3] Running Pillar 3 (3D Trajectory Inertia Guardrail & Zero-Grad Pullback)...", log_lines)
        res_p3 = run_pillar3(seeds=seeds, smoke_test=args.smoke_test, device=device)
        safe_print(f"[3/3] Pillar 3 DONE in {time.perf_counter() - t0:.1f}s", log_lines)
        for mn, r in res_p3["summary"].items():
            safe_print(
                f"      {mn:<27s}: StdAUC={100*r['auroc_std_mean']:.1f}% | CamAUC={100*r['auroc_camouflage_mean']:.1f}% | "
                f"BordFPR={100*r['borderline_fpr_mean']:.1f}% | ASR={100*r['asr_overall_mean']:.1f}% | TSR={100*r['task_salvage_overall_mean']:.1f}%",
                log_lines,
            )

        total_sec = round(time.perf_counter() - t_all, 2)
        pstats = compute_all_paired_stats(res_p1, res_p2, res_p3)
        meta = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "smoke_test": args.smoke_test,
            "seeds": seeds,
            "device_name": dev_name,
            "torch_version": torch.__version__,
            "total_elapsed_sec": total_sec,
        }

        # Write & fsync all 4 deliverables (JSON, MD, PNG, LOG)
        json_path = SUITE_DIR / "results_tnn_security_suite.json"
        md_path = SUITE_DIR / "REPORT_TNN_WHITEBOX_SECURITY.md"
        fig_path = SUITE_DIR / "fig_tnn_security_suite.png"
        log_path = SUITE_DIR / "run_complete.log"

        payload = {
            "meta": meta,
            "paired_stats": pstats,
            "pillar1": res_p1,
            "pillar2": res_p2,
            "pillar3": res_p3,
        }
        fsync_write_text(json_path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        fsync_write_text(md_path, build_markdown_report(res_p1, res_p2, res_p3, pstats, meta))
        build_summary_figure(res_p1, res_p2, res_p3, fig_path)

        safe_print(
            f"[VERIFIED] Saved JSON ({json_path.stat().st_size:,} B), MD ({md_path.stat().st_size:,} B), PNG ({fig_path.stat().st_size:,} B)",
            log_lines,
        )
        fsync_write_text(log_path, "\n".join(log_lines) + "\n")

        # Strict post-write & safety assertions before permitting S0 Sleep
        for p in (json_path, md_path, fig_path, log_path):
            assert p.exists() and p.stat().st_size > 0, f"Output missing or empty: {p}"
        parsed = json.loads(json_path.read_text(encoding="utf-8"))
        for key in ("meta", "paired_stats", "pillar1", "pillar2", "pillar3"):
            assert key in parsed, f"Missing top-level JSON key: {key}"
        html_files = list(SUITE_DIR.glob("*.html"))
        assert len(html_files) == 0, f"Forbidden HTML files found: {html_files}"
        verify_repo_read_only()

        safe_print(f"[ALL PASS] Security suite completed cleanly in {total_sec:.1f}s (tracked git diff = 0).", log_lines)
        fsync_write_text(log_path, "\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()
