"""
Phase 3: Unified Report Assembler for Plan 1 + Plan 2 Fair Showdown.
Reads phase1_results.json and phase2_results.json, writes & os.fsync()s:
  - sonnet_geonet/results_plan12_fair_showdown/summary_plan12_fair_showdown.json
  - sonnet_geonet/results_plan12_fair_showdown/summary_plan12_fair_showdown.md
"""
from datetime import datetime
import json
import math
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from models_plan12 import fsync_write_text, fsync_write_json


def fms(s: Dict[str, Any]) -> str:
    if not s or s.get("n", 0) == 0 or math.isnan(s.get("mean", float("nan"))):
        return "N/A"
    return f"{s['mean']:.3f} ± {s['sd']:.3f}"


def fp(p: float) -> str:
    if math.isnan(p):
        return "N/A"
    return f"{p:.2e}" if p < 0.0001 else f"{p:.4f}"


def build_markdown(p1: Dict[str, Any], p2: Dict[str, Any], meta: Dict[str, Any]) -> str:
    lines: List[str] = []
    lp = p1["localization_and_probes"]
    dp = p1["stage1_dual_pathway"]
    winner = p2["dev10_winner"]
    dev_sum = p2["dev10_summary"]
    t_arches = p2["test10_architectures"]
    pw = p2["test10_pairwise_wilcoxon"]

    lines.append("# Plan 1 & Plan 2 Report: Recipient Causal Localization, Diffusion Dynamics, and Fair Coupling-Budget Showdown")
    lines.append("")
    lines.append(f"- **Generated**: {meta['generated_at']}")
    lines.append(f"- **Device / Runtime**: CPU-only (`torch {meta['torch_version']}`, `threads={meta['torch_num_threads']}`, `N=48, D=20, T_MP=6, steps=3500`, `task_seed=2026`)")
    lines.append(f"- **Phase 1 Scope**: Symmetric Donor × Recipient Localization Matrix (`n=10` ring pairs, 0%-overlap disjoint controls + Rank-5 RRR / Time-Shared bottlenecks), `t=0..5` per-module linear decoding trajectories (`n=10`), and Stage 1 continuous Redundant Dual-Pathway metrics (`seeds 110–119`).")
    lines.append(f"- **Phase 2 Scope**: Dev-10 screening (`dev_init_seeds=220..229`) of 3 task-agnostic sparse GeoNet candidates → frozen **`GeoNet-Sparse*` = `{winner}`** → Test-10 (`test_init_seeds=200..209`) 4-model showdown (`GeoNet-Base [165, box=1.5]`, `GeoNet-Sparse*`, `LowRankGRU-Matched [168]`, `DenseGRU-2592 [2,592 active / 2,640 raw]`).")
    lines.append("")

    # ==================== PHASE 1 ====================
    lines.append("## Phase 1: Symmetric Donor × Recipient Causal Localization & Diffusion Dynamics (Zero Retraining)")
    lines.append("")
    lines.append("### 1.1 Symmetric Donor vs. Recipient Localization Matrix (Held-Out Unseen Test Pairs, `n = 10` Ring Pairs)")
    lines.append("")
    lines.append("| Condition (Donor → Recipient) | Overlap w/ Target | `GeoNet` AB-Mean (`p` vs Main) | `DenseGRU` AB-Mean (`p` vs Main) |")
    lines.append("|---|:---:|---|---|")

    cond_labels = [
        ("D_corr_to_R_corr", "**`D_corr → R_corr` (Main)**", "100% / 100%"),
        ("D_wrong_to_R_corr", "Donor: `D_wrong → R_corr`", "0% / 100%"),
        ("D_disjoint_rand_to_R_corr", "Donor: `D_disjoint_rand → R_corr`", "**0%** / 100%"),
        ("D_any_rand_to_R_corr", "Donor: `D_any_rand → R_corr` (old Ctrl 3b)", "~35–45% / 100%"),
        ("D_corr_to_R_wrong", "**Recipient: `D_corr → R_wrong`**", "100% / **0%**"),
        ("D_corr_to_R_disjoint_rand", "**Recipient: `D_corr → R_disjoint_rand`**", "100% / **0%**"),
        ("D_corr_to_R_any_rand", "**Recipient: `D_corr → R_any_rand`**", "100% / ~35–45%"),
    ]
    for ck, lbl, ov in cond_labels:
        gs = lp["geonet"]["cond_agg"][ck]["AB"]
        ds = lp["densegru"]["cond_agg"][ck]["AB"]
        gp = "—" if ck == "D_corr_to_R_corr" else f"`p={fp(lp['geonet']['wilcoxon_vs_main'][f'Main_vs_{ck}']['p_value'])}`"
        dp_v = "—" if ck == "D_corr_to_R_corr" else f"`p={fp(lp['densegru']['wilcoxon_vs_main'][f'Main_vs_{ck}']['p_value'])}`"
        lines.append(f"| {lbl} | {ov} | {fms(gs)} ({gp}) | {fms(ds)} ({dp_v}) |")
    lines.append("")

    # Asymmetry tests
    lines.append("**Direct Donor-vs-Recipient Asymmetry Tests (Paired Wilcoxon, `n = 10`):**")
    for arch_nm, ak in (("`GeoNet`", "geonet"), ("`DenseGRU`", "densegru")):
        asym = lp[ak]["wilcoxon_asymmetry"]
        w_dj = asym["D_disjoint_vs_R_disjoint"]
        w_wr = asym["D_wrong_vs_R_wrong"]
        w_an = asym["D_any_vs_R_any"]
        lines.append(
            f"- {arch_nm}: `D_disjoint` vs `R_disjoint` Δ=`{w_dj['delta_mean']:+.3f}` (`p={fp(w_dj['p_value'])}`); "
            f"`D_wrong` vs `R_wrong` Δ=`{w_wr['delta_mean']:+.3f}` (`p={fp(w_wr['p_value'])}`); "
            f"`D_any` vs `R_any` Δ=`{w_an['delta_mean']:+.3f}` (`p={fp(w_an['p_value'])}`)"
        )
    lines.append("")

    # Bottleneck diagnostics
    lines.append("### 1.2 DOF-Restricted Linear Mapping Diagnostics (Rank-5 RRR & Time-Shared Ridge, Held-Out Test AB-Mean)")
    lines.append("")
    lines.append("| Architecture & Map | `D_corr → R_corr` | `D_wrong → R_corr` (`p`) | `D_disjoint_rand → R_corr` (`p`) |")
    lines.append("|---|---:|---|---|")
    for arch_nm, ak in (("GeoNet", "geonet"), ("DenseGRU", "densegru")):
        ca = lp[ak]["cond_agg"]
        wm = lp[ak]["wilcoxon_vs_main"]
        lines.append(
            f"| {arch_nm}: Full Per-Step Ridge | **{fms(ca['D_corr_to_R_corr']['AB'])}** | "
            f"{fms(ca['D_wrong_to_R_corr']['AB'])} (`p={fp(wm['Main_vs_D_wrong_to_R_corr']['p_value'])}`) | "
            f"{fms(ca['D_disjoint_rand_to_R_corr']['AB'])} (`p={fp(wm['Main_vs_D_disjoint_rand_to_R_corr']['p_value'])}`) |"
        )
        for bm, bml in (("rank5_rrr", "Rank-5 RRR Bottleneck"), ("time_shared", "Time-Shared Single W")):
            ba = lp[ak]["bottlenecks_agg"][bm]
            lines.append(
                f"| {arch_nm}: {bml} | **{fms(ba['D_corr_to_R_corr'])}** | "
                f"{fms(ba['D_wrong_to_R_corr'])} (`p={fp(ba['wilcoxon_corr_vs_wrong']['p_value'])}`) | "
                f"{fms(ba['D_disjoint_rand_to_R_corr'])} (`p={fp(ba['wilcoxon_corr_vs_disjoint']['p_value'])}`) |"
            )
    lines.append("")

    # Per-timestep decoding trajectory
    lines.append("### 1.3 Message-Passing Timestep (`t = 0..5`) Linear Probe Accuracy (Held-Out Unseen Pairs, Chance = `0.200`, `n = 10`)")
    lines.append("")
    lines.append("| Arch & Target | Source Module | `t = 0` | `t = 1` | `t = 2` | `t = 3` | `t = 4` | `t = 5` |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for arch_nm, ak in (("GeoNet", "geonet"), ("DenseGRU", "densegru")):
        pa = lp[ak]["probes_agg"]
        for tgt_k, tgt_lbl in (("yA_from", "`yA`"), ("yB_from", "`yB`")):
            for mod in ("A", "B", "C"):
                vals = " | ".join(f"{pa[tgt_k][mod][t]['mean']:.3f}" for t in range(6))
                lines.append(f"| {arch_nm} {tgt_lbl} | Module `{mod}` | {vals} |")
    lines.append("")

    # Stage 1 continuous dual-pathway reanalysis
    lines.append("### 1.4 Stage 1 (`seeds 110–119`) Refined Continuous Dual-Pathway Re-Aggregation")
    lines.append("")
    lines.append("Replacing the over-strong `NoBridge` label with continuous `Bridge_Retention = max(0, (cut_acc_C - 0.20) / 0.80)` and `Bypass_Drop = intact_acc_C - cut_acc_C`:")
    lines.append("")
    lines.append("| Partition | Group | `Bypass_Drop` (`Mean ± SD`) | `Bridge_Retention` (`Mean ± SD`) | `IIA_Recovery` (`Mean ± SD`) | Refined Class Counts |")
    lines.append("|---|---|---:|---:|---:|---|")
    for pn in ("voronoi", "func_cka_auto"):
        d = dp[pn]
        cc = ", ".join(f"`{k}`:{v}" for k, v in d["class_counts"].items())
        lines.append(
            f"| `{pn}` | Failed 6 Branches | {fms(d['failed6_summary']['bypass_drop'])} | "
            f"{fms(d['failed6_summary']['bridge_retention'])} | {fms(d['failed6_summary']['iia_recovery'])} | {cc} |"
        )
        lines.append(
            f"| `{pn}` | Succeeded 14 Branches | {fms(d['succeeded14_summary']['bypass_drop'])} | "
            f"{fms(d['succeeded14_summary']['bridge_retention'])} | {fms(d['succeeded14_summary']['iia_recovery'])} | — |"
        )
    lines.append("")
    lines.append("| Failed Branch (`voronoi`) | Leak | Cut `acc_C` | `Bypass_Drop` | `Bridge_Retention` | IIA (`intact → cut`) | Refined Taxonomy |")
    lines.append("|---|---:|---:|---:|---:|---|---|")
    for b in dp["voronoi"]["all20_branches"]:
        if b["is_baseline_failed6"]:
            lines.append(
                f"| `s{b['seed']}-{b['branch']}` | {b['leak']:.2f} | {b['cut_acc_C']:.3f} | {b['bypass_drop']:.3f} | "
                f"{b['bridge_retention']:.3f} | {b['intact_iia']:.2f} → {b['cut_branch_iia']:.2f} ({b['iia_recovery']:+.2f}) | `{b['refined_class']}` |"
            )
    lines.append("")

    # ==================== PHASE 2 ====================
    lines.append("## Phase 2: Fair Coupling-Budget & Sparsity Showdown (`Dev-10 → Test-10`)")
    lines.append("")
    lines.append("### 2.1 Dev-10 Screening (`dev_init_seeds = 220..229`, `task_seed = 2026`, Zero Test-Seed Leakage)")
    lines.append("")
    lines.append(f"- **Frozen Winner (`GeoNet-Sparse*`)**: **`{winner}`** ({p2['dev10_selection_reason']})")
    lines.append("")
    lines.append("| Candidate | Coupling Params | Solved (`>=0.95`) | `voronoi` Macro IIA | `allport` Macro IIA | `func_cka_auto` IIA | **Selection Score `0.5*(vor+auto)`** | `ARI(F,V)` | `K/N` (`zero%`) | `leakC_max` |")
    lines.append("|---|---:|:---:|---:|---:|---:|---:|---:|---|---:|")
    for cname, ds in dev_sum.items():
        mark = " **(WINNER)**" if cname == winner else ""
        lines.append(
            f"| `{cname}`{mark} | {ds['cfg']['coupling_params']} | {ds['n_solved']}/10 | "
            f"{fms(ds['voronoi_macro'])} | {fms(ds['allport_macro'])} | {fms(ds['func_cka_auto_macro'])} | "
            f"**{fms(ds['combo_score'])}** | {fms(ds['ari_func_vor'])} | "
            f"{ds['K_sum_per_N']['mean']:.2f} ({ds['K_exact_zero_frac']['mean']*100:.0f}%) | {fms(ds['leak_vorC_max'])} |"
        )
    lines.append("")

    lines.append("### 2.2 Test-10 Four-Model Fair Showdown (`test_init_seeds = 200..209`, `task_seed = 2026`, `n = 10`)")
    lines.append("")
    lines.append("*Note: `GeoNet-Base` uses the repository's original `GeoNetMultiPort` checkpoints (`box=1.5, sigma=0.6`, 165 coupling params, 5,000 total). For `LowRankGRU-Matched` (non-metric inner product, 168 coupling params), `voronoi`/`allport`/`ARI` are computed formally on its 3D latent vectors `(U, W_in, W_out)` to contrast arbitrary 3D vectors against true Euclidean distance coupling.*")
    lines.append("")
    lines.append("| Model | Coupling Params (Total) | Solved | `K/N` (`zero%`) | `leakC` (`auto`/`vor`) | **`func_cka_auto` Self-IIA** | `voronoi` Macro IIA | `allport` Macro IIA | `ARI(F,V)` | **Transplant Main** | `D_disjoint → R_corr` (Gap) | `D_corr → R_disjoint` (Gap) |")
    lines.append("|---|---:|:---:|---|---|---:|---:|---:|---:|---:|---|---|")
    for ak in ("GeoNet-Base", "GeoNet-Sparse*", "LowRankGRU-Matched", "DenseGRU-2592"):
        s = t_arches[ak]["summary"]
        pr = s["params"]
        lk_v = "—" if math.isnan(s["leak_vorC_max"]["mean"]) else f"{s['leak_vorC_max']['mean']:.2f}"
        lines.append(
            f"| **{ak}** | {pr['coupling_params_active']} ({pr['total_params']}) | {s['n_solved']}/10 | "
            f"{s['K_sum_per_N']['mean']:.2f} ({s['K_exact_zero_frac']['mean']*100:.0f}%) | "
            f"{s['leak_autoC_max']['mean']:.2f} / {lk_v} | **{fms(s['func_cka_auto_macro'])}** | "
            f"{fms(s['voronoi_macro'])} | {fms(s['allport_macro'])} | {fms(s['ari_func_vor'])} | "
            f"**{fms(s['transplant_main_AB'])}** | "
            f"{s['transplant_donor_disjoint_AB']['mean']:.3f} ({s['donor_specificity_gap']['mean']:+.3f}) | "
            f"{s['transplant_recip_disjoint_AB']['mean']:.3f} ({s['recip_specificity_gap']['mean']:+.3f}) |"
        )
    lines.append("")

    lines.append("### 2.3 Key Pairwise Paired Wilcoxon Signed-Rank Tests (Test-10, `n = 10`, Two-Sided)")
    lines.append("")
    lines.append("| Comparison (`X vs Y`) | `func_cka_auto` IIA (`Δ, p`) | `voronoi` IIA (`Δ, p`) | `ARI(F,V)` (`Δ, p`) | `K/N` (`Δ, p`) | Transplant Main (`Δ, p`) | Donor Spec. Gap (`Δ, p`) |")
    lines.append("|---|---|---|---|---|---|---|")
    for k, lbl in (
        ("Sparse_vs_Base", "`GeoNet-Sparse*` vs `GeoNet-Base`"),
        ("Sparse_vs_LowRank", "`GeoNet-Sparse*` vs `LowRankGRU-Matched` (168p fair)"),
        ("Sparse_vs_Dense", "`GeoNet-Sparse*` vs `DenseGRU-2592` (16x budget)"),
        ("Base_vs_LowRank", "`GeoNet-Base` vs `LowRankGRU-Matched`"),
        ("LowRank_vs_Dense", "`LowRankGRU-Matched` vs `DenseGRU-2592`"),
    ):
        c = pw[k]
        def cell(m: str) -> str:
            if m not in c:
                return "—"
            w = c[m]
            return f"{w['delta_mean']:+.3f} (`p={fp(w['p_value'])}`)"
        lines.append(
            f"| {lbl} | {cell('func_cka_auto_macro')} | {cell('voronoi_macro')} | {cell('ari_func_vor')} | "
            f"{cell('K_sum_per_N')} | {cell('transplant_main_AB')} | {cell('donor_specificity_gap')} |"
        )
    lines.append("")

    # ==================== JAPANESE SUMMARY ====================
    g_p1 = lp["geonet"]["cond_agg"]
    d_p1 = lp["densegru"]["cond_agg"]
    s_base = t_arches["GeoNet-Base"]["summary"]
    s_sp = t_arches["GeoNet-Sparse*"]["summary"]
    s_lr = t_arches["LowRankGRU-Matched"]["summary"]
    s_dn = t_arches["DenseGRU-2592"]["summary"]

    lines.append("## Phase 3: ソネット先生・オーパス先生共有用サマリー（日本語）")
    lines.append("")
    lines.append("1. **案1（受け手側の因果局在性 vs ドナー側の情報拡散）**：")
    lines.append(
        f"   - **重複 0% の厳密な対称比較**で、ドナー側を正解外ランダムへ変えても（`D_disjoint_rand → R_corr`）"
        f"`GeoNet` `{fms(g_p1['D_disjoint_rand_to_R_corr']['AB'])}` / `DenseGRU` `{fms(d_p1['D_disjoint_rand_to_R_corr']['AB'])}` と相当残る一方、"
        f"**レシピエント（書き換え先）を正解外ランダムへ変えると（`D_corr → R_disjoint_rand`）** "
        f"`GeoNet` **`{fms(g_p1['D_corr_to_R_disjoint_rand']['AB'])}`**（`R_wrong`: `{fms(g_p1['D_corr_to_R_wrong']['AB'])}`） / "
        f"`DenseGRU` **`{fms(d_p1['D_corr_to_R_disjoint_rand']['AB'])}`**（`R_wrong`: `{fms(d_p1['D_corr_to_R_wrong']['AB'])}`）へ劇的に崩壊しました"
        f"（`D_disjoint` vs `R_disjoint` の非対称性検定：`GeoNet p={fp(lp['geonet']['wilcoxon_asymmetry']['D_disjoint_vs_R_disjoint']['p_value'])}`, "
        f"`DenseGRU p={fp(lp['densegru']['wilcoxon_asymmetry']['D_disjoint_vs_R_disjoint']['p_value'])}`）。"
    )
    lines.append(
        f"   - **時刻別線形デコード（`t=0..5`）**：`t=0` では `yA` は主に Module A に局在（`GeoNet` A:`{lp['geonet']['probes_agg']['yA_from']['A'][0]['mean']:.2f}` vs B:`{lp['geonet']['probes_agg']['yA_from']['B'][0]['mean']:.2f}` / C:`{lp['geonet']['probes_agg']['yA_from']['C'][0]['mean']:.2f}`；"
        f"`DenseGRU` A:`{lp['densegru']['probes_agg']['yA_from']['A'][0]['mean']:.2f}` vs B:`{lp['densegru']['probes_agg']['yA_from']['B'][0]['mean']:.2f}` / C:`{lp['densegru']['probes_agg']['yA_from']['C'][0]['mean']:.2f}`）しつつ、"
        f"`t=2..5` の内部通信で他モジュールへ拡散（`t=5` 時点で `DenseGRU` B:`{lp['densegru']['probes_agg']['yA_from']['B'][5]['mean']:.2f}`・C:`{lp['densegru']['probes_agg']['yA_from']['C'][5]['mean']:.2f}`）することが可視化されました。"
        f"これにより**「因果的実行部位（受け手側）は強く局在し、表現情報（ドナー側）は通信で拡散する」**という実体が確定しました。"
    )
    lines.append(
        f"   - **Stage 1 二重経路の精緻化**：失敗 6 枝（`voronoi`）は `Bypass_Drop = {fms(dp['voronoi']['failed6_summary']['bypass_drop'])}` である一方、"
        f"`Bridge_Retention = {fms(dp['voronoi']['failed6_summary']['bridge_retention'])}` が残存しており、完全無橋ではなく「冗長な二重経路（`Redundant_Dual_Pathway`）」として記述するのが正確です。"
    )
    lines.append(f"2. **案2（結合パラメータ数・疎結合度を揃えた4モデル公平対決, Dev-10 `220..229` → Test-10 `200..209`）**：")
    lines.append(
        f"   - Dev-10 自動選定で **`{winner}`** が凍結され（Dev-10 収束 `{dev_sum[winner]['n_solved']}/10`, `vor={dev_sum[winner]['voronoi_macro']['mean']:.3f}`, `auto={dev_sum[winner]['func_cka_auto_macro']['mean']:.3f}`）、テスト用 10 seed (`200..209`) で4モデルを直接比較しました。"
    )
    lines.append(
        f"   - **`GeoNet-Base`（165p）**：`K/N={s_base['K_sum_per_N']['mean']:.2f}`, `auto IIA={fms(s_base['func_cka_auto_macro'])}`, `voronoi={fms(s_base['voronoi_macro'])}`, `ARI={fms(s_base['ari_func_vor'])}`, Transplant Main=`{fms(s_base['transplant_main_AB'])}`"
    )
    lines.append(
        f"   - **`GeoNet-Sparse*`（{s_sp['params']['coupling_params_active']}p）**：収束 `{s_sp['n_solved']}/10`, `K/N={s_sp['K_sum_per_N']['mean']:.2f}`（厳密ゼロ率 `{s_sp['K_exact_zero_frac']['mean']*100:.0f}%`）, `auto IIA={fms(s_sp['func_cka_auto_macro'])}`, `voronoi={fms(s_sp['voronoi_macro'])}`, `ARI={fms(s_sp['ari_func_vor'])}`, Transplant Main=`{fms(s_sp['transplant_main_AB'])}`（ドナー特異性ギャップ `{s_sp['donor_specificity_gap']['mean']:+.3f}`）"
    )
    lines.append(
        f"   - **`LowRankGRU-Matched`（168p, 非空間同予算）**：収束 `{s_lr['n_solved']}/10`, `K/N={s_lr['K_sum_per_N']['mean']:.2f}`, `auto IIA={fms(s_lr['func_cka_auto_macro'])}`, 形式 `voronoi(U,W_out)={fms(s_lr['voronoi_macro'])}`, `ARI={fms(s_lr['ari_func_vor'])}`, Transplant Main=`{fms(s_lr['transplant_main_AB'])}`"
    )
    lines.append(
        f"   - **`DenseGRU-2592`（2,592p, 16倍予算上限）**：収束 `{s_dn['n_solved']}/10`, `K/N={s_dn['K_sum_per_N']['mean']:.2f}`, `auto IIA={fms(s_dn['func_cka_auto_macro'])}`, Transplant Main=`{fms(s_dn['transplant_main_AB'])}`"
    )
    lines.append(
        f"   - **主要検定（Test-10）**：`GeoNet-Sparse*` vs `GeoNet-Base`（`auto IIA p={fp(pw['Sparse_vs_Base']['func_cka_auto_macro']['p_value'])}`, `voronoi p={fp(pw['Sparse_vs_Base']['voronoi_macro']['p_value'])}`, `K/N p={fp(pw['Sparse_vs_Base']['K_sum_per_N']['p_value'])}`, `Transplant p={fp(pw['Sparse_vs_Base']['transplant_main_AB']['p_value'])}`）；"
        f"`GeoNet-Sparse*` vs `LowRankGRU-Matched`（168p 公平対決：`auto IIA p={fp(pw['Sparse_vs_LowRank']['func_cka_auto_macro']['p_value'])}`, `voronoi p={fp(pw['Sparse_vs_LowRank']['voronoi_macro']['p_value'])}`, `Transplant p={fp(pw['Sparse_vs_LowRank']['transplant_main_AB']['p_value'])}`）；"
        f"`GeoNet-Sparse*` vs `DenseGRU-2592`（`auto IIA p={fp(pw['Sparse_vs_Dense']['func_cka_auto_macro']['p_value'])}`, `Transplant p={fp(pw['Sparse_vs_Dense']['transplant_main_AB']['p_value'])}`）。"
    )
    lines.append("")
    return "\n".join(lines) + "\n"


def main():
    p1_path = OUT_DIR / "phase1_results.json"
    p2_path = OUT_DIR / "phase2_results.json"
    assert p1_path.exists() and p2_path.exists(), "Phase 1 and Phase 2 JSON outputs must exist!"
    p1 = json.loads(p1_path.read_text(encoding="utf-8"))
    p2 = json.loads(p2_path.read_text(encoding="utf-8"))

    meta = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "device": "cpu",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torch_num_threads": int(torch.get_num_threads()),
        "phase1_elapsed_sec": p1["elapsed_sec"],
        "phase2_elapsed_sec": p2["elapsed_sec"],
    }

    unified = {"metadata": meta, "phase1": p1, "phase2": p2}
    json_path = OUT_DIR / "summary_plan12_fair_showdown.json"
    md_path = OUT_DIR / "summary_plan12_fair_showdown.md"
    fsync_write_json(json_path, unified)
    fsync_write_text(md_path, build_markdown(p1, p2, meta))

    assert json_path.stat().st_size > 1000 and md_path.stat().st_size > 1000
    print(
        f"=== Phase 3 REPORT ASSEMBLED & FSYNCED ===\n"
        f"  JSON: {json_path} ({json_path.stat().st_size} B)\n"
        f"  MD  : {md_path} ({md_path.stat().st_size} B)",
        flush=True,
    )


if __name__ == "__main__":
    main()
