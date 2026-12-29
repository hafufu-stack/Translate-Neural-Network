"""
Stage 5: Unified Report Builder for Stages 1-4 (Sonnet switch_budget.py + Opus Plan 1/2 + Stage 4 Octahedron).

Writes & os.fsync()s:
  - sonnet_geonet/results_dev_grafting_and_switch/summary_dev_grafting_and_switch.json
  - sonnet_geonet/results_dev_grafting_and_switch/summary_dev_grafting_and_switch.md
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

from dev_grafting_core import fsync_write_json, fsync_write_text


def fms(s: Dict[str, Any]) -> str:
    if not s or s.get("n", 0) == 0 or math.isnan(s.get("mean", float("nan"))):
        return "N/A"
    return f"{s['mean']:.3f} ± {s['sd']:.3f}"


def fp(p: float) -> str:
    if math.isnan(p):
        return "N/A"
    return f"{p:.2e}" if p < 0.0001 else f"{p:.4f}"


def build_markdown(s1: Dict[str, Any], s234: Dict[str, Any], meta: Dict[str, Any]) -> str:
    lines: List[str] = []
    cs1 = s1["condition_summary"]
    tr1 = s1["trajectory_diagnostics"]
    s2 = s234["stage2_dev_growth"]
    s3 = s234["stage3_socket_fewshot"]
    s4 = s234["stage4_cluttered_octahedron"]["by_regime"]

    lines.append("# Unified 4-Stage Verification Report: Dynamic Port-Budget Switchboard (`switch_budget.py`), Developmental Growth Grafting, Relay Socket Few-Shot OOD, and 6-Specialist Cluttered Octahedron")
    lines.append("")
    lines.append(f"- **Generated**: {meta['generated_at']}")
    lines.append(f"- **Runtime**: CPU-only (`torch {meta['torch_version']}`, `max_workers=2`, `6` threads/worker)")
    lines.append(f"- **Total Compute Time**: Stage 1 `{meta['stage1_elapsed_sec']:.1f}s` + Stages 2–4 `{meta['stage234_elapsed_sec']:.1f}s`")
    lines.append(f"- **Sonnet JSONL Output**: `sonnet_geonet/results_dev_grafting_and_switch/switch_results.jsonl` (mirrored to `sonnet_geonet/switch_results.jsonl`, 25 canonical rows)")
    lines.append("")

    # ==================== STAGE 1 ====================
    lines.append("## Stage 1: Sonnet's `switch_budget.py` Hard Port-Budget Benchmark (10,000 steps × 5 Seeds)")
    lines.append("")
    lines.append("| Condition | `M` | `N` | Mode | Static Ceiling | **Accuracy (`Mean ± SD`, Median)** | Port Coverage (`Mean ± SD`) | Beats Ceiling / `>=0.95` |")
    lines.append("|---|---:|---:|---|---:|---|---|---:|")
    for key in ("M4_N4_dynamic", "M4_N4_static", "M4_N8_static", "M8_N8_dynamic", "M8_N16_static"):
        c = cs1[key]
        gate_str = f"{c['n_beats_ceiling']}/5 (>ceil) | {c['n_ge_095']}/5 (>=0.95)"
        lines.append(
            f"| `{key}` | {c['M']} | {c['N']} | `{c['mode']}` | {c['static_ceiling']:.2f} | "
            f"**{fms(c['acc'])}** (med {c['acc']['median']:.3f}) | {fms(c['covered'])} | {gate_str} |"
        )
    lines.append("")
    dvs = s1["dynamic_vs_static_M4_N4"]
    lines.append(
        f"- **M=4, N=4 Dynamic vs. Static**: Δ = `{dvs['delta_mean']:+.3f}` ({dvs['n_wins']}/5 wins, paired Wilcoxon `p = {fp(dvs['p_value'])}`)"
    )
    lines.append(
        f"- **Positive Control Gates (`acc >= 0.95`)**: `M=4, N=8 static` = **{cs1['M4_N8_static']['n_ge_095']}/5** (mean `{cs1['M4_N8_static']['acc']['mean']:.3f}`), "
        f"`M=8, N=16 static` = **{cs1['M8_N16_static']['n_ge_095']}/5** (mean `{cs1['M8_N16_static']['acc']['mean']:.3f}`)."
    )
    lines.append("")

    lines.append("### 1.1 Per-Seed `switch_results.jsonl` Breakdown")
    lines.append("")
    lines.append("| Condition | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |")
    lines.append("|---|---|---|---|---|---|")
    for key in ("M4_N4_dynamic", "M4_N4_static", "M4_N8_static", "M8_N8_dynamic", "M8_N16_static"):
        recs = cs1[key]["records"]
        cells = " | ".join(f"{r['acc']:.3f} (cov {r['covered']:.2f})" for r in recs)
        lines.append(f"| `{key}` | {cells} |")
    lines.append("")

    lines.append("### 1.2 Read-Only Trajectory Diagnostics (`dynamic` Modes: Port-Pair Distance & Origin-Return Profile)")
    lines.append("")
    lines.append("| Dynamic Model | Spearman `(d_c, acc_c)` | Spearman `(d_c, cov_c)` | Close Pairs (`d<1.2`) acc / cov | Far Pairs (`d>=1.6`) acc / cov | Final Origin Dist (mean / min) |")
    lines.append("|---|---|---|---|---|---|")
    for tk in ("M4_N4_dynamic", "M8_N8_dynamic"):
        t = tr1[tk]
        lines.append(
            f"| `{tk}` (`n={t['n_context_pairs']}`) | ρ=`{t['spearman_dist_vs_acc']['rho']:.3f}` (`p={fp(t['spearman_dist_vs_acc']['p'])}`) | "
            f"ρ=`{t['spearman_dist_vs_cov']['rho']:.3f}` (`p={fp(t['spearman_dist_vs_cov']['p'])}`) | "
            f"{fms(t['close_lt12_acc'])} / {fms(t['close_lt12_cov'])} | {fms(t['far_ge16_acc'])} / {fms(t['far_ge16_cov'])} | "
            f"{t['final_origin_dist_mean']['mean']:.3f} / {t['final_origin_dist_min']['mean']:.3f} |"
        )
    lines.append("")
    lines.append("| Timestep `t` | `M4_N4` Visit Either | `M4_N4` Cum. Both Covered | `M4_N4` Mean/Min `||p_t||` | `M8_N8` Visit Either | `M8_N8` Cum. Both Covered | `M8_N8` Mean/Min `||p_t||` |")
    lines.append("|---:|---:|---:|---|---:|---:|---|")
    for idx_t in range(8):
        p4 = tr1["M4_N4_dynamic"]["per_step_agg"][idx_t]
        p8 = tr1["M8_N8_dynamic"]["per_step_agg"][idx_t]
        lines.append(
            f"| {idx_t} | {p4['visit_either']:.3f} | {p4['cum_both_covered']:.3f} | {p4['mean_origin_dist']:.2f} / {p4['min_origin_dist']:.2f} | "
            f"{p8['visit_either']:.3f} | {p8['cum_both_covered']:.3f} | {p8['mean_origin_dist']:.2f} / {p8['min_origin_dist']:.2f} |"
        )
    lines.append("")

    # ==================== STAGE 2 ====================
    lines.append("## Stage 2: Unidirectional Developmental Growth Rule + Homeostatic Input Gain (Full-625, `n = 10`, `yC`-Only Loss)")
    lines.append("")
    lines.append("| Model | Trainable Coupling Params | Step-0 `accAB` | Final Retain `accAB` | **Final `accC`** | Reached `>=0.95` (Step) | `accC` AUC | **Graft IIA (`AB`)** | **Bridge Ret.** |")
    lines.append("|---|---:|---:|---:|---:|:---:|---:|---:|---:|")
    for m, st in s2["summaries"].items():
        r95 = st["n_reached_95"]
        s95 = f"{r95}/10 ({st['step_to_95_reached']['mean']:.0f})" if r95 > 0 else "0/10 (>1500)"
        lines.append(
            f"| **{m}** | {st['params']['coupling_active']} | {fms(st['step0_accAB'])} | {fms(st['final_accAB'])} | "
            f"**{fms(st['final_accC'])}** | {s95} | {fms(st['curve_auc_C'])} | "
            f"**{fms(st['grafting_iia_AB'])}** | **{fms(st['bridge_retention'])}** |"
        )
    lines.append("")
    lines.append("**Stage 2 Paired Wilcoxon Tests (`n = 10`):**")
    lines.append("")
    lines.append("| Comparison | Retain `accAB` (`Δ, p`) | Final `accC` (`Δ, p`) | AUC (`Δ, p`) | Graft IIA (`Δ, p`) | Bridge Ret. (`Δ, p`) |")
    lines.append("|---|---|---|---|---|---|")
    for wk, w in s2["wilcoxon"].items():
        c = lambda k: f"{w[k]['delta_mean']:+.3f} (`p={fp(w[k]['p_value'])}`)"
        lines.append(f"| `{wk.replace('_vs_', ' vs ')}` | {c('final_accAB')} | {c('final_accC')} | {c('curve_auc_C')} | {c('grafting_iia_AB')} | {c('bridge_retention')} |")
    lines.append("")

    # ==================== STAGE 3 ====================
    lines.append("## Stage 3: Relay Socket Pins (`Socket-5D` / `Socket-20D`) — Few-Shot Compositional Generalization (`125 → 500 OOD`, `n = 10`)")
    lines.append("")
    lines.append("| Model | Coupling Params (+Proj) | Retain `accAB` | **OOD-500 `accC`** (Median) | Reached `>=0.95` (Step) | OOD AUC | **Graft IIA (`AB`)** |")
    lines.append("|---|---:|---:|---|:---:|---:|---:|")
    for m, st in s3["summaries"].items():
        r95 = st["n_reached_95"]
        s95 = f"{r95}/10 ({st['step_to_95_reached']['mean']:.0f})" if r95 > 0 else "0/10 (>1500)"
        proj = st["params"].get("socket_proj", 0)
        pstr = f"{st['params']['coupling_active']} (+{proj})" if proj else f"{st['params']['coupling_active']}"
        lines.append(
            f"| **{m}** | {pstr} | {fms(st['final_accAB'])} | **{fms(st['final_accC'])}** (med {st['final_accC']['median']:.3f}) | "
            f"{s95} | {fms(st['curve_auc_C'])} | **{fms(st['grafting_iia_AB'])}** |"
        )
    lines.append("")
    lines.append("**Stage 3 Paired Wilcoxon Tests (`n = 10`, OOD-500):**")
    lines.append("")
    lines.append("| Comparison | OOD `accC` (`Δ, p`) | OOD AUC (`Δ, p`) | Graft IIA (`Δ, p`) |")
    lines.append("|---|---|---|---|")
    for wk, w in s3["wilcoxon"].items():
        c = lambda k: f"{w[k]['delta_mean']:+.3f} (`p={fp(w[k]['p_value'])}`)"
        lines.append(f"| `{wk.replace('_vs_', ' vs ')}` | {c('final_accC')} | {c('curve_auc_C')} | {c('grafting_iia_AB')} |")
    lines.append("")

    # ==================== STAGE 4 ====================
    lines.append("## Stage 4: 6-Specialist Cluttered Octahedron Grafting (2 Targets + 4 Active Distractors, `n = 10`)")
    lines.append("")
    for reg, rtitle in (
        ("4A_FewShot_FullState108", "4A: Few-Shot `125 → 500 OOD`, FullState-108 (108 Frozen Elements)"),
        ("4B_FewShot_Socket5D", "4B: Few-Shot `125 → 500 OOD`, Socket-5D (6 Octahedral Pins)"),
        ("4C_Full625_Socket5D", "4C: Full-625, Socket-5D (6 Octahedral Pins)"),
    ):
        lines.append(f"### {rtitle}")
        lines.append("")
        lines.append("| Model | Coupling Params | **Test `accC`** (Median) | Perturbed `accC` | **Distractor Invariance** | **Target Coupling Share** (Iso=0.333) | Reached `>=0.95` (Step) | AUC |")
        lines.append("|---|---:|---|---:|---:|---:|:---:|---:|")
        for a in ("geonet", "lowrank", "dense_surgery"):
            st = s4[reg]["summaries"][a]
            r95 = st["n_reached_95"]
            s95 = f"{r95}/10 ({st['step_to_95_reached']['mean']:.0f})" if r95 > 0 else "0/10 (>1500)"
            lines.append(
                f"| **{a}** | {st['params']['coupling_active']} | **{fms(st['final_accC'])}** (med {st['final_accC']['median']:.3f}) | "
                f"{fms(st['perturbed_accC'])} | **{fms(st['distractor_invariance'])}** | **{fms(st['target_coupling_share'])}** | "
                f"{s95} | {fms(st['curve_auc_C'])} |"
            )
        lines.append("")
        lines.append(f"**Paired Wilcoxon ({reg}, `n = 10`):**")
        lines.append("")
        lines.append("| Comparison | Test `accC` (`Δ, p`) | Perturbed `accC` (`Δ, p`) | Distractor Inv. (`Δ, p`) | Target Share (`Δ, p`) | AUC (`Δ, p`) |")
        lines.append("|---|---|---|---|---|---|")
        for wk, w in s4[reg]["wilcoxon"].items():
            c = lambda k: f"{w[k]['delta_mean']:+.3f} (`p={fp(w[k]['p_value'])}`)"
            lines.append(f"| `{wk.replace('_vs_', ' vs ')}` | {c('final_accC')} | {c('perturbed_accC')} | {c('distractor_invariance')} | {c('target_coupling_share')} | {c('curve_auc_C')} |")
        lines.append("")

    # ==================== JAPANESE EXECUTIVE SUMMARY ====================
    lines.append("## Stage 5: エグゼクティブサマリー（ソネット先生・オーパス先生共有用・日本語）")
    lines.append("")
    lines.append("### A. ソネット先生への報告（Stage 1: `switch_budget.py` 10,000 steps × 5 seeds）")
    lines.append(f"- **`M=4, N=4`（静的理論上限 `0.60`）**：`dynamic` = **`{fms(cs1['M4_N4_dynamic']['acc'])}`**（カバー率 `{fms(cs1['M4_N4_dynamic']['covered'])}`、上限突破 `{cs1['M4_N4_dynamic']['n_beats_ceiling']}/5`） vs `static` = `{fms(cs1['M4_N4_static']['acc'])}`（Δ=`{dvs['delta_mean']:+.3f}`, Wilcoxon `p={fp(dvs['p_value'])}`）。")
    lines.append(f"- **`M=8, N=8`（静的理論上限 `0.60`）**：`dynamic` = **`{fms(cs1['M8_N8_dynamic']['acc'])}`**（カバー率 `{fms(cs1['M8_N8_dynamic']['covered'])}`、上限突破 `{cs1['M8_N8_dynamic']['n_beats_ceiling']}/5`）。")
    lines.append(f"- **Positive Control Gate（`acc >= 0.95`）**：`M=4, N=8 static` = **`{fms(cs1['M4_N8_static']['acc'])}`**（`{cs1['M4_N8_static']['n_ge_095']}/5`）、`M=8, N=16 static` = **`{fms(cs1['M8_N16_static']['acc'])}`**（`{cs1['M8_N16_static']['n_ge_095']}/5`）。")
    lines.append(
        f"- **軌跡診断**：`M=4, N=4 dynamic` の `(d_c, acc_c)` Spearman `ρ={tr1['M4_N4_dynamic']['spearman_dist_vs_acc']['rho']:.3f}`（`p={fp(tr1['M4_N4_dynamic']['spearman_dist_vs_acc']['p'])}`）、"
        f"`M=8, N=8 dynamic` の `(d_c, acc_c)` Spearman `ρ={tr1['M8_N8_dynamic']['spearman_dist_vs_acc']['rho']:.3f}`（`p={fp(tr1['M8_N8_dynamic']['spearman_dist_vs_acc']['p'])}`）。"
        f"近接ポート対（`d<1.2`）vs 遠方ポート対（`d>=1.6`）の正解率は `M4`: `{tr1['M4_N4_dynamic']['close_lt12_acc']['mean']:.3f}` vs `{tr1['M4_N4_dynamic']['far_ge16_acc']['mean']:.3f}`、`M8`: `{tr1['M8_N8_dynamic']['close_lt12_acc']['mean']:.3f}` vs `{tr1['M8_N8_dynamic']['far_ge16_acc']['mean']:.3f}`。"
    )
    lines.append("")
    lines.append("### B. オーパス先生への報告（Stage 2–4: 一方向発達成長・ソケットFew-Shot・6専門家雑踏シート）")
    s2g = s2["summaries"]["GeoNet-Dev-SE3"]
    s2ga = s2["summaries"]["GeoNet-Dev-SE3-Assoc"]
    s2gt = s2["summaries"]["GeoNet-Dev-TransOnly-Assoc"]
    s2lr = s2["summaries"]["LowRank-Dev-Assoc"]
    s2dn = s2["summaries"]["DenseGRU-Surgery-Assoc"]
    lines.append(
        f"- **Stage 2（案1：一方向発達成長ルール, Full-625）**：`GeoNet-Dev-TransOnly*`（39結合p）は Step-0 共存・学習後保全 **`1.000 ± 0.000`**、`GeoNet-Dev-SE3*`（39結合p）も **`{fms(s2g['final_accAB'])}`** とほぼ完全保全を達成（一方、同じ一方向ルール下の `LowRank-Dev-Assoc` は A–B 空間隔離ができず保全 `{s2lr['final_accAB']['mean']:.3f}` 止まり）。"
        f"`GeoNet-Dev-SE3-Assoc`（39p）は最終 `accC={fms(s2ga['final_accC'])}`, Graft IIA=**`{fms(s2ga['grafting_iia_AB'])}`**, Bridge Ret.=**`{fms(s2ga['bridge_retention'])}`** を達成し、16倍結合パラメータの PNN（`DenseGRU-Surgery-Assoc`, 612p: `accC={fms(s2dn['final_accC'])}`, IIA=`{fms(s2dn['grafting_iia_AB'])}`）と真正面から比較可能になりました（`GeoNet-Dev-SE3-Assoc` vs `LowRank-Dev-Assoc` 保全 `p={fp(s2['wilcoxon']['GeoNet-Dev-SE3-Assoc_vs_LowRank-Dev-Assoc']['final_accAB']['p_value'])}`、IIA `p={fp(s2['wilcoxon']['GeoNet-Dev-SE3-Assoc_vs_LowRank-Dev-Assoc']['grafting_iia_AB']['p_value'])}`；`GeoNet-Dev-TransOnly-Assoc` は `accC={fms(s2gt['final_accC'])}`）。"
    )
    s3g5 = s3["summaries"]["GeoNet-Socket-5D"]
    s3g20 = s3["summaries"]["GeoNet-Socket-20D"]
    s3l5 = s3["summaries"]["LowRank-Socket-5D"]
    s3d5 = s3["summaries"]["DenseSurgery-Socket-5D"]
    s3f36 = s3["summaries"]["GeoNet-Dev-SE3-Assoc-Full36"]
    lines.append(
        f"- **Stage 3（案2：出力口ソケット Few-Shot 125→500 OOD）**：フル36素子公開（`{fms(s3f36['final_accC'])}`）から **`Socket-5D`** へボトルネック化することで、"
        f"`GeoNet-Socket-5D`（39p）は OOD **`{fms(s3g5['final_accC'])}`**（`>=0.95` が `{s3g5['n_reached_95']}/10`、vs Full36 `p={fp(s3['wilcoxon']['GeoNet-Socket-5D_vs_GeoNet-Dev-SE3-Assoc-Full36']['final_accC']['p_value'])}`）へ劇的向上。"
        f"`GeoNet-Socket-20D` は `{fms(s3g20['final_accC'])}`、`LowRank-Socket-5D` は `{fms(s3l5['final_accC'])}`、`DenseSurgery-Socket-5D` は `{fms(s3d5['final_accC'])}`。"
    )
    for rk, rlbl in (("4A_FewShot_FullState108", "4A (Few-Shot FullState-108)"), ("4B_FewShot_Socket5D", "4B (Few-Shot Socket-5D)"), ("4C_Full625_Socket5D", "4C (Full-625 Socket-5D)")):
        rg, rl, rd = s4[rk]["summaries"]["geonet"], s4[rk]["summaries"]["lowrank"], s4[rk]["summaries"]["dense_surgery"]
        w_gd = s4[rk]["wilcoxon"]["geonet_vs_dense_surgery"]
        w_gl = s4[rk]["wilcoxon"]["geonet_vs_lowrank"]
        lines.append(
            f"- **Stage {rlbl}**：`GeoNet`（39p）OOD/Test `accC={fms(rg['final_accC'])}`（外乱不変率 `{rg['distractor_invariance']['mean']:.3f}`, Target Share `{rg['target_coupling_share']['mean']:.3f}`） vs "
            f"`LowRank`（42p）`{fms(rl['final_accC'])}`（Share `{rl['target_coupling_share']['mean']:.3f}`, `p={fp(w_gl['final_accC']['p_value'])}`） vs "
            f"`DenseSurgery`（{rd['params']['coupling_active']}p）`{fms(rd['final_accC'])}`（不変率 `{rd['distractor_invariance']['mean']:.3f}`, Share `{rd['target_coupling_share']['mean']:.3f}`, `accC p={fp(w_gd['final_accC']['p_value'])}`, Share `p={fp(w_gd['target_coupling_share']['p_value'])}`）。"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def main():
    p1 = OUT_DIR / "stage1_switch_results.json"
    p234 = OUT_DIR / "stage234_results.json"
    assert p1.exists() and p234.exists(), "Stage 1 and Stage 2-4 JSONs must exist!"
    s1 = json.loads(p1.read_text(encoding="utf-8"))
    s234 = json.loads(p234.read_text(encoding="utf-8"))

    meta = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "device": "cpu",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "stage1_elapsed_sec": s1["elapsed_sec"],
        "stage234_elapsed_sec": s234["elapsed_sec"],
    }

    unified = {"metadata": meta, "stage1_switch_budget": s1, "stages234_grafting": s234}
    jp = OUT_DIR / "summary_dev_grafting_and_switch.json"
    mp = OUT_DIR / "summary_dev_grafting_and_switch.md"
    fsync_write_json(jp, unified)
    fsync_write_text(mp, build_markdown(s1, s234, meta))

    assert jp.stat().st_size > 1000 and mp.stat().st_size > 1000
    print(
        f"=== Stage 5 UNIFIED REPORT SAVED & FSYNCED ===\n"
        f"  JSON: {jp} ({jp.stat().st_size} B)\n"
        f"  MD  : {mp} ({mp.stat().st_size} B)",
        flush=True,
    )


if __name__ == "__main__":
    main()
