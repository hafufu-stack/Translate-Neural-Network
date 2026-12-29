"""
Stage 3: Unified Report Builder for Stage 0 (Per-Output Switch Rates), Stage 1 (Top-8 MAC-Matched),
and Stage 2 (Post-Hoc Module Grafting).

Writes & os.fsync()s:
  - sonnet_geonet/results_grafting_and_topk/summary_grafting_and_topk.json
  - sonnet_geonet/results_grafting_and_topk/summary_grafting_and_topk.md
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
PLANAB_DIR = OUT_DIR.parent / "results_planAB_transplant"
for p in (str(OUT_DIR), str(PLANAB_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from core_planAB import fsync_write_text, fsync_write_json


def fms(s: Dict[str, Any]) -> str:
    if not s or s.get("n", 0) == 0 or math.isnan(s.get("mean", float("nan"))):
        return "N/A"
    return f"{s['mean']:.3f} ± {s['sd']:.3f}"


def fp(p: float) -> str:
    if math.isnan(p):
        return "N/A"
    return f"{p:.2e}" if p < 0.0001 else f"{p:.4f}"


def build_markdown(s01: Dict[str, Any], s2: Dict[str, Any], meta: Dict[str, Any]) -> str:
    lines: List[str] = []
    s0 = s01["stage0_switch_rates"]
    s1 = s01["stage1_topk8"]
    full = s2["Full625"]
    few = s2["FewShot125"]

    lines.append("# Unified Verification Report: Per-Output Switch Rates, Top-8 MAC-Matched Sparsity, and Post-Hoc Module Grafting")
    lines.append("")
    lines.append(f"- **Generated**: {meta['generated_at']}")
    lines.append(f"- **Runtime**: CPU-only (`torch {meta['torch_version']}`, `threads={meta['torch_num_threads']}`, `task_seed=2026`)")
    lines.append(f"- **Stage 0**: Per-output switch rate & preservation decomposition from Phase 1 (`n=10` ring pairs)")
    lines.append(f"- **Stage 1**: Zero-tuning Fixed-`sigma=0.6` + Top-8 MAC-matched showdown (`384` active edges = `-83.0%` comm MACs vs dense `2,256` edges, `seeds 200..209`)")
    lines.append(f"- **Stage 2**: Post-Hoc Module Grafting (`18 frozen A + 18 frozen B + 12 trainable C = 48`, constant port gains `IN=2.0 / OUT=3.0`, `yC`-only loss, `n=10` independent seeds, Full-625 & Few-Shot 125→OOD-500)")
    lines.append("")

    # ==================== STAGE 0 ====================
    lines.append("## Stage 0: Per-Output Target Switch Rate vs. Non-Target Preservation (`n = 10` Ring Pairs)")
    lines.append("")
    lines.append("Separates whether `joint IIA = 0.000` means 'target output never switches' vs 'non-target output was broken':")
    lines.append("")
    lines.append("| Arch & Condition | Role A: `outA` (Switch) / `outB` (Pres.) / `outC` / Joint | Role B: `outB` (Switch) / `outA` (Pres.) / `outC` / Joint | **AB Target Switch** (`p` vs Main) | AB Preserve |")
    lines.append("|---|---|---|---|---:|")
    cond_lbls = [
        ("D_corr_to_R_corr", "**`D_corr → R_corr` (Main)**"),
        ("D_wrong_to_R_corr", "Donor `D_wrong`"),
        ("D_disjoint_rand_to_R_corr", "Donor `D_disjoint` (0% ov)"),
        ("D_any_rand_to_R_corr", "Donor `D_any`"),
        ("D_corr_to_R_wrong", "**Recip `R_wrong`** (0% ov)"),
        ("D_corr_to_R_disjoint_rand", "**Recip `R_disjoint`** (0% ov)"),
        ("D_corr_to_R_any_rand", "**Recip `R_any`**"),
    ]
    for arch_nm, ak in (("GeoNet", "geonet"), ("DenseGRU", "densegru")):
        ctbl = s0[ak]["conditions"]
        wt = s0[ak]["wilcoxon_target_switch_vs_main"]
        for cn, lbl in cond_lbls:
            rA, rB, ab = ctbl[cn]["roleA"], ctbl[cn]["roleB"], ctbl[cn]["AB_mean"]
            p_s = "—" if cn == "D_corr_to_R_corr" else f"`p={fp(wt[f'Main_vs_{cn}']['p_value'])}`"
            lines.append(
                f"| {arch_nm}: {lbl} | "
                f"{rA['target_outA']['mean']:.3f} / {rA['preserve_outB']['mean']:.3f} / {rA['bridge_outC']['mean']:.3f} / {rA['joint']['mean']:.3f} | "
                f"{rB['target_outB']['mean']:.3f} / {rB['preserve_outA']['mean']:.3f} / {rB['bridge_outC']['mean']:.3f} / {rB['joint']['mean']:.3f} | "
                f"**{fms(ab['target_switch'])}** ({p_s}) | {ab['nontarget_preserve']['mean']:.3f} |"
            )
    lines.append("")

    # ==================== STAGE 1 ====================
    lines.append("## Stage 1: Fixed `sigma=0.6` + Top-8 MAC-Matched Sparsity Showdown (`seeds 200..209`, `n = 10`)")
    lines.append("")
    lines.append("| Model | Coupling Params | Active Edges (Comm MACs/step) | Solved | `K/N` | **`func_cka_auto` IIA** | `voronoi` IIA | `allport` IIA | `ARI(F,V)` | **Transplant Main** | `D_disj` (Gap) | `R_disj` |")
    lines.append("|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---|---:|")

    ref_s = s1["reference_summaries"]
    tk_rows = [
        ("**GeoNet-TopK8**", s1["GeoNet-TopK8"]["summary"], "165", "384 (7,680; **-83%**)"),
        ("**DenseGRU-TopK8**", s1["DenseGRU-TopK8"]["summary"], "2,592", "384 (7,680; **-83%**)"),
        ("GeoNet-Base (ref)", ref_s["GeoNet-Base"], "165", "2,256 (45,120)"),
        ("LowRankGRU-Matched (ref)", ref_s["LowRankGRU-Matched"], "168", "2,256 (45,120)"),
        ("DenseGRU-2592 (ref)", ref_s["DenseGRU-2592"], "2,592", "2,256 (45,120)"),
    ]
    for lbl, st, cp, mac_s in tk_rows:
        lines.append(
            f"| {lbl} | {cp} | {mac_s} | {st['n_solved']}/10 | {st['K_sum_per_N']['mean']:.2f} | "
            f"**{fms(st['func_cka_auto_macro'])}** | {fms(st['voronoi_macro'])} | {fms(st['allport_macro'])} | "
            f"{fms(st['ari_func_vor'])} | **{fms(st['transplant_main_AB'])}** | "
            f"{st['transplant_donor_disjoint_AB']['mean']:.3f} ({st['donor_specificity_gap']['mean']:+.3f}) | "
            f"{st['transplant_recip_disjoint_AB']['mean']:.3f} |"
        )
    lines.append("")

    lines.append("### Stage 1 Paired Wilcoxon Tests (`n = 10`)")
    lines.append("")
    lines.append("| Comparison | `func_cka_auto` IIA (`Δ, p`) | `voronoi` IIA (`Δ, p`) | `ARI(F,V)` (`Δ, p`) | Transplant Main (`Δ, p`) | Donor Spec. Gap (`Δ, p`) |")
    lines.append("|---|---|---|---|---|---|")
    for wk, lbl in (
        ("GeoNetTopK8_vs_GeoNetBase", "`GeoNet-TopK8` vs `GeoNet-Base` (-83% MACs)"),
        ("GeoNetTopK8_vs_DenseGRUTopK8", "`GeoNet-TopK8` vs `DenseGRU-TopK8` (Iso-MAC 384)"),
        ("GeoNetTopK8_vs_LowRankGRU", "`GeoNet-TopK8` vs `LowRankGRU-Matched` (165p vs 168p)"),
        ("DenseGRUTopK8_vs_DenseGRU2592", "`DenseGRU-TopK8` vs `DenseGRU-2592`"),
    ):
        w = s1["wilcoxon"][wk]
        def wc(k: str) -> str:
            if k not in w:
                return "—"
            return f"{w[k]['delta_mean']:+.3f} (`p={fp(w[k]['p_value'])}`)"
        lines.append(f"| {lbl} | {wc('func_cka_auto_macro')} | {wc('voronoi_macro')} | {wc('ari_func_vor')} | {wc('transplant_main_AB')} | {wc('donor_specificity_gap')} |")
    lines.append("")

    # ==================== STAGE 2 ====================
    lines.append("## Stage 2: Post-Hoc Module Grafting (`18 Frozen A + 18 Frozen B + 12 Trainable C`, `yC`-Only Loss, `n = 10`)")
    lines.append("")
    lines.append("### 2.1 Pre-Trained 18-Element Specialist Quality (20 per family = 10 A + 10 B, `steps=2500`, `IN=2.0 / OUT=3.0`)")
    lines.append("")
    sp_s = s2["specialist_summary"]
    lines.append("| Family | Specialists `>=0.95` | Accuracy (`Mean ± SD`) | `K/N` (`Mean ± SD`) |")
    lines.append("|---|:---:|---:|---:|")
    for fam in ("geonet", "geonet_topk", "lowrank", "dense"):
        lines.append(f"| `{fam}` | {sp_s[fam]['n_ge_095']}/20 | {fms(sp_s[fam]['acc'])} | {fms(sp_s[fam]['K_sum_per_N'])} |")
    lines.append("")

    def add_graft_table(title: str, reg: Dict[str, Any]) -> None:
        lines.append(f"### {title}")
        lines.append("")
        lines.append("| Model | Trainable Coupling Params | Step-0 Coexist `accAB` | Final Retain `accAB` | **Final `accC`** | Reached `>=0.95` (`Step` mean) | `accC` Curve AUC | **Graft IIA (`AB`)** | **Bridge Ret. (`Kin[C]=0`)** |")
        lines.append("|---|---:|---:|---:|---:|:---:|---:|---:|---:|")
        for m, st in reg["summaries"].items():
            cp = st["params"]["trainable_coupling_active"]
            r95 = st["n_reached_95"]
            st_str = f"{r95}/10 ({st['step_to_95_reached_only']['mean']:.0f})" if r95 > 0 else "0/10 (>1500)"
            lines.append(
                f"| **{m}** | {cp} | {fms(st['step0_accAB'])} | {fms(st['final_accAB'])} | "
                f"**{fms(st['final_accC'])}** | {st_str} | {fms(st['curve_auc_C'])} | "
                f"**{fms(st['grafting_iia_AB'])}** | **{fms(st['bridge_retention'])}** |"
            )
        lines.append("")
        lines.append(f"**Paired Wilcoxon Tests ({title}, `n = 10`):**")
        lines.append("")
        lines.append("| Comparison | Step-0 `accAB` (`Δ, p`) | Final Retain `accAB` (`Δ, p`) | Final `accC` (`Δ, p`) | Curve AUC (`Δ, p`) | Graft IIA (`Δ, p`) | Bridge Ret. (`Δ, p`) |")
        lines.append("|---|---|---|---|---|---|---|")
        for wk, w in reg["wilcoxon"].items():
            def c(k: str) -> str:
                if k not in w:
                    return "—"
                return f"{w[k]['delta_mean']:+.3f} (`p={fp(w[k]['p_value'])}`)"
            lines.append(
                f"| `{wk.replace('_vs_', ' vs ')}` | {c('step0_accAB')} | {c('final_accAB')} | "
                f"{c('final_accC')} | {c('curve_auc_C')} | {c('grafting_iia_AB')} | {c('bridge_retention')} |"
            )
        lines.append("")

    add_graft_table("2.2 Regime Full-625 (All 625 Inputs, Learning Speed, Non-Forgetting & Causal Purity)", full)
    add_graft_table("2.3 Regime Few-Shot Compositional (125 Latin-Stratified Train → 500 Unseen OOD Test Pairs)", few)

    # ==================== JAPANESE SUMMARY ====================
    g_tk = s1["GeoNet-TopK8"]["summary"]
    d_tk = s1["DenseGRU-TopK8"]["summary"]
    fg = full["summaries"]["GeoNet-Graft-SE3"]
    ft = full["summaries"]["GeoNet-Graft-TransOnly"]
    fk = full["summaries"]["GeoNet-TopK8-Graft-SE3"]
    fl = full["summaries"]["LowRankGRU-Native-Graft"]
    fdn = full["summaries"]["DenseGRU-Native-Graft"]
    fds = full["summaries"]["DenseGRU-Surgery-Graft"]
    fsc_g = full["summaries"]["GeoNet-Scratch-ABC"]
    fsc_d = full["summaries"]["DenseGRU-Scratch-ABC"]

    og = few["summaries"]["GeoNet-Graft-SE3"]
    ok = few["summaries"]["GeoNet-TopK8-Graft-SE3"]
    ol = few["summaries"]["LowRankGRU-Native-Graft"]
    odn = few["summaries"]["DenseGRU-Native-Graft"]
    ods = few["summaries"]["DenseGRU-Surgery-Graft"]
    osc_g = few["summaries"]["GeoNet-Scratch-ABC"]
    osc_d = few["summaries"]["DenseGRU-Scratch-ABC"]

    lines.append("## Stage 3: ソネット先生・オーパス先生共有用サマリー（日本語）")
    lines.append("")
    lines.append("1. **Stage 0（受け手側対照の出力別スイッチ率）**：")
    lines.append(
        f"   - 受け手側の書き換え先を正解外（`R_wrong` / `R_disjoint`）へ変えたとき、対象出力スイッチ率（`outA` / `outB`）は `GeoNet`・`DenseGRU` ともに **`0.000`**（Main は `GeoNet 0.921` / `DenseGRU 0.958`, `p = 0.0020`）であり、`R_wrong` では非対象枝の保全率も `0.21–0.28` に低下しました。一方 `R_disjoint` では対象出力は一度も動かず、因果的実行部位が厳密にモジュール内へ局在することが出力別にも裏付けられました。"
    )
    lines.append("2. **Stage 1（固定 `sigma=0.6` ＋ Top-8 MAC一致対決, 通信 MAC 83% 削減）**：")
    lines.append(
        f"   - ハイパラ調整ゼロの **`GeoNet-TopK8`**（165p, 384エッジ）は収束 `{g_tk['n_solved']}/10`, `func_cka_auto IIA = {fms(g_tk['func_cka_auto_macro'])}`, `voronoi = {fms(g_tk['voronoi_macro'])}`, `ARI = {fms(g_tk['ari_func_vor'])}`, Transplant Main = `{fms(g_tk['transplant_main_AB'])}`（`GeoNet-Base` との差：`auto IIA p={fp(s1['wilcoxon']['GeoNetTopK8_vs_GeoNetBase']['func_cka_auto_macro']['p_value'])}`, `Transplant p={fp(s1['wilcoxon']['GeoNetTopK8_vs_GeoNetBase']['transplant_main_AB']['p_value'])}`）。"
    )
    lines.append(
        f"   - MAC一致非空間対照 **`DenseGRU-TopK8`**（2,592p, 384エッジ）は収束 `{d_tk['n_solved']}/10`, `auto IIA = {fms(d_tk['func_cka_auto_macro'])}`, Transplant Main = `{fms(d_tk['transplant_main_AB'])}`（`GeoNet-TopK8` vs `DenseGRU-TopK8`：`auto IIA p={fp(s1['wilcoxon']['GeoNetTopK8_vs_DenseGRUTopK8']['func_cka_auto_macro']['p_value'])}`, `Transplant p={fp(s1['wilcoxon']['GeoNetTopK8_vs_DenseGRUTopK8']['transplant_main_AB']['p_value'])}`）。"
    )
    lines.append("3. **Stage 2（本命：事後モジュール接ぎ木 Post-Hoc Module Grafting, `yC` 単独学習, `n=10`）**：")
    lines.append("   - **Regime Full-625（学習速度・非忘却・因果純度）**：")
    lines.append(f"     - `GeoNet-Graft-SE3`（**39結合p**, 手術なし）：Step-0共存 `{fms(fg['step0_accAB'])}` → 学習後保全 `{fms(fg['final_accAB'])}`, 最終 `accC = {fms(fg['final_accC'])}`（95%到達 `{fg['n_reached_95']}/10`, AUC `{fg['curve_auc_C']['mean']:.3f}`）, Graft IIA `{fms(fg['grafting_iia_AB'])}`, Bridge Ret. `{fms(fg['bridge_retention'])}`")
    lines.append(f"     - `GeoNet-Graft-TransOnly`（39p）：Step-0 `{fms(ft['step0_accAB'])}` → 保全 `{fms(ft['final_accAB'])}`, 最終 `accC = {fms(ft['final_accC'])}`, Graft IIA `{fms(ft['grafting_iia_AB'])}`")
    lines.append(f"     - `GeoNet-TopK8-Graft-SE3`（39p, -83% MAC）：Step-0 `{fms(fk['step0_accAB'])}` → 保全 `{fms(fk['final_accAB'])}`, 最終 `accC = {fms(fk['final_accC'])}`（95%到達 `{fk['n_reached_95']}/10`, AUC `{fk['curve_auc_C']['mean']:.3f}`）, Graft IIA `{fms(fk['grafting_iia_AB'])}`, Bridge Ret. `{fms(fk['bridge_retention'])}`")
    lines.append(f"     - `LowRankGRU-Native-Graft`（42p, 手術なし）：Step-0 `{fms(fl['step0_accAB'])}` → 保全 `{fms(fl['final_accAB'])}`, 最終 `accC = {fms(fl['final_accC'])}`（AUC `{fl['curve_auc_C']['mean']:.3f}`）, Graft IIA `{fms(fl['grafting_iia_AB'])}`")
    lines.append(f"     - `DenseGRU-Native-Graft`（1,092p, 手術なし）：Step-0 `{fms(fdn['step0_accAB'])}` → 保全 `{fms(fdn['final_accAB'])}`, 最終 `accC = {fms(fdn['final_accC'])}`（AUC `{fdn['curve_auc_C']['mean']:.3f}`）, Graft IIA `{fms(fdn['grafting_iia_AB'])}`")
    lines.append(f"     - `DenseGRU-Surgery-Graft`（660p, 人手完全隔離手術）：Step-0 `{fms(fds['step0_accAB'])}` → 保全 `{fms(fds['final_accAB'])}`, 最終 `accC = {fms(fds['final_accC'])}`（95%到達 `{fds['n_reached_95']}/10`, AUC `{fds['curve_auc_C']['mean']:.3f}`）, Graft IIA `{fms(fds['grafting_iia_AB'])}`, Bridge Ret. `{fms(fds['bridge_retention'])}`")
    lines.append(f"     - From-Scratch（`GeoNet-Scratch-ABC` / `DenseGRU-Scratch-ABC`）：最終 `accC = {fms(fsc_g['final_accC'])}` / `{fms(fsc_d['final_accC'])}`（AUC `{fsc_g['curve_auc_C']['mean']:.3f}` / `{fsc_d['curve_auc_C']['mean']:.3f}`）")
    lines.append("   - **Regime Few-Shot Compositional（125学習 → 未知500 OOD 構成的汎化）**：")
    lines.append(
        f"     - `GeoNet-Graft-SE3`（39p, 手術なし）OOD `accC = {fms(og['final_accC'])}`（保全 `{og['final_accAB']['mean']:.3f}`, Graft IIA `{og['grafting_iia_AB']['mean']:.3f}`, Bridge Ret. `{og['bridge_retention']['mean']:.3f}`）"
        f" ／ `GeoNet-TopK8-Graft-SE3`（39p）OOD `accC = {fms(ok['final_accC'])}`（保全 `{ok['final_accAB']['mean']:.3f}`）"
        f" ／ `LowRankGRU-Native`（42p）OOD `{fms(ol['final_accC'])}`（保全 `{ol['final_accAB']['mean']:.3f}`）"
        f" ／ `DenseGRU-Native`（1,092p）OOD `{fms(odn['final_accC'])}`（保全 `{odn['final_accAB']['mean']:.3f}`）"
        f" ／ `DenseGRU-Surgery`（660p, 手術あり）OOD `{fms(ods['final_accC'])}`（保全 `{ods['final_accAB']['mean']:.3f}`）"
        f" ／ From-Scratch `GeoNet-ABC` `{fms(osc_g['final_accC'])}`・`DenseGRU-ABC` `{fms(osc_d['final_accC'])}`。"
    )
    lines.append(
        f"     - Few-Shot OOD `accC` Wilcoxon：`GeoNet-Graft-SE3` vs `LowRankGRU-Native` `p={fp(few['wilcoxon']['GeoNet-Graft-SE3_vs_LowRankGRU-Native-Graft']['final_accC']['p_value'])}`、"
        f"vs `DenseGRU-Native` `p={fp(few['wilcoxon']['GeoNet-Graft-SE3_vs_DenseGRU-Native-Graft']['final_accC']['p_value'])}`、"
        f"vs `DenseGRU-Surgery` `p={fp(few['wilcoxon']['GeoNet-Graft-SE3_vs_DenseGRU-Surgery-Graft']['final_accC']['p_value'])}`、"
        f"vs `GeoNet-Scratch-ABC` `p={fp(few['wilcoxon']['GeoNet-Graft-SE3_vs_GeoNet-Scratch-ABC']['final_accC']['p_value'])}`、"
        f"vs `DenseGRU-Scratch-ABC` `p={fp(few['wilcoxon']['GeoNet-Graft-SE3_vs_DenseGRU-Scratch-ABC']['final_accC']['p_value'])}`。"
    )
    lines.append("")
    return "\n".join(lines) + "\n"


def main():
    p01 = OUT_DIR / "stage0_stage1_results.json"
    p2 = OUT_DIR / "stage2_grafting_results.json"
    assert p01.exists() and p2.exists(), "Run stage0_and_stage1_topk.py and stage2_grafting_suite.py first!"
    s01 = json.loads(p01.read_text(encoding="utf-8"))
    s2 = json.loads(p2.read_text(encoding="utf-8"))

    meta = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "device": "cpu",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torch_num_threads": int(torch.get_num_threads()),
        "stage0_stage1_elapsed_sec": s01["elapsed_sec"],
        "stage2_elapsed_sec": s2["elapsed_sec"],
    }

    unified = {"metadata": meta, "stage0_and_stage1": s01, "stage2_grafting": s2}
    json_path = OUT_DIR / "summary_grafting_and_topk.json"
    md_path = OUT_DIR / "summary_grafting_and_topk.md"
    fsync_write_json(json_path, unified)
    fsync_write_text(md_path, build_markdown(s01, s2, meta))

    assert json_path.stat().st_size > 1000 and md_path.stat().st_size > 1000
    print(
        f"=== Stage 3 REPORT ASSEMBLED & FSYNCED ===\n"
        f"  JSON: {json_path} ({json_path.stat().st_size} B)\n"
        f"  MD  : {md_path} ({md_path.stat().st_size} B)",
        flush=True,
    )


if __name__ == "__main__":
    main()
