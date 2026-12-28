# -*- coding: utf-8 -*-
"""
Unified Version 8 Monograph Automated Audit Script for Project TNN (Parts I--XIX + Exp 86, Exp 01--86):
Audits:
  - papers/Translate_Neural_Network_v8.tex -> papers/Translate_Neural_Network_v8.pdf
  - papers/Translate_Neural_Network_v8.log

Checks (exit code 0 iff ALL pass):
  1. Abstract word count strictly within [280, 320] words (verified on TeX abstract body)
  2. Zero sentinel values (+1000000), zero banned hype words, zero CMOS, zero self-citations / old Zenodo DOIs
  3. Zero prohibited legacy V7 overstatements (unqualified '+70.55 pt', 'eliminates unseen-fault collapse',
     'matching permutation-invariant SetAttn', unqualified Exp 78 'Knowledge Transfer')
  4. Zero non-[htbp] float options ([!htbp], [h], [p]) and zero '|' inside \\multicolumn
  5. Zero overfull hbox (>10pt) and zero undefined/multiply-defined references/citations in .log and PDF ('??')
  6. Total embedded figure count == 86 (41 raster PNGs [Figures 1..41] + 45 vector PDFs [Figures 42..86]), zero missing figure files
  7. Zero cross-page paragraph splits by floats and zero intra-page paragraph splits by floats across all pages
  8. Zero excessive bottom whitespace (>33% on non-final pages) across all pages
  9. Required V8 metadata (December 28, 2026), URLs, BIMT citations (Liu et al. 2023/2024; Nainani 2024),
     Part XIX GeoNet (Exp 82-85), and Exp 86 Post-Audit Settlement verification
 10. Exact numerical spot-check assertions against results/exp36..86*.json
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
import fitz

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
PAPERS = ROOT / "papers"
RES = ROOT / "results"
FIGS = ROOT / "figures"

BANNED_WORDS = [
    "rigorous", "rigorously", "confound-free", "genuine", "genuinely",
    "proves", "prove", "proven", "dramatically", "dramatic",
    "breakthrough", "revolutionary", "paradigm-shifting", "unprecedented",
    "miraculous", "vastly superior", "quantum supremacy", "true quantum speedup",
    "remarkable", "remarkably", "striking", "strikingly", "compelling",
    "stunning", "superior", "overwhelming", "seamlessly", "effortlessly",
    "decisive", "decisively", "beats", "outperforms", "pre-registered", "preregistered",
]

BANNED_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in BANNED_WORDS) + r")\b", re.IGNORECASE)
CMOS_RE = re.compile(r"\bCMOS\b")
OLD_DOI_OR_SELFCITE_RE = re.compile(r"(zenodo|funasaki2026|2512851[0-9]|2516374[0-9])", re.IGNORECASE)
SENTINEL_RE = re.compile(r"1000000")
CAPTION_RE = re.compile(r"^(Figure|Table)\s+\d+:")
VEC_FIG_CAP_RE = re.compile(r"^Figure\s+(4[2-9]|[5-7][0-9]|8[0-6]):")
BAD_FLOAT_RE = re.compile(r"\\begin\{(figure|table)\}\[(?!htbp\])[^\]]*\]")
BAD_MULTICOL_RE = re.compile(r"\\multicolumn\{\d+\}\{[^}]*\|[^}]*\}")

# Prohibited legacy V7 phrases that MUST be absent from V8 (except explicit retraction/audit annotations)
PROHIBITED_V7_PATTERNS = [
    (re.compile(r"eliminates?\s+(?:\texttt\{HGv3\}'s\s+|HGv3's\s+)?unseen-fault\s+collapse", re.IGNORECASE), "V7_HGV4_COLLAPSE_OVERCLAIM"),
    (re.compile(r"Unseen-Fault\s+Collapse\s+Eliminated", re.IGNORECASE), "V7_HGV4_COLLAPSE_HEADING"),
    (re.compile(r"matching\s+permutation-invariant\s+(?:\\texttt\{)?SetAttn", re.IGNORECASE), "V7_EXP62_SETATTN_OVERCLAIM"),
    (re.compile(r"Zero-Prior\s+Cross-Model\s+Knowledge\s+Transfer", re.IGNORECASE), "V7_EXP78_TITLE_OVERCLAIM"),
    (re.compile(r"fictional\s+knowledge\s+transfer", re.IGNORECASE), "V7_EXP78_FICTIONAL_TRANSFER_OVERCLAIM"),
    (re.compile(r"True\s+External\s+Knowledge\s+Transfer", re.IGNORECASE), "V7_EXP78_EXTERNAL_TRANSFER_OVERCLAIM"),
    (re.compile(r"Lazy\s+Rev-9.{0,80}crater\s+(?:resilience|survival)", re.IGNORECASE), "V7_LAZY_REV9_BLACKOUT_OVERCLAIM"),
    (re.compile(r"across\s+twelve\s+generations", re.IGNORECASE), "STALE_TWELVE_GENERATIONS"),
    (re.compile(r"eighteen\s+differentiable\s+GPU\s+neural\s+generations", re.IGNORECASE), "STALE_EIGHTEEN_GENERATIONS"),
    (re.compile(r"unseen-fault\s+recovery", re.IGNORECASE), "V7_FIG60_UNSEEN_RECOVERY"),
    (re.compile(r"bottom-left\s+optimum", re.IGNORECASE), "V7_FIG61_BOTTOM_LEFT_OPTIMUM"),
    (re.compile(r"crater-MAE\s+preservation", re.IGNORECASE), "V7_FIG66_CRATER_PRESERVATION"),
]

VECTOR_FIG_MAP = {
    42: FIGS / "exp42_waveformer_bimodality_cure.pdf",
    43: FIGS / "exp43_verification_controls.pdf",
    44: FIGS / "exp44_tile_fission_fusion_neuos.pdf",
    45: FIGS / "exp45_slow_coordinate_adaptation.pdf",
    46: FIGS / "exp46_v10_part9_synthesis.pdf",
    47: FIGS / "exp47_universal_neuos_guard.pdf",
    48: FIGS / "exp48_t1000_bullethole_fission.pdf",
    49: FIGS / "exp49_v11_part10_synthesis.pdf",
    50: FIGS / "exp50_o1_comprypto_firewall.pdf",
    51: FIGS / "exp51_detachable_stealth_probe.pdf",
    52: FIGS / "exp52_slit_streaming_quarantine.pdf",
    53: FIGS / "exp53_rope_shortconv_dilution_controls.pdf",
    54: FIGS / "exp54_homeoguard_v3_unseen_seu_hardening.pdf",
    55: FIGS / "exp55_fair_rebalance_16zone_shuffled_slow.pdf",
    56: FIGS / "exp56_v12_master_synthesis.pdf",
    57: FIGS / "exp57_liquid_repair_guard_bfp16_seu.pdf",
    58: FIGS / "exp58_real_metrla_liquid_sensor_net.pdf",
    59: FIGS / "exp59_real_3deeg_spoofed_crater_fusion.pdf",
    60: FIGS / "exp60_v13_master_synthesis.pdf",
    61: FIGS / "exp61_rev9_road_manifold_kriging.pdf",
    62: FIGS / "exp62_zeroshot_crossbody_transplantation.pdf",
    63: FIGS / "exp63_gpt2_124m_bfp16_tmr_vs_ecc.pdf",
    64: FIGS / "exp64_metrla_frozen_coord_online_drift.pdf",
    65: FIGS / "exp65_v14_master_synthesis.pdf",
    66: FIGS / "exp66_gpt2_allregime_shield_and_lazy_rev9.pdf",
    67: FIGS / "exp67_rosetta_3d_atlas_11d_cliques.pdf",
    68: FIGS / "exp68_aletheia_3d_causal_surgery.pdf",
    69: FIGS / "exp69_phase_compiler_and_thought_transfer.pdf",
    70: FIGS / "exp70_softbody_inertial_asymmetry_fission.pdf",
    71: FIGS / "exp71_hippocampus_vram_cortex_ssd_paging.pdf",
    72: FIGS / "exp72_v15_master_synthesis.pdf",
    73: FIGS / "exp73_mosaic_3d_cognitive_deficit_atlas.pdf",
    74: FIGS / "exp74_exact_delta_subspace_transplant_and_self_rescue.pdf",
    75: FIGS / "exp75_mosaic_liquid_symbiosis_routing.pdf",
    76: FIGS / "exp76_v16_mosaic_master_synthesis.pdf",
    77: FIGS / "exp77_continual_10stage_liquid_growth.pdf",
    78: FIGS / "exp78_fictional_world_knowledge_transfer.pdf",
    79: FIGS / "exp79_continuous_depth_layer_migration.pdf",
    80: FIGS / "exp80_reversible_bfp16_weight_baking.pdf",
    81: FIGS / "exp81_v17_liquid_growth_synthesis.pdf",
    82: FIGS / "exp82_geonet_fresh_seed_replication.pdf",
    83: FIGS / "exp83_triple_dissociation_and_bridge_circuit.pdf",
    84: FIGS / "exp84_dynamic_inference_morphing_whitebox.pdf",
    85: FIGS / "exp85_v18_whitebox_synthesis.pdf",
    86: FIGS / "exp86_v7_audit_settlement_reruns.pdf",
}

TEXTWIDTH_PT = 453.54  # A4 210mm - 2*25mm = 160mm = 453.54 pt


def count_tex_abstract_words(tex_text: str):
    m = re.search(
        r"\\begin\{abstract\}\s*\\footnotesize\s*(.*?)\s*(\\medskip\s*\\noindent\\textbf\{Code:\}.*?)\s*\\end\{abstract\}",
        tex_text,
        flags=re.DOTALL,
    )
    if not m:
        return -1, -1
    body, footer = m.group(1), m.group(2)

    def _cnt(frag: str) -> int:
        s = re.sub(r"\\(footnotesize|medskip|noindent)\b", " ", frag)
        s = re.sub(r"\\url\{[^}]*\}", " URL ", s)
        s = re.sub(r"\\(textbf|textit|emph|texttt|mathrm|text)\{([^}]*)\}", r" \2 ", s)
        s = re.sub(r"\\[a-zA-Z]+", " ", s)
        s = re.sub(r"[\$\{\}~]", " ", s)
        return len([w for w in s.split() if any(ch.isalnum() for ch in w)])

    return _cnt(body), _cnt(body + "\n" + footer)


def get_vector_fig_heights() -> tuple:
    heights = {}
    missing_files = []
    for fnum, fpath in VECTOR_FIG_MAP.items():
        if fpath.exists():
            d = fitz.open(str(fpath))
            r = d[0].rect
            heights[fnum] = TEXTWIDTH_PT * (r.height / r.width)
            d.close()
        else:
            missing_files.append(str(fpath))
            heights[fnum] = 264.0
    return heights, missing_files


def check_lexical(path: Path) -> list:
    hits = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for idx, line in enumerate(lines, 1):
        for m in BANNED_RE.finditer(line):
            hits.append((path.name, idx, m.group(0), line.strip()[:100]))
        for m in CMOS_RE.finditer(line):
            hits.append((path.name, idx, m.group(0), line.strip()[:100]))
        for m in OLD_DOI_OR_SELFCITE_RE.finditer(line):
            hits.append((path.name, idx, f"OLD_DOI/SELFCITE:{m.group(0)}", line.strip()[:100]))
        for m in SENTINEL_RE.finditer(line):
            hits.append((path.name, idx, f"SENTINEL:{m.group(0)}", line.strip()[:100]))
        for pat, tag in PROHIBITED_V7_PATTERNS:
            for m in pat.finditer(line):
                hits.append((path.name, idx, f"{tag}:{m.group(0)}", line.strip()[:100]))
        # Check for unqualified +70.55 pt claims (allowed ONLY when accompanied by retraction/bug/Exp 86A/V7 note on same line!)
        if "70.55" in line:
            low = line.lower()
            if not any(k in low for k in ("bug", "retract", "supersed", "exp~86", "exp 86", "v7", "artifact", "offset", "invalid")):
                hits.append((path.name, idx, "UNQUALIFIED_70_55", line.strip()[:100]))
        if path.suffix == ".tex":
            for m in BAD_FLOAT_RE.finditer(line):
                hits.append((path.name, idx, f"BAD_FLOAT:{m.group(0)}", line.strip()[:100]))
            for m in BAD_MULTICOL_RE.finditer(line):
                hits.append((path.name, idx, f"BAD_MULTICOL:{m.group(0)}", line.strip()[:100]))
    return hits


def check_overfull_hbox(log_path: Path, thresh_pt: float = 10.0) -> list:
    if not log_path.exists():
        return [(999.0, f"MISSING_LOG:{log_path}")]
    hits = []
    pat = re.compile(r"Overfull \\hbox \(([0-9.]+)pt too wide\).*")
    for line in log_path.read_text(encoding="latin-1", errors="ignore").splitlines():
        m = pat.search(line)
        if m and float(m.group(1)) > thresh_pt:
            hits.append((float(m.group(1)), line.strip()))
    return hits


def check_log_undef_refs(log_path: Path) -> list:
    if not log_path.exists():
        return ["MISSING_LOG"]
    hits = []
    for line in log_path.read_text(encoding="latin-1", errors="ignore").splitlines():
        if (
            ("LaTeX Warning: Reference" in line and "undefined" in line)
            or ("LaTeX Warning: Citation" in line and "undefined" in line)
            or ("There were undefined references" in line)
            or ("multiply-defined labels" in line)
            or ("File `" in line and "not found" in line)
        ):
            hits.append(line.strip())
    return hits


def is_page_number_block(block, page_height):
    text = block[4].strip()
    return text.isdigit() and block[1] > page_height * 0.85


def get_body_lines_and_blocks(page, vec_heights: dict):
    h = page.rect.height
    raw_blocks = [b for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
    text_blocks = [b for b in raw_blocks if not is_page_number_block(b, h)]
    text_blocks.sort(key=lambda b: (b[1], b[0]))
    img_infos = page.get_image_info(xrefs=True)
    img_bboxes = sorted([info["bbox"] for info in img_infos], key=lambda bb: bb[1])

    vec_bboxes = []
    xobjs = page.get_xobjects()
    for b in text_blocks:
        txt = " ".join(b[4].split())
        m = VEC_FIG_CAP_RE.match(txt)
        if m and len(xobjs) >= 1:
            fnum = int(m.group(1))
            fh = vec_heights.get(fnum, 264.0)
            cap_y0 = b[1]
            y1 = max(36.0, cap_y0 - 4.0)
            y0 = max(36.0, cap_y0 - 16.0 - fh)
            vec_bboxes.append((70.87, y0, 70.87 + TEXTWIDTH_PT, y1, fnum))

    standalone_imgs = []
    for bb in img_bboxes:
        cy = 0.5 * (bb[1] + bb[3])
        if any((vb[1] - 8.0) <= cy <= (vb[3] + 8.0) for vb in vec_bboxes):
            continue
        standalone_imgs.append(bb)
    return text_blocks, standalone_imgs, vec_bboxes


def get_table_y_ranges(page, text_blocks, vec_bboxes):
    vec_y_ranges = [(vb[1] - 4.0, vb[3] + 4.0) for vb in vec_bboxes]
    h_rules = []
    for d in page.get_drawings():
        r = d.get("rect")
        if r and (r.width > 120.0) and (r.height < 4.0):
            if not any(vy0 <= r.y0 <= vy1 for vy0, vy1 in vec_y_ranges):
                h_rules.append(r.y0)
    h_rules.sort()
    ranges = []
    for b in text_blocks:
        txt = " ".join(b[4].split())
        if re.match(r"^Table\s+\d+:", txt):
            cap_y0 = b[1]
            above_rules = [y for y in h_rules if 0 < cap_y0 - y < 680.0]
            if len(above_rules) >= 2:
                ranges.append((min(above_rules) - 4.0, max(above_rules) + 6.0))
            elif len(above_rules) == 1:
                ranges.append((above_rules[0] - 80.0, above_rules[0] + 6.0))
    return ranges


def in_y_ranges(block, ranges):
    cy = 0.5 * (block[1] + block[3])
    return any(y0 <= cy <= y1 for y0, y1 in ranges)


def is_footnote_block(page, block):
    h = page.rect.height
    if block[1] < h * 0.72:
        return False
    txt = " ".join(block[4].split())
    return bool(re.match(r"^[1-9]\s*(Terminology|Disambiguated|See\s)", txt) or re.match(r"^[1-9](Terminology|Disambiguated)", txt))


def classify_page_elements(page, text_blocks, img_bboxes, vec_bboxes):
    table_ranges = get_table_y_ranges(page, text_blocks, vec_bboxes)
    vec_y_ranges = [(vb[1] - 4.0, vb[3] + 2.0) for vb in vec_bboxes]
    items = []
    non_vec_texts = []
    for bb in img_bboxes:
        items.append((bb[1], bb[3], "FLOAT", "[IMAGE]"))
    for vb in vec_bboxes:
        items.append((vb[1], vb[3], "FLOAT", f"[VECTOR_PDF_FIG_{vb[4]}]"))
    for b in text_blocks:
        if in_y_ranges(b, vec_y_ranges):
            continue
        txt = " ".join(b[4].split())
        non_vec_texts.append(txt)
        if is_footnote_block(page, b):
            continue
        if bool(CAPTION_RE.match(txt)) or in_y_ranges(b, table_ranges):
            items.append((b[1], b[3], "FLOAT", txt))
        else:
            items.append((b[1], b[3], "BODY", txt))
    items.sort(key=lambda x: x[0])
    return items, non_vec_texts


def check_numeric_spotchecks(tex_text: str) -> list:
    errs = []
    e36 = json.loads((RES / "exp36_v7_llm_statistical_audit.json").read_text(encoding="utf-8"))
    e41 = json.loads((RES / "exp41_v8_statistical_audit.json").read_text(encoding="utf-8"))
    e56 = json.loads((RES / "exp56_v12_master_audit.json").read_text(encoding="utf-8"))
    e60 = json.loads((RES / "exp60_v13_master_audit.json").read_text(encoding="utf-8"))
    e65 = json.loads((RES / "exp65_v14_master_audit.json").read_text(encoding="utf-8"))
    e72 = json.loads((RES / "exp72_v15_master_audit.json").read_text(encoding="utf-8"))
    e76 = json.loads((RES / "exp76_v16_mosaic_master_audit.json").read_text(encoding="utf-8"))
    e81 = json.loads((RES / "exp81_v17_liquid_growth_master_audit.json").read_text(encoding="utf-8"))
    e85 = json.loads((RES / "exp85_v18_whitebox_master_audit.json").read_text(encoding="utf-8"))
    e86_path = RES / "exp86_v7_audit_settlement_reruns.json"
    e86 = json.loads(e86_path.read_text(encoding="utf-8")) if e86_path.exists() else None
    sc36 = Counter(h["outcome"] for h in e36["primary_hypotheses_20"])

    checks = [
        # Parts I-XVIII preserved checks
        (f"{e36['integrity']['total_trained_configs']}", "Exp 36 total_trained_configs"),
        (f"{sc36['TNN-VII advantage']} TNN-VII advantage", "Exp 36 Scorecard TNN-VII count"),
        (f"{e41['integrity']['n_trained_configs']}", "Exp 41 n_trained_configs (40)"),
        ("204{,}800", "Exp 43A corrected 204,800 sequences"),
        ("93.13", "Exp 53A1 R3 WaveFormer plain lr=3e-3"),
        ("84.03", "Exp 53A1 R2 RoPE+ShortConv lr=3e-3"),
        ("54.74", "Exp 53A2 R5 RealDN O(1) OOW"),
        ("2.3375", "Exp 54 D4 HomeoGuard_v3 intact WT2 BPB"),
        ("97.56", "Exp 55B T4 Tile3D Liquid"),
        ("72.88", "Exp 55B T2 SetNo3D Static"),
        ("28.03", "Exp 55B T3 Tile3D Static"),
        ("47/47", f"Exp 56 {e56['integrity']['cudagraph_exact_count']}/47 CGs"),
        ("87.63", "Exp 57 HGv4 unseen Do-No-Harm"),
        ("91.27", "Exp 57 Full_BFP16_TMR UCI-HAR SEU F1"),
        ("90.96", "Exp 62A 8ch wearable EEG X5 F1"),
        ("92.72", "Exp 62A 8ch wearable EEG X4 Static 3D F1"),
        ("94.51", "Exp 62A 8ch wearable EEG X3 SetAttn F1"),
        ("50.23", "Exp 62A 8ch wearable EEG X1 GNN F1"),
        ("246.16", "Exp 66A S3 BFP16-TMR+MSB4 MB"),
        ("28.64", "Exp 66A S3 all-regime acc"),
        ("0.431", "Exp 71 resident VRAM 0.431 MB"),
        ("82.92", "Exp 75 M6 8-LLM symbiosis acc"),
        ("96.67", "Exp 78A unseen fictional free-gen"),
        ("84.17", "Exp 78B1 Llama-1B unseen 4-choice"),
        ("71.25", "Exp 78B2 gpt2 unseen 4-choice"),
        ("61.02", "Exp 79 D5 single-depth acc"),
        ("0.0000", "Exp 80 B4 0.0000% permuted un-bake corruption"),
        (f"{e60['integrity']['max_param_err_pct']:.4f}", "Exp 60 max_param_err_pct"),
        (f"{e65['integrity']['max_param_err_pct']:.4f}", "Exp 65 max_param_err_pct"),
        (f"{e72['integrity']['max_param_err_pct']:.4f}", "Exp 72 max_param_err_pct"),
        (f"{e76['integrity']['max_param_err_pct']:.4f}", "Exp 76 max_param_err_pct"),
        (f"{e81['integrity']['max_param_err_pct']:.4f}", "Exp 81 max_param_err_pct"),
        # Part XIX (Exp 82-85 GeoNet)
        ("0.724", "Exp 82 independent DDI 0.724"),
        ("0.523", "Exp 82 shuffled DDI 0.523"),
        ("0.095", "Exp 82 shared DDI 0.095"),
        ("0.652", "Exp 83A indep3 DDI_3 0.652"),
        ("0.058", "Exp 83A shared3 DDI_3 0.058"),
        ("0.629", "Exp 83B Voronoi DBDS 0.629"),
        ("0.761", "Exp 83B C-bridge selectivity 0.761"),
        ("0.354", "Exp 83B pure k-means DBDS 0.354"),
        ("91.96", "Exp 84 M2 Swap Flip lam=0.03"),
        ("54.42", "Exp 84 M1 Freeze P(0) lam=0.03"),
        ("51.94", "Exp 84 M1 RandNorm Flip lam=0.03"),
        ("0.0383", f"Exp 85 Exp 84 param_err {e85['integrity']['exp84_max_param_err_pct']:.4f}"),
        ("liu2023bimt", "BIMT Liu et al. citation"),
        ("nainani2024bimt", "BIMT Nainani 2024 citation"),
    ]
    if e86 is not None:
        b0_cr58 = e86["part_86b"]["historical_baselines"]["B0_Historical_DoW_x_ToD_Mean"]["crater_30_exp58_mae"]
        b0_cr61 = e86["part_86b"]["historical_baselines"]["B0_Historical_DoW_x_ToD_Mean"]["crater_30_exp61_mae"]
        b0_int = e86["part_86b"]["historical_baselines"]["B0_Historical_DoW_x_ToD_Mean"]["intact_mean_mae"]
        checks.extend([
            (f"{b0_cr58:.2f}", "Exp 86B B0 DoW x ToD Exp 58 crater MAE"),
            (f"{b0_cr61:.2f}", "Exp 86B B0 DoW x ToD Exp 61 crater MAE"),
            (f"{b0_int:.2f}", "Exp 86B B0 DoW x ToD intact MAE"),
            ("homeoguard", "Exp 86C forensic file citation"),
        ])

    for needle, label in checks:
        if needle not in tex_text:
            errs.append(f"MISSING_CHECK [{label}]: {needle}")
    if "409{,}600" in tex_text or "409,600" in tex_text:
        errs.append("STALE_V6_BUG: 409,600 still present in Exp 43A!")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--precheck-only", action="store_true")
    args = ap.parse_args()

    tex_path = PAPERS / "Translate_Neural_Network_v8.tex"
    pdf_path = PAPERS / "Translate_Neural_Network_v8.pdf"
    log_path = PAPERS / "Translate_Neural_Network_v8.log"

    all_ok = True
    tex_text = tex_path.read_text(encoding="utf-8")

    print("=== 1. Abstract Word Count Audit (Target: 280..320 words) ===")
    body_wc, full_wc = count_tex_abstract_words(tex_text)
    print(f"  TeX Abstract prose body words: {body_wc} (280..320 -> {'PASS' if 280 <= body_wc <= 320 else 'FAIL'})")
    print(f"  TeX Abstract total words (with footer): {full_wc}")
    if not (280 <= body_wc <= 320):
        all_ok = False

    print("\n=== 2. Lexical, Prohibited V7 Overclaims, Float-Option & Zero-Old-DOI Audit ===")
    tex_hits = check_lexical(tex_path)
    print(f"  Translate_Neural_Network_v8.tex: {len(tex_hits)} hits")
    for h in tex_hits[:40]:
        print(f"    {h[0]}:{h[1]} [{h[2]}] -> {h[3]}")
    if tex_hits:
        all_ok = False

    print("\n=== 3. Numerical Spot-Check vs Results JSON Logs (Parts I--XIX + Exp 86) ===")
    num_errs = check_numeric_spotchecks(tex_text)
    print(f"  Numeric/honesty mismatches: {len(num_errs)}")
    for e in num_errs:
        print(f"    {e}")
    if num_errs:
        all_ok = False

    if args.precheck_only:
        sys.exit(0 if all_ok else 1)

    print("\n=== 4. Overfull hbox (>10pt) & Undefined References / Missing Files ===")
    ov = check_overfull_hbox(log_path, 10.0)
    undef = check_log_undef_refs(log_path)
    print(f"  Overfull >10pt: {len(ov)} hits")
    for pt, ln in ov[:20]:
        print(f"    {pt:.2f}pt: {ln}")
    print(f"  Log undef/multiply-defined/missing-file warnings: {len(undef)} hits")
    for ln in undef[:20]:
        print(f"    {ln}")
    if ov or undef:
        all_ok = False

    vec_heights, missing_vec_files = get_vector_fig_heights()
    if missing_vec_files:
        print(f"  MISSING vector PDF files: {missing_vec_files}")
        all_ok = False

    doc = fitz.open(str(pdf_path))
    total_raster_images = 0
    total_vector_figs = 0
    seen_vec_fnums = set()
    full_text_parts = []
    non_vec_text_parts = []
    all_uris = set()
    page_data = []
    part19_start_page = None
    exp86_start_page = None

    print(f"\n=== 5. PDF Layout Audit: {pdf_path.name} (Pages: {len(doc)}) ===")
    for i, page in enumerate(doc):
        text = page.get_text()
        full_text_parts.append(text)
        if part19_start_page is None and "Part XIX: Project TNN-XIX" in text:
            part19_start_page = i + 1
        if exp86_start_page is None and "Experiment 86" in text and "Settlement" in text:
            exp86_start_page = i + 1
        for link in page.get_links():
            if "uri" in link:
                all_uris.add(link["uri"])
        text_blocks, img_bboxes, vec_bboxes = get_body_lines_and_blocks(page, vec_heights)
        items, non_vec_texts = classify_page_elements(page, text_blocks, img_bboxes, vec_bboxes)
        non_vec_text_parts.extend(non_vec_texts)
        total_raster_images += len(img_bboxes)
        total_vector_figs += len(vec_bboxes)
        for vb in vec_bboxes:
            seen_vec_fnums.add(vb[4])

        bottoms = [b[3] for b in text_blocks] + [bb[3] for bb in img_bboxes] + [vb[3] for vb in vec_bboxes]
        blank_pct = (1.0 - max(bottoms) / page.rect.height) * 100.0 if bottoms else 100.0
        lines = [ln.strip() for ln in text.split("\n") if ln.strip() and not (ln.strip().isdigit() and len(ln.strip()) <= 3)]
        first_line = lines[0] if lines else "EMPTY"
        if blank_pct > 29.0 or (i + 1) in (1, 2, len(doc)):
            print(
                f"  Page {i+1:3d}: {len(lines):3d} lines, {len(img_bboxes)} png, {len(vec_bboxes)} pdf_fig, "
                f"bottom_blank={blank_pct:4.1f}% | '{first_line[:54]}'"
            )
        page_data.append((page, text_blocks, img_bboxes, vec_bboxes, items))

    splits = []
    for p in range(len(doc) - 1):
        _, _, _, _, items_cur = page_data[p]
        _, _, _, _, items_nxt = page_data[p + 1]
        if not items_nxt or items_nxt[0][2] != "FLOAT":
            continue
        body_cur = [it for it in items_cur if it[2] == "BODY"]
        if not body_cur:
            continue
        last_body_text = body_cur[-1][3]
        body_after = [it for it in items_nxt if it[2] == "BODY"]
        resume_page = p + 2
        if not body_after:
            q = p + 2
            while q < len(doc) and not body_after:
                body_after = [it for it in page_data[q][4] if it[2] == "BODY"]
                resume_page = q + 1
                q += 1
        if not body_after:
            continue
        first_body_after = body_after[0][3]
        ends_cleanly = last_body_text[-1] in ".?!:"
        starts_lower = bool(first_body_after and first_body_after[0].islower())
        if (not ends_cleanly) or starts_lower:
            splits.append((p + 1, resume_page, last_body_text[-75:], first_body_after[:75]))

    intra_splits = []
    for p, (_, _, _, _, items) in enumerate(page_data):
        for idx in range(1, len(items) - 1):
            if items[idx][2] != "FLOAT":
                continue
            prev_body = [it for it in items[:idx] if it[2] == "BODY"]
            next_body = [it for it in items[idx + 1:] if it[2] == "BODY"]
            if prev_body and next_body:
                up_txt = prev_body[-1][3]
                dn_txt = next_body[0][3]
                if up_txt and dn_txt and ((up_txt[-1] not in ".?!:") or dn_txt[0].islower()):
                    intra_splits.append((p + 1, up_txt[-70:], dn_txt[:70]))
                    break

    whitespaces = []
    for p in range(len(doc) - 1):
        page, blocks, imgs, vecs, _ = page_data[p]
        bottoms = [b[3] for b in blocks] + [bb[3] for bb in imgs] + [vb[3] for vb in vecs]
        if not bottoms:
            whitespaces.append((p + 1, 1.0))
            continue
        blank_frac = 1.0 - (max(bottoms) / page.rect.height)
        if blank_frac > 0.33:
            whitespaces.append((p + 1, blank_frac))

    full_text = "\n".join(full_text_parts)
    non_vec_full_text = "\n".join(non_vec_text_parts)
    compact_text = re.sub(r"\s+", "", full_text)
    qmarks = non_vec_full_text.count("??")
    pdf_old_doi = OLD_DOI_OR_SELFCITE_RE.findall(non_vec_full_text)
    pdf_banned = BANNED_RE.findall(non_vec_full_text)
    pdf_sentinels = SENTINEL_RE.findall(non_vec_full_text)

    required_strings = [
        "Hiroto Funasaki",
        "Independent Researcher, Japan",
        "0009-0004-2517-0177",
        "hifunsk@gmail.com",
        "hafufu-stack",
        "Version 8 (December 28, 2026)",
        "86 controlled multi-seed experiments",
        "Version 8 Post-Audit Corrections",
        "Zero-Prior Inference-Time Latent State Relay",
        "Superseded (Exp 86A)",
        "Superseded (Exp 86B)",
        "Superseded (Exp 86C)",
        "across eighteen differentiable GPU parts",
        "eighteen differentiable GPU neural parts",
        "Brain-Inspired Modular Training",
        "Nainani",
        "AI Collaboration Statement",
        "Unified Law of Spatial Coordinates",
        "Experiment 01",
        "Experiment 81",
        "Experiment 82",
        "Experiment 83",
        "Experiment 84",
        "Experiment 85",
        "Experiment 86",
    ]
    forbidden_pdf_phrases = [
        "across twelve generations",
        "unseen-fault recovery",
        "bottom-left optimum",
        "crater-MAE preservation",
        "Zero-Prior Fictional World Transfer",
    ]
    required_urls = [
        "https://github.com/hafufu-stack/Translate-Neural-Network",
        "https://note.com/cell_activation/n/n3cfcf73ffe71",
        "https://github.com/sponsors/hafufu-stack",
    ]
    norm_space_text = re.sub(r"\s+", " ", full_text)
    missing = [s for s in required_strings if s not in full_text and s not in norm_space_text]
    for u in required_urls:
        if u not in all_uris and u not in compact_text:
            missing.append(u)
    pdf_forbidden_hits = [p for p in forbidden_pdf_phrases if p.lower() in norm_space_text.lower()]

    unresolved_total = qmarks + len(undef)
    splits_total = len(splits) + len(intra_splits)
    total_figs = total_raster_images + total_vector_figs
    expected_vec_set = set(range(42, 87))
    missing_vec_fnums = sorted(expected_vec_set - seen_vec_fnums)

    print(f"\n=== 6. Summary Metrics ===")
    print(f"  Part XIX Start Page: {part19_start_page} | Exp 86 Start Page: {exp86_start_page}")
    print(f"  Total Pages: {len(doc)}")
    print(f"  Figures: {total_figs} total ({total_raster_images} raster PNGs + {total_vector_figs} vector PDFs; expected 41 + 45 = 86)")
    print(f"  Missing vector figure captions (42..86): {missing_vec_fnums}")
    print(f"  PDF '??' count: {qmarks}")
    print(f"  PDF sentinel (+1000000) hits: {pdf_sentinels}")
    print(f"  PDF old DOI / self-cite hits: {pdf_old_doi}")
    print(f"  PDF banned word hits (prose/tables/captions): {len(pdf_banned)} ({pdf_banned[:10]})")
    print(f"  Cross-page SPLIT: {len(splits)}")
    for s in splits[:15]:
        print(f"    p{s[0]}->p{s[1]}: ...{s[2]} || {s[3]}...")
    print(f"  Intra-page SPLIT: {len(intra_splits)}")
    for s in intra_splits[:15]:
        print(f"    p{s[0]}: ...{s[1]} || {s[2]}...")
    print(f"  Excessive WHITESPACE (>33%): {len(whitespaces)}")
    for p, f in whitespaces[:15]:
        print(f"    p{p}: {f*100:.1f}% bottom blank")
    print(f"  Missing metadata/citations: {missing}")
    print(f"  Forbidden legacy PDF phrases: {pdf_forbidden_hits}")

    ok = (
        all_ok
        and 140 <= len(doc) <= 250
        and total_raster_images == 41
        and total_vector_figs == 45
        and seen_vec_fnums == expected_vec_set
        and unresolved_total == 0
        and not pdf_sentinels
        and not pdf_old_doi
        and not pdf_banned
        and not pdf_forbidden_hits
        and splits_total == 0
        and len(whitespaces) == 0
        and not missing
    )
    print(f"\nOVERALL TNN V8 MANUSCRIPT AUDIT: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
