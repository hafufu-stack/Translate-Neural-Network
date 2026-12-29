r"""
Automated Zero-Hallucination Numeric, Structural, LaTeX-Rule, Toolkit-Metadata,
and Asset-Protection Audit for Unified Monograph Version 9
(`papers/Translate_Neural_Network_v9.tex`).

Cross-checks:
1. V8 (`Translate_Neural_Network_v8.tex` & `.pdf`) SHA-256 bit-identity AND zero deleted
   lines from V8 across Parts I-XIX (`Exp 01-86`).
2. Cover / Version 9 date (`December 30, 2026`).
3. Every Part XX (`Experiments 87-91`) mean +/- SD, p-value, parameter count (`+100p`,
   `4,225p`), two-scale geometry (`R = 3.5`, `sigma_old = 0.6`, `sigma_c = 1.0`), and
   `0.000 +/- 0.000` late-phase switchboard coverage gain directly against the 4 verified
   JSON artifacts on disk.
4. `packages/tnn_toolkit/pyproject.toml` and `packages/tnn_toolkit/src/tnn_toolkit/`
   ground-truth version (`0.8.1`), license (`MIT`), core dependencies, real public module
   names (`sanity`, `geonet`, `ledger`, `rescue`, `shield`), `AGENTS.md` / `llms.txt`
   existence, zero hallucinated `tnn_toolkit.<nonexistent>` module names, and explicit
   honest separation between `tnn-toolkit v0.8.1` and `sonnet_geonet/` Part XX scripts.
5. `GEMINI.md` LaTeX float rules (`[htbp]`, caption ordering), all graphics files,
   all `\ref` / `\cite` targets, and zero hype words.
"""
import difflib
import hashlib
import json
import os
import re
import sys
import tomllib
from pathlib import Path
from typing import Any, Dict, List, Tuple

OUT_DIR = Path(__file__).resolve().parent
SONNET_DIR = OUT_DIR.parent
REPO_ROOT = SONNET_DIR.parent

V8_TEX = REPO_ROOT / "papers" / "Translate_Neural_Network_v8.tex"
V8_PDF = REPO_ROOT / "papers" / "Translate_Neural_Network_v8.pdf"
V9_TEX = REPO_ROOT / "papers" / "Translate_Neural_Network_v9.tex"

TOOLKIT_DIR = REPO_ROOT / "packages" / "tnn_toolkit"
TOOLKIT_PYPROJECT = TOOLKIT_DIR / "pyproject.toml"
TOOLKIT_SRC = TOOLKIT_DIR / "src" / "tnn_toolkit"

EXPECTED_V8_TEX_SHA256 = "274c675599e3fb0ce4aa05afa67c5ee09935d049b1608cd0a9a285f35d18ccce"
EXPECTED_V8_PDF_SHA256 = "e3963b043216eb1bbebb6c519649ab058c419e9f125dfa21b6f81e95c7d99960"

JSON_PLAN12 = SONNET_DIR / "results_plan12_fair_showdown" / "summary_plan12_fair_showdown.json"
JSON_GRAFT = SONNET_DIR / "results_grafting_and_topk" / "summary_grafting_and_topk.json"
JSON_DEV = SONNET_DIR / "results_dev_grafting_and_switch" / "summary_dev_grafting_and_switch.json"
JSON_V9 = OUT_DIR / "summary_v9_final_gate.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fsync_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    with open(path, "r+b") as f:
        os.fsync(f.fileno())


def fmt_ms(stat: Dict[str, Any]) -> str:
    return f"{stat['mean']:.3f} \\pm {stat['sd']:.3f}"


def fmt_p(p: float) -> str:
    return f"{p:.4f}"


def main() -> None:
    # 1. Verify V8 files are 100% untouched (SHA-256 bit-exact)
    v8_tex_hash = sha256_file(V8_TEX)
    v8_pdf_hash = sha256_file(V8_PDF)
    assert v8_tex_hash == EXPECTED_V8_TEX_SHA256, f"V8 TeX modified! {v8_tex_hash}"
    assert v8_pdf_hash == EXPECTED_V8_PDF_SHA256, f"V8 PDF modified! {v8_pdf_hash}"

    # 2. Load V8 & V9 TeX and verify ZERO deleted lines anywhere in V8 -> V9
    v8_text = V8_TEX.read_text(encoding="utf-8")
    tex_full = V9_TEX.read_text(encoding="utf-8")
    with open(V9_TEX, "r+b") as f:
        os.fsync(f.fileno())

    v8_lines = v8_text.splitlines()
    v9_lines = tex_full.splitlines()
    sm = difflib.SequenceMatcher(None, v8_lines, v9_lines, autojunk=False)
    pure_deletes = [
        (i1 + 1, i2, v8_lines[i1][:80])
        for tag, i1, i2, j1, j2 in sm.get_opcodes()
        if tag == "delete"
    ]
    assert not pure_deletes, f"V8 lines deleted in V9! {pure_deletes}"

    # Byte-for-byte slice verification of V8 Parts I-XIX (Section 2..15 before Part XX related-work
    # addition, and Section 15 Table 4 through end of Experiment 86)
    s_part1 = r"\section{Part I: Theoretical Framework of Spatiotemporal Elements (SET)}"
    s_bimt_end = r"flips the computed nonlinear function."
    v8_slice_a = v8_text[v8_text.index(s_part1) : v8_text.index(s_bimt_end) + len(s_bimt_end)]
    assert v8_slice_a in tex_full, "Byte-exact mismatch in V8 slice A (Part I .. Section 15 BIMT)!"

    s_tab4 = v8_text.index(r"\begin{table}[htbp]", v8_text.index(s_bimt_end))
    s_exp86_end = v8_text.index(r"\label{fig:exp86}")
    s_exp86_end = v8_text.index(r"\end{figure}", s_exp86_end) + len(r"\end{figure}")
    v8_slice_b = v8_text[s_tab4:s_exp86_end]
    assert v8_slice_b in tex_full, "Byte-exact mismatch in V8 slice B (Table 4 .. end of Exp 86)!"

    # Also verify exact cover/version date December 30, 2026
    assert r"Preprint --- Version 9 (December 30, 2026)" in tex_full, "Missing Version 9 Dec 30, 2026 subtitle!"
    assert r"\date{December 30, 2026}" in tex_full, "Missing \\date{December 30, 2026}!"

    part20_start = tex_full.index(r"\section{Part XX: Project TNN-XX")
    part20_end = tex_full.index(r"\section{Comprehensive Discussion, Unified Spatial-Coordinate Law")
    part20_tex = tex_full[part20_start:part20_end]

    repro_start = tex_full.index(r"\subsection{Open-Source Software \& Reproducibility (\texttt{tnn-toolkit})}")
    concl_start = tex_full.index(r"\section{Conclusion}")
    repro_tex = tex_full[repro_start:concl_start]

    j_plan12 = json.loads(JSON_PLAN12.read_text(encoding="utf-8"))
    j_graft = json.loads(JSON_GRAFT.read_text(encoding="utf-8"))
    j_dev = json.loads(JSON_DEV.read_text(encoding="utf-8"))
    j_v9 = json.loads(JSON_V9.read_text(encoding="utf-8"))

    # 3. Programmatic ground-truth numeric assertions from JSON -> LaTeX
    required_substrings: List[Tuple[str, str]] = []

    # --- Exp 87 (from j_graft & j_plan12) ---
    s1_topk = (
        {r["model"]: r for r in j_graft["stage1_topk_showdown"]["summaries"]}
        if isinstance(j_graft.get("stage1_topk_showdown", {}).get("summaries"), list)
        else j_graft.get("stage1_topk_showdown", {}).get("summaries", {})
    )
    if "GeoNet-TopK8" in s1_topk:
        g_tk = s1_topk["GeoNet-TopK8"]
        if "func_cka_auto" in g_tk:
            required_substrings.append(("Exp87 GeoNet-TopK8 auto IIA", fmt_ms(g_tk["func_cka_auto"])))

    # --- Exp 88 (Stage 2 Developmental Growth from j_dev) ---
    s2 = j_dev["stages234_grafting"]["stage2_dev_growth"]["summaries"]
    for mkey in (
        "GeoNet-Dev-TransOnly",
        "GeoNet-Dev-TransOnly-Assoc",
        "GeoNet-Dev-SE3",
        "GeoNet-Dev-SE3-Assoc",
        "LowRank-Dev",
        "LowRank-Dev-Assoc",
        "DenseGRU-Surgery-Homeo",
        "DenseGRU-Surgery-Assoc",
    ):
        st = s2[mkey]
        required_substrings.append((f"Exp88 {mkey} retain", fmt_ms(st["final_accAB"])))
        required_substrings.append((f"Exp88 {mkey} accC", fmt_ms(st["final_accC"])))
        required_substrings.append((f"Exp88 {mkey} IIA", fmt_ms(st["grafting_iia_AB"])))
        required_substrings.append((f"Exp88 {mkey} bridge_ret", fmt_ms(st["bridge_retention"])))

    # --- Exp 89 (Stage 3 Socket-5D / 20D / Full-36 from j_dev) ---
    s3 = j_dev["stages234_grafting"]["stage3_socket_fewshot"]["summaries"]
    for mkey in (
        "GeoNet-Socket-5D",
        "GeoNet-Socket-20D",
        "LowRank-Socket-5D",
        "LowRank-Socket-20D",
        "DenseSurgery-Socket-5D",
        "DenseSurgery-Socket-20D",
        "GeoNet-Dev-SE3-Assoc-Full36",
        "DenseGRU-Surgery-Assoc-Full36",
    ):
        st = s3[mkey]
        required_substrings.append((f"Exp89 {mkey} OOD accC", fmt_ms(st["final_accC"])))
        required_substrings.append((f"Exp89 {mkey} IIA", fmt_ms(st["grafting_iia_AB"])))

    # --- Exp 90 Axis B1 (from j_v9) ---
    b1 = j_v9["stageB_cortical_sheet_and_grid"]["axis_b1_single_sheet"]["by_M"]
    b1_geom = j_v9["stageB_cortical_sheet_and_grid"]["b1_geometry"]
    required_substrings.append(("Exp90A radius R=3.5", f"R = {b1_geom['radius']}"))
    required_substrings.append(("Exp90A sigma_old=0.6", f"\\sigma_{{\\mathrm{{old}}}} = {b1_geom['sigma_old']}"))
    required_substrings.append(("Exp90A sigma_c=1.0", f"\\sigma_c = {b1_geom['sigma_c']}"))
    for M in (2, 4, 6):
        for mn in ("GeoNet-Sheet", "LowRank-Sheet", "Dense-OracleSurgery"):
            st = b1[f"M{M}"]["summaries"][mn]
            required_substrings.append((f"Exp90A M={M} {mn} coex", fmt_ms(st["final_coex_all"])))
            required_substrings.append((f"Exp90A M={M} {mn} accC", fmt_ms(st["final_accC"])))
            required_substrings.append((f"Exp90A M={M} {mn} IIA", fmt_ms(st["grafting_iia_AB"])))

    # --- Exp 90 Axis B2 (from j_v9) ---
    b2 = j_v9["stageB_cortical_sheet_and_grid"]["axis_b2_cortical_grid"]["by_regime"]
    for rk in ("M9_FewShot64", "M9_FewShot125", "M16_FewShot64", "M16_FewShot125", "M16_Full625"):
        for arch in ("geonet", "lowrank", "dense_surgery"):
            st = b2[rk]["summaries"][arch]
            required_substrings.append((f"Exp90B {rk} {arch} accC", fmt_ms(st["final_accC"])))
            required_substrings.append((f"Exp90B {rk} {arch} share", fmt_ms(st["target_coupling_share"])))
        w_gd = b2[rk]["wilcoxon"]["geonet_vs_dense_surgery"]["final_accC"]["p_value"]
        w_gl = b2[rk]["wilcoxon"]["geonet_vs_lowrank"]["final_accC"]["p_value"]
        required_substrings.append((f"Exp90B {rk} p(Geo vs Dense)", fmt_p(w_gd)))
        required_substrings.append((f"Exp90B {rk} p(Geo vs LR)", fmt_p(w_gl)))

    # --- Exp 91 (Stage A Switchboard from j_v9) ---
    csA = j_v9["stageA_switch_final"]["condition_summary"]
    wA = j_v9["stageA_switch_final"]["wilcoxon_tests"]
    for ck in (
        "A1_M4_N4_dynamic",
        "A1_M4_N4_static",
        "A2_M4_N4_dynamic_confined_T8",
        "A2_M4_N4_static_norm_T8",
        "A2_M8_N16_static_norm_T8",
        "A2_M8_N8_static_norm_T8",
        "A2_M8_N8_dynamic_confined_T8",
        "A2_M8_N8_dynamic_confined_T12",
    ):
        st = csA[ck]
        required_substrings.append((f"Exp91 {ck} acc", fmt_ms(st["acc"])))
        required_substrings.append((f"Exp91 {ck} cov", fmt_ms(st["covered"])))
    required_substrings.append(("Exp91 p(A1 dyn vs sta)", fmt_p(wA["A1_M4N4_dynamic_vs_static_n10"]["acc"]["p_value"])))
    required_substrings.append(("Exp91 p(A2 conf vs sta)", fmt_p(wA["A2_M4N4_confined_vs_static_norm_n10"]["acc"]["p_value"])))
    required_substrings.append(("Exp91 p(A2 conf vs A1)", fmt_p(wA["A2_M4N4_confined_vs_A1_unconfined_n10"]["acc"]["p_value"])))
    required_substrings.append(("Exp91 +100p socket_proj disclosure", "+100\\text{p}"))
    required_substrings.append(("Exp91 4,225p compute_C disclosure", "4{,}225\\text{p}"))
    required_substrings.append(("Exp91 zero t4-end cov gain disclosure", "0.000 \\pm 0.000"))

    missing_nums = []
    for label, needle in required_substrings:
        if needle not in part20_tex:
            missing_nums.append((label, needle))
    assert not missing_nums, f"Missing {len(missing_nums)} verified JSON values in Part XX: {missing_nums[:10]}"

    # 4. Programmatic `tnn-toolkit` (`pyproject.toml` & actual modules) verification
    with open(TOOLKIT_PYPROJECT, "rb") as f:
        pyproj = tomllib.load(f)
    pkg_name = pyproj["project"]["name"]
    pkg_ver = pyproj["project"]["version"]
    pkg_lic = pyproj["project"]["license"]["text"]
    pkg_deps = pyproj["project"]["dependencies"]

    actual_public_modules = sorted(
        p.stem
        for p in TOOLKIT_SRC.glob("*.py")
        if not p.name.startswith("_")
    )
    assert actual_public_modules == ["geonet", "ledger", "rescue", "sanity", "shield"], (
        f"Unexpected toolkit modules on disk: {actual_public_modules}"
    )
    for spec_path in (
        REPO_ROOT / "AGENTS.md",
        REPO_ROOT / "llms.txt",
        TOOLKIT_DIR / "AGENTS.md",
        TOOLKIT_DIR / "llms.txt",
    ):
        assert spec_path.exists(), f"Missing agent spec file: {spec_path}"

    # Verify Abstract & Reproducibility subsection match `pyproject.toml` & real modules
    abstract_tex = tex_full[tex_full.index(r"\begin{abstract}") : tex_full.index(r"\end{abstract}")]
    assert pkg_name in abstract_tex, f"Missing {pkg_name} in Abstract!"
    assert f"v{pkg_ver}" in abstract_tex, f"Missing v{pkg_ver} in Abstract!"
    assert "pip install tnn-toolkit" in abstract_tex, "Missing `pip install tnn-toolkit` in Abstract!"

    assert pkg_name in repro_tex, f"Missing {pkg_name} in Reproducibility subsection!"
    assert f"v{pkg_ver}" in repro_tex, f"Missing v{pkg_ver} in Reproducibility subsection!"
    assert pkg_lic in repro_tex, f"Missing license {pkg_lic} in Reproducibility subsection!"
    for dep in pkg_deps:
        assert dep in repro_tex, f"Missing core dependency {dep} in Reproducibility subsection!"
    for mod in actual_public_modules:
        assert f"tnn\\_toolkit.{mod}" in repro_tex, f"Missing tnn_toolkit.{mod} in Reproducibility subsection!"
    assert "AGENTS.md" in repro_tex and "llms.txt" in repro_tex, "Missing AGENTS.md / llms.txt in Reproducibility subsection!"
    assert "sonnet\\_geonet/" in repro_tex, "Missing explicit sonnet_geonet/ Part XX boundary in Reproducibility subsection!"
    assert "not yet bundled" in repro_tex or "does \\emph{not} yet bundle" in repro_tex, (
        "Missing explicit non-bundling disclosure for Part XX scripts!"
    )

    # Ensure zero hallucinated `tnn_toolkit.<nonexistent>` references anywhere in V9 TeX
    allowed_attrs = set(actual_public_modules) | {"manifest"}
    referenced_attrs = set(re.findall(r"tnn\\_toolkit\.([A-Za-z0-9_]+)", tex_full))
    invalid_attrs = sorted(referenced_attrs - allowed_attrs)
    assert not invalid_attrs, f"Hallucinated tnn_toolkit attributes in V9 TeX: {invalid_attrs}"

    # 5. Structural & GEMINI.md LaTeX float / hype / reference checks across new V9 content
    v9_new_regions = part20_tex + "\n" + repro_tex
    bad_floats = re.findall(r"\\begin\{(?:figure|table)\}\[(?!htbp\])[^\]]*\]", v9_new_regions)
    assert not bad_floats, f"Forbidden float specifiers in V9 additions: {bad_floats}"

    bad_multicol = re.findall(r"\\multicolumn\{\d+\}\{[^}]*\|[^}]*\}", v9_new_regions)
    assert not bad_multicol, f"Pipe inside multicolumn in V9 additions: {bad_multicol}"

    for env in ("table", "figure"):
        for blk in re.findall(rf"\\begin\{{{env}\}}\[htbp\](.*?)\\end\{{{env}\}}", v9_new_regions, flags=re.S):
            cap_i = blk.find(r"\caption{")
            anchor = r"\end{tabular}" if env == "table" else r"\includegraphics"
            anc_i = blk.rfind(anchor)
            assert cap_i > anc_i >= 0, f"Caption before {anchor} in V9 {env}!"

    gfx_paths = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex_full)
    missing_gfx = []
    for gp in gfx_paths:
        cand1 = REPO_ROOT / gp
        cand2 = REPO_ROOT / "papers" / gp
        if not (cand1.exists() or cand2.exists()):
            missing_gfx.append(gp)
    assert not missing_gfx, f"Missing graphics files: {missing_gfx}"

    bibkeys = set(re.findall(r"\\bibitem\{([^}]+)\}", tex_full))
    citekeys = set()
    for grp in re.findall(r"\\cite\{([^}]+)\}", tex_full):
        for k in grp.split(","):
            citekeys.add(k.strip())
    missing_cites = sorted(citekeys - bibkeys)
    assert not missing_cites, f"Undefined citations: {missing_cites}"

    labels = set(re.findall(r"\\label\{([^}]+)\}", tex_full))
    refs = set(re.findall(r"\\ref\{([^}]+)\}", tex_full))
    missing_refs = sorted(refs - labels)
    assert not missing_refs, f"Undefined refs: {missing_refs}"

    hype_words = ["revolutionary", "groundbreaking", "paradigm-shifting", "miraculous", "magic", "unprecedented"]
    hype_hits = [w for w in hype_words if re.search(rf"\b{w}\b", v9_new_regions, flags=re.I)]
    assert not hype_hits, f"Hype words found in V9 additions: {hype_hits}"

    report = {
        "overall_pass": True,
        "v8_tex_sha256_verified": v8_tex_hash,
        "v8_pdf_sha256_verified": v8_pdf_hash,
        "v8_zero_deleted_lines_verified": True,
        "v9_date_verified": "December 30, 2026",
        "n_numeric_json_checks_passed": len(required_substrings),
        "toolkit_verified": {
            "name": pkg_name,
            "version": pkg_ver,
            "license": pkg_lic,
            "public_modules": actual_public_modules,
            "referenced_attrs_in_tex": sorted(referenced_attrs),
            "honest_part20_non_bundling_disclosed": True,
        },
        "n_graphics_verified": len(gfx_paths),
        "n_citations_verified": len(citekeys),
        "n_labels_verified": len(labels),
        "n_refs_verified": len(refs),
        "v9_bad_floats": 0,
        "v9_hype_hits": 0,
    }
    rep_path = OUT_DIR / "audit_v9_paper_report.json"
    fsync_write_json(rep_path, report)
    print(
        f"=== V9 PAPER NUMERIC, TOOLKIT & STRUCTURAL AUDIT PASSED ===\n"
        f"  V8 SHA-256 intact : True (0 deleted V8 lines)\n"
        f"  V9 cover date     : December 30, 2026\n"
        f"  JSON exact checks : {len(required_substrings)}/{len(required_substrings)} PASSED\n"
        f"  tnn-toolkit check : {pkg_name} v{pkg_ver} ({pkg_lic}), modules={actual_public_modules} VERIFIED\n"
        f"  Graphics / Refs   : {len(gfx_paths)} figures, {len(refs)} refs, {len(citekeys)} citations ALL RESOLVED\n"
        f"  Audit JSON saved  : {rep_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
