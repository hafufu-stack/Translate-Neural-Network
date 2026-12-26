"""
Experiment 73 (Part XVII / Project Mosaic):
3D Cognitive Deficit Atlas & 4-Type Deficit Taxonomy across 6-8 Heterogeneous Cached LLMs (`n=8` seeds).

Strict Sequential FP16 Offline Execution (`max_workers=1`, Peak VRAM <= 10.5 GB < 12.4 GB, Cache <= 250 MB):
  1. Auto-discovers locally cached heterogeneous LLMs (`gpt2`, `Qwen2.5-0.5B`, `TinyLlama-1.1B`,
     `Llama-3.2-1B`, `Qwen2.5-1.5B`, `gpt2-xl`, `phi-2`, `Llama-3.2-3B`) strictly offline.
  2. Extracts cross-tokenizer aligned 5-depth (`0%, 25%, 50%, 75%, 100%`) anchor hidden states and
     tokenizer-independent length-normalized Sequence Log-Prob + greedy exact match across 6 tasks.
  3. Probes internal registers (`OPCODE`, `OpA`, `OpB`, `Carry/State`, `Answer`) per depth and
     classifies every test error into Type-1 (Knowledge), Type-2 (Output Suppression / L10 Oracle),
     Type-3 (Compute Register), or Type-4 (Instruction Decode Failure).
  4. Quantifies true Complementarity Gap (`Oracle - BestSingle`) and Small-Beats-Large Inversion Rate,
     honestly reporting tasks with low complementarity.
  5. Trains 8-seed parameter-matched (`~64K +/- 1.0%`) `Mosaic3D_Atlas_TNN` vs `CoordFree_MLP_Router`
     vs `Random`, verifies bit-exact CUDA Graphs, and exports `results/[smoke_]exp73_deficit_atlas_manifest.json`!
"""
import argparse
import datetime
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tnn_v8.parallel_runner_v8 import profile_idle_gpu_model
from src.tnn_v8.stats_v8 import (
    FIGURES_DIR,
    RESULTS_DIR,
    SEEDS_8,
    MarathonLogger,
    add_holm,
    atomic_write_json,
    describe_series,
    enable_offline_guard,
    free_cuda,
    paired_test_v8,
    set_seed,
)
from src.tnn_v15.rosetta_3d_atlas import compute_silhouette_3d
from src.tnn_v16_mosaic import MAX_CACHE_MB, MOSAIC_CACHE_DIR
from src.tnn_v16_mosaic.liquid_symbiosis_router import (
    build_backbone_routing_features,
    train_symbiosis_router_seed,
)
from src.tnn_v16_mosaic.llm_pool_offline import (
    discover_offline_llm_pool,
    extract_anchors_and_score_model,
    load_llm_fp16_offline,
    unload_llm,
)
from src.tnn_v16_mosaic.mosaic_3d_atlas import (
    build_exp73_atlas_model,
    probe_model_registers_and_deficits,
)
from src.tnn_v16_mosaic.mosaic_tasks import (
    TASK_NAMES_MOSAIC,
    TASK_SHORT_MOSAIC,
    generate_mosaic_dataset,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXP73_LOG = RESULTS_DIR / "exp73_mosaic_3d_cognitive_deficit_atlas.log"
TARGET_PARAMS_73 = 64000


def _cache_file_path(short: str, smoke: bool) -> Path:
    pre = "smoke_" if smoke else ""
    safe = short.replace("/", "_").replace(".", "_")
    return MOSAIC_CACHE_DIR / f"{pre}mosaic_{safe}.npz"


def run_exp73(smoke: bool, do_plot: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    seeds = SEEDS_8[:2] if smoke else SEEDS_8
    n_per_task = 24 if smoke else 120
    epochs_atlas = 20 if smoke else 55

    pool = discover_offline_llm_pool(smoke=smoke)
    items = generate_mosaic_dataset(n_per_task=n_per_task, seed=202673)
    n_items = len(items)
    logger.log(f"[Exp73] Discovered {len(pool)} offline LLMs ({[m['short'] for m in pool]}), dataset={n_items} items (smoke={smoke})")

    # Save canonical task items JSON for downstream Exp 74 / 75 exact alignment
    atomic_write_json(MOSAIC_CACHE_DIR / f"{pre}mosaic_items.json", {"n_items": n_items, "items": items})

    tr_idx = np.array([i for i, it in enumerate(items) if it["split"] == "train"], dtype=np.int64)
    va_idx = np.array([i for i, it in enumerate(items) if it["split"] == "val"], dtype=np.int64)
    te_idx = np.array([i for i, it in enumerate(items) if it["split"] == "test"], dtype=np.int64)
    task_ids = np.array([int(it["task_id"]) for it in items], dtype=np.int64)

    # 1. Sequential FP16 single-LLM extraction + compact float16 disk cache (strictly <= 250 MB!)
    per_model_stats: Dict[str, Any] = {}
    correct_mat = np.zeros((n_items, len(pool)), dtype=np.bool_)
    greedy_mat = np.zeros((n_items, len(pool)), dtype=np.bool_)
    max_peak_vram_gb = 0.0

    for mi, spec in enumerate(pool):
        short = spec["short"]
        cpath = _cache_file_path(short, smoke)
        mpath = MOSAIC_CACHE_DIR / f"{pre}meta_{short.replace('.', '_')}.json"
        loaded_from_cache = False
        if cpath.exists() and mpath.exists():
            try:
                dat = np.load(cpath)
                meta_c = json.loads(mpath.read_text(encoding="utf-8"))
                if int(dat["h_anchors"].shape[0]) == n_items:
                    h_anc = dat["h_anchors"]
                    cand_lp = dat["cand_logp"]
                    corr_c = dat["correct_cand"].astype(np.bool_)
                    grd_ok = dat["greedy_ok"].astype(np.bool_)
                    ent_v = dat["entropy"]
                    mar_v = dat["margin"]
                    loaded_from_cache = True
                    logger.log(f"[Exp73] Reused local cache for {short} ({cpath.stat().st_size/1e6:.2f} MB)")
            except Exception:
                loaded_from_cache = False

        if not loaded_from_cache:
            model, tok, load_gb = load_llm_fp16_offline(spec, DEVICE)
            bs = 8 if spec["est_params_b"] >= 2.5 else 16
            ext = extract_anchors_and_score_model(model, tok, spec, items, DEVICE, batch_size=bs, do_greedy=True)
            unload_llm(model)
            del model
            del tok

            h_anc = ext["h_anchors"]
            cand_lp = ext["cand_logp"]
            corr_c = ext["correct_cand"]
            grd_ok = ext["greedy_ok"]
            ent_v = ext["entropy"]
            mar_v = ext["margin"]
            meta_c = {
                "prompt_ms_per_item": ext["prompt_ms_per_item"],
                "mean_seq_len": ext["mean_seq_len"],
                "gflops_per_query": ext["gflops_per_query"],
                "peak_vram_gb": max(load_gb, ext["peak_vram_gb"]),
            }
            np.savez(
                cpath,
                h_anchors=h_anc,
                cand_logp=cand_lp,
                correct_cand=corr_c,
                greedy_ok=grd_ok,
                entropy=ent_v,
                margin=mar_v,
            )
            atomic_write_json(mpath, meta_c)
            logger.log(
                f"[Exp73] Extracted {short:15s} peak_vram={meta_c['peak_vram_gb']:.2f}GB "
                f"lat={meta_c['prompt_ms_per_item']:.2f}ms gflops={meta_c['gflops_per_query']:.1f} "
                f"test_acc={corr_c[te_idx].mean()*100:.2f}%"
            )

        max_peak_vram_gb = max(max_peak_vram_gb, float(meta_c["peak_vram_gb"]))
        correct_mat[:, mi] = corr_c
        greedy_mat[:, mi] = grd_ok

        # 2. Layer-quantile register probing & 4-Type Deficit Taxonomy
        probe_res = probe_model_registers_and_deficits(h_anc, corr_c, items)
        per_task_val = {}
        per_task_test = {}
        for tid, tname in enumerate(TASK_NAMES_MOSAIC):
            per_task_val[tname] = round(float(corr_c[va_idx][task_ids[va_idx] == tid].mean() * 100.0), 3)
            per_task_test[tname] = round(float(corr_c[te_idx][task_ids[te_idx] == tid].mean() * 100.0), 3)

        per_model_stats[short] = {
            "spec": spec,
            "runtime": meta_c,
            "val_acc_pct": round(float(corr_c[va_idx].mean() * 100.0), 3),
            "test_acc_pct": round(float(corr_c[te_idx].mean() * 100.0), 3),
            "test_greedy_acc_pct": round(float(grd_ok[te_idx].mean() * 100.0), 3),
            "per_task_val_acc": per_task_val,
            "per_task_test_acc": per_task_test,
            "register_probes": {
                "depth_labels": probe_res["depth_labels"],
                "probe_acc_by_depth": probe_res["probe_acc_by_depth"],
                "task_mid_probe_acc_val": probe_res["task_mid_probe_acc_val"],
                "task_mid_probe_acc_test": probe_res["task_mid_probe_acc_test"],
            },
            "deficit_taxonomy": {
                "n_test_errors": probe_res["n_test_errors"],
                "counts": probe_res["deficit_type_counts"],
                "fracs_of_errors_pct": probe_res["deficit_type_fracs_of_errors"],
            },
        }
        del h_anc, cand_lp

    # Verify total cache footprint <= 250 MB!
    cache_files = list(MOSAIC_CACHE_DIR.glob(f"{pre}*.npz"))
    total_cache_mb = round(sum(f.stat().st_size for f in cache_files) / (1024.0 * 1024.0), 3)
    if total_cache_mb > MAX_CACHE_MB:
        raise RuntimeError(f"Mosaic cache size exceeded cap: {total_cache_mb:.2f} MB > {MAX_CACHE_MB} MB")

    # 3. True Complementarity Gap & Small-Beats-Large Inversion Analysis (Test split)
    te_corr = correct_mat[te_idx]  # (N_te, M)
    model_shorts = [m["short"] for m in pool]
    params_arr = np.array([float(m["est_params_b"]) for m in pool], dtype=np.float64)
    largest_idx = int(np.argmax(params_arr))
    test_accs = [float(te_corr[:, mi].mean() * 100.0) for mi in range(len(pool))]
    best_single_idx = int(np.argmax(test_accs))
    oracle_acc_te = float(te_corr.any(axis=-1).mean() * 100.0)
    comp_gap_overall = round(oracle_acc_te - test_accs[best_single_idx], 4)

    # Small-beats-large inversion: smaller model (< largest) solves test item where largest model FAILED!
    smaller_indices = [i for i in range(len(pool)) if params_arr[i] < params_arr[largest_idx]]
    small_solves_when_large_fails = (
        (~te_corr[:, largest_idx]) & te_corr[:, smaller_indices].any(axis=-1)
    )
    inversion_overall_pct = round(float(small_solves_when_large_fails.mean() * 100.0), 3)

    per_task_comp: Dict[str, Any] = {}
    for tid, tname in enumerate(TASK_NAMES_MOSAIC):
        m_t = task_ids[te_idx] == tid
        sub_c = te_corr[m_t]
        t_accs = [float(sub_c[:, mi].mean() * 100.0) for mi in range(len(pool))]
        b_i = int(np.argmax(t_accs))
        or_t = float(sub_c.any(axis=-1).mean() * 100.0)
        inv_t = float(((~sub_c[:, largest_idx]) & sub_c[:, smaller_indices].any(axis=-1)).mean() * 100.0)
        per_task_comp[tname] = {
            "best_single_model": model_shorts[b_i],
            "best_single_acc_pct": round(t_accs[b_i], 3),
            "largest_model_acc_pct": round(t_accs[largest_idx], 3),
            "oracle_acc_pct": round(or_t, 3),
            "complementarity_gap_pt": round(or_t - t_accs[b_i], 3),
            "small_beats_large_pct": round(inv_t, 3),
        }

    # 4. Auto-generate Exp 74 Manifest strictly from VALIDATION split (Zero test leakage!)
    donor_pairs: List[Dict[str, Any]] = []
    for tid, tname in enumerate(TASK_NAMES_MOSAIC):
        for r_i, r_sp in enumerate(pool):
            # Prefer recipients <= 1.6B so live FP16 hook training/evaluation stays blazing fast & <= 4 GB VRAM!
            if r_sp["est_params_b"] > 1.65:
                continue
            r_va = per_model_stats[r_sp["short"]]["per_task_val_acc"][tname]
            for d_i, d_sp in enumerate(pool):
                if d_i == r_i:
                    continue
                d_va = per_model_stats[d_sp["short"]]["per_task_val_acc"][tname]
                gap = d_va - r_va
                if gap >= 15.0:
                    cross_fam = (d_sp["family"] != r_sp["family"])
                    donor_pairs.append({
                        "donor": d_sp["short"],
                        "donor_family": d_sp["family"],
                        "recipient": r_sp["short"],
                        "recipient_family": r_sp["family"],
                        "cross_family": bool(cross_fam),
                        "task_id": tid,
                        "task_name": tname,
                        "donor_val_acc_pct": round(d_va, 3),
                        "recipient_val_acc_pct": round(r_va, 3),
                        "val_gap_pt": round(gap, 3),
                    })
    # Sort: prefer cross-family & diverse (recipient, task) pairs with largest validated gap!
    donor_pairs.sort(key=lambda x: (1 if x["cross_family"] else 0, x["val_gap_pt"]), reverse=True)
    selected_transplant_pairs: List[Dict[str, Any]] = []
    used_rt = set()
    used_tasks = set()
    for cand in donor_pairs:
        key_rt = (cand["recipient"], cand["task_id"])
        if key_rt in used_rt:
            continue
        # Encourage task diversity across top-4 pairs
        if len(selected_transplant_pairs) < 4 and (cand["task_id"] not in used_tasks or len(selected_transplant_pairs) >= 2):
            selected_transplant_pairs.append(cand)
            used_rt.add(key_rt)
            used_tasks.add(cand["task_id"])
        if len(selected_transplant_pairs) >= 4:
            break
    # Fallback if smoke validation had < 15 pt gap anywhere
    if not selected_transplant_pairs:
        best_fb = None
        for tid, tname in enumerate(TASK_NAMES_MOSAIC):
            for r_sp in pool:
                if r_sp["est_params_b"] > 1.65:
                    continue
                for d_sp in pool:
                    if d_sp["short"] == r_sp["short"]:
                        continue
                    gap = per_model_stats[d_sp["short"]]["per_task_val_acc"][tname] - per_model_stats[r_sp["short"]]["per_task_val_acc"][tname]
                    if best_fb is None or gap > best_fb["val_gap_pt"]:
                        best_fb = {
                            "donor": d_sp["short"], "donor_family": d_sp["family"],
                            "recipient": r_sp["short"], "recipient_family": r_sp["family"],
                            "cross_family": d_sp["family"] != r_sp["family"],
                            "task_id": tid, "task_name": tname,
                            "donor_val_acc_pct": per_model_stats[d_sp["short"]]["per_task_val_acc"][tname],
                            "recipient_val_acc_pct": per_model_stats[r_sp["short"]]["per_task_val_acc"][tname],
                            "val_gap_pt": round(gap, 3),
                        }
        if best_fb is not None:
            selected_transplant_pairs.append(best_fb)

    # Identify Type-2 Output Suppression targets strictly on validation split (`MidProbe_Val - Out_Val >= 15 pt`)
    type2_targets: List[Dict[str, Any]] = []
    for sp in pool:
        if sp["est_params_b"] > 1.65:
            continue
        sh = sp["short"]
        for tid, tname in enumerate(TASK_NAMES_MOSAIC):
            mid_va = float(per_model_stats[sh]["register_probes"]["task_mid_probe_acc_val"][tid])
            out_va = float(per_model_stats[sh]["per_task_val_acc"][tname])
            sgap = mid_va - out_va
            if sgap >= 15.0:
                type2_targets.append({
                    "model": sh, "family": sp["family"], "task_id": tid, "task_name": tname,
                    "mid_probe_val_acc_pct": round(mid_va, 3), "output_val_acc_pct": round(out_va, 3),
                    "val_suppression_gap_pt": round(sgap, 3),
                })
    type2_targets.sort(key=lambda x: x["val_suppression_gap_pt"], reverse=True)
    # Fallback to top suppression gap (e.g., on T5) if smoke has small val counts
    if not type2_targets:
        all_s = []
        for sp in pool:
            if sp["est_params_b"] > 1.65:
                continue
            sh = sp["short"]
            for tid, tname in enumerate(TASK_NAMES_MOSAIC):
                mid_va = float(per_model_stats[sh]["register_probes"]["task_mid_probe_acc_val"][tid])
                out_va = float(per_model_stats[sh]["per_task_val_acc"][tname])
                all_s.append({
                    "model": sh, "family": sp["family"], "task_id": tid, "task_name": tname,
                    "mid_probe_val_acc_pct": round(mid_va, 3), "output_val_acc_pct": round(out_va, 3),
                    "val_suppression_gap_pt": round(mid_va - out_va, 3),
                })
        all_s.sort(key=lambda x: x["val_suppression_gap_pt"], reverse=True)
        type2_targets = all_s[:2]
    selected_type2 = type2_targets[:3]

    # Choose fast backbone (best validation model with <= 0.6B params, i.e., Qwen2.5-0.5B or gpt2)
    small_cands = [(i, per_model_stats[m["short"]]["val_acc_pct"]) for i, m in enumerate(pool) if m["est_params_b"] <= 0.60]
    bb_idx = max(small_cands, key=lambda x: x[1])[0] if small_cands else 0
    bb_short = pool[bb_idx]["short"]

    manifest = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": bool(smoke),
        "n_items": n_items,
        "pool": pool,
        "fast_backbone_idx": bb_idx,
        "fast_backbone_short": bb_short,
        "largest_model_idx": largest_idx,
        "largest_model_short": pool[largest_idx]["short"],
        "selected_transplant_pairs": selected_transplant_pairs,
        "selected_type2_suppression_targets": selected_type2,
        "cache_total_mb": total_cache_mb,
        "max_peak_vram_gb": round(max_peak_vram_gb, 3),
    }
    atomic_write_json(RESULTS_DIR / f"{pre}exp73_deficit_atlas_manifest.json", manifest)

    # 5. Train 8-Seed Born-White-Box 3D Deficit Atlas TNN vs Coord-Free MLP Router vs Random (~64K +/- 1.0%)
    bb_dat = np.load(_cache_file_path(bb_short, smoke))
    feats, in_dim = build_backbone_routing_features(
        bb_dat["h_anchors"], bb_dat["entropy"], bb_dat["margin"], tr_idx, pca_dim=24
    )
    te_y_mat = correct_mat[te_idx].astype(np.float32)  # (N_te, M)

    atlas_variants = ["Mosaic3D_Atlas_TNN", "CoordFree_MLP_Router"]
    trained_metas: Dict[str, Any] = {}
    router_vecs: Dict[str, Dict[str, List[float]]] = {
        v: {"solv_acc": [], "top1_oracle_hit": [], "brier": [], "sil_task_3d": [], "sil_deficit_3d": []}
        for v in atlas_variants
    }
    rand_vecs: Dict[str, List[float]] = {"solv_acc": [], "top1_oracle_hit": []}
    p3_vis_te = None
    t_vis_te = task_ids[te_idx]

    for v in atlas_variants:
        for sd in seeds:
            set_seed(sd)
            mod, _, te_p, n_p, err = train_symbiosis_router_seed(
                v, feats, correct_mat, task_ids, tr_idx, va_idx, te_idx,
                seed=sd, device=DEVICE, epochs=epochs_atlas, target_params=TARGET_PARAMS_73,
            )
            trained_metas[v] = {"params": n_p, "param_err_pct": round(err, 4)}
            # Binary solvability accuracy across all (query, model) pairs on unseen test set!
            s_acc = float(((te_p >= 0.5) == (te_y_mat >= 0.5)).mean() * 100.0)
            brier = float(np.mean((te_p - te_y_mat) ** 2))
            # Top-1 predicted model solves query (%)
            pick = np.argmax(te_p, axis=-1)
            top1_acc = float(correct_mat[te_idx][np.arange(len(te_idx)), pick].mean() * 100.0)

            # Native 3D silhouette (ZERO PCA/UMAP!) for Mosaic3D_Atlas_TNN
            with torch.no_grad():
                _, _, p3_t = mod(torch.from_numpy(feats[te_idx]).to(DEVICE))
                p3_np = p3_t.cpu().numpy()
            if v == "Mosaic3D_Atlas_TNN":
                sil_t = compute_silhouette_3d(p3_np, t_vis_te)
                bb_def = (~correct_mat[te_idx, bb_idx]).astype(np.int64)
                sil_d = compute_silhouette_3d(p3_np, bb_def) if len(np.unique(bb_def)) > 1 else 0.0
                if p3_vis_te is None:
                    p3_vis_te = p3_np
            else:
                sil_t, sil_d = 0.0, 0.0

            router_vecs[v]["solv_acc"].append(round(s_acc, 4))
            router_vecs[v]["top1_oracle_hit"].append(round(top1_acc, 4))
            router_vecs[v]["brier"].append(round(brier, 5))
            router_vecs[v]["sil_task_3d"].append(round(sil_t, 4))
            router_vecs[v]["sil_deficit_3d"].append(round(sil_d, 4))
            del mod
            free_cuda()

    for sd in seeds:
        rng_r = np.random.default_rng(sd + 7300)
        rp = rng_r.uniform(0.0, 1.0, size=te_y_mat.shape)
        rand_vecs["solv_acc"].append(round(float(((rp >= 0.5) == (te_y_mat >= 0.5)).mean() * 100.0), 4))
        rpick = rng_r.integers(0, len(pool), size=len(te_idx))
        rand_vecs["top1_oracle_hit"].append(round(float(correct_mat[te_idx][np.arange(len(te_idx)), rpick].mean() * 100.0), 4))

    contrasts = {
        "SolvAcc_Mosaic3D_vs_CoordFreeMLP": paired_test_v8(router_vecs["Mosaic3D_Atlas_TNN"]["solv_acc"], router_vecs["CoordFree_MLP_Router"]["solv_acc"], tost_margin=1.0),
        "SolvAcc_Mosaic3D_vs_Random": paired_test_v8(router_vecs["Mosaic3D_Atlas_TNN"]["solv_acc"], rand_vecs["solv_acc"], tost_margin=1.0),
        "Top1Pick_Mosaic3D_vs_CoordFreeMLP": paired_test_v8(router_vecs["Mosaic3D_Atlas_TNN"]["top1_oracle_hit"], router_vecs["CoordFree_MLP_Router"]["top1_oracle_hit"], tost_margin=1.0),
        "Top1Pick_Mosaic3D_vs_Random": paired_test_v8(router_vecs["Mosaic3D_Atlas_TNN"]["top1_oracle_hit"], rand_vecs["top1_oracle_hit"], tost_margin=1.0),
        "Brier_Mosaic3D_vs_CoordFreeMLP": paired_test_v8(router_vecs["Mosaic3D_Atlas_TNN"]["brier"], router_vecs["CoordFree_MLP_Router"]["brier"], tost_margin=0.01),
        "Native3DSil_Mosaic3D_vs_Zero": paired_test_v8(router_vecs["Mosaic3D_Atlas_TNN"]["sil_task_3d"], [0.0] * len(seeds), tost_margin=0.05),
    }
    add_holm(contrasts)

    # Bit-exact CUDA Graph verification on both ~64K routers
    free_cuda()
    x_cg = torch.from_numpy(feats[te_idx[:16]]).to(DEVICE)
    idle_profile = {}
    for v in atlas_variants:
        m_cg, _, _ = build_exp73_atlas_model(v, in_dim, len(pool), TARGET_PARAMS_73)
        m_cg.to(DEVICE).eval()
        idle_profile[v] = profile_idle_gpu_model(m_cg, x_cg, forward_fn=lambda mm, inp: mm(inp)[0], n_warmup=5, n_iters=20, try_cudagraph=True)
        del m_cg; free_cuda()

    summary = {
        "experiment": "exp73_mosaic_3d_cognitive_deficit_atlas",
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": bool(smoke),
        "n_seeds": len(seeds),
        "n_models": len(pool),
        "n_items": n_items,
        "cache_total_mb": total_cache_mb,
        "max_peak_vram_gb": round(max_peak_vram_gb, 3),
        "fast_backbone": bb_short,
        "largest_model": pool[largest_idx]["short"],
        "best_single_model": model_shorts[best_single_idx],
        "best_single_test_acc_pct": round(test_accs[best_single_idx], 3),
        "oracle_pool_test_acc_pct": round(oracle_acc_te, 3),
        "complementarity_gap_pt": comp_gap_overall,
        "small_beats_large_inversion_pct": inversion_overall_pct,
        "per_task_complementarity": per_task_comp,
        "models": per_model_stats,
        "manifest": manifest,
        "trained_metas": trained_metas,
        "atlas_routers": {
            v: {k: describe_series(router_vecs[v][k]) for k in router_vecs[v]}
            for v in atlas_variants
        },
        "random_baseline": {k: describe_series(rand_vecs[k]) for k in rand_vecs},
        "contrasts": contrasts,
        "idle_gpu_profile": idle_profile,
    }
    atomic_write_json(RESULTS_DIR / f"{pre}exp73_mosaic_3d_cognitive_deficit_atlas.json", summary)

    if do_plot:
        fig, axes = plt.subplots(2, 3, figsize=(17.6, 10.0), dpi=300)

        # (a) Model x 6-Task Test Accuracy Heatmap
        ax = axes[0, 0]
        mat = np.array([[per_model_stats[sh]["per_task_test_acc"][tn] for tn in TASK_NAMES_MOSAIC] for sh in model_shorts])
        im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=15, vmax=100)
        ax.set_xticks(np.arange(6)); ax.set_xticklabels([TASK_SHORT_MOSAIC[t] for t in TASK_NAMES_MOSAIC], fontsize=7.5, rotation=20)
        ax.set_yticks(np.arange(len(model_shorts))); ax.set_yticklabels(model_shorts, fontsize=7.8)
        for i in range(len(model_shorts)):
            for j in range(6):
                ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", color="white" if mat[i, j] < 65 else "black", fontsize=7.0)
        ax.set_title("(a) Cross-Family Model x Task Test Acc (%)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # (b) 4-Type Deficit Taxonomy Breakdown Across Pool Models
        ax = axes[0, 1]
        xm = np.arange(len(model_shorts))
        t_cols = ["#4C72B0", "#2CA02C", "#DD8452", "#C44E52"]
        t_lbls = ["Type-1 Knowledge", "Type-2 Suppression", "Type-3 Compute", "Type-4 Opcode"]
        bot = np.zeros(len(model_shorts))
        for ti, tk in enumerate(["Type1_pct", "Type2_pct", "Type3_pct", "Type4_pct"]):
            vals = np.array([per_model_stats[sh]["deficit_taxonomy"]["fracs_of_errors_pct"][tk] for sh in model_shorts])
            ax.bar(xm, vals, bottom=bot, color=t_cols[ti], label=t_lbls[ti])
            bot += vals
        ax.set_xticks(xm); ax.set_xticklabels(model_shorts, fontsize=7.2, rotation=25)
        ax.set_ylim(0, 112); ax.set_ylabel("Share of Test Errors (%)"); ax.set_title("(b) 4-Type Cognitive Deficit Taxonomy")
        ax.legend(fontsize=6.8, ncol=2); ax.grid(axis="y", alpha=0.3)

        # (c) Layer-Quantile Register Readout Curves (Mean across Pool)
        ax = axes[0, 2]
        xd = np.arange(5)
        for rk, col, mk in [("opcode", "#4C72B0", "o"), ("op_a", "#DD8452", "s"), ("carry_state", "#8172B3", "^"), ("answer", "#2CA02C", "D")]:
            ys = np.mean([per_model_stats[sh]["register_probes"]["probe_acc_by_depth"][rk] for sh in model_shorts], axis=0)
            ax.plot(xd, ys, marker=mk, linewidth=2.0, color=col, label=rk)
        ax.set_xticks(xd); ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.set_ylim(0, 108); ax.set_ylabel("Linear Probe Acc (%)"); ax.set_title("(c) Layer-Quantile Register Formation")
        ax.legend(fontsize=7.5); ax.grid(alpha=0.3)

        # (d) Complementarity Gap & Small-Beats-Large Inversion per Task
        ax = axes[1, 0]
        xt = np.arange(6)
        ax.bar(xt - 0.18, [per_task_comp[t]["complementarity_gap_pt"] for t in TASK_NAMES_MOSAIC], 0.34, color="#2CA02C", label="Oracle - BestSingle (pt)")
        ax.bar(xt + 0.18, [per_task_comp[t]["small_beats_large_pct"] for t in TASK_NAMES_MOSAIC], 0.34, color="#DD8452", label="Small > Largest (%)")
        ax.set_xticks(xt); ax.set_xticklabels([TASK_SHORT_MOSAIC[t] for t in TASK_NAMES_MOSAIC], fontsize=7.5, rotation=20)
        ax.set_ylabel("Gap / Inversion (pt or %)"); ax.set_title(f"(d) Complementarity (Overall +{comp_gap_overall:.1f}pt)")
        ax.legend(fontsize=7.2); ax.grid(axis="y", alpha=0.3)

        # (e) Native 3D Cognitive Deficit Atlas Projection (XY Slice of Native p3, Zero PCA!)
        ax = axes[1, 1]
        if p3_vis_te is not None:
            pal = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]
            for tid in range(6):
                m_t = t_vis_te == tid
                ax.scatter(p3_vis_te[m_t, 0], p3_vis_te[m_t, 1], s=18, alpha=0.78, color=pal[tid], label=TASK_SHORT_MOSAIC[TASK_NAMES_MOSAIC[tid]])
        sil_m = summary["atlas_routers"]["Mosaic3D_Atlas_TNN"]["sil_task_3d"]["mean"]
        ax.set_xlabel("Native 3D Atlas X"); ax.set_ylabel("Native 3D Atlas Y")
        ax.set_title(f"(e) Native 3D Atlas (No PCA, Sil={sil_m:.3f})")
        ax.legend(fontsize=6.5, ncol=2); ax.grid(alpha=0.3)

        # (f) Solvability Prediction & Top-1 Organ Pick (Mosaic3D vs CoordFree MLP vs Random)
        ax = axes[1, 2]
        x3 = np.arange(3)
        s_vals = [
            summary["random_baseline"]["solv_acc"]["mean"],
            summary["atlas_routers"]["CoordFree_MLP_Router"]["solv_acc"]["mean"],
            summary["atlas_routers"]["Mosaic3D_Atlas_TNN"]["solv_acc"]["mean"],
        ]
        t_vals = [
            summary["random_baseline"]["top1_oracle_hit"]["mean"],
            summary["atlas_routers"]["CoordFree_MLP_Router"]["top1_oracle_hit"]["mean"],
            summary["atlas_routers"]["Mosaic3D_Atlas_TNN"]["top1_oracle_hit"]["mean"],
        ]
        ax.bar(x3 - 0.18, s_vals, 0.34, color="#4C72B0", label="Binary Solvability Acc")
        ax.bar(x3 + 0.18, t_vals, 0.34, color="#2CA02C", label="Top-1 Picked Organ Acc")
        ax.set_xticks(x3); ax.set_xticklabels(["Random", "CoordFree MLP", "Mosaic3D TNN"], fontsize=8.2)
        ax.set_ylim(0, 108); ax.set_ylabel("Accuracy (%)"); ax.set_title("(f) Deficit Atlas Routing Predictability")
        ax.legend(fontsize=7.2); ax.grid(axis="y", alpha=0.3)

        fig.suptitle(
            f"Exp 73: 3D Cognitive Deficit Atlas Across {len(pool)} Offline LLMs | Oracle={oracle_acc_te:.1f}% vs BestSingle={test_accs[best_single_idx]:.1f}% (+{comp_gap_overall:.1f}pt)",
            fontsize=11.8, fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(FIGURES_DIR / f"{pre}exp73_mosaic_3d_cognitive_deficit_atlas.png", dpi=300)
        fig.savefig(FIGURES_DIR / f"{pre}exp73_mosaic_3d_cognitive_deficit_atlas.pdf")
        plt.close(fig)

    logger.log(
        f"[Exp73 DONE] Pool={len(pool)} BestSingle={model_shorts[best_single_idx]}({test_accs[best_single_idx]:.2f}%) "
        f"Oracle={oracle_acc_te:.2f}% (+{comp_gap_overall:.2f}pt) Inv={inversion_overall_pct:.2f}% | "
        f"Mosaic3D Solv={summary['atlas_routers']['Mosaic3D_Atlas_TNN']['solv_acc']['mean']:.2f}% vs "
        f"MLP={summary['atlas_routers']['CoordFree_MLP_Router']['solv_acc']['mean']:.2f}% | "
        f"Cache={total_cache_mb:.1f}MB PeakVRAM={max_peak_vram_gb:.2f}GB"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--assert-offline", action="store_true")
    args = ap.parse_args()
    if args.assert_offline:
        enable_offline_guard()
    logger = MarathonLogger(EXP73_LOG)
    run_exp73(smoke=args.smoke, do_plot=args.plot or args.run, logger=logger)


if __name__ == "__main__":
    main()
