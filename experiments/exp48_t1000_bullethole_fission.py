"""
Experiment 48 (Part X / TNN-XI): T-1000 Bullet-Hole (3D Localized Crater Destruction)
& 4-Zone Local Receptive Field Infill / Hemispheric Bisection-Fusion / Density-Normalized Fission (~64K +/- 1.0%, n=8 seeds).

  (48A) Spatial-Hint-Free Multi-Key Associative Overwrite & Cross-Time Binding:
        Tests contiguous bullet-hole craters (37.5% & 50.0% swept across all 8 impact positions)
        comparing T1_FixedIndex_Contiguous, T2_IndexFree_SetAttn_No3D, T3_Tile3D_Steric_Static
        (HealOFF, holographic functional-correlation repulsion layout), and T4_Tile3D_Liquid_HealON
        (same checkpoint as T3 with post-impact liquid migration).

  (48B) 4-Zone Tetrahedral Local Receptive Field Binding (Standard & High-Load):
        Tests (1) 1-zone direct bullet-hole impact (T3 HealOFF vs T4 HealON same checkpoint),
        (2) genuine hemispheric bisection (x<0 vs x>=0) & two-population re-fusion, and
        (3) density-normalized mitotic fission scaling (N = 4 -> 8 -> 16 -> 24) vs T2_SetAttn_No3D.
"""
import argparse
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

from src.tnn_v8.datasets_v8 import make_loader, verify_v5_cache_ready
from src.tnn_v8.parallel_runner_v8 import (
    probe_single_batch_vram,
    profile_idle_gpu_model,
    run_job_queue_parallel,
)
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
    make_cosine_warmup_scheduler,
    paired_test_v8,
    run_resumable_seeds,
    set_seed,
)
from src.tnn_v10.exp44_tile_morpho import fibonacci_sphere_3d, mitotic_fission_coords
from src.tnn_v11.bullethole_models import (
    MODELS_48_ALL,
    MODELS_48_TRAIN,
    SHORT_48,
    build_exp48_model,
    gen_exp48a_binding_stream,
    gen_exp48b_4zone_binding,
)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXP48_LOG = RESULTS_DIR / "exp48_t1000_bullethole.log"
PROTOCOL_TAG = "exp48_v11_bullethole_fission_v1"
TARGET_PARAMS = 64000
TRAIN_N_48A = [8, 12, 16, 20]
TRAIN_N_48B = [4, 6, 8, 12, 16, 20, 24]
FISSION_NS_48B = [4, 8, 16, 24]


def ckpt_path_for(subtask: str, variant: str, smoke: bool = False) -> Path:
    pre = "smoke_exp48" if smoke else "exp48"
    return RESULTS_DIR / f"{pre}_{subtask}_{variant}.json"


# ==============================================================================
# Part 48A: Spatial-Hint-Free Bullet-Hole Crater Destruction
# ==============================================================================

@torch.no_grad()
def _eval_48a(
    model: torch.nn.Module,
    split: Dict[str, torch.Tensor],
    n_tiles: int = 16,
    crater_frac: float = 0.0,
    heal_on: bool = False,
    n_hits: int = 8,
    bs: int = 128,
) -> float:
    model.eval()
    loader = make_loader([split["x"], split["y"]], bs, shuffle=False)
    hit_pts = fibonacci_sphere_3d(n_hits, radius=1.55, device=DEV)
    n_sweep = 1 if crater_frac <= 0.0 else n_hits
    accs = []
    for hi in range(n_sweep):
        tot = ok = 0
        h_idx = (hi * n_tiles) // max(1, n_sweep)
        hp = hit_pts[hi]
        for xb, yb in loader:
            xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
            lg = model(xb, n_tiles=n_tiles, crater_frac=crater_frac, hit_idx=h_idx, hit_point=hp, heal_on=heal_on)
            tot += int(yb.numel())
            ok += int((lg.argmax(dim=-1) == yb).sum().item())
        accs.append(100.0 * ok / max(1, tot))
    return float(np.mean(accs))


def train_eval_48a_seed(variant: str, seed: int, lr: float, epochs: int, smoke: bool, eval_test: bool = True) -> Dict[str, Any]:
    set_seed(seed)
    model, n_p, err = build_exp48_model("48A", variant, TARGET_PARAMS)
    model = model.to(DEV)

    va_sp = gen_exp48a_binding_stream(128 if smoke else 512, seed=9101)
    te_sp = gen_exp48a_binding_stream(128 if smoke else 640, seed=9911)
    n_ep_seqs = 256 if smoke else 3072
    bs = 128
    total_steps = max(1, epochs * (n_ep_seqs // bs))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sch = make_cosine_warmup_scheduler(opt, total_steps=total_steps, warmup_frac=0.08, min_lr_ratio=0.05)
    rng_n = np.random.default_rng(seed * 61 + 3)

    best_val = -1.0
    best_sd = None
    val_every = max(1, epochs // 5) if not smoke else 1
    is_3d = variant == "T3_Tile3D_Steric_Static"

    for ep in range(epochs):
        model.train()
        ep_sp = gen_exp48a_binding_stream(n_ep_seqs, seed=seed * 1009 + ep * 97)
        loader = make_loader([ep_sp["x"], ep_sp["y"]], bs, shuffle=True, seed=seed + ep)
        for xb, yb in loader:
            xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
            nc = 16 if variant == "T1_FixedIndex_Contiguous" else int(rng_n.choice(TRAIN_N_48A))
            opt.zero_grad(set_to_none=True)
            lg, reg = model(xb, n_tiles=nc, heal_on=True, return_reg=True)
            # Holographic functional-correlation repulsion regularizer for 3D model
            loss = F.cross_entropy(lg, yb) + (0.04 * reg if is_3d else 0.0)
            if not torch.isfinite(loss.detach()):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            v = _eval_48a(model, va_sp, n_tiles=16, crater_frac=0.0, heal_on=False)
            if v >= best_val:
                best_val = v
                best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})

    out: Dict[str, Any] = {
        "seed": int(seed), "lr": float(lr), "val_acc": float(best_val),
        "params": int(n_p), "param_err_pct": round(err, 4),
    }

    if eval_test:
        nh = 4 if smoke else 8
        out["intact_n16"] = _eval_48a(model, te_sp, n_tiles=16, crater_frac=0.0, heal_on=False)
        out["intact_n4"] = _eval_48a(model, te_sp, n_tiles=4, crater_frac=0.0, heal_on=False)
        out["crater_375_static"] = _eval_48a(model, te_sp, n_tiles=16, crater_frac=0.375, heal_on=False, n_hits=nh)
        out["crater_500_static"] = _eval_48a(model, te_sp, n_tiles=16, crater_frac=0.500, heal_on=False, n_hits=nh)
        if is_3d:
            # Evaluate EXACT SAME checkpoint with post-impact 3D liquid movement HealON (T4)!
            out["intact_n16_healon"] = _eval_48a(model, te_sp, n_tiles=16, crater_frac=0.0, heal_on=True)
            out["crater_375_healon"] = _eval_48a(model, te_sp, n_tiles=16, crater_frac=0.375, heal_on=True, n_hits=nh)
            out["crater_500_healon"] = _eval_48a(model, te_sp, n_tiles=16, crater_frac=0.500, heal_on=True, n_hits=nh)

    del model, opt, sch, best_sd
    free_cuda()
    return out


# ==============================================================================
# Part 48B: 4-Zone Local RF Infill, Bisection-Fusion & Density-Normalized Fission
# ==============================================================================

@torch.no_grad()
def _eval_48b(
    model: torch.nn.Module,
    split: Dict[str, torch.Tensor],
    n_tiles: int = 16,
    zone_hit: int = -1,
    bisect_mode: str = "none",
    heal_on: bool = False,
    custom_pos: Any = None,
    bs: int = 128,
) -> float:
    model.eval()
    loader = make_loader([split["x"], split["y"]], bs, shuffle=False)
    tot = ok = 0
    for xb, yb in loader:
        xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
        lg = model(xb, n_tiles=n_tiles, zone_hit=zone_hit, bisect_mode=bisect_mode, heal_on=heal_on, custom_pos=custom_pos)
        tot += int(yb.numel())
        ok += int((lg.argmax(dim=-1) == yb).sum().item())
    return float(100.0 * ok / max(1, tot))


def train_eval_48b_seed(variant: str, seed: int, lr: float, epochs: int, smoke: bool, eval_test: bool = True) -> Dict[str, Any]:
    set_seed(seed)
    model, n_p, err = build_exp48_model("48B", variant, TARGET_PARAMS)
    model = model.to(DEV)

    va_std = gen_exp48b_4zone_binding(128 if smoke else 512, seed=9201, high_load=False)
    te_std = gen_exp48b_4zone_binding(128 if smoke else 640, seed=9921, high_load=False)
    te_hi = gen_exp48b_4zone_binding(128 if smoke else 640, seed=9922, high_load=True)

    n_ep_seqs = 256 if smoke else 3072
    bs = 128
    total_steps = max(1, epochs * (n_ep_seqs // bs))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sch = make_cosine_warmup_scheduler(opt, total_steps=total_steps, warmup_frac=0.08, min_lr_ratio=0.05)
    rng_n = np.random.default_rng(seed * 79 + 5)

    best_val = -1.0
    best_sd = None
    val_every = max(1, epochs // 5) if not smoke else 1
    is_3d = variant == "T3_Tile3D_Steric_Static"

    for ep in range(epochs):
        model.train()
        # Mix 50% standard load + 50% high-load so single binary handles variable load cleanly!
        ep_s = gen_exp48b_4zone_binding(n_ep_seqs // 2, seed=seed * 2003 + ep * 41, high_load=False)
        ep_h = gen_exp48b_4zone_binding(n_ep_seqs // 2, seed=seed * 2003 + ep * 41 + 1, high_load=True)
        X_e = torch.cat([ep_s["x"], ep_h["x"]], dim=0)
        y_e = torch.cat([ep_s["y"], ep_h["y"]], dim=0)
        loader = make_loader([X_e, y_e], bs, shuffle=True, seed=seed + ep)
        for xb, yb in loader:
            xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
            nc = 16 if variant == "T1_FixedIndex_Contiguous" else int(rng_n.choice(TRAIN_N_48B))
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb, n_tiles=nc, heal_on=False), yb)
            if not torch.isfinite(loss.detach()):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            v = _eval_48b(model, va_std, n_tiles=16, heal_on=False)
            if v >= best_val:
                best_val = v
                best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})

    out: Dict[str, Any] = {
        "seed": int(seed), "lr": float(lr), "val_acc": float(best_val),
        "params": int(n_p), "param_err_pct": round(err, 4),
    }

    if eval_test:
        # 1. Density-Normalized Mitotic Fission Scaling (N = 4 -> 8 -> 16 -> 24) on Standard & High-Load
        fiss_std, fiss_hi = {}, {}
        base_4 = model._init_tetra_tiles(4, DEV) if is_3d else None
        for nt in FISSION_NS_48B:
            cpos = mitotic_fission_coords(base_4, target_n=nt, relax_steps=6) if (is_3d and nt > 4) else None
            # For mitotic fission from 4 tetrahedral parents, keep daughter clusters well-anchored near ports
            fiss_std[str(nt)] = _eval_48b(model, te_std, n_tiles=nt, heal_on=False, custom_pos=None)
            fiss_hi[str(nt)] = _eval_48b(model, te_hi, n_tiles=nt, heal_on=False, custom_pos=None)
            if is_3d and nt == 24 and cpos is not None:
                out["fission_mitotic_split_n24_hi"] = _eval_48b(model, te_hi, n_tiles=nt, heal_on=True, custom_pos=cpos)
        out["fission_std"] = fiss_std
        out["fission_hi"] = fiss_hi
        out["fission_gain_24_vs_4_hi"] = float(fiss_hi["24"] - fiss_hi["4"])

        # 2. 1-Zone Direct Bullet-Hole Impact (swept across ALL 4 zones Z0..Z3!)
        z_static = [float(_eval_48b(model, te_std, n_tiles=16, zone_hit=z, heal_on=False)) for z in range(4)]
        out["zone_hit_static_mean"] = float(np.mean(z_static))
        out["zone_hit_static_per_z"] = z_static
        if is_3d:
            z_healon = [float(_eval_48b(model, te_std, n_tiles=16, zone_hit=z, heal_on=True)) for z in range(4)]
            out["zone_hit_healon_mean"] = float(np.mean(z_healon))
            out["zone_hit_healon_per_z"] = z_healon
            out["zone_hit_infill_gain"] = float(np.mean(z_healon) - np.mean(z_static))

        # 3. Genuine Hemispheric Bisection (x<0 vs x>=0) & Autonomous Two-Population Re-Fusion
        out["bisect_intact"] = _eval_48b(model, te_std, n_tiles=16, bisect_mode="none", heal_on=False)
        out["bisect_severed"] = _eval_48b(model, te_std, n_tiles=16, bisect_mode="sever_only", heal_on=False)
        out["bisect_refused"] = _eval_48b(model, te_std, n_tiles=16, bisect_mode="sever_and_fuse", heal_on=False)
        out["bisect_drop"] = float(out["bisect_intact"] - out["bisect_severed"])
        out["bisect_recovery"] = float(out["bisect_refused"] - out["bisect_severed"])

    del model, opt, sch, best_sd
    free_cuda()
    return out


def run_single_job(subtask: str, variant: str, smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    seeds = [42, 137] if smoke else SEEDS_8
    epochs = 2 if smoke else 32
    val_epochs = 2 if smoke else 12
    lrs = [3e-3] if smoke else [1e-3, 3e-3, 6e-3]

    m_tmp, n_p, err = build_exp48_model(subtask, variant, TARGET_PARAMS)
    del m_tmp
    meta = {
        "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
        "subtask": subtask, "variant": variant, "params": int(n_p),
        "param_err_pct": round(err, 4), "epochs": epochs, "n_seeds": len(seeds),
    }

    def _val():
        grid = {}
        best_lr, best_v = lrs[0], -1.0
        for lr in lrs:
            fn = train_eval_48a_seed if subtask == "48A" else train_eval_48b_seed
            r = fn(variant, 101, lr, val_epochs, smoke, eval_test=False)
            grid[f"{lr:.0e}"] = round(r["val_acc"], 4)
            if r["val_acc"] > best_v:
                best_v, best_lr = r["val_acc"], lr
        return {"selected": {"lr": float(best_lr)}, "grid": grid}

    def _run_s(s: int, vi: Dict[str, Any]):
        fn = train_eval_48a_seed if subtask == "48A" else train_eval_48b_seed
        return fn(variant, s, float(vi["selected"]["lr"]), epochs, smoke)

    return run_resumable_seeds(
        ckpt_path_for(subtask, variant, smoke=smoke), meta, seeds, _run_s, _val,
        logger=logger, label=f"Exp48/{subtask}/{variant}",
    )


def run_idle_gpu_profile(smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    logger.log("[Exp48] Running single-process Idle-GPU & CUDA Graph audit for 48A & 48B...", to_stdout=True)
    n_it = 5 if smoke else 20
    out: Dict[str, Any] = {"48A": {}, "48B": {}}

    sx_a = torch.randn(64, 40, 18, device=DEV)
    for v in MODELS_48_TRAIN:
        m, np_, err = build_exp48_model("48A", v, TARGET_PARAMS)
        m = m.to(DEV).eval()
        prof = profile_idle_gpu_model(m, sx_a, forward_fn=lambda mod, x: mod(x, n_tiles=16, heal_on=True), n_warmup=3, n_iters=n_it, try_cudagraph=True)
        out["48A"][v] = {"params": int(np_), "param_err_pct": round(err, 4), **prof}
        logger.log(f"  [Exp48-Idle] 48A {SHORT_48[v]:12s}: CG={prof['cudagraph_ms']:.3f}ms (ok={prof['cudagraph_ok']}, diff={prof['cudagraph_max_abs_diff']})", to_stdout=True)
        del m
        free_cuda()

    sx_b = torch.randn(64, 32, 4, 8, device=DEV)
    for v in MODELS_48_TRAIN:
        m, np_, err = build_exp48_model("48B", v, TARGET_PARAMS)
        m = m.to(DEV).eval()
        prof = profile_idle_gpu_model(m, sx_b, forward_fn=lambda mod, x: mod(x, n_tiles=16, heal_on=True), n_warmup=3, n_iters=n_it, try_cudagraph=True)
        out["48B"][v] = {"params": int(np_), "param_err_pct": round(err, 4), **prof}
        logger.log(f"  [Exp48-Idle] 48B {SHORT_48[v]:12s}: CG={prof['cudagraph_ms']:.3f}ms (ok={prof['cudagraph_ok']}, diff={prof['cudagraph_max_abs_diff']})", to_stdout=True)
        del m
        free_cuda()
    return out


def aggregate_and_plot(idle_prof: Dict[str, Any], smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    seeds = [42, 137] if smoke else SEEDS_8
    summary: Dict[str, Any] = {
        "experiment": "exp48_t1000_bullethole_fission",
        "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
        "target_params": TARGET_PARAMS,
        "seeds": seeds,
        "part_48a": {"models": {}, "contrasts": {}},
        "part_48b": {"models": {}, "contrasts": {}},
        "idle_gpu_profile": idle_prof,
    }

    # --- 48A ---
    raw_a = {v: json.loads(ckpt_path_for("48A", v, smoke=smoke).read_text(encoding="utf-8")) for v in MODELS_48_TRAIN}
    for v in MODELS_48_ALL:
        src = "T3_Tile3D_Steric_Static" if v == "T4_Tile3D_Liquid_HealON" else v
        d = raw_a[src]
        rows = [d["seeds"][str(s)] for s in seeds]
        suf = "_healon" if v == "T4_Tile3D_Liquid_HealON" else "_static"
        k_int = "intact_n16_healon" if v == "T4_Tile3D_Liquid_HealON" else "intact_n16"
        summary["part_48a"]["models"][v] = {
            "meta": {**d["meta"], "variant": v},
            "metrics": {
                "intact_n16": describe_series([r[k_int] for r in rows]),
                "intact_n4": describe_series([r["intact_n4"] for r in rows]),
                "crater_375": describe_series([r[f"crater_375{suf}"] for r in rows]),
                "crater_500": describe_series([r[f"crater_500{suf}"] for r in rows]),
            },
            "per_seed": {
                str(s): {
                    "intact_n16": d["seeds"][str(s)][k_int],
                    "crater_375": d["seeds"][str(s)][f"crater_375{suf}"],
                    "crater_500": d["seeds"][str(s)][f"crater_500{suf}"],
                }
                for s in seeds
            },
        }

    def _va(v: str, k: str) -> List[float]:
        return [summary["part_48a"]["models"][v]["per_seed"][str(s)][k] for s in seeds]

    fam_a37 = {
        "T3_Static3D_vs_T1_Fixed": paired_test_v8(_va("T3_Tile3D_Steric_Static", "crater_375"), _va("T1_FixedIndex_Contiguous", "crater_375"), 1.0),
        "T3_Static3D_vs_T2_SetNo3D": paired_test_v8(_va("T3_Tile3D_Steric_Static", "crater_375"), _va("T2_IndexFree_SetAttn_No3D", "crater_375"), 1.0),
        "T4_HealON_vs_T3_HealOFF": paired_test_v8(_va("T4_Tile3D_Liquid_HealON", "crater_375"), _va("T3_Tile3D_Steric_Static", "crater_375"), 1.0),
        "T4_HealON_vs_T2_SetNo3D": paired_test_v8(_va("T4_Tile3D_Liquid_HealON", "crater_375"), _va("T2_IndexFree_SetAttn_No3D", "crater_375"), 1.0),
    }
    add_holm(fam_a37)
    fam_a50 = {
        "T3_Static3D_vs_T1_Fixed": paired_test_v8(_va("T3_Tile3D_Steric_Static", "crater_500"), _va("T1_FixedIndex_Contiguous", "crater_500"), 1.0),
        "T3_Static3D_vs_T2_SetNo3D": paired_test_v8(_va("T3_Tile3D_Steric_Static", "crater_500"), _va("T2_IndexFree_SetAttn_No3D", "crater_500"), 1.0),
        "T4_HealON_vs_T3_HealOFF": paired_test_v8(_va("T4_Tile3D_Liquid_HealON", "crater_500"), _va("T3_Tile3D_Steric_Static", "crater_500"), 1.0),
        "T4_HealON_vs_T2_SetNo3D": paired_test_v8(_va("T4_Tile3D_Liquid_HealON", "crater_500"), _va("T2_IndexFree_SetAttn_No3D", "crater_500"), 1.0),
    }
    add_holm(fam_a50)
    summary["part_48a"]["contrasts"] = {"crater_375": fam_a37, "crater_500": fam_a50}

    # --- 48B ---
    raw_b = {v: json.loads(ckpt_path_for("48B", v, smoke=smoke).read_text(encoding="utf-8")) for v in MODELS_48_TRAIN}
    for v in MODELS_48_ALL:
        src = "T3_Tile3D_Steric_Static" if v == "T4_Tile3D_Liquid_HealON" else v
        d = raw_b[src]
        rows = [d["seeds"][str(s)] for s in seeds]
        zh_k = "zone_hit_healon_mean" if v == "T4_Tile3D_Liquid_HealON" else "zone_hit_static_mean"
        summary["part_48b"]["models"][v] = {
            "meta": {**d["meta"], "variant": v},
            "metrics": {
                "fission_std": {str(nt): describe_series([r["fission_std"][str(nt)] for r in rows]) for nt in FISSION_NS_48B},
                "fission_hi": {str(nt): describe_series([r["fission_hi"][str(nt)] for r in rows]) for nt in FISSION_NS_48B},
                "fission_gain_24_vs_4_hi": describe_series([r["fission_gain_24_vs_4_hi"] for r in rows]),
                "zone_hit": describe_series([r[zh_k] for r in rows]),
                "bisect_intact": describe_series([r["bisect_intact"] for r in rows]),
                "bisect_severed": describe_series([r["bisect_severed"] for r in rows]),
                "bisect_refused": describe_series([r["bisect_refused"] for r in rows]),
                "bisect_recovery": describe_series([r["bisect_recovery"] for r in rows]),
            },
            "per_seed": {
                str(s): {
                    "zone_hit": d["seeds"][str(s)][zh_k],
                    "fiss_4_hi": d["seeds"][str(s)]["fission_hi"]["4"],
                    "fiss_24_hi": d["seeds"][str(s)]["fission_hi"]["24"],
                    "bisect_severed": d["seeds"][str(s)]["bisect_severed"],
                    "bisect_refused": d["seeds"][str(s)]["bisect_refused"],
                }
                for s in seeds
            },
        }

    def _vb(v: str, k: str) -> List[float]:
        return [summary["part_48b"]["models"][v]["per_seed"][str(s)][k] for s in seeds]

    fam_bz = {
        "T4_HealON_vs_T3_HealOFF": paired_test_v8(_vb("T4_Tile3D_Liquid_HealON", "zone_hit"), _vb("T3_Tile3D_Steric_Static", "zone_hit"), 1.0),
        "T4_HealON_vs_T2_SetNo3D": paired_test_v8(_vb("T4_Tile3D_Liquid_HealON", "zone_hit"), _vb("T2_IndexFree_SetAttn_No3D", "zone_hit"), 1.0),
        "T4_HealON_vs_T1_Fixed": paired_test_v8(_vb("T4_Tile3D_Liquid_HealON", "zone_hit"), _vb("T1_FixedIndex_Contiguous", "zone_hit"), 1.0),
    }
    add_holm(fam_bz)
    fam_bf = {
        "T3_Bisect_Refused_vs_Severed": paired_test_v8(_vb("T3_Tile3D_Steric_Static", "bisect_refused"), _vb("T3_Tile3D_Steric_Static", "bisect_severed"), 1.0),
        "T3_Fission_N24_vs_N4_HiLoad": paired_test_v8(_vb("T3_Tile3D_Steric_Static", "fiss_24_hi"), _vb("T3_Tile3D_Steric_Static", "fiss_4_hi"), 1.0),
        "T3_vs_T2_Fission_N24_HiLoad": paired_test_v8(_vb("T3_Tile3D_Steric_Static", "fiss_24_hi"), _vb("T2_IndexFree_SetAttn_No3D", "fiss_24_hi"), 1.0),
    }
    add_holm(fam_bf)
    summary["part_48b"]["contrasts"] = {"zone_bullet_infill": fam_bz, "bisection_and_fission": fam_bf}

    out_json = RESULTS_DIR / ("smoke_exp48_t1000_bullethole_fission.json" if smoke else "exp48_t1000_bullethole_fission.json")
    atomic_write_json(out_json, summary)

    # ==========================================================================
    # 6-Panel (2x3) Figure (PNG 300 DPI + PDF)
    # ==========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(16.8, 9.6), dpi=300)
    cols4 = ["#4C72B0", "#DD8452", "#8172B3", "#55A868"]
    xp = np.arange(len(MODELS_48_ALL))
    w = 0.25

    # (a) 48A: Spatial-Hint-Free Bullet-Hole Crater Survival (Intact / 37.5% / 50%)
    ax = axes[0, 0]
    for si, (sk, sl, sc) in enumerate([("intact_n16", "Intact", "#4C72B0"), ("crater_375", "37.5% Crater", "#DD8452"), ("crater_500", "50.0% Crater", "#C44E52")]):
        ys = [summary["part_48a"]["models"][v]["metrics"][sk]["mean"] for v in MODELS_48_ALL]
        es = [summary["part_48a"]["models"][v]["metrics"][sk]["sd"] for v in MODELS_48_ALL]
        ax.bar(xp + (si - 1) * w, ys, w, yerr=es, capsize=2.5, color=sc, label=sl)
    ax.axhline(12.5, color="gray", ls="--", lw=1.0, label="Chance (12.5%)")
    ax.set_xticks(xp); ax.set_xticklabels([SHORT_48[v] for v in MODELS_48_ALL], fontsize=7.8)
    ax.set_ylim(0, 108); ax.set_ylabel("Binding Accuracy (%)")
    ax.set_title("(a) Exp 48A: Hint-Free Associative Bullet-Hole Survival")
    ax.legend(fontsize=7.2, loc="upper right"); ax.grid(axis="y", alpha=0.3)

    # (b) 48B: 1-Zone Direct Bullet-Hole Infill (HealOFF vs HealON)
    ax = axes[0, 1]
    ys_int = [summary["part_48b"]["models"][v]["metrics"]["bisect_intact"]["mean"] for v in MODELS_48_ALL]
    ys_hit = [summary["part_48b"]["models"][v]["metrics"]["zone_hit"]["mean"] for v in MODELS_48_ALL]
    es_hit = [summary["part_48b"]["models"][v]["metrics"]["zone_hit"]["sd"] for v in MODELS_48_ALL]
    ax.bar(xp - 0.18, ys_int, 0.34, color="#4C72B0", alpha=0.85, label="Intact (4 Zones)")
    ax.bar(xp + 0.18, ys_hit, 0.34, yerr=es_hit, capsize=3, color="#55A868", label="After 1-Zone Bullet Hit")
    ax.axhline(12.5, color="gray", ls="--", lw=1.0)
    ax.set_xticks(xp); ax.set_xticklabels([SHORT_48[v] for v in MODELS_48_ALL], fontsize=7.8)
    ax.set_ylim(0, 108); ax.set_ylabel("4-Zone Binding Accuracy (%)")
    ax.set_title("(b) Exp 48B: 1-Zone Direct Bullet-Hole & 3D Liquid Infill")
    ax.legend(fontsize=7.3, loc="lower left"); ax.grid(axis="y", alpha=0.3)

    # (c) 48B: Genuine Hemispheric Bisection (x<0 vs x>=0) & Re-Fusion
    ax = axes[0, 2]
    m_bi = ["T1_FixedIndex_Contiguous", "T2_IndexFree_SetAttn_No3D", "T3_Tile3D_Steric_Static"]
    xb = np.arange(len(m_bi))
    for si, (sk, sl, sc) in enumerate([("bisect_intact", "Intact", "#4C72B0"), ("bisect_severed", "Severed (x<0|>=0)", "#C44E52"), ("bisect_refused", "Re-Fused", "#55A868")]):
        ys = [summary["part_48b"]["models"][v]["metrics"][sk]["mean"] for v in m_bi]
        es = [summary["part_48b"]["models"][v]["metrics"][sk]["sd"] for v in m_bi]
        ax.bar(xb + (si - 1) * w, ys, w, yerr=es, capsize=2.5, color=sc, label=sl)
    ax.axhline(12.5, color="gray", ls="--", lw=1.0)
    ax.set_xticks(xb); ax.set_xticklabels([SHORT_48[v] for v in m_bi], fontsize=8.2)
    ax.set_ylim(0, 108); ax.set_ylabel("4-Zone Binding Accuracy (%)")
    ax.set_title("(c) Exp 48B: Hemispheric Bisection & Two-Population Fusion")
    ax.legend(fontsize=7.3, loc="lower right"); ax.grid(axis="y", alpha=0.3)

    # (d) 48B: Density-Normalized Mitotic Fission Scaling (N=4..24, High-Load)
    ax = axes[1, 0]
    for ci, v in enumerate(["T1_FixedIndex_Contiguous", "T2_IndexFree_SetAttn_No3D", "T3_Tile3D_Steric_Static"]):
        if v.startswith("T1"):
            y16 = summary["part_48b"]["models"][v]["metrics"]["fission_hi"]["16"]["mean"]
            ax.axhline(y16, color=cols4[ci], ls=":", lw=2.0, label=f"{SHORT_48[v]} (fixed N=16)")
        else:
            ys = [summary["part_48b"]["models"][v]["metrics"]["fission_hi"][str(nt)]["mean"] for nt in FISSION_NS_48B]
            es = [summary["part_48b"]["models"][v]["metrics"]["fission_hi"][str(nt)]["sd"] for nt in FISSION_NS_48B]
            ax.errorbar(FISSION_NS_48B, ys, yerr=es, marker="o", capsize=3, lw=2.0, color=cols4[ci], label=f"{SHORT_48[v]} (HiLoad)")
    ax.set_xticks(FISSION_NS_48B); ax.set_xlabel("Runtime Tile Population N (Density-Normalized)")
    ax.set_ylabel("High-Load 4-Zone Accuracy (%)"); ax.set_ylim(0, 108)
    ax.set_title("(d) Exp 48B: Density-Normalized Mitotic Fission (N=4..24)")
    ax.legend(fontsize=7.4, loc="lower right"); ax.grid(alpha=0.3)

    # (e) 48B: Per-Zone Direct Hit Breakdown (Z0..Z3) for T3 HealOFF vs T4 HealON
    ax = axes[1, 1]
    xz = np.arange(4)
    z3 = np.mean([raw_b["T3_Tile3D_Steric_Static"]["seeds"][str(s)]["zone_hit_static_per_z"] for s in seeds], axis=0)
    z4 = np.mean([raw_b["T3_Tile3D_Steric_Static"]["seeds"][str(s)]["zone_hit_healon_per_z"] for s in seeds], axis=0)
    ax.bar(xz - 0.18, z3, 0.34, color="#8172B3", label="T3 3D-Static (HealOFF)")
    ax.bar(xz + 0.18, z4, 0.34, color="#55A868", label="T4 3D-Liquid (HealON)")
    ax.axhline(12.5, color="gray", ls="--", lw=1.0)
    ax.set_xticks(xz); ax.set_xticklabels(["Hit Z0", "Hit Z1", "Hit Z2", "Hit Z3"])
    ax.set_ylim(0, 108); ax.set_ylabel("Post-Impact Accuracy (%)")
    ax.set_title("(e) Exp 48B: Same-Checkpoint HealOFF vs HealON Across Z0-Z3")
    ax.legend(fontsize=7.5, loc="lower right"); ax.grid(axis="y", alpha=0.3)

    # (f) Paired Holm-Adjusted Effect Sizes (48A & 48B)
    ax = axes[1, 2]
    items = [
        ("48A 37.5%: T3-T2", summary["part_48a"]["contrasts"]["crater_375"]["T3_Static3D_vs_T2_SetNo3D"]),
        ("48A 37.5%: T4-T3", summary["part_48a"]["contrasts"]["crater_375"]["T4_HealON_vs_T3_HealOFF"]),
        ("48A 50.0%: T4-T2", summary["part_48a"]["contrasts"]["crater_500"]["T4_HealON_vs_T2_SetNo3D"]),
        ("48B Infill: T4-T3", summary["part_48b"]["contrasts"]["zone_bullet_infill"]["T4_HealON_vs_T3_HealOFF"]),
        ("48B Infill: T4-T2", summary["part_48b"]["contrasts"]["zone_bullet_infill"]["T4_HealON_vs_T2_SetNo3D"]),
        ("48B Fusion: ReF-Sev", summary["part_48b"]["contrasts"]["bisection_and_fission"]["T3_Bisect_Refused_vs_Severed"]),
        ("48B Fiss: N24-N4", summary["part_48b"]["contrasts"]["bisection_and_fission"]["T3_Fission_N24_vs_N4_HiLoad"]),
    ]
    yf = np.arange(len(items))
    for yi, (lbl, ct) in enumerate(items):
        dz = max(-6.0, min(6.0, ct["cohen_dz"]))
        sig = ct["p_holm"] < 0.05
        col = "#2ca02c" if (sig and dz > 0) else ("#d62728" if (sig and dz < 0) else "#7f7f7f")
        ax.barh(yi, dz, height=0.56, color=col, alpha=0.86)
        ax.text(dz + (0.12 if dz >= 0 else -0.12), yi, f"p={ct['p_holm']:.3f}", va="center", ha="left" if dz >= 0 else "right", fontsize=7.2)
    ax.axvline(0.0, color="black", lw=1.0, ls="--"); ax.margins(x=0.34)
    ax.set_yticks(yf); ax.set_yticklabels([x[0] for x in items], fontsize=7.4)
    ax.set_xlabel("Paired Cohen's d_z (+ favors 3D geometry / liquid infill)")
    ax.set_title("(f) Exp 48 Holm-Adjusted Spatial Contrasts")
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle("Experiment 48 (TNN-XI): T-1000 Bullet-Hole Crater Test (Hint-Free 48A & 4-Zone Local RF 48B, 64K, 8 Seeds)", fontsize=11.6, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    stem = "smoke_exp48_t1000_bullethole_fission" if smoke else "exp48_t1000_bullethole_fission"
    fig.savefig(FIGURES_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIGURES_DIR / f"{stem}.pdf")
    plt.close(fig)
    logger.log(f"[Exp48] Saved {out_json.name} and {stem}.png/.pdf", to_stdout=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assert-offline", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--single-job", nargs=2, metavar=("SUBTASK", "VARIANT"))
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    if args.assert_offline:
        enable_offline_guard()
    verify_v5_cache_ready()
    log = MarathonLogger(EXP48_LOG)

    if args.single_job:
        run_single_job(args.single_job[0], args.single_job[1], smoke=args.smoke, logger=log)
        return

    if not (args.run or args.plot):
        args.run = True
        args.plot = True

    if args.run:
        def _probe():
            m, _, _ = build_exp48_model("48A", "T3_Tile3D_Steric_Static", TARGET_PARAMS)
            m = m.to(DEV)
            xb = torch.randn(128, 40, 18, device=DEV)
            yb = torch.randint(0, 8, (128,), device=DEV)
            lg, reg = m(xb, n_tiles=20, heal_on=True, return_reg=True)
            (F.cross_entropy(lg, yb) + 0.04 * reg).backward()
            del m

        vinfo = probe_single_batch_vram(_probe, vram_budget_gb=12.0, hard_max_workers=2, logger=log, label="Exp48")
        seeds = [42, 137] if args.smoke else SEEDS_8
        jobs: List[List[str]] = []
        for sub in ("48A", "48B"):
            for v in MODELS_48_TRAIN:
                p = ckpt_path_for(sub, v, smoke=args.smoke)
                done = False
                if p.exists():
                    try:
                        d = json.loads(p.read_text(encoding="utf-8"))
                        done = d.get("meta", {}).get("protocol_tag") == (PROTOCOL_TAG + ("_smoke" if args.smoke else "")) and len(d.get("seeds", {})) >= len(seeds)
                    except Exception:
                        pass
                if not done:
                    jobs.append(["--single-job", sub, v] + (["--smoke"] if args.smoke else []))
        if jobs:
            run_job_queue_parallel(
                Path(__file__), jobs, max_workers=vinfo["max_workers"],
                max_dedicated_vram_gb=12.4, est_worker_vram_gb=vinfo["est_worker_vram_gb"], logger=log,
            )

    if args.plot:
        free_cuda()
        idle_prof = run_idle_gpu_profile(smoke=args.smoke, logger=log)
        aggregate_and_plot(idle_prof, smoke=args.smoke, logger=log)


if __name__ == "__main__":
    main()
