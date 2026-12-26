"""
Experiment 55 (Part XII / TNN-XII — V6 Peer-Review Settlement C):
  (55A) Fair Symmetric Port-Rebalance on 4-Zone Local-RF (~64K +/- 1.0%, n=8 seeds):
        Equips coordinate-free `T2b_SetNo3D_PortRebalance` with the EXACT SAME non-oracle
        port-coverage homeostasis rule as `T4_Tile3D_Liquid` on the same checkpoint as `T2_Static`.
  (55B) 4x4 = 16-Zone 2D Physical Sensor Array with 2x2 Local Crater (~64K +/- 1.0%, n=8 seeds):
        Real offline UCI-HAR 9-axis waveforms + 2D propagating spatial wave on [-1.5, 1.5]^2.
        A contiguous 2x2 crater destroys 4 adjacent tiles AND removes their port ID beacons!
        Compares FixedIndex, SetNo3D (Static & PortRebalance), and Tile3D (HealOFF & HealON
        using beacon-free center-of-mass spatial void infill).
  (55C) Shuffled-Window Exp 45 (192-byte Slow Structural Memory on Unseen Drifted UCI-HAR, ~24K, n=10):
        Permutes w=1..20 window order inside each episode to flatten 0-byte `S1_Frozen` slope to ~0 pt,
        isolating true label-free online adaptation Delta(w20 - w1)!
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

from src.tnn_v8.datasets_v8 import load_uci_har_tensors, make_loader, verify_v5_cache_ready
from src.tnn_v8.parallel_runner_v8 import (
    probe_single_batch_vram,
    profile_idle_gpu_model,
    run_job_queue_parallel,
)
from src.tnn_v8.stats_v8 import (
    FIGURES_DIR,
    RESULTS_DIR,
    SEEDS_8,
    SEEDS_10,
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
from src.tnn_v10.exp45_slow_coord_adapt import (
    build_exp45_matched,
    run_unsupervised_episode_adaptation,
)
from src.tnn_v11.bullethole_models import gen_exp48b_4zone_binding
from src.tnn_v12.spatial_array_controls import (
    build_exp55_model,
    build_exp55b_16zone_dataset,
    build_shuffled_unseen_subject_episodes,
)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXP55_LOG = RESULTS_DIR / "exp55_fair_rebalance_16zone_shuffled_slow.log"
PROTOCOL_TAG = "exp55_v12_rebalance_16zone_shuffled_v1"
TARGET_64K = 64000
TARGET_24K = 24000

JOBS_55A = [("55A", "T1_FixedIndex"), ("55A", "T2_SetNo3D"), ("55A", "T3_Tile3D")]
JOBS_55B = [("55B", "T1_FixedIndex_16Z"), ("55B", "T2_SetNo3D_16Z"), ("55B", "T3_Tile3D_16Z")]
JOBS_55C = [
    ("55C", "S2_SlowVector_GRU_MatchedBytes"),
    ("55C", "S3_SlowSlot_SetAttn_NoSpace"),
    ("55C", "S4_SlowCoord_TileTNN"),
]


def ckpt_path_for(sub: str, variant: str, smoke: bool = False) -> Path:
    pre = "smoke_exp55" if smoke else "exp55"
    return RESULTS_DIR / f"{pre}_{sub}_{variant}.json"


# ==============================================================================
# 55A: 4-Zone Symmetric Port-Rebalance
# ==============================================================================

@torch.no_grad()
def _eval_55a(model: torch.nn.Module, variant: str, X: torch.Tensor, y: torch.Tensor, zone_hit: int = -1, flag_on: bool = False, bs: int = 128) -> float:
    model.eval()
    corr, tot = 0, 0
    for xb, yb in make_loader([X, y], bs, shuffle=False):
        xb, yb = xb.to(DEV), yb.to(DEV)
        if variant == "T1_FixedIndex":
            lg = model(xb, zone_hit=zone_hit)
        elif variant == "T2_SetNo3D":
            lg = model(xb, n_tiles=16, zone_hit=zone_hit, rebalance_on=flag_on)
        else:
            lg = model(xb, n_tiles=16, zone_hit=zone_hit, heal_on=flag_on)
        corr += int((lg.argmax(dim=-1) == yb).sum().item())
        tot += int(yb.numel())
    return round(float(corr / max(1, tot) * 100.0), 4)


def train_eval_55a_seed(variant: str, seed: int, lr: float, epochs: int, smoke: bool, eval_full: bool = True) -> Dict[str, Any]:
    set_seed(seed)
    tr = gen_exp48b_4zone_binding(384 if smoke else 3200, seed=5500 + seed)
    va = gen_exp48b_4zone_binding(160 if smoke else 640, seed=5550 + seed)
    te = gen_exp48b_4zone_binding(192 if smoke else 800, seed=5600 + seed)

    model, n_p, err = build_exp55_model("55A", variant, TARGET_64K)
    model = model.to(DEV)
    loader = make_loader([tr["x"], tr["y"]], 128, shuffle=True, seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sch = make_cosine_warmup_scheduler(opt, total_steps=max(1, epochs * len(loader)), warmup_frac=0.10, min_lr_ratio=0.05)

    best_v, best_sd = -1.0, None
    val_every = max(1, epochs // 5) if not smoke else 1
    for ep in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEV), yb.to(DEV)
            opt.zero_grad(set_to_none=True)
            lg = model(xb)
            loss = F.cross_entropy(lg, yb)
            if not torch.isfinite(loss.detach()):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            v = _eval_55a(model, variant, va["x"], va["y"], zone_hit=-1, flag_on=False)
            if v >= best_v:
                best_v = v
                best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})

    out: Dict[str, Any] = {"seed": int(seed), "lr": float(lr), "params": int(n_p), "param_err_pct": round(err, 4), "val_acc": best_v}
    if eval_full:
        out["intact_acc"] = _eval_55a(model, variant, te["x"], te["y"], zone_hit=-1, flag_on=False)
        out["zone_hit_static_acc"] = round(float(np.mean([_eval_55a(model, variant, te["x"], te["y"], zone_hit=z, flag_on=False) for z in range(4)])), 4)
        if variant in ("T2_SetNo3D", "T3_Tile3D"):
            out["zone_hit_heal_acc"] = round(float(np.mean([_eval_55a(model, variant, te["x"], te["y"], zone_hit=z, flag_on=True) for z in range(4)])), 4)
    del model
    free_cuda()
    return out


# ==============================================================================
# 55B: 4x4 = 16-Zone Physical 2D Sensor Array with 2x2 Crater
# ==============================================================================

@torch.no_grad()
def _eval_55b(model: torch.nn.Module, te: Dict[str, torch.Tensor], crater_q: int = -1, heal_on: bool = False, bs: int = 128) -> Dict[str, float]:
    model.eval()
    loader = make_loader([te["x_grid"], te["y"], te["quadrant"]], bs, shuffle=False)
    preds, trues, quads = [], [], []
    for xb, yb, qb in loader:
        lg = model(xb.to(DEV), crater_q=crater_q, heal_on=heal_on)
        preds.append(lg.argmax(dim=-1).cpu().numpy())
        trues.append(yb.numpy())
        quads.append(qb.numpy())
    yp = np.concatenate(preds)
    yt = np.concatenate(trues)
    yq = np.concatenate(quads)
    overall = float((yp == yt).mean() * 100.0)
    if crater_q >= 0:
        m_hit = yq == int(crater_q)
        hit_acc = float((yp[m_hit] == yt[m_hit]).mean() * 100.0) if m_hit.any() else overall
    else:
        hit_acc = overall
    return {"overall_acc": round(overall, 4), "crater_target_acc": round(hit_acc, 4)}


def train_eval_55b_seed(variant: str, seed: int, lr: float, epochs: int, smoke: bool, eval_full: bool = True) -> Dict[str, Any]:
    set_seed(seed)
    tr = build_exp55b_16zone_dataset("train", n_samples=384 if smoke else 2560, seed=5510 + seed)
    va = build_exp55b_16zone_dataset("val", n_samples=160 if smoke else 512, seed=5520 + seed)
    te = build_exp55b_16zone_dataset("test", n_samples=192 if smoke else 800, seed=5530 + seed)

    model, n_p, err = build_exp55_model("55B", variant, TARGET_64K)
    model = model.to(DEV)
    loader = make_loader([tr["x_grid"], tr["y"]], 128, shuffle=True, seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sch = make_cosine_warmup_scheduler(opt, total_steps=max(1, epochs * len(loader)), warmup_frac=0.10, min_lr_ratio=0.05)

    best_v, best_sd = -1.0, None
    val_every = max(1, epochs // 5) if not smoke else 1
    for ep in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEV), yb.to(DEV)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb, crater_q=-1, heal_on=False), yb)
            if not torch.isfinite(loss.detach()):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            v = _eval_55b(model, va, crater_q=-1, heal_on=False)["overall_acc"]
            if v >= best_v:
                best_v = v
                best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})

    out: Dict[str, Any] = {"seed": int(seed), "lr": float(lr), "params": int(n_p), "param_err_pct": round(err, 4), "val_acc": best_v}
    if eval_full:
        out["intact_acc"] = _eval_55b(model, te, crater_q=-1, heal_on=False)["overall_acc"]
        st_evs = [_eval_55b(model, te, crater_q=q, heal_on=False) for q in range(4)]
        out["crater_static_overall_acc"] = round(float(np.mean([e["overall_acc"] for e in st_evs])), 4)
        out["crater_static_target_acc"] = round(float(np.mean([e["crater_target_acc"] for e in st_evs])), 4)
        if variant in ("T2_SetNo3D_16Z", "T3_Tile3D_16Z"):
            hl_evs = [_eval_55b(model, te, crater_q=q, heal_on=True) for q in range(4)]
            out["crater_heal_overall_acc"] = round(float(np.mean([e["overall_acc"] for e in hl_evs])), 4)
            out["crater_heal_target_acc"] = round(float(np.mean([e["crater_target_acc"] for e in hl_evs])), 4)
    del model
    free_cuda()
    return out


# ==============================================================================
# 55C: Shuffled-Window Exp 45 (192-Byte Slow State Pure Online Adaptation)
# ==============================================================================

def _train_55c_base(variant: str, seed: int, lr: float, epochs: int, smoke: bool):
    set_seed(seed)
    ds = load_uci_har_tensors(normalize=True)
    X_tr, y_tr = ds["X_train"], ds["y_train"]
    X_va, y_va = ds["X_val"], ds["y_val"]
    if smoke:
        X_tr, y_tr = X_tr[:384], y_tr[:384]
        X_va, y_va = X_va[:192], y_va[:192]
    model, n_p, err = build_exp45_matched(variant, in_ch=9, n_classes=6, target_params=TARGET_24K)
    model = model.to(DEV)
    loader = make_loader([X_tr, y_tr], 128, shuffle=True, seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sch = make_cosine_warmup_scheduler(opt, total_steps=max(1, epochs * len(loader)), warmup_frac=0.10, min_lr_ratio=0.05)

    best_v, best_sd = -1.0, None
    val_every = max(1, epochs // 5) if not smoke else 1
    for ep in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEV), yb.to(DEV)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            if not torch.isfinite(loss.detach()):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                corr, tot = 0, 0
                for xb, yb in make_loader([X_va, y_va], 256, shuffle=False):
                    corr += int((model(xb.to(DEV)).argmax(dim=-1).cpu() == yb).sum().item())
                    tot += int(yb.numel())
                v = corr / max(1, tot) * 100.0
            if v >= best_v:
                best_v = v
                best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}
    if best_sd is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})
    return model, n_p, err, best_v


def train_eval_55c_seed(variant: str, seed: int, lr: float, adapt_lr: float, epochs: int, smoke: bool) -> Dict[str, Any]:
    model, n_p, err, val_acc = _train_55c_base(variant, seed, lr, epochs, smoke)
    use_steric = variant == "S4_SlowCoord_TileTNN"
    ep_data = build_shuffled_unseen_subject_episodes(n_windows=20, max_episodes=10 if smoke else 45, seed=9500 + seed, split="test")
    ev_froz = run_unsupervised_episode_adaptation(model, ep_data["X_ep"], ep_data["y_ep"], adapt=False, use_steric=False, adapt_lr=adapt_lr, adapt_steps=2, device=DEV)
    ev_adap = run_unsupervised_episode_adaptation(model, ep_data["X_ep"], ep_data["y_ep"], adapt=True, use_steric=use_steric, adapt_lr=adapt_lr, adapt_steps=2, device=DEV)
    out = {
        "seed": int(seed), "lr": float(lr), "adapt_lr": float(adapt_lr),
        "params": int(n_p), "param_err_pct": round(err, 4),
        "slow_state_bytes": int(model.slow_state_bytes()),
        "val_acc": round(float(val_acc), 4),
        "frozen": ev_froz, "adapted": ev_adap,
    }
    del model
    free_cuda()
    return out


def run_single_job(sub: str, variant: str, smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    if sub in ("55A", "55B"):
        seeds = [42, 137] if smoke else SEEDS_8
        epochs = 2 if smoke else 34
        val_epochs = 2 if smoke else 14
        lrs = [3e-3] if smoke else [1e-3, 3e-3, 1e-2]
        m_tmp, n_p, err = build_exp55_model(sub, variant, TARGET_64K)
        del m_tmp
        meta = {"protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""), "sub": sub, "variant": variant, "params": int(n_p), "param_err_pct": round(err, 4), "epochs": epochs, "n_seeds": len(seeds)}
        fn = train_eval_55a_seed if sub == "55A" else train_eval_55b_seed

        def _vs() -> Dict[str, Any]:
            grid = {}
            best_lr, best_v = lrs[0], -1.0
            for lr in lrs:
                r = fn(variant, seed=101, lr=lr, epochs=val_epochs, smoke=smoke, eval_full=False)
                grid[f"{lr:.0e}"] = r["val_acc"]
                if r["val_acc"] > best_v:
                    best_v, best_lr = r["val_acc"], lr
            return {"selected_lr": float(best_lr), "val_grid": grid}

        return run_resumable_seeds(
            ckpt_path=ckpt_path_for(sub, variant, smoke), meta=meta, seeds=seeds, val_select_fn=_vs,
            run_one_seed_fn=lambda sd, vs: fn(variant, sd, float(vs["selected_lr"]), epochs, smoke, True),
            logger=logger, label=f"Exp55/{sub}/{variant}",
        )
    else:
        seeds = [42, 137] if smoke else SEEDS_10
        epochs = 2 if smoke else 24
        val_epochs = 2 if smoke else 12
        lrs = [3e-3] if smoke else [1e-3, 3e-3, 1e-2]
        alrs = [0.15] if smoke else [0.06, 0.16, 0.35]
        m_tmp, n_p, err = build_exp45_matched(variant, in_ch=9, n_classes=6, target_params=TARGET_24K)
        sb = int(m_tmp.slow_state_bytes())
        del m_tmp
        meta = {"protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""), "sub": sub, "variant": variant, "params": int(n_p), "param_err_pct": round(err, 4), "slow_state_bytes": sb, "epochs": epochs, "n_seeds": len(seeds), "shuffled_windows": True}

        def _vs_c() -> Dict[str, Any]:
            lr_grid = {}
            best_lr, best_v, best_m = lrs[0], -1.0, None
            for lr in lrs:
                m, _, _, v = _train_55c_base(variant, 101, lr, val_epochs, smoke)
                lr_grid[f"{lr:.0e}"] = round(v, 4)
                if v > best_v:
                    if best_m is not None:
                        del best_m
                    best_v, best_lr, best_m = v, lr, m
                else:
                    del m
                free_cuda()
            val_ep = build_shuffled_unseen_subject_episodes(n_windows=20, max_episodes=8 if smoke else 16, seed=9400, split="val")
            use_steric = variant == "S4_SlowCoord_TileTNN"
            alr_grid = {}
            best_alr, best_sc = alrs[0], -1e9
            for alr in alrs:
                ev = run_unsupervised_episode_adaptation(best_m, val_ep["X_ep"], val_ep["y_ep"], adapt=True, use_steric=use_steric, adapt_lr=alr, adapt_steps=2, device=DEV)
                sc = float(ev["mean_all_acc"] + 0.5 * ev["delta_tail3_w1_acc"])
                alr_grid[f"{alr:.2f}"] = round(sc, 4)
                if sc > best_sc:
                    best_sc, best_alr = sc, alr
            del best_m
            free_cuda()
            return {"selected_lr": float(best_lr), "selected_adapt_lr": float(best_alr), "lr_grid": lr_grid, "alr_grid": alr_grid}

        return run_resumable_seeds(
            ckpt_path=ckpt_path_for(sub, variant, smoke), meta=meta, seeds=seeds, val_select_fn=_vs_c,
            run_one_seed_fn=lambda sd, vs: train_eval_55c_seed(variant, sd, float(vs["selected_lr"]), float(vs["selected_adapt_lr"]), epochs, smoke),
            logger=logger, label=f"Exp55/55C/{variant}",
        )


def _profile_idle_gpu(smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    free_cuda()
    prof: Dict[str, Any] = {"55A": {}, "55B": {}, "55C": {}}
    xa = torch.randn((16, 32, 4, 8), device=DEV)
    for _, v in JOBS_55A:
        m, n_p, err = build_exp55_model("55A", v, TARGET_64K)
        m = m.to(DEV).eval()
        p = profile_idle_gpu_model(m, xa, n_warmup=3 if smoke else 6, n_iters=6 if smoke else 16)
        p["params"] = int(n_p); p["param_err_pct"] = round(err, 4)
        prof["55A"][v] = p
        logger.log(f"[Exp55 IdleGPU] 55A/{v}: cg={p['cudagraph_ms']:.3f}ms ok={p['cudagraph_ok']} diff={p['cudagraph_max_abs_diff']}")
        del m; free_cuda()

    xb = torch.randn((16, 24, 16, 11), device=DEV)
    for _, v in JOBS_55B:
        m, n_p, err = build_exp55_model("55B", v, TARGET_64K)
        m = m.to(DEV).eval()
        p = profile_idle_gpu_model(m, xb, n_warmup=3 if smoke else 6, n_iters=6 if smoke else 16)
        p["params"] = int(n_p); p["param_err_pct"] = round(err, 4)
        prof["55B"][v] = p
        logger.log(f"[Exp55 IdleGPU] 55B/{v}: cg={p['cudagraph_ms']:.3f}ms ok={p['cudagraph_ok']} diff={p['cudagraph_max_abs_diff']}")
        del m; free_cuda()

    xc = torch.randn((16, 128, 9), device=DEV)
    for _, v in JOBS_55C:
        m, n_p, err = build_exp45_matched(v, in_ch=9, n_classes=6, target_params=TARGET_24K)
        m = m.to(DEV).eval()
        s_init = m.get_init_slow_state(16, DEV)
        p = profile_idle_gpu_model(m, xc, forward_fn=lambda mod, x, st=s_init: mod(x, slow_state=st), n_warmup=3 if smoke else 6, n_iters=6 if smoke else 16)
        p["params"] = int(n_p); p["param_err_pct"] = round(err, 4)
        prof["55C"][v] = p
        logger.log(f"[Exp55 IdleGPU] 55C/{v}: cg={p['cudagraph_ms']:.3f}ms ok={p['cudagraph_ok']} diff={p['cudagraph_max_abs_diff']}")
        del m; free_cuda()
    return prof


def aggregate_and_plot(smoke: bool, do_plot: bool, logger: MarathonLogger) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "experiment": "exp55_fair_rebalance_16zone_shuffled_slow",
        "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
        "smoke": bool(smoke),
        "part_55a": {"models": {}, "contrasts": {}},
        "part_55b": {"models": {}, "contrasts": {}},
        "part_55c": {"models": {}, "contrasts": {}},
    }

    s8 = [42, 137] if smoke else SEEDS_8
    s10 = [42, 137] if smoke else SEEDS_10
    # --- 55A ---
    a_raw = {v: json.loads(ckpt_path_for("55A", v, smoke).read_text(encoding="utf-8")) for _, v in JOBS_55A}
    t1a = [a_raw["T1_FixedIndex"]["seeds"][str(s)] for s in s8]
    t2a = [a_raw["T2_SetNo3D"]["seeds"][str(s)] for s in s8]
    t3a = [a_raw["T3_Tile3D"]["seeds"][str(s)] for s in s8]
    summary["part_55a"]["models"] = {
        "T1_FixedIndex": {"meta": a_raw["T1_FixedIndex"]["meta"], "intact_acc": describe_series([r["intact_acc"] for r in t1a]), "zone_hit_acc": describe_series([r["zone_hit_static_acc"] for r in t1a])},
        "T2_SetNo3D_Static": {"meta": a_raw["T2_SetNo3D"]["meta"], "intact_acc": describe_series([r["intact_acc"] for r in t2a]), "zone_hit_acc": describe_series([r["zone_hit_static_acc"] for r in t2a])},
        "T2b_SetNo3D_PortRebalance": {"meta": a_raw["T2_SetNo3D"]["meta"], "intact_acc": describe_series([r["intact_acc"] for r in t2a]), "zone_hit_acc": describe_series([r["zone_hit_heal_acc"] for r in t2a])},
        "T3_Tile3D_Static": {"meta": a_raw["T3_Tile3D"]["meta"], "intact_acc": describe_series([r["intact_acc"] for r in t3a]), "zone_hit_acc": describe_series([r["zone_hit_static_acc"] for r in t3a])},
        "T4_Tile3D_Liquid": {"meta": a_raw["T3_Tile3D"]["meta"], "intact_acc": describe_series([r["intact_acc"] for r in t3a]), "zone_hit_acc": describe_series([r["zone_hit_heal_acc"] for r in t3a])},
    }
    ct_a = {
        "ZoneHit_T2bRebal_vs_T2Static": paired_test_v8([r["zone_hit_heal_acc"] for r in t2a], [r["zone_hit_static_acc"] for r in t2a], tost_margin=2.0),
        "ZoneHit_T4Liquid_vs_T3Static": paired_test_v8([r["zone_hit_heal_acc"] for r in t3a], [r["zone_hit_static_acc"] for r in t3a], tost_margin=2.0),
        "ZoneHit_T4Liquid_vs_T2bRebal": paired_test_v8([r["zone_hit_heal_acc"] for r in t3a], [r["zone_hit_heal_acc"] for r in t2a], tost_margin=2.0),
        "ZoneHit_T4Liquid_vs_T1Fixed": paired_test_v8([r["zone_hit_heal_acc"] for r in t3a], [r["zone_hit_static_acc"] for r in t1a], tost_margin=2.0),
    }
    add_holm(ct_a)
    summary["part_55a"]["contrasts"] = ct_a

    # --- 55B ---
    b_raw = {v: json.loads(ckpt_path_for("55B", v, smoke).read_text(encoding="utf-8")) for _, v in JOBS_55B}
    t1b = [b_raw["T1_FixedIndex_16Z"]["seeds"][str(s)] for s in s8]
    t2b = [b_raw["T2_SetNo3D_16Z"]["seeds"][str(s)] for s in s8]
    t3b = [b_raw["T3_Tile3D_16Z"]["seeds"][str(s)] for s in s8]
    summary["part_55b"]["models"] = {
        "T1_FixedIndex_16Z": {"meta": b_raw["T1_FixedIndex_16Z"]["meta"], "intact_acc": describe_series([r["intact_acc"] for r in t1b]), "crater_overall_acc": describe_series([r["crater_static_overall_acc"] for r in t1b]), "crater_target_acc": describe_series([r["crater_static_target_acc"] for r in t1b])},
        "T2_SetNo3D_Static_16Z": {"meta": b_raw["T2_SetNo3D_16Z"]["meta"], "intact_acc": describe_series([r["intact_acc"] for r in t2b]), "crater_overall_acc": describe_series([r["crater_static_overall_acc"] for r in t2b]), "crater_target_acc": describe_series([r["crater_static_target_acc"] for r in t2b])},
        "T2b_SetNo3D_PortRebalance_16Z": {"meta": b_raw["T2_SetNo3D_16Z"]["meta"], "intact_acc": describe_series([r["intact_acc"] for r in t2b]), "crater_overall_acc": describe_series([r["crater_heal_overall_acc"] for r in t2b]), "crater_target_acc": describe_series([r["crater_heal_target_acc"] for r in t2b])},
        "T3_Tile3D_Static_16Z": {"meta": b_raw["T3_Tile3D_16Z"]["meta"], "intact_acc": describe_series([r["intact_acc"] for r in t3b]), "crater_overall_acc": describe_series([r["crater_static_overall_acc"] for r in t3b]), "crater_target_acc": describe_series([r["crater_static_target_acc"] for r in t3b])},
        "T4_Tile3D_Liquid_16Z": {"meta": b_raw["T3_Tile3D_16Z"]["meta"], "intact_acc": describe_series([r["intact_acc"] for r in t3b]), "crater_overall_acc": describe_series([r["crater_heal_overall_acc"] for r in t3b]), "crater_target_acc": describe_series([r["crater_heal_target_acc"] for r in t3b])},
    }
    ct_b = {
        "Crater16Z_Overall_T4Liquid_vs_T3Static": paired_test_v8([r["crater_heal_overall_acc"] for r in t3b], [r["crater_static_overall_acc"] for r in t3b], tost_margin=1.5),
        "Crater16Z_Overall_T4Liquid_vs_T2bRebal": paired_test_v8([r["crater_heal_overall_acc"] for r in t3b], [r["crater_heal_overall_acc"] for r in t2b], tost_margin=1.5),
        "Crater16Z_Target_T4Liquid_vs_T3Static": paired_test_v8([r["crater_heal_target_acc"] for r in t3b], [r["crater_static_target_acc"] for r in t3b], tost_margin=2.0),
        "Crater16Z_Target_T4Liquid_vs_T2bRebal": paired_test_v8([r["crater_heal_target_acc"] for r in t3b], [r["crater_heal_target_acc"] for r in t2b], tost_margin=2.0),
        "Crater16Z_Target_T4Liquid_vs_T1Fixed": paired_test_v8([r["crater_heal_target_acc"] for r in t3b], [r["crater_static_target_acc"] for r in t1b], tost_margin=2.0),
    }
    add_holm(ct_b)
    summary["part_55b"]["contrasts"] = ct_b

    # --- 55C ---
    c_raw = {v: json.loads(ckpt_path_for("55C", v, smoke).read_text(encoding="utf-8")) for _, v in JOBS_55C}
    s2c = [c_raw["S2_SlowVector_GRU_MatchedBytes"]["seeds"][str(s)] for s in s10]
    s3c = [c_raw["S3_SlowSlot_SetAttn_NoSpace"]["seeds"][str(s)] for s in s10]
    s4c = [c_raw["S4_SlowCoord_TileTNN"]["seeds"][str(s)] for s in s10]
    summary["part_55c"]["models"] = {
        "S1_FrozenCoord_Reset": {
            "meta": dict(c_raw["S4_SlowCoord_TileTNN"]["meta"], slow_state_bytes=0),
            "mean_acc": describe_series([r["frozen"]["mean_all_acc"] for r in s4c]),
            "delta_w20_w1": describe_series([r["frozen"]["delta_tail3_w1_acc"] for r in s4c]),
            "late_acc": describe_series([r["frozen"]["w18_20_mean_acc"] for r in s4c]),
            "window_curve": np.mean([r["frozen"]["win_acc"] for r in s4c], axis=0).round(3).tolist(),
        },
        "S2_SlowVector_GRU_MatchedBytes": {
            "meta": c_raw["S2_SlowVector_GRU_MatchedBytes"]["meta"],
            "mean_acc": describe_series([r["adapted"]["mean_all_acc"] for r in s2c]),
            "delta_w20_w1": describe_series([r["adapted"]["delta_tail3_w1_acc"] for r in s2c]),
            "late_acc": describe_series([r["adapted"]["w18_20_mean_acc"] for r in s2c]),
            "window_curve": np.mean([r["adapted"]["win_acc"] for r in s2c], axis=0).round(3).tolist(),
        },
        "S3_SlowSlot_SetAttn_NoSpace": {
            "meta": c_raw["S3_SlowSlot_SetAttn_NoSpace"]["meta"],
            "mean_acc": describe_series([r["adapted"]["mean_all_acc"] for r in s3c]),
            "delta_w20_w1": describe_series([r["adapted"]["delta_tail3_w1_acc"] for r in s3c]),
            "late_acc": describe_series([r["adapted"]["w18_20_mean_acc"] for r in s3c]),
            "window_curve": np.mean([r["adapted"]["win_acc"] for r in s3c], axis=0).round(3).tolist(),
        },
        "S4_SlowCoord_TileTNN": {
            "meta": c_raw["S4_SlowCoord_TileTNN"]["meta"],
            "mean_acc": describe_series([r["adapted"]["mean_all_acc"] for r in s4c]),
            "delta_w20_w1": describe_series([r["adapted"]["delta_tail3_w1_acc"] for r in s4c]),
            "late_acc": describe_series([r["adapted"]["w18_20_mean_acc"] for r in s4c]),
            "window_curve": np.mean([r["adapted"]["win_acc"] for r in s4c], axis=0).round(3).tolist(),
        },
    }
    ct_c = {
        "Shuffled_Delta_S4_vs_S1Frozen": paired_test_v8([r["adapted"]["delta_tail3_w1_acc"] for r in s4c], [r["frozen"]["delta_tail3_w1_acc"] for r in s4c], tost_margin=1.0),
        "Shuffled_MeanAcc_S4_vs_S1Frozen": paired_test_v8([r["adapted"]["mean_all_acc"] for r in s4c], [r["frozen"]["mean_all_acc"] for r in s4c], tost_margin=1.0),
        "Shuffled_LateAcc_S4_vs_S2GRU": paired_test_v8([r["adapted"]["w18_20_mean_acc"] for r in s4c], [r["adapted"]["w18_20_mean_acc"] for r in s2c], tost_margin=1.5),
        "Shuffled_LateAcc_S4_vs_S3Set": paired_test_v8([r["adapted"]["w18_20_mean_acc"] for r in s4c], [r["adapted"]["w18_20_mean_acc"] for r in s3c], tost_margin=1.5),
        "Shuffled_MeanAcc_S2GRU_vs_S1Frozen": paired_test_v8([r["adapted"]["mean_all_acc"] for r in s2c], [r["frozen"]["mean_all_acc"] for r in s4c], tost_margin=1.5),
    }
    add_holm(ct_c)
    summary["part_55c"]["contrasts"] = ct_c

    summary["idle_gpu_profile"] = _profile_idle_gpu(smoke, logger)

    pre = "smoke_" if smoke else ""
    out_json = RESULTS_DIR / f"{pre}exp55_fair_rebalance_16zone_shuffled_slow.json"
    atomic_write_json(out_json, summary)

    if do_plot:
        fig, axes = plt.subplots(2, 3, figsize=(17.0, 9.8), dpi=300)
        cols5 = ["#7f7f7f", "#C44E52", "#DD8452", "#4C72B0", "#55A868"]
        lbl5 = ["T1 Fix", "T2 SetOff", "T2b SetReb", "T3 3DOff", "T4 3DOn"]
        x5 = np.arange(5)

        # (a) 55A: 4-Zone Symmetric Port-Rebalance
        ax = axes[0, 0]
        k5a = ["T1_FixedIndex", "T2_SetNo3D_Static", "T2b_SetNo3D_PortRebalance", "T3_Tile3D_Static", "T4_Tile3D_Liquid"]
        ys = [summary["part_55a"]["models"][k]["zone_hit_acc"]["mean"] for k in k5a]
        es = [summary["part_55a"]["models"][k]["zone_hit_acc"]["sd"] for k in k5a]
        bars = ax.bar(x5, ys, yerr=es, capsize=3, color=cols5)
        for b, v in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8)
        ax.set_xticks(x5); ax.set_xticklabels(lbl5, fontsize=8)
        ax.set_ylim(0, 108); ax.set_ylabel("1-Zone Bullet-Hole Acc (%)")
        ax.set_title("(a) 55A: Fair 4-Zone Port-Rebalance Control")
        ax.grid(axis="y", alpha=0.3)

        # (b) 55B: 4x4=16-Zone 2x2 Crater — Overall Accuracy
        ax = axes[0, 1]
        k5b = ["T1_FixedIndex_16Z", "T2_SetNo3D_Static_16Z", "T2b_SetNo3D_PortRebalance_16Z", "T3_Tile3D_Static_16Z", "T4_Tile3D_Liquid_16Z"]
        ys = [summary["part_55b"]["models"][k]["crater_overall_acc"]["mean"] for k in k5b]
        es = [summary["part_55b"]["models"][k]["crater_overall_acc"]["sd"] for k in k5b]
        bars = ax.bar(x5, ys, yerr=es, capsize=3, color=cols5)
        for b, v in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8)
        ax.set_xticks(x5); ax.set_xticklabels(lbl5, fontsize=8)
        ax.set_ylim(0, 108); ax.set_ylabel("2x2 Crater Overall Acc (%)")
        ax.set_title("(b) 55B: 16-Zone Sensor Array Overall Acc")
        ax.grid(axis="y", alpha=0.3)

        # (c) 55B: 4x4=16-Zone 2x2 Crater — Crater-Targeted Signal Accuracy (Beacon-Free!)
        ax = axes[0, 2]
        ys = [summary["part_55b"]["models"][k]["crater_target_acc"]["mean"] for k in k5b]
        es = [summary["part_55b"]["models"][k]["crater_target_acc"]["sd"] for k in k5b]
        bars = ax.bar(x5, ys, yerr=es, capsize=3, color=cols5)
        for b, v in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8)
        ax.set_xticks(x5); ax.set_xticklabels(lbl5, fontsize=8)
        ax.set_ylim(0, 108); ax.set_ylabel("Crater-Hit Signal Acc (%)")
        ax.set_title("(c) 55B: Beacon-Free 2x2 Crater Interpolation")
        ax.grid(axis="y", alpha=0.3)

        # (d) 55C: Shuffled-Window Adaptation Trajectory (w=1..20)
        ax = axes[1, 0]
        w_ax = np.arange(1, 21)
        for k, lb, col in [
            ("S1_FrozenCoord_Reset", "S1 Frozen (0B)", "#7f7f7f"),
            ("S2_SlowVector_GRU_MatchedBytes", "S2 SlowGRU (192B)", "#4C72B0"),
            ("S3_SlowSlot_SetAttn_NoSpace", "S3 SlowSet (192B)", "#DD8452"),
            ("S4_SlowCoord_TileTNN", "S4 Slow3D (192B)", "#55A868"),
        ]:
            ax.plot(w_ax, summary["part_55c"]["models"][k]["window_curve"], marker="o", ms=3, color=col, label=lb)
        ax.set_xlabel("Shuffled Episode Window Index (w=1..20)")
        ax.set_ylabel("Drifted Unseen Subject Acc (%)")
        ax.set_title("(d) 55C: Shuffled-Window Online Adaptation")
        ax.legend(fontsize=7.3); ax.grid(alpha=0.3)

        # (e) 55C: Shuffled Delta(w20 - w1) Bar Chart
        ax = axes[1, 1]
        kc = ["S1_FrozenCoord_Reset", "S2_SlowVector_GRU_MatchedBytes", "S3_SlowSlot_SetAttn_NoSpace", "S4_SlowCoord_TileTNN"]
        lc = ["S1 Frozen\n(0B)", "S2 GRU\n(192B)", "S3 Set\n(192B)", "S4 3D\n(192B)"]
        cc = ["#7f7f7f", "#4C72B0", "#DD8452", "#55A868"]
        x4 = np.arange(4)
        yd = [summary["part_55c"]["models"][k]["delta_w20_w1"]["mean"] for k in kc]
        ed = [summary["part_55c"]["models"][k]["delta_w20_w1"]["sd"] for k in kc]
        ax.bar(x4, yd, yerr=ed, capsize=3, color=cc)
        ax.axhline(0.0, color="black", lw=0.9)
        ax.set_xticks(x4); ax.set_xticklabels(lc, fontsize=8)
        ax.set_ylabel("Delta(w17-20 minus w1-4) (pt)")
        ax.set_title("(e) 55C: Pure Online Slope (Order-Free)")
        ax.grid(axis="y", alpha=0.3)

        # (f) 55C: Mean Adapted Accuracy vs S1 Frozen
        ax = axes[1, 2]
        ym = [summary["part_55c"]["models"][k]["mean_acc"]["mean"] for k in kc]
        em = [summary["part_55c"]["models"][k]["mean_acc"]["sd"] for k in kc]
        bars = ax.bar(x4, ym, yerr=em, capsize=3, color=cc)
        for b, v in zip(bars, ym):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x4); ax.set_xticklabels(lc, fontsize=8)
        ax.set_ylim(0, 100); ax.set_ylabel("Mean Episode Acc (%)")
        ax.set_title("(f) 55C: Shuffled Drifted Subject Accuracy")
        ax.grid(axis="y", alpha=0.3)

        fig.suptitle("Exp 55: Fair Port Rebalance (55A), 16-Zone Sensor Crater (55B) & Shuffled Slow State (55C)", fontsize=12.5, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(FIGURES_DIR / f"{pre}exp55_fair_rebalance_16zone_shuffled_slow.png", dpi=300)
        fig.savefig(FIGURES_DIR / f"{pre}exp55_fair_rebalance_16zone_shuffled_slow.pdf")
        plt.close(fig)

    logger.log(f"[Exp55 DONE] Wrote {out_json.name}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--assert-offline", action="store_true")
    ap.add_argument("--worker-job", type=str, default="")
    args = ap.parse_args()

    if args.assert_offline:
        enable_offline_guard()
    verify_v5_cache_ready()
    logger = MarathonLogger(EXP55_LOG)

    if args.worker_job:
        sub, v = args.worker_job.split(":", 1)
        run_single_job(sub, v, smoke=args.smoke, logger=logger)
        return

    if args.run:
        def _probe() -> None:
            m, _, _ = build_exp55_model("55B", "T3_Tile3D_16Z", TARGET_64K)
            m = m.to(DEV)
            x = torch.randn((128, 24, 16, 11), device=DEV)
            y = torch.randint(0, 8, (128,), device=DEV)
            F.cross_entropy(m(x), y).backward()
            del m

        vinfo = probe_single_batch_vram(_probe, vram_budget_gb=12.0, hard_max_workers=2, logger=logger, label="Exp55")

        jobs = [f"{s}:{v}" for (s, v) in (JOBS_55A + JOBS_55B + JOBS_55C)]
        if args.smoke:
            for j in jobs:
                s, v = j.split(":", 1)
                run_single_job(s, v, smoke=True, logger=logger)
        else:
            job_args = [["--worker-job", j] for j in jobs]
            run_job_queue_parallel(
                script_path=Path(__file__).resolve(),
                job_args_list=job_args,
                max_workers=vinfo["max_workers"],
                max_dedicated_vram_gb=12.4,
                est_worker_vram_gb=vinfo["est_worker_vram_gb"],
                logger=logger,
            )

    if args.run or args.plot:
        aggregate_and_plot(smoke=args.smoke, do_plot=args.plot, logger=logger)


if __name__ == "__main__":
    main()
