"""
Stage 2: Post-Hoc Module Grafting Benchmark ("Adding New Capabilities Afterward", CPU-only, max_workers=2).

  1. Pre-trains 80 independent 18-element Specialists (4 families x {A, B} x 10 seeds, steps=2500)
     with unified constant port gains (IN_PORT_GAIN=2.0, OUT_PORT_GAIN=3.0).
  2. Evaluates 6 Grafted Architectures + 4 From-Scratch 48-element baselines across 10 independent
     graft seeds (graft_idx = 0..9) under BOTH:
       - Regime Full (625 train -> 625 eval)
       - Regime Few-Shot Compositional (125 Latin-stratified train -> 500 unseen OOD eval)
  3. Measures all 5 metrics:
       (1) Step-0 zero-shot coexistence (acc_A, acc_B)
       (2) Post-1500-step retention / forgetting (acc_A, acc_B under yC-only loss!)
       (3) Convergence speed (step_to_95, learning curve AUC over 50-step checkpoints)
       (4) Few-Shot OOD compositional generalization (acc_C on 500 unseen pairs)
       (5) Causal purity (Grafting IIA on A/B + Bridge_Retention under Kin_norm[C,:]=0 bypass cut)

All checkpoints and outputs saved & fsynced strictly under sonnet_geonet/results_grafting_and_topk/.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

OUT_DIR = Path(__file__).resolve().parent
PLANAB_DIR = OUT_DIR.parent / "results_planAB_transplant"
for p in (str(OUT_DIR), str(PLANAB_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from core_planAB import (
    make_data_83b,
    sqdist,
    fsync_write_json,
    fsync_save_state,
    mean_sd,
    paired_wilcoxon,
)
from grafting_models import (
    SpecialistModel,
    GraftedSystem,
    ScratchBaseline48,
    train_specialist,
)

TASK_SEED = 2026
GRAFT_SEEDS = list(range(10))  # graft_idx = 0..9 -> seed_A = 300+i, seed_B = 400+i
SPEC_STEPS = 2500
GRAFT_STEPS = 1500
EVAL_EVERY = 50

FAMILIES = ("geonet", "geonet_topk", "lowrank", "dense")

GRAFT_MODELS = (
    ("GeoNet-Graft-SE3", "geonet"),
    ("GeoNet-Graft-TransOnly", "geonet"),
    ("GeoNet-TopK8-Graft-SE3", "geonet_topk"),
    ("LowRankGRU-Native-Graft", "lowrank"),
    ("DenseGRU-Native-Graft", "dense"),
    ("DenseGRU-Surgery-Graft", "dense"),
)

SCRATCH_MODELS = (
    ("GeoNet-Scratch-yC", "geonet", "yC_only"),
    ("GeoNet-Scratch-ABC", "geonet", "ABC"),
    ("DenseGRU-Scratch-yC", "dense", "yC_only"),
    ("DenseGRU-Scratch-ABC", "dense", "ABC"),
)

ALL_MODEL_NAMES = [m[0] for m in GRAFT_MODELS] + [m[0] for m in SCRATCH_MODELS]


# ---------------------------------------------------------------------
# Latin-Stratified 125 Train / 500 Unseen OOD Split
# ---------------------------------------------------------------------

def make_fewshot_latin_split(x: torch.Tensor, graft_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Selects EXACTLY 125 training samples (20%) such that every (a1,a2) pair u in 0..24
    appears EXACTLY 5 times and every (b1,b2) pair v in 0..24 appears EXACTLY 5 times.
    Remaining 500 samples (80%) are completely unseen (a1,a2,b1,b2) OOD combinations.
    """
    u = x[:, 0] * 5 + x[:, 1]
    v = x[:, 2] * 5 + x[:, 3]
    g = torch.Generator().manual_seed(8000 + graft_idx)
    pi_u = torch.randperm(25, generator=g)
    pi_v = torch.randperm(25, generator=g)
    tr_mask = ((pi_u[u] + pi_v[v]) % 5) == 0
    tr_idx = torch.where(tr_mask)[0]
    te_idx = torch.where(~tr_mask)[0]
    assert len(tr_idx) == 125 and len(te_idx) == 500
    assert (torch.bincount(u[tr_idx], minlength=25) == 5).all()
    assert (torch.bincount(v[tr_idx], minlength=25) == 5).all()
    return tr_idx, te_idx


# ---------------------------------------------------------------------
# Step 2.2: Train 80 Independent 18-Element Specialists (max_workers=2)
# ---------------------------------------------------------------------

def _train_one_specialist(task: Tuple[str, str, int]) -> Dict[str, Any]:
    fam, role, gidx = task
    t0 = time.perf_counter()
    x, y = make_data_83b("bridge", TASK_SEED)
    seed = (300 + gidx) if role == "A" else (400 + gidx)
    x2 = x[:, 0:2] if role == "A" else x[:, 2:4]
    y1 = y[:, 0] if role == "A" else y[:, 1]

    torch.manual_seed(seed)
    net = SpecialistModel(fam, n_elem=18, d_hidden=20, t_mp=6, n_in=2, n_out=1, top_k=6, rank=3)
    ckpt = OUT_DIR / "ckpts_stage2" / f"spec_{fam}_{role}_g{gidx}.pt"
    loaded = False
    if ckpt.exists():
        net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        loaded = True
    else:
        train_specialist(net, x2, y1, steps=SPEC_STEPS)
        fsync_save_state(ckpt, net.state_dict())

    with torch.no_grad():
        acc = float((net(x2).argmax(-1)[:, 0] == y1).float().mean().item())
        k_per_n = float(net.couplings()[0].sum().item() / net.N)

    el = time.perf_counter() - t0
    return {
        "family": fam,
        "role": role,
        "graft_idx": gidx,
        "seed": seed,
        "loaded": loaded,
        "elapsed_sec": round(el, 2),
        "acc": round(acc, 5),
        "K_sum_per_N": round(k_per_n, 4),
    }


def load_specialist(fam: str, role: str, gidx: int) -> SpecialistModel:
    net = SpecialistModel(fam, n_elem=18, d_hidden=20, t_mp=6, n_in=2, n_out=1, top_k=6, rank=3)
    ckpt = OUT_DIR / "ckpts_stage2" / f"spec_{fam}_{role}_g{gidx}.pt"
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return net


# ---------------------------------------------------------------------
# Step 2.3 & 2.4: Grafting & From-Scratch Evaluation Worker (per graft_idx)
# ---------------------------------------------------------------------

@torch.no_grad()
def eval_graft_iia_and_bypass(
    model: GraftedSystem,
    x: torch.Tensor,
    y: torch.Tensor,
    eval_idx: torch.Tensor,
    eval_seed: int,
    n_pairs: int = 2000,
) -> Dict[str, Any]:
    """
    Computes:
      - Grafting IIA on Module A (0:18) and Module B (18:36) using eval_idx pool
      - Post-normalization bypass cut Kin_norm[36:48, :] = 0 -> acc_C_cutC & Bridge_Retention
      - Max input leakage into Bridge C (36:48)
    """
    g = torch.Generator().manual_seed(eval_seed)
    pool = eval_idx.long()
    base = pool[torch.randint(len(pool), (n_pairs,), generator=g)]
    src = pool[torch.randint(len(pool), (n_pairs,), generator=g)]
    _, src_states = model.forward_with_hooks(x[src])
    ya, yb, yc = y.T

    mask_A = torch.zeros(48, dtype=torch.bool)
    mask_A[0:18] = True
    mask_B = torch.zeros(48, dtype=torch.bool)
    mask_B[18:36] = True

    iia_res = {}
    for rname, role, mask in (("A", 0, mask_A), ("B", 1, mask_B)):
        pred = model.forward_with_hooks(x[base], state_mask=mask, source_states=src_states)[0].argmax(-1)
        if role == 0:
            want = torch.stack([ya[src], yb[base], (ya[src] + yb[base]) % 5], dim=1)
        else:
            want = torch.stack([ya[base], yb[src], (ya[base] + yb[src]) % 5], dim=1)
        inf = want[:, 2] != yc[base]
        p_inf, w_inf = pred[inf], want[inf]
        iia_res[rname] = {
            "joint": float((p_inf == w_inf).all(1).float().mean().item()),
            "outC_follow": float((p_inf[:, 2] == w_inf[:, 2]).float().mean().item()),
        }

    # Bypass cut: zero ALL direct Kin_norm into Bridge C (36..47) AFTER column normalization
    _, Kin, _ = model.couplings()
    Kin_norm = Kin / (Kin.sum(0, keepdim=True) + 1e-6)
    leak_C_max = float(max(Kin_norm[36:48, k].sum().item() for k in range(4)))
    leak_C_mean = float(np.mean([Kin_norm[36:48, k].sum().item() for k in range(4)]))

    km_cut = torch.ones((48, 4), dtype=torch.float32)
    km_cut[36:48, :] = 0.0
    logits_cut, _ = model.forward_with_hooks(x[eval_idx], kin_mask=km_cut)
    acc_cut = (logits_cut.argmax(-1) == y[eval_idx]).float().mean(0).tolist()
    bridge_ret = float(max(0.0, (acc_cut[2] - 0.20) / 0.80))

    return {
        "iia_A": iia_res["A"]["joint"],
        "iia_B": iia_res["B"]["joint"],
        "iia_AB": 0.5 * (iia_res["A"]["joint"] + iia_res["B"]["joint"]),
        "outC_follow_AB": 0.5 * (iia_res["A"]["outC_follow"] + iia_res["B"]["outC_follow"]),
        "acc_cutC": acc_cut,
        "bridge_retention": bridge_ret,
        "leak_C_max": round(leak_C_max, 4),
        "leak_C_mean": round(leak_C_mean, 4),
    }


def _run_graft_experiment(task: Tuple[str, str, str, int]) -> Dict[str, Any]:
    """
    Runs one (regime, model_name, family_or_loss, graft_idx) for 1500 steps with 50-step curve logging.
    Caches result JSON atomically for full resumability.
    """
    regime, model_name, tag, gidx = task
    cache_path = OUT_DIR / "runs_stage2" / f"{regime}_{model_name}_g{gidx}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    x, y = make_data_83b("bridge", TASK_SEED)
    if regime == "Full625":
        tr_idx = torch.arange(len(x), dtype=torch.long)
        ev_idx = torch.arange(len(x), dtype=torch.long)
    elif regime == "FewShot125":
        tr_idx, ev_idx = make_fewshot_latin_split(x, gidx)
    else:
        raise ValueError(regime)

    x_tr, y_tr = x[tr_idx], y[tr_idx]
    x_ev, y_ev = x[ev_idx], y[ev_idx]

    is_graft = model_name in {m[0] for m in GRAFT_MODELS}
    if is_graft:
        spec_A = load_specialist(tag, "A", gidx)
        spec_B = load_specialist(tag, "B", gidx)
        model = GraftedSystem(model_name, spec_A, spec_B, graft_seed=gidx)
        param_info = model.count_trainable_params()
    else:
        arch, loss_mode = tag.split(":")
        torch.manual_seed(9000 + gidx)
        model = ScratchBaseline48(arch)
        tot_p = sum(p.numel() for p in model.parameters())
        param_info = {"trainable_total": int(tot_p), "trainable_compute_C": 0, "trainable_coupling_active": 165 if arch == "geonet" else 2592}

    # Step 0 evaluation BEFORE any training step
    with torch.no_grad():
        acc0 = (model(x_ev).argmax(-1) == y_ev).float().mean(0).tolist()

    curve_steps = [0]
    curve_accA = [round(acc0[0], 5)]
    curve_accB = [round(acc0[1], 5)]
    curve_accC = [round(acc0[2], 5)]
    step_to_95: Optional[int] = 0 if acc0[2] >= 0.95 else None

    # Training loop (1500 steps, deterministic per graft_idx)
    torch.manual_seed(10000 + gidx + (0 if regime == "Full625" else 500))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable_params, lr=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, GRAFT_STEPS, eta_min=1e-3)

    for step in range(1, GRAFT_STEPS + 1):
        idx = torch.randint(len(x_tr), (128,))
        logits = model(x_tr[idx])
        ramp = min(1.0, max(0.0, (step - 1 - GRAFT_STEPS * 0.2) / (GRAFT_STEPS * 0.4)))

        if is_graft:
            # STRICT yC-ONLY LOSS (zero yA or yB supervision -> tests true non-forgetting!)
            ce = F.cross_entropy(logits[:, 2], y_tr[idx, 2])
            K = model.couplings()[0]
            wire_c = (K[36:, :].sum() + K[:, 36:].sum()) / 12.0
            loss = ce + 0.03 * ramp * wire_c
            if model_name in ("GeoNet-Graft-SE3", "GeoNet-Graft-TransOnly", "GeoNet-TopK8-Graft-SE3"):
                pos_all = torch.cat([model.pos_AB, model.pos_C], dim=0)
                d_c = (sqdist(model.pos_C, pos_all) + 1e-9).sqrt()  # (12, 48)
                self_mask = torch.ones((12, 48), dtype=torch.float32)
                for ci in range(12):
                    self_mask[ci, 36 + ci] = 0.0
                repel_c = ((F.relu(model.r_min - d_c) ** 2) * self_mask).sum() / 12.0
                loss = loss + repel_c
        else:
            arch, loss_mode = tag.split(":")
            if loss_mode == "yC_only":
                ce = F.cross_entropy(logits[:, 2], y_tr[idx, 2])
            else:
                ce = sum(F.cross_entropy(logits[:, t], y_tr[idx, t]) for t in range(3))
            K = model.couplings()[0]
            loss = ce + 0.03 * ramp * K.sum() / model.N
            if arch == "geonet":
                d = (sqdist(model.pos, model.pos) + 1e-9).sqrt()
                loss = loss + (F.relu(model.r_min - d).triu(1) ** 2).sum() / model.N

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()
        sch.step()

        with torch.no_grad():
            if is_graft and model_name in ("GeoNet-Graft-SE3", "GeoNet-Graft-TransOnly", "GeoNet-TopK8-Graft-SE3"):
                model.pos_C.clamp_(-model.box, model.box)
                model.qout_C.clamp_(-model.box, model.box)
            elif (not is_graft) and tag.startswith("geonet"):
                for q in (model.pos, model.qin, model.qout):
                    q.clamp_(-model.box, model.box)

        if step % EVAL_EVERY == 0:
            with torch.no_grad():
                accs = (model(x_ev).argmax(-1) == y_ev).float().mean(0).tolist()
            curve_steps.append(step)
            curve_accA.append(round(accs[0], 5))
            curve_accB.append(round(accs[1], 5))
            curve_accC.append(round(accs[2], 5))
            if step_to_95 is None and accs[2] >= 0.95:
                step_to_95 = step

    # Post-training causal purity (Grafting IIA + Bridge Retention under Kin_norm[C,:]=0)
    if is_graft:
        purity = eval_graft_iia_and_bypass(model, x, y, ev_idx, eval_seed=2000 + gidx)
    else:
        purity = {
            "iia_A": float("nan"), "iia_B": float("nan"), "iia_AB": float("nan"),
            "outC_follow_AB": float("nan"), "acc_cutC": [float("nan")] * 3,
            "bridge_retention": float("nan"), "leak_C_max": float("nan"), "leak_C_mean": float("nan"),
        }

    rec = {
        "regime": regime,
        "model": model_name,
        "graft_idx": gidx,
        "is_graft": is_graft,
        "params": param_info,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "step0_acc": [round(v, 5) for v in acc0],
        "final_acc": [curve_accA[-1], curve_accB[-1], curve_accC[-1]],
        "step_to_95": step_to_95,
        "step_to_95_capped": int(step_to_95) if step_to_95 is not None else (GRAFT_STEPS + 50),
        "reached_95": bool(step_to_95 is not None),
        "curve_auc_C": round(float(np.mean(curve_accC)), 5),
        "curve_steps": curve_steps,
        "curve_accC": curve_accC,
        "purity": purity,
    }
    fsync_write_json(cache_path, rec)
    return rec


def aggregate_regime(records: List[Dict[str, Any]], regime: str) -> Dict[str, Any]:
    by_model: Dict[str, List[Dict[str, Any]]] = {m: [] for m in ALL_MODEL_NAMES}
    for r in records:
        if r["regime"] == regime:
            by_model[r["model"]].append(r)
    for m in by_model:
        by_model[m].sort(key=lambda r: r["graft_idx"])

    summaries = {}
    for m in ALL_MODEL_NAMES:
        sub = by_model[m]
        reached_steps = [r["step_to_95"] for r in sub if r["step_to_95"] is not None]
        summaries[m] = {
            "model": m,
            "is_graft": sub[0]["is_graft"],
            "params": sub[0]["params"],
            "n_seeds": len(sub),
            "n_reached_95": len(reached_steps),
            "step0_accA": mean_sd([r["step0_acc"][0] for r in sub]),
            "step0_accB": mean_sd([r["step0_acc"][1] for r in sub]),
            "step0_accAB": mean_sd([0.5 * (r["step0_acc"][0] + r["step0_acc"][1]) for r in sub]),
            "final_accA": mean_sd([r["final_acc"][0] for r in sub]),
            "final_accB": mean_sd([r["final_acc"][1] for r in sub]),
            "final_accAB": mean_sd([0.5 * (r["final_acc"][0] + r["final_acc"][1]) for r in sub]),
            "final_accC": mean_sd([r["final_acc"][2] for r in sub]),
            "step_to_95_reached_only": mean_sd(reached_steps),
            "step_to_95_capped": mean_sd([r["step_to_95_capped"] for r in sub]),
            "curve_auc_C": mean_sd([r["curve_auc_C"] for r in sub]),
            "grafting_iia_AB": mean_sd([r["purity"]["iia_AB"] for r in sub]),
            "grafting_iia_A": mean_sd([r["purity"]["iia_A"] for r in sub]),
            "grafting_iia_B": mean_sd([r["purity"]["iia_B"] for r in sub]),
            "bridge_retention": mean_sd([r["purity"]["bridge_retention"] for r in sub]),
            "leak_C_max": mean_sd([r["purity"]["leak_C_max"] for r in sub]),
        }

    # Key paired Wilcoxon comparisons (all 10 graft seeds paired!)
    def cmp_models(m1: str, m2: str) -> Dict[str, Any]:
        s1, s2 = by_model[m1], by_model[m2]
        out = {
            "final_accC": paired_wilcoxon([r["final_acc"][2] for r in s1], [r["final_acc"][2] for r in s2]),
            "curve_auc_C": paired_wilcoxon([r["curve_auc_C"] for r in s1], [r["curve_auc_C"] for r in s2]),
            "step_to_95_capped": paired_wilcoxon([r["step_to_95_capped"] for r in s1], [r["step_to_95_capped"] for r in s2]),
            "final_accAB": paired_wilcoxon(
                [0.5 * (r["final_acc"][0] + r["final_acc"][1]) for r in s1],
                [0.5 * (r["final_acc"][0] + r["final_acc"][1]) for r in s2],
            ),
            "step0_accAB": paired_wilcoxon(
                [0.5 * (r["step0_acc"][0] + r["step0_acc"][1]) for r in s1],
                [0.5 * (r["step0_acc"][0] + r["step0_acc"][1]) for r in s2],
            ),
        }
        if s1[0]["is_graft"] and s2[0]["is_graft"]:
            out["grafting_iia_AB"] = paired_wilcoxon([r["purity"]["iia_AB"] for r in s1], [r["purity"]["iia_AB"] for r in s2])
            out["bridge_retention"] = paired_wilcoxon([r["purity"]["bridge_retention"] for r in s1], [r["purity"]["bridge_retention"] for r in s2])
        return out

    pairs_to_test = [
        ("GeoNet-Graft-SE3", "GeoNet-Graft-TransOnly"),
        ("GeoNet-Graft-SE3", "GeoNet-TopK8-Graft-SE3"),
        ("GeoNet-Graft-SE3", "LowRankGRU-Native-Graft"),
        ("GeoNet-Graft-SE3", "DenseGRU-Native-Graft"),
        ("GeoNet-Graft-SE3", "DenseGRU-Surgery-Graft"),
        ("GeoNet-Graft-SE3", "GeoNet-Scratch-yC"),
        ("GeoNet-Graft-SE3", "GeoNet-Scratch-ABC"),
        ("GeoNet-Graft-SE3", "DenseGRU-Scratch-ABC"),
        ("GeoNet-TopK8-Graft-SE3", "DenseGRU-Native-Graft"),
        ("GeoNet-TopK8-Graft-SE3", "DenseGRU-Surgery-Graft"),
        ("DenseGRU-Surgery-Graft", "DenseGRU-Native-Graft"),
    ]
    wilc = {f"{a}_vs_{b}": cmp_models(a, b) for a, b in pairs_to_test}
    return {"summaries": summaries, "wilcoxon": wilc}


def main():
    t0 = time.perf_counter()
    # 1. Pre-train 80 independent 18-element specialists (max_workers=2)
    spec_tasks = [(fam, role, gidx) for fam in FAMILIES for role in ("A", "B") for gidx in GRAFT_SEEDS]
    print(f"=== Stage 2A: Training 80 Independent 18-Element Specialists (steps={SPEC_STEPS}, max_workers=2) ===", flush=True)
    with ProcessPoolExecutor(max_workers=2) as ex:
        spec_logs = list(ex.map(_train_one_specialist, spec_tasks))

    spec_summary = {}
    for fam in FAMILIES:
        sub = [r for r in spec_logs if r["family"] == fam]
        spec_summary[fam] = {
            "n_total": len(sub),
            "n_ge_095": sum(1 for r in sub if r["acc"] >= 0.95),
            "acc": mean_sd([r["acc"] for r in sub]),
            "K_sum_per_N": mean_sd([r["K_sum_per_N"] for r in sub]),
        }
        print(
            f"  [Specialists {fam:12s}] ge0.95={spec_summary[fam]['n_ge_095']}/20 "
            f"acc={spec_summary[fam]['acc']['mean']:.4f} +/- {spec_summary[fam]['acc']['sd']:.4f} "
            f"K/N={spec_summary[fam]['K_sum_per_N']['mean']:.3f}",
            flush=True,
        )

    # 2. Run all 200 grafting & from-scratch experiments (2 regimes x 10 models x 10 seeds, max_workers=2)
    run_tasks: List[Tuple[str, str, str, int]] = []
    for regime in ("Full625", "FewShot125"):
        for gidx in GRAFT_SEEDS:
            for mname, fam in GRAFT_MODELS:
                run_tasks.append((regime, mname, fam, gidx))
            for mname, arch, lmode in SCRATCH_MODELS:
                run_tasks.append((regime, mname, f"{arch}:{lmode}", gidx))

    print(f"\n=== Stage 2B: Running {len(run_tasks)} Post-Hoc Grafting & Scratch Experiments (steps={GRAFT_STEPS}, max_workers=2) ===", flush=True)
    t_g = time.perf_counter()
    all_recs: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        for i, rec in enumerate(ex.map(_run_graft_experiment, run_tasks), 1):
            all_recs.append(rec)
            if i % 20 == 0 or i == len(run_tasks):
                print(
                    f"  [Progress {i:3d}/{len(run_tasks)}] ({time.perf_counter()-t_g:.0f}s) "
                    f"last={rec['regime']} {rec['model']} g{rec['graft_idx']}: "
                    f"s0AB={0.5*(rec['step0_acc'][0]+rec['step0_acc'][1]):.2f} -> "
                    f"finAB={0.5*(rec['final_acc'][0]+rec['final_acc'][1]):.2f} finC={rec['final_acc'][2]:.3f} "
                    f"st95={rec['step_to_95']} IIA={rec['purity']['iia_AB']:.2f} BR={rec['purity']['bridge_retention']:.2f}",
                    flush=True,
                )

    full_agg = aggregate_regime(all_recs, "Full625")
    few_agg = aggregate_regime(all_recs, "FewShot125")

    for reg_name, agg in (("Full625", full_agg), ("FewShot125 (OOD-500)", few_agg)):
        print(f"\n=== Stage 2 Summary: {reg_name} ===")
        for m in ALL_MODEL_NAMES:
            s = agg["summaries"][m]
            print(
                f"  {m:24s} | s0AB={s['step0_accAB']['mean']:.3f} finAB={s['final_accAB']['mean']:.3f} "
                f"finC={s['final_accC']['mean']:.3f} r95={s['n_reached_95']:2d}/10 AUC={s['curve_auc_C']['mean']:.3f} "
                f"IIA={s['grafting_iia_AB']['mean']:.3f} BR={s['bridge_retention']['mean']:.3f}"
            )

    payload = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "specialist_summary": spec_summary,
        "specialist_logs": spec_logs,
        "Full625": full_agg,
        "FewShot125": few_agg,
        "all_records": all_recs,
    }
    out_path = OUT_DIR / "stage2_grafting_results.json"
    fsync_write_json(out_path, payload)
    print(f"\n=== Stage 2 COMPLETED in {payload['elapsed_sec']:.1f}s -> {out_path} ({out_path.stat().st_size} B) ===", flush=True)


if __name__ == "__main__":
    main()
