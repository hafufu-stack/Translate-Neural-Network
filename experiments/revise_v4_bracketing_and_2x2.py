"""
Project TNN Version 2 Empirical Revision Script:
  Stage A: Upper-bound LR bracketing (lr in {1e-2, 3e-2} added to {3e-4, 1e-3, 3e-3} on seed 0)
           across all 40 (model, task/suite) pairs in Exp 21, Exp 22A, Exp 22B, and Exp 23.
  Stage B: Automatic 10-seed re-runs for any pair whose seed-0 validation peak shifts to 1e-2 or 3e-2.
  Stage C: Exact same-checkpoint 2x2 lesion decomposition (M0_P0, M1_P0, M0_P1, M1_P1) across
           Exp 23 TNN-bearing models (Pure_TNN_IV, Hybrid_TX_Always, Hybrid_Rev9_Surprise)
           in suites s1 (8K stream), s2 (8K digits), and s3 (24K stream).

Resumable: checkpoints every JSON file immediately after completion.
"""
import json
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import numpy as np
import torch

import exp21_geometry_delay_disentangle as e21
import exp22_tuned_baselines_and_capacity as e22
import exp23_exo_liquid_hybrids as e23
from src.tnn_v4 import SEEDS_10, count_params, free_cuda, tnn_model_macs
from src.tnn_v4.benchmarks_v4 import get_digits_stream_loaders
from src.tnn_v4.harness_v4 import final_acc, kv_metrics, kv_val_score, per_step_acc

RESULTS = PROJECT_ROOT / "results"
LR_GRID_5 = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
UPPER_LRS = [1e-2, 3e-2]

MODES_2X2 = [
    ("M0_P0", False, False),
    ("M1_P0", True, False),
    ("M0_P1", False, True),
    ("M1_P1", True, True),
]


def _pick_best_lr(sweep: dict) -> float:
    best_lr, best_v = LR_GRID_5[0], -1e18
    for lr in LR_GRID_5:
        k = f"{lr:.0e}"
        if k in sweep:
            v = float(sweep[k])
            if math.isfinite(v) and v > best_v:
                best_v = v
                best_lr = lr
    return float(best_lr)


def _lesion_2x2(model, ld, kind: str, frac: float) -> dict:
    out = {}
    for tag, m_flag, p_flag in MODES_2X2:
        vals = []
        for ls in (999, 1000, 1001):
            if kind == "stream":
                acc, _ = per_step_acc(
                    model, ld["test"],
                    lesion_frac=frac, lesion_step=4, lesion_seed=ls,
                    mask_dead_senders=m_flag, motion_after_lesion=p_flag,
                )
                vals.append(float(acc[5:].mean()))
            else:
                vals.append(float(final_acc(
                    model, ld["test_standard"],
                    lesion_frac=frac, lesion_step=4, lesion_seed=ls,
                    mask_dead_senders=m_flag, motion_after_lesion=p_flag,
                )))
        out[tag] = float(np.mean(vals))
    return out


def stage_a_bracketing():
    print("=== STAGE A: Upper-LR Bracketing (1e-2, 3e-2) across all 40 pairs ===", flush=True)
    changed = []
    ld_dg = get_digits_stream_loaders()

    # --- Exp 21 (12 pairs)
    for task in ("A", "B"):
        for cond in e21.CONDS:
            path = RESULTS / f"exp21_{task}_{cond}.json"
            d = json.loads(path.read_text(encoding="utf-8"))
            dirty = False
            for lr in UPPER_LRS:
                k = f"{lr:.0e}"
                if k not in d["sweep"]:
                    model, best_v = e21.fit(cond, task, 0, lr)
                    del model
                    free_cuda()
                    d["sweep"][k] = float(best_v)
                    dirty = True
            if dirty:
                path.write_text(json.dumps(d, indent=2), encoding="utf-8")
            new_lr = _pick_best_lr(d["sweep"])
            tag = "CHANGED" if abs(new_lr - d["lr"]) > 1e-12 else "SAME"
            if tag == "CHANGED":
                changed.append(("exp21", task, cond, d["lr"], new_lr))
            sw_s = " ".join(f"{lr:.0e}:{d['sweep'][f'{lr:.0e}']:.2f}" for lr in LR_GRID_5)
            print(f"  [E21 {task} {cond:30s}] {d['lr']:.0e} -> {new_lr:.0e} ({tag}) | {sw_s}", flush=True)

    # --- Exp 22A & 22B (10 pairs)
    for mname in e22.MODELS:
        # 22A
        p_kv = RESULTS / f"exp22_kv_{mname}.json"
        d = json.loads(p_kv.read_text(encoding="utf-8"))
        dirty = False
        for lr in UPPER_LRS:
            k = f"{lr:.0e}"
            if k not in d["sweep"]:
                model, macs, ld = e22.fit_kv(mname, 64, 0, lr)
                v = float(kv_val_score(model, ld))
                if not math.isfinite(v):
                    v = -100.0
                del model
                free_cuda()
                d["sweep"][k] = v
                dirty = True
        if dirty:
            p_kv.write_text(json.dumps(d, indent=2), encoding="utf-8")
        new_lr = _pick_best_lr(d["sweep"])
        tag = "CHANGED" if abs(new_lr - d["lr"]) > 1e-12 else "SAME"
        if tag == "CHANGED":
            changed.append(("exp22_kv", "kv", mname, d["lr"], new_lr))
        sw_s = " ".join(f"{lr:.0e}:{d['sweep'][f'{lr:.0e}']:.2f}" for lr in LR_GRID_5)
        print(f"  [E22A {mname:28s}] {d['lr']:.0e} -> {new_lr:.0e} ({tag}) | {sw_s}", flush=True)

        # 22B
        p_dg = RESULTS / f"exp22_dg_{mname}.json"
        d = json.loads(p_dg.read_text(encoding="utf-8"))
        dirty = False
        for lr in UPPER_LRS:
            k = f"{lr:.0e}"
            if k not in d["sweep"]:
                model, macs, best_v = e22.fit_dg(mname, ld_dg, 0, lr)
                del model
                free_cuda()
                d["sweep"][k] = float(best_v)
                dirty = True
        if dirty:
            p_dg.write_text(json.dumps(d, indent=2), encoding="utf-8")
        new_lr = _pick_best_lr(d["sweep"])
        tag = "CHANGED" if abs(new_lr - d["lr"]) > 1e-12 else "SAME"
        if tag == "CHANGED":
            changed.append(("exp22_dg", "dg", mname, d["lr"], new_lr))
        sw_s = " ".join(f"{lr:.0e}:{d['sweep'][f'{lr:.0e}']:.2f}" for lr in LR_GRID_5)
        print(f"  [E22B {mname:28s}] {d['lr']:.0e} -> {new_lr:.0e} ({tag}) | {sw_s}", flush=True)

    # --- Exp 23 (18 pairs)
    for suite in ("s1", "s2", "s3"):
        for mname in e23.MODELS:
            p23 = RESULTS / f"exp23_{suite}_{mname}.json"
            d = json.loads(p23.read_text(encoding="utf-8"))
            dirty = False
            for lr in UPPER_LRS:
                k = f"{lr:.0e}"
                if k not in d["sweep"]:
                    model, best_v = e23.fit(mname, suite, 0, lr)
                    del model
                    free_cuda()
                    d["sweep"][k] = float(best_v)
                    dirty = True
            if dirty:
                p23.write_text(json.dumps(d, indent=2), encoding="utf-8")
            new_lr = _pick_best_lr(d["sweep"])
            tag = "CHANGED" if abs(new_lr - d["lr"]) > 1e-12 else "SAME"
            if tag == "CHANGED":
                changed.append(("exp23", suite, mname, d["lr"], new_lr))
            sw_s = " ".join(f"{lr:.0e}:{d['sweep'][f'{lr:.0e}']:.2f}" for lr in LR_GRID_5)
            print(f"  [E23 {suite} {mname:25s}] {d['lr']:.0e} -> {new_lr:.0e} ({tag}) | {sw_s}", flush=True)

    print(f"=== STAGE A COMPLETE: {len(changed)} / 40 pairs shifted optimal lr ===", flush=True)
    for item in changed:
        print("  SHIFT:", item, flush=True)
    return changed


def stage_b_conditional_reruns():
    print("=== STAGE B: Conditional 10-Seed Re-runs for Shifted lr* ===", flush=True)
    old_best = json.loads((RESULTS / "exp21_geometry_delay_disentangle.json").read_text(encoding="utf-8"))["best_tnn_v4_mode"]

    # --- Exp 21
    e21_changed = False
    for task in ("A", "B"):
        for cond in e21.CONDS:
            path = RESULTS / f"exp21_{task}_{cond}.json"
            d = json.loads(path.read_text(encoding="utf-8"))
            best_lr = _pick_best_lr(d["sweep"])
            if abs(best_lr - d["lr"]) > 1e-12:
                e21_changed = True
                t0 = time.time()
                print(f"[Rerun E21 {task} {cond}] lr={best_lr:.0e}", flush=True)
                seeds_out = []
                for seed in SEEDS_10:
                    model, val = e21.fit(cond, task, seed, best_lr)
                    rec = e21.evaluate(model, task)
                    rec["seed"] = seed
                    rec["val"] = val
                    seeds_out.append(rec)
                    del model
                    free_cuda()
                d["lr"] = best_lr
                d["seeds"] = seeds_out
                path.write_text(json.dumps(d, indent=2), encoding="utf-8")
                key = "overall" if task == "A" else "acc_standard"
                print(f"  [done E21 {task} {cond}] {key}={np.mean([r[key] for r in seeds_out]):.2f} ({time.time()-t0:.0f}s)", flush=True)

    s21 = e21.aggregate()
    new_best = s21["best_tnn_v4_mode"]
    print(f"Exp 21 best_tnn_v4_mode: old={old_best}, new={new_best}", flush=True)
    # Keep C6_DynamicPos_MyelinatedDelay pinned for Exp 22 B5 and Exp 23 2x2 dynamic-motion test
    e22.BEST = "C6_DynamicPos_MyelinatedDelay"
    e23.BEST = "C6_DynamicPos_MyelinatedDelay"
    mode_changed = False

    # --- Exp 22A & 22B
    ld_dg = get_digits_stream_loaders()
    for mname in e22.MODELS:
        force_b5 = (mode_changed and mname == "B5_Best_TNN_IV")
        # 22A
        p_kv = RESULTS / f"exp22_kv_{mname}.json"
        d = json.loads(p_kv.read_text(encoding="utf-8"))
        if force_b5:
            d["sweep"] = {}
            for lr in LR_GRID_5:
                model, _, ld = e22.fit_kv(mname, 64, 0, lr)
                v = float(kv_val_score(model, ld))
                d["sweep"][f"{lr:.0e}"] = v if math.isfinite(v) else -100.0
                del model
                free_cuda()
        best_lr = _pick_best_lr(d["sweep"])
        if force_b5 or abs(best_lr - d["lr"]) > 1e-12:
            t0 = time.time()
            print(f"[Rerun E22A {mname}] lr={best_lr:.0e}", flush=True)
            per_M = {}
            for M in e22.MS:
                recs = []
                for seed in SEEDS_10:
                    model, macs, ld = e22.fit_kv(mname, M, seed, best_lr)
                    n = count_params(model)
                    r = kv_metrics(model, ld, n, macs)
                    r["seed"] = seed
                    recs.append(r)
                    del model
                    free_cuda()
                per_M[str(M)] = dict(seeds=recs, params=n, macs=macs)
                print(f"  M={M}: acc={np.mean([r['retrieval_acc'] for r in recs]):.2f}", flush=True)
            d["lr"] = best_lr
            d["per_M"] = per_M
            p_kv.write_text(json.dumps(d, indent=2), encoding="utf-8")
            print(f"  [done E22A {mname}] ({time.time()-t0:.0f}s)", flush=True)

        # 22B
        p_dg = RESULTS / f"exp22_dg_{mname}.json"
        d = json.loads(p_dg.read_text(encoding="utf-8"))
        if force_b5:
            d["sweep"] = {}
            for lr in LR_GRID_5:
                model, _, bv = e22.fit_dg(mname, ld_dg, 0, lr)
                d["sweep"][f"{lr:.0e}"] = float(bv)
                del model
                free_cuda()
        best_lr = _pick_best_lr(d["sweep"])
        if force_b5 or abs(best_lr - d["lr"]) > 1e-12:
            t0 = time.time()
            print(f"[Rerun E22B {mname}] lr={best_lr:.0e}", flush=True)
            seeds_out = []
            for seed in SEEDS_10:
                model, macs, val = e22.fit_dg(mname, ld_dg, seed, best_lr)
                rec = dict(
                    seed=seed, val=val,
                    acc_standard=final_acc(model, ld_dg["test_standard"]),
                    acc_stretched=final_acc(model, ld_dg["test_stretched"]),
                )
                seeds_out.append(rec)
                d["params"], d["macs"] = count_params(model), macs
                del model
                free_cuda()
            d["lr"] = best_lr
            d["seeds"] = seeds_out
            p_dg.write_text(json.dumps(d, indent=2), encoding="utf-8")
            print(f"  [done E22B {mname}] std={np.mean([r['acc_standard'] for r in seeds_out]):.2f} str={np.mean([r['acc_stretched'] for r in seeds_out]):.2f} ({time.time()-t0:.0f}s)", flush=True)

    # --- Exp 23 non-TNN models
    non_tnn = [m for m in e23.MODELS if m not in e23.HAS_TNN]
    for suite in ("s1", "s2", "s3"):
        for mname in non_tnn:
            p23 = RESULTS / f"exp23_{suite}_{mname}.json"
            d = json.loads(p23.read_text(encoding="utf-8"))
            best_lr = _pick_best_lr(d["sweep"])
            if abs(best_lr - d["lr"]) > 1e-12:
                t0 = time.time()
                print(f"[Rerun E23 {suite} {mname}] lr={best_lr:.0e}", flush=True)
                seeds_out = []
                for i, seed in enumerate(SEEDS_10):
                    model, val = e23.fit(mname, suite, seed, best_lr)
                    rec = e23.eval_record(model, mname, suite, seed, i == 0)
                    rec["val"] = val
                    seeds_out.append(rec)
                    del model
                    free_cuda()
                d["lr"] = best_lr
                d["seeds"] = seeds_out
                p23.write_text(json.dumps(d, indent=2), encoding="utf-8")
                key = "overall" if e23.SUITES[suite]["kind"] == "stream" else "acc_standard"
                print(f"  [done E23 {suite} {mname}] {key}={np.mean([r[key] for r in seeds_out]):.2f} ({time.time()-t0:.0f}s)", flush=True)

    return mode_changed


def stage_c_exp23_2x2(mode_changed: bool):
    print("=== STAGE C: Exp 23 TNN Models Same-Checkpoint 2x2 Lesion Decomposition ===", flush=True)
    tnn_models = ["Pure_TNN_IV", "Hybrid_TX_Always", "Hybrid_Rev9_Surprise"]
    for suite in ("s1", "s2", "s3"):
        cfg = e23.SUITES[suite]
        kind = cfg["kind"]
        ld = e23.loaders(suite)
        fracs = (0.3, 0.5) if kind == "stream" else (0.3,)
        for mname in tnn_models:
            p23 = RESULTS / f"exp23_{suite}_{mname}.json"
            d = json.loads(p23.read_text(encoding="utf-8"))
            if mode_changed:
                d["sweep"] = {}
                for lr in LR_GRID_5:
                    model, bv = e23.fit(mname, suite, 0, lr)
                    d["sweep"][f"{lr:.0e}"] = float(bv)
                    del model
                    free_cuda()
            best_lr = _pick_best_lr(d["sweep"])
            has_2x2 = ("les30_M1_P0" in d["seeds"][0]) if d.get("seeds") else False
            if has_2x2 and (not mode_changed) and abs(best_lr - d["lr"]) < 1e-12:
                print(f"  [skip 2x2] {suite} {mname} (already has 2x2 at lr={best_lr:.0e})", flush=True)
                continue

            t0 = time.time()
            print(f"[Run 2x2 E23 {suite} {mname}] lr={best_lr:.0e}", flush=True)
            seeds_out = []
            for i, seed in enumerate(SEEDS_10):
                model, val = e23.fit(mname, suite, seed, best_lr)
                rec = e23.eval_record(model, mname, suite, seed, i == 0)
                rec["val"] = val
                for frac in fracs:
                    pct = int(frac * 100)
                    d2x2 = _lesion_2x2(model, ld, kind, frac)
                    for tag, v in d2x2.items():
                        rec[f"les{pct}_{tag}"] = v
                    rec[f"les{pct}_on"] = d2x2["M1_P1"]
                    rec[f"les{pct}_off"] = d2x2["M0_P0"]
                if i == 0:
                    d["params"] = count_params(model)
                    if suite == "s1":
                        d["latency_eager_ms"], d["latency_graph_ms"] = e23.measure_latency(model, mname, suite)
                seeds_out.append(rec)
                print(
                    f"  seed {seed}: les30 M0P0={rec['les30_M0_P0']:.2f} M1P0={rec['les30_M1_P0']:.2f} "
                    f"M0P1={rec['les30_M0_P1']:.2f} M1P1={rec['les30_M1_P1']:.2f}",
                    flush=True,
                )
                del model
                free_cuda()

            d["lr"] = best_lr
            d["seeds"] = seeds_out
            probe = e23.build(mname, suite)
            wake = None
            if mname == "Hybrid_Rev9_Surprise" and suite != "s2":
                wake = float(np.mean([np.mean(r["wake_intact"]) for r in seeds_out]))
            d["wake_mean"] = wake
            d["macs"] = e23.analytic_macs(probe, mname, suite, wake)
            del probe
            p23.write_text(json.dumps(d, indent=2), encoding="utf-8")

            m00 = np.mean([r["les30_M0_P0"] for r in seeds_out])
            m10 = np.mean([r["les30_M1_P0"] for r in seeds_out])
            m01 = np.mean([r["les30_M0_P1"] for r in seeds_out])
            m11 = np.mean([r["les30_M1_P1"] for r in seeds_out])
            print(
                f"[done 2x2 {suite} {mname}] {time.time()-t0:.0f}s | "
                f"30%: M0P0={m00:.2f} M1P0={m10:.2f} (mask={m10-m00:+.2f}) "
                f"M0P1={m01:.2f} M1P1={m11:.2f} (motion|mask={m11-m10:+.2f})",
                flush=True,
            )


def main():
    t_all = time.time()
    stage_a_bracketing()
    mode_changed = stage_b_conditional_reruns()
    stage_c_exp23_2x2(mode_changed)
    print(f"=== ALL REVISION GPU STAGES COMPLETE in {(time.time() - t_all)/60.0:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
