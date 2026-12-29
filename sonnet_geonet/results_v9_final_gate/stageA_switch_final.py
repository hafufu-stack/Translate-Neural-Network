"""
Stage A: Dynamic Port-Budget Benchmark Statistical Confirmation (n=10) & Unit-Ball Confined M=8 Scaling.

  - Exp A1 (unmodified sonnet_geonet/switch_budget.py):
      M=4, N=4 dynamic vs static across seeds 0..9 (reusing Read-Only seeds 0..4 from
      results_dev_grafting_and_switch/stage1_switch_results.json + running new seeds 5..9).
  - Exp A2 (SwitchConfined: unit-ball confinement ||p|| <= 1.0 + degree-normalized communication):
      * M=4, N=4: dynamic_confined (T=8) vs static_norm (T=8), seeds 0..9 (n=10)
      * M=8 scaling (seeds 0..4, n=5):
          - M=8, N=16 static_norm (T=8) [Positive Control Gate: acc >= 0.95]
          - M=8, N=8  static_norm (T=8) [Oracle static ceiling 0.60]
          - M=8, N=8  dynamic_confined (T=8)
          - M=8, N=8  dynamic_confined (T=12)

CPU-only, ProcessPoolExecutor(max_workers=2), torch.set_num_threads(6), Windows keep-awake guard,
60s heartbeats, atomic flush+os.fsync per-run caching.
"""
from concurrent.futures import ProcessPoolExecutor
import ctypes
import json
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    from scipy.stats import spearmanr, pearsonr, wilcoxon
except Exception:
    spearmanr = pearsonr = wilcoxon = None

OUT_DIR = Path(__file__).resolve().parent
SONNET_DIR = OUT_DIR.parent
PREV_STAGE1_JSON = SONNET_DIR / "results_dev_grafting_and_switch" / "stage1_switch_results.json"
CKPT_DIR = OUT_DIR / "ckpts_stageA"

if str(SONNET_DIR) not in sys.path:
    sys.path.insert(0, str(SONNET_DIR))
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import switch_budget as sb
from switch_confined_models import SwitchConfined, analyze_switch_trajectory


def set_keep_awake(enable: bool) -> None:
    del enable
    return


def fsync_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    with open(path, "r+b") as f:
        os.fsync(f.fileno())


def fsync_write_json(path: Path, payload: Any) -> None:
    fsync_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def fsync_save_state(path: Path, state: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    with open(path, "r+b") as f:
        os.fsync(f.fileno())


def mean_sd(vals: List[float]) -> Dict[str, Any]:
    arr = np.array([v for v in vals if v is not None and not np.isnan(v)], dtype=np.float64)
    if len(arr) == 0:
        return {"n": 0, "mean": float("nan"), "sd": float("nan"), "median": float("nan"), "min": float("nan"), "max": float("nan")}
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0,
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def paired_wilcoxon(a: List[float], b: List[float]) -> Dict[str, Any]:
    diff = np.array(a, dtype=np.float64) - np.array(b, dtype=np.float64)
    n_wins = int(np.sum(diff > 1e-12))
    n_ties = int(np.sum(np.abs(diff) <= 1e-12))
    n_losses = int(np.sum(diff < -1e-12))
    if wilcoxon is None or np.allclose(diff, 0.0):
        p = 1.0
    else:
        try:
            p = float(wilcoxon(diff, alternative="two-sided").pvalue)
        except Exception:
            p = float("nan")
    return {
        "n": int(len(diff)),
        "delta_mean": float(np.mean(diff)),
        "delta_median": float(np.median(diff)),
        "n_wins": n_wins,
        "n_ties": n_ties,
        "n_losses": n_losses,
        "p_value": p,
    }


def safe_corr(fn, a: List[float], b: List[float]) -> Tuple[float, float]:
    if fn is None or len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan"), float("nan")
    res = fn(a, b)
    return float(res.statistic), float(res.pvalue)


def _worker_run(task: Tuple[str, int, int, str, int, int, int]) -> Dict[str, Any]:
    """
    task = (cond_key, M, N, mode, T_steps, seed, steps)
      - mode in {'dynamic', 'static'}           -> unmodified switch_budget.Switch
      - mode in {'dynamic_confined', 'static_norm'} -> SwitchConfined
    """
    torch.set_num_threads(6)
    cond_key, M, N, mode, T_steps, seed, steps = task
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    res_json = CKPT_DIR / f"res_{cond_key}_s{seed}_{steps}.json"
    final_pt = CKPT_DIR / f"final_{cond_key}_s{seed}_{steps}.pt"

    is_dyn = mode in ("dynamic", "dynamic_confined")
    if res_json.exists() and (not is_dyn or final_pt.exists()):
        return json.loads(res_json.read_text(encoding="utf-8"))

    t0 = time.time()
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    confined = mode in ("dynamic_confined", "static_norm")
    if confined:
        net = SwitchConfined(M, N, mode, seed, T=T_steps)
    else:
        assert T_steps == sb.T
        net = sb.Switch(M, N, mode, seed)

    lr, bs = 5e-3, 256
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 10.0)

    for step in range(steps):
        tau = max(0.05, 1.0 * (0.05 / 1.0) ** (step / (0.7 * steps)))
        x, c, y = sb.batch(M, bs, g)
        loss = F.cross_entropy(net(x, c, tau=tau, noise=True), y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()

    with torch.no_grad():
        x, c, y = sb.batch(M, 20000, torch.Generator().manual_seed(999 + seed))
        out, plugs = net(x, c, trace=True)
        acc = (out.argmax(-1) == y).float().mean().item()
        seen = plugs.sum((1, 2)) > 0
        covered = (seen[torch.arange(len(c)), 2 * c] & seen[torch.arange(len(c)), 2 * c + 1]).float().mean().item()

    half = min(N // 2, M)
    rec = dict(
        cond_key=cond_key,
        M=M,
        N=N,
        mode=mode,
        T=T_steps,
        seed=seed,
        acc=acc,
        covered=covered,
        static_ceiling=(half + 0.2 * (M - half)) / M,
        steps=steps,
    )
    elapsed = round(time.time() - t0, 2)
    fsync_save_state(final_pt, net.state_dict())

    traj = analyze_switch_trajectory(net, M, seed, confined=confined) if is_dyn else None
    out_obj = {"record": rec, "elapsed_sec": elapsed, "trajectory": traj}
    fsync_write_json(res_json, out_obj)
    return out_obj


def _load_readonly_prev_a1() -> Dict[Tuple[str, int], Dict[str, Any]]:
    """Loads Read-Only seeds 0..4 of M=4,N=4 dynamic and static from previous verified Stage 1."""
    assert PREV_STAGE1_JSON.exists(), f"Missing read-only previous Stage 1 JSON: {PREV_STAGE1_JSON}"
    prev = json.loads(PREV_STAGE1_JSON.read_text(encoding="utf-8"))
    out: Dict[Tuple[str, int], Dict[str, Any]] = {}
    traj_by_seed = {
        tr["seed"]: tr for tr in prev["trajectory_diagnostics"]["M4_N4_dynamic"]["per_seed"]
    }
    for prev_k, new_k in (("M4_N4_dynamic", "A1_M4_N4_dynamic"), ("M4_N4_static", "A1_M4_N4_static")):
        for r in prev["condition_summary"][prev_k]["records"]:
            s = int(r["seed"])
            rec = dict(r)
            rec["cond_key"] = new_k
            rec["T"] = 8
            tr = None
            if new_k == "A1_M4_N4_dynamic":
                tr = dict(traj_by_seed[s])
                tr["T"] = 8
                tr["confined"] = False
                cov4 = tr["per_step"][4]["cum_both_covered"]
                cov7 = tr["per_step"][7]["cum_both_covered"]
                tr["cum_cov_t4"] = cov4
                tr["cum_cov_end"] = cov7
                tr["cum_cov_gain_t4_to_end"] = round(cov7 - cov4, 4)
            out[(new_k, s)] = {"record": rec, "elapsed_sec": 0.0, "trajectory": tr, "reused_readonly": True}
    return out


def _aggregate_traj(t_list: List[Dict[str, Any]], T_steps: int) -> Dict[str, Any]:
    dists, accs_c, covs_c = [], [], []
    for tr in t_list:
        for pc in tr["per_context"]:
            dists.append(pc["port_dist"])
            accs_c.append(pc["acc"])
            covs_c.append(pc["covered"])
    sr_acc_rho, sr_acc_p = safe_corr(spearmanr, dists, accs_c)
    sr_cov_rho, sr_cov_p = safe_corr(spearmanr, dists, covs_c)
    close_acc = [a for d, a in zip(dists, accs_c) if d < 1.2]
    far_acc = [a for d, a in zip(dists, accs_c) if d >= 1.6]
    per_step_agg = []
    for ti in range(T_steps):
        per_step_agg.append({
            "t": ti,
            "visit_either": round(float(np.mean([tr["per_step"][ti]["visit_either"] for tr in t_list])), 4),
            "cum_both_covered": round(float(np.mean([tr["per_step"][ti]["cum_both_covered"] for tr in t_list])), 4),
            "mean_origin_dist": round(float(np.mean([tr["per_step"][ti]["mean_origin_dist"] for tr in t_list])), 4),
            "min_origin_dist": round(float(np.mean([tr["per_step"][ti]["min_origin_dist"] for tr in t_list])), 4),
        })
    return {
        "n_seeds": len(t_list),
        "T": T_steps,
        "n_context_pairs": len(dists),
        "spearman_dist_vs_acc": {"rho": sr_acc_rho, "p": sr_acc_p},
        "spearman_dist_vs_cov": {"rho": sr_cov_rho, "p": sr_cov_p},
        "close_lt12_acc": mean_sd(close_acc),
        "far_ge16_acc": mean_sd(far_acc),
        "cum_cov_t4": mean_sd([tr["cum_cov_t4"] for tr in t_list]),
        "cum_cov_end": mean_sd([tr["cum_cov_end"] for tr in t_list]),
        "cum_cov_gain_t4_to_end": mean_sd([tr["cum_cov_gain_t4_to_end"] for tr in t_list]),
        "final_origin_dist_mean": mean_sd([tr["final_origin_dist_mean"] for tr in t_list]),
        "final_origin_dist_min": mean_sd([tr["final_origin_dist_min"] for tr in t_list]),
        "per_step_agg": per_step_agg,
        "per_seed": t_list,
    }


def _run_main() -> None:
    t0 = time.perf_counter()
    reused = _load_readonly_prev_a1()

    # Define all condition specs (order preserved for canonical JSONL & tables)
    cond_specs = [
        # (cond_key, M, N, mode, T, seeds)
        ("A1_M4_N4_dynamic", 4, 4, "dynamic", 8, list(range(10))),
        ("A1_M4_N4_static", 4, 4, "static", 8, list(range(10))),
        ("A2_M4_N4_dynamic_confined_T8", 4, 4, "dynamic_confined", 8, list(range(10))),
        ("A2_M4_N4_static_norm_T8", 4, 4, "static_norm", 8, list(range(10))),
        ("A2_M8_N16_static_norm_T8", 8, 16, "static_norm", 8, list(range(5))),
        ("A2_M8_N8_static_norm_T8", 8, 8, "static_norm", 8, list(range(5))),
        ("A2_M8_N8_dynamic_confined_T8", 8, 8, "dynamic_confined", 8, list(range(5))),
        ("A2_M8_N8_dynamic_confined_T12", 8, 8, "dynamic_confined", 12, list(range(5))),
    ]

    results_map: Dict[Tuple[str, int], Dict[str, Any]] = dict(reused)
    tasks: List[Tuple[str, int, int, str, int, int, int]] = []
    for ck, M, N, mode, T_steps, seeds in cond_specs:
        for s in seeds:
            if (ck, s) not in results_map:
                tasks.append((ck, M, N, mode, T_steps, s, 10000))

    print(
        f"=== Stage A: Switchboard 10-Seed & Unit-Ball Confined Scaling "
        f"({len(tasks)} new runs + {len(reused)} reused Read-Only, max_workers=2, threads=6) ===",
        flush=True,
    )

    with ProcessPoolExecutor(max_workers=2) as ex:
        fut_to_t = {ex.submit(_worker_run, t): t for t in tasks}
        pending = set(fut_to_t.keys())
        done = 0
        last_beat = time.time()
        while pending:
            finished = [f for f in list(pending) if f.done()]
            if not finished:
                time.sleep(2.0)
                if time.time() - last_beat >= 60.0:
                    print(f"  [Stage A Heartbeat] {done}/{len(tasks)} new runs done ({time.perf_counter()-t0:.0f}s)", flush=True)
                    last_beat = time.time()
                continue
            for f in finished:
                pending.remove(f)
                res = f.result()
                r = res["record"]
                results_map[(r["cond_key"], int(r["seed"]))] = res
                done += 1
                last_beat = time.time()
                print(
                    f"  [Stage A {done:2d}/{len(tasks)}] {r['cond_key']:30s} s{r['seed']}: "
                    f"acc={r['acc']:.3f} cov={r['covered']:.3f} (ceil={r['static_ceiling']:.2f}) [{res['elapsed_sec']:.0f}s]",
                    flush=True,
                )

    # Canonical JSONL & condition summaries
    jsonl_lines = []
    cond_summary = {}
    traj_summary = {}
    for ck, M, N, mode, T_steps, seeds in cond_specs:
        objs = [results_map[(ck, s)] for s in seeds]
        recs = [o["record"] for o in objs]
        for r in recs:
            jsonl_lines.append(json.dumps(r))
        accs = [r["acc"] for r in recs]
        covs = [r["covered"] for r in recs]
        ceil = recs[0]["static_ceiling"]
        cond_summary[ck] = {
            "M": M,
            "N": N,
            "mode": mode,
            "T": T_steps,
            "n_seeds": len(seeds),
            "static_ceiling": ceil,
            "acc": mean_sd(accs),
            "covered": mean_sd(covs),
            "n_beats_ceiling": int(sum(1 for a in accs if a > ceil + 0.01)),
            "n_ge_095": int(sum(1 for a in accs if a >= 0.95)),
            "records": recs,
        }
        if mode in ("dynamic", "dynamic_confined"):
            traj_summary[ck] = _aggregate_traj([o["trajectory"] for o in objs], T_steps)

    fsync_write_text(OUT_DIR / "switch_v9_results.jsonl", "\n".join(jsonl_lines) + "\n")

    # Paired Wilcoxon comparisons
    def _accs(ck: str) -> List[float]:
        return [r["acc"] for r in cond_summary[ck]["records"]]

    def _covs(ck: str) -> List[float]:
        return [r["covered"] for r in cond_summary[ck]["records"]]

    wilcoxon_tests = {
        "A1_M4N4_dynamic_vs_static_n10": {
            "acc": paired_wilcoxon(_accs("A1_M4_N4_dynamic"), _accs("A1_M4_N4_static")),
            "covered": paired_wilcoxon(_covs("A1_M4_N4_dynamic"), _covs("A1_M4_N4_static")),
        },
        "A2_M4N4_confined_vs_static_norm_n10": {
            "acc": paired_wilcoxon(_accs("A2_M4_N4_dynamic_confined_T8"), _accs("A2_M4_N4_static_norm_T8")),
            "covered": paired_wilcoxon(_covs("A2_M4_N4_dynamic_confined_T8"), _covs("A2_M4_N4_static_norm_T8")),
        },
        "A2_M4N4_confined_vs_A1_unconfined_n10": {
            "acc": paired_wilcoxon(_accs("A2_M4_N4_dynamic_confined_T8"), _accs("A1_M4_N4_dynamic")),
            "covered": paired_wilcoxon(_covs("A2_M4_N4_dynamic_confined_T8"), _covs("A1_M4_N4_dynamic")),
            "cum_cov_gain_t4_to_end": paired_wilcoxon(
                [tr["cum_cov_gain_t4_to_end"] for tr in traj_summary["A2_M4_N4_dynamic_confined_T8"]["per_seed"]],
                [tr["cum_cov_gain_t4_to_end"] for tr in traj_summary["A1_M4_N4_dynamic"]["per_seed"]],
            ),
            "final_origin_dist_mean": paired_wilcoxon(
                [tr["final_origin_dist_mean"] for tr in traj_summary["A2_M4_N4_dynamic_confined_T8"]["per_seed"]],
                [tr["final_origin_dist_mean"] for tr in traj_summary["A1_M4_N4_dynamic"]["per_seed"]],
            ),
        },
        "A2_M8N8_confinedT8_vs_static_norm_n5": {
            "acc": paired_wilcoxon(_accs("A2_M8_N8_dynamic_confined_T8"), _accs("A2_M8_N8_static_norm_T8")),
            "covered": paired_wilcoxon(_covs("A2_M8_N8_dynamic_confined_T8"), _covs("A2_M8_N8_static_norm_T8")),
        },
        "A2_M8N8_confinedT12_vs_static_norm_n5": {
            "acc": paired_wilcoxon(_accs("A2_M8_N8_dynamic_confined_T12"), _accs("A2_M8_N8_static_norm_T8")),
            "covered": paired_wilcoxon(_covs("A2_M8_N8_dynamic_confined_T12"), _covs("A2_M8_N8_static_norm_T8")),
        },
        "A2_M8N8_confinedT12_vs_confinedT8_n5": {
            "acc": paired_wilcoxon(_accs("A2_M8_N8_dynamic_confined_T12"), _accs("A2_M8_N8_dynamic_confined_T8")),
            "covered": paired_wilcoxon(_covs("A2_M8_N8_dynamic_confined_T12"), _covs("A2_M8_N8_dynamic_confined_T8")),
        },
    }

    payload = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "condition_summary": cond_summary,
        "wilcoxon_tests": wilcoxon_tests,
        "trajectory_diagnostics": traj_summary,
    }
    out_p = OUT_DIR / "stageA_switch_results.json"
    fsync_write_json(out_p, payload)
    print(f"=== Stage A COMPLETED in {payload['elapsed_sec']:.1f}s -> {out_p} ({out_p.stat().st_size} B) ===", flush=True)


def main() -> None:
    set_keep_awake(True)
    try:
        _run_main()
    finally:
        set_keep_awake(False)


if __name__ == "__main__":
    main()
