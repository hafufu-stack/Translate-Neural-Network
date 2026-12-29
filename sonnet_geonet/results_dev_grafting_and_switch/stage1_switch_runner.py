"""
Stage 1: Sonnet's switch_budget.py 25-run benchmark (5 conditions x 5 seeds, 10,000 steps)
+ Read-Only Trajectory Diagnostics for Dynamic M=4,N=4 and M=8,N=8.

Strictly imports unmodified sonnet_geonet/switch_budget.py; preserves exact RNG streams,
hyperparameters, and JSONL schema. Uses ProcessPoolExecutor(max_workers=2) with
torch.set_num_threads(6) per worker and periodic parent heartbeat logs.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
import json
import math
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

try:
    from scipy.stats import spearmanr, pearsonr, wilcoxon
except Exception:
    spearmanr = pearsonr = wilcoxon = None

import numpy as np
import torch
import torch.nn.functional as F

OUT_DIR = Path(__file__).resolve().parent
SONNET_DIR = OUT_DIR.parent
CKPT_DIR = OUT_DIR / "ckpts_switch"

if str(SONNET_DIR) not in sys.path:
    sys.path.insert(0, str(SONNET_DIR))

import switch_budget as sb


CONDITIONS: List[Tuple[int, int, str, int]] = [
    (4, 4, "dynamic", 10000),
    (4, 4, "static", 10000),
    (4, 8, "static", 10000),
    (8, 8, "dynamic", 10000),
    (8, 16, "static", 10000),
]
SEEDS = [0, 1, 2, 3, 4]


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


@torch.no_grad()
def analyze_dynamic_trajectory(net: sb.Switch, M: int, seed: int) -> Dict[str, Any]:
    """
    Read-only trajectory diagnostics on deterministic hard-plug evaluation (20,000 samples):
      - Per-context port-pair Euclidean distance d_c = ||port_{2c} - port_{2c+1}||_2 vs acc_c, cov_c
      - Per-timestep t=0..7 visit rates to port_{2c}, port_{2c+1}, cumulative both-covered rate,
        and mean / min element distance to the readout origin ||p_t||_2.
    """
    x, c, y = sb.batch(M, 20000, torch.Generator().manual_seed(999 + seed))
    B, N = x.shape[0], net.N
    ex = net.val[x] + net.pid[None]
    cx = net.ctx[c][:, None].expand(B, N, sb.D)
    h = ex.new_zeros(B, N, sb.D)
    p = net.pos0.expand(B, N, 3).clone()
    eye = torch.eye(N)

    pos_trace = [p.clone()]  # t=0..T (length T+1)
    plugs = []
    for t in range(sb.T):
        lg = -((p[:, :, None] - net.ports[None, None]) ** 2).sum(-1) / 0.05
        hard = F.one_hot(lg.argmax(-1), 2 * M).float()
        plugs.append(hard)
        u = hard @ ex
        K = torch.exp(-((p[:, :, None] - p[:, None]) ** 2).sum(-1) / (2 * sb.SIGMA ** 2)) * (1 - eye)
        m = K @ net.msg(h)
        h = net.cell(
            torch.cat([m, u, cx, u * cx], -1).reshape(B * N, 4 * sb.D),
            h.reshape(B * N, sb.D),
        ).reshape(B, N, sb.D)
        tt = torch.full((B, N, 1), t / sb.T)
        v = net.vel(torch.cat([h, cx, p, tt], -1))
        v = v * (sb.V_MAX / v.norm(dim=-1, keepdim=True).clamp_min(sb.V_MAX))
        p = p + v
        pos_trace.append(p.clone())

    w = torch.softmax(-(p ** 2).sum(-1) / (2 * sb.SIGMA ** 2), 1)
    out = net.head((w[..., None] * h).sum(1))
    correct = (out.argmax(-1) == y).float()
    plugs_t = torch.stack(plugs, dim=1)  # (B, T, N, 2M)
    seen_all = plugs_t.sum((1, 2)) > 0   # (B, 2M)
    ar = torch.arange(B)
    cov_sample = (seen_all[ar, 2 * c] & seen_all[ar, 2 * c + 1]).float()

    # Per-context breakdown
    per_ctx = []
    for ci in range(M):
        mask = (c == ci)
        d_c = float((net.ports[2 * ci] - net.ports[2 * ci + 1]).norm().item())
        per_ctx.append({
            "context": ci,
            "port_dist": round(d_c, 5),
            "acc": round(float(correct[mask].mean().item()), 5),
            "covered": round(float(cov_sample[mask].mean().item()), 5),
            "n_samples": int(mask.sum().item()),
        })

    # Per-timestep visit rates & origin return distance
    per_step = []
    cum_a = torch.zeros(B, dtype=torch.bool)
    cum_b = torch.zeros(B, dtype=torch.bool)
    for t in range(sb.T):
        vis_t = plugs_t[:, t].sum(1) > 0  # (B, 2M)
        va = vis_t[ar, 2 * c]
        vb = vis_t[ar, 2 * c + 1]
        cum_a = cum_a | va
        cum_b = cum_b | vb
        p_norm = pos_trace[t].norm(dim=-1)  # (B, N)
        per_step.append({
            "t": t,
            "visit_2c": round(float(va.float().mean().item()), 4),
            "visit_2c1": round(float(vb.float().mean().item()), 4),
            "visit_either": round(float((va | vb).float().mean().item()), 4),
            "cum_both_covered": round(float((cum_a & cum_b).float().mean().item()), 4),
            "mean_origin_dist": round(float(p_norm.mean().item()), 4),
            "min_origin_dist": round(float(p_norm.min(dim=1).values.mean().item()), 4),
        })
    p_end_norm = pos_trace[sb.T].norm(dim=-1)
    return {
        "seed": seed,
        "M": M,
        "N": N,
        "overall_acc": round(float(correct.mean().item()), 5),
        "overall_covered": round(float(cov_sample.mean().item()), 5),
        "final_origin_dist_mean": round(float(p_end_norm.mean().item()), 4),
        "final_origin_dist_min": round(float(p_end_norm.min(dim=1).values.mean().item()), 4),
        "per_context": per_ctx,
        "per_step": per_step,
    }


def _worker_run_switch(task: Tuple[int, int, str, int, int]) -> Dict[str, Any]:
    """
    Runs one exact switch_budget.py configuration with torch.set_num_threads(6),
    preserving verbatim RNG stream, training loop, and evaluation while also saving
    final model weights for read-only trajectory diagnostics.
    """
    torch.set_num_threads(6)
    M, N, mode, seed, steps = task
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    res_json = CKPT_DIR / f"res_M{M}_N{N}_{mode}_s{seed}_{steps}.json"
    final_pt = CKPT_DIR / f"final_M{M}_N{N}_{mode}_s{seed}_{steps}.pt"

    if res_json.exists() and (mode != "dynamic" or final_pt.exists()):
        cached = json.loads(res_json.read_text(encoding="utf-8"))
        return cached

    t0 = time.time()
    # Exact verbatim reproduction of switch_budget.run()
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    net = sb.Switch(M, N, mode, seed)
    lr, bs = 5e-3, 256
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 10)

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
        M=M,
        N=N,
        mode=mode,
        seed=seed,
        acc=acc,
        covered=covered,
        static_ceiling=(half + 0.2 * (M - half)) / M,
        steps=steps,
    )
    elapsed = round(time.time() - t0, 2)
    fsync_save_state(final_pt, net.state_dict())

    traj = analyze_dynamic_trajectory(net, M, seed) if mode == "dynamic" else None
    out_obj = {"record": rec, "elapsed_sec": elapsed, "trajectory": traj}
    fsync_write_json(res_json, out_obj)
    return out_obj


def mean_sd(vals: List[float]) -> Dict[str, Any]:
    arr = np.array(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0,
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def set_keep_awake(enable: bool) -> None:
    del enable
    return


def safe_wilcoxon(diff: np.ndarray) -> float:
    if wilcoxon is None or np.allclose(diff, 0.0):
        return 1.0
    try:
        return float(wilcoxon(diff, alternative="two-sided").pvalue)
    except Exception:
        return float("nan")


def safe_corr(fn, a: List[float], b: List[float]) -> Tuple[float, float]:
    if fn is None or len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan"), float("nan")
    res = fn(a, b)
    return float(res.statistic), float(res.pvalue)


def main() -> None:
    set_keep_awake(True)
    try:
        _run_main()
    finally:
        set_keep_awake(False)


def _run_main() -> None:
    t0 = time.perf_counter()
    tasks = [(M, N, mode, s, steps) for (M, N, mode, steps) in CONDITIONS for s in SEEDS]
    print(f"=== Stage 1: switch_budget.py ({len(tasks)} runs, 10,000 steps, max_workers=2, threads=6) ===", flush=True)

    results_by_key: Dict[Tuple[int, int, str, int], Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        fut_to_task = {ex.submit(_worker_run_switch, t): t for t in tasks}
        pending = set(fut_to_task.keys())
        done_count = 0
        last_beat = time.time()

        while pending:
            # Poll with 60s timeout so parent prints regular heartbeats (prevents idle timeout)
            finished = set()
            for f in list(pending):
                if f.done():
                    finished.add(f)
            if not finished:
                time.sleep(2.0)
                if time.time() - last_beat >= 60.0:
                    print(
                        f"  [Stage 1 Heartbeat] {done_count}/{len(tasks)} done, elapsed={time.perf_counter()-t0:.0f}s",
                        flush=True,
                    )
                    last_beat = time.time()
                continue

            for f in finished:
                pending.remove(f)
                t = fut_to_task[f]
                res = f.result()
                r = res["record"]
                results_by_key[(r["M"], r["N"], r["mode"], r["seed"])] = res
                done_count += 1
                last_beat = time.time()
                print(
                    f"  [Stage 1 {done_count:2d}/{len(tasks)}] M={r['M']} N={r['N']:2d} {r['mode']:7s} s{r['seed']}: "
                    f"acc={r['acc']:.3f} cov={r['covered']:.3f} (ceil={r['static_ceiling']:.2f}) [{res['elapsed_sec']:.0f}s]",
                    flush=True,
                )

    # Write canonical 25-line switch_results.jsonl in exact specified order (both copies fsynced)
    jsonl_lines = []
    ordered_objs = []
    for (M, N, mode, steps) in CONDITIONS:
        for s in SEEDS:
            obj = results_by_key[(M, N, mode, s)]
            ordered_objs.append(obj)
            jsonl_lines.append(json.dumps(obj["record"]))
    jsonl_text = "\n".join(jsonl_lines) + "\n"

    jsonl_out = OUT_DIR / "switch_results.jsonl"
    jsonl_sonnet = SONNET_DIR / "switch_results.jsonl"
    fsync_write_text(jsonl_out, jsonl_text)
    fsync_write_text(jsonl_sonnet, jsonl_text)

    # Aggregate summary by condition + trajectory correlation analysis
    cond_summary = {}
    for (M, N, mode, steps) in CONDITIONS:
        key = f"M{M}_N{N}_{mode}"
        sub = [results_by_key[(M, N, mode, s)]["record"] for s in SEEDS]
        accs = [r["acc"] for r in sub]
        covs = [r["covered"] for r in sub]
        ceil = sub[0]["static_ceiling"]
        cond_summary[key] = {
            "M": M,
            "N": N,
            "mode": mode,
            "steps": steps,
            "static_ceiling": ceil,
            "acc": mean_sd(accs),
            "covered": mean_sd(covs),
            "n_beats_ceiling": int(sum(1 for a in accs if a > ceil + 0.01)),
            "n_ge_095": int(sum(1 for a in accs if a >= 0.95)),
            "records": sub,
        }

    # Dynamic vs Static paired Wilcoxon at M=4, N=4
    d44 = [results_by_key[(4, 4, "dynamic", s)]["record"]["acc"] for s in SEEDS]
    s44 = [results_by_key[(4, 4, "static", s)]["record"]["acc"] for s in SEEDS]
    dyn_vs_stat_m4 = {
        "delta_mean": float(np.mean(np.array(d44) - np.array(s44))),
        "n_wins": int(sum(1 for a, b in zip(d44, s44) if a > b)),
        "p_value": safe_wilcoxon(np.array(d44) - np.array(s44)),
    }

    # Trajectory correlation diagnostics for dynamic M=4,N=4 and M=8,N=8
    traj_summary = {}
    for (M, N) in ((4, 4), (8, 8)):
        t_list = [results_by_key[(M, N, "dynamic", s)]["trajectory"] for s in SEEDS]
        dists, accs_c, covs_c = [], [], []
        for tr in t_list:
            for pc in tr["per_context"]:
                dists.append(pc["port_dist"])
                accs_c.append(pc["acc"])
                covs_c.append(pc["covered"])
        sr_acc_rho, sr_acc_p = safe_corr(spearmanr, dists, accs_c)
        pr_acc_r, pr_acc_p = safe_corr(pearsonr, dists, accs_c)
        sr_cov_rho, sr_cov_p = safe_corr(spearmanr, dists, covs_c)
        pr_cov_r, pr_cov_p = safe_corr(pearsonr, dists, covs_c)

        close_acc = [a for d, a in zip(dists, accs_c) if d < 1.2]
        far_acc = [a for d, a in zip(dists, accs_c) if d >= 1.6]
        close_cov = [c_v for d, c_v in zip(dists, covs_c) if d < 1.2]
        far_cov = [c_v for d, c_v in zip(dists, covs_c) if d >= 1.6]

        per_step_agg = []
        for t_idx in range(sb.T):
            per_step_agg.append({
                "t": t_idx,
                "visit_either": round(float(np.mean([tr["per_step"][t_idx]["visit_either"] for tr in t_list])), 4),
                "cum_both_covered": round(float(np.mean([tr["per_step"][t_idx]["cum_both_covered"] for tr in t_list])), 4),
                "mean_origin_dist": round(float(np.mean([tr["per_step"][t_idx]["mean_origin_dist"] for tr in t_list])), 4),
                "min_origin_dist": round(float(np.mean([tr["per_step"][t_idx]["min_origin_dist"] for tr in t_list])), 4),
            })

        traj_summary[f"M{M}_N{N}_dynamic"] = {
            "n_context_pairs": len(dists),
            "spearman_dist_vs_acc": {"rho": sr_acc_rho, "p": sr_acc_p},
            "pearson_dist_vs_acc": {"r": pr_acc_r, "p": pr_acc_p},
            "spearman_dist_vs_cov": {"rho": sr_cov_rho, "p": sr_cov_p},
            "pearson_dist_vs_cov": {"r": pr_cov_r, "p": pr_cov_p},
            "close_lt12_acc": mean_sd(close_acc) if close_acc else {"n": 0, "mean": float("nan"), "sd": float("nan")},
            "far_ge16_acc": mean_sd(far_acc) if far_acc else {"n": 0, "mean": float("nan"), "sd": float("nan")},
            "close_lt12_cov": mean_sd(close_cov) if close_cov else {"n": 0, "mean": float("nan"), "sd": float("nan")},
            "far_ge16_cov": mean_sd(far_cov) if far_cov else {"n": 0, "mean": float("nan"), "sd": float("nan")},
            "final_origin_dist_mean": mean_sd([tr["final_origin_dist_mean"] for tr in t_list]),
            "final_origin_dist_min": mean_sd([tr["final_origin_dist_min"] for tr in t_list]),
            "per_step_agg": per_step_agg,
            "per_seed": t_list,
        }

    payload = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "condition_summary": cond_summary,
        "dynamic_vs_static_M4_N4": dyn_vs_stat_m4,
        "trajectory_diagnostics": traj_summary,
    }
    fsync_write_json(OUT_DIR / "stage1_switch_results.json", payload)
    print(f"=== Stage 1 COMPLETED in {payload['elapsed_sec']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
