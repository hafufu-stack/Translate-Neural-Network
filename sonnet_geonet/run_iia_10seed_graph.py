"""
Pre-registered 10-seed (110-119) + 3-seed reproducibility (100-102) IIA benchmark
and coupling-matrix (K) graph-partition evaluation for Exp 83B Bridge GeoNet.

Strictly preserves sonnet_geonet/iia_bridge.py's exact CPU training, RNG stream,
forward pass, IIA protocol, best_assignment, and boundary_r2, while adding:
  - spectral_K : Port-free spectral clustering on internal coupling W only
  - k_flow_out : Output-anchored multi-hop graph conduction partition using W & Kout only
  - boundary_r2 across voronoi, allport, and k_flow_out
  - Paired Wilcoxon signed-rank tests (scipy.stats.wilcoxon with exact fallback)
  - Both all-10-seed and solved-gate (min_acc >= 0.95) aggregations
  - Disk-flushed + os.fsync() JSON & Markdown reports in sonnet_geonet/results_10seed/
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import math
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    from scipy.stats import wilcoxon as scipy_wilcoxon
except Exception:
    scipy_wilcoxon = None


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_REPO = SCRIPT_DIR.parent
DEFAULT_OUT_DIR = SCRIPT_DIR / "results_10seed"

METHODS: Tuple[str, ...] = (
    "voronoi",
    "allport",
    "kmeans",
    "random",
    "spectral_K",
    "k_flow_out",
)

WILCOXON_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("voronoi", "random"),
    ("allport", "voronoi"),
    ("spectral_K", "kmeans"),
    ("spectral_K", "random"),
    ("k_flow_out", "voronoi"),
)


def fsync_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text and force flush + os.fsync to disk."""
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


# ---------------------------------------------------------------------
# Exact copies of sonnet_geonet/iia_bridge.py core routines (CPU-only)
# ---------------------------------------------------------------------

def train(net, x, y, steps, sqdist_fn, batch=128, lam=0.03):
    """Exact copy of iia_bridge.py train() preserving identical RNG stream on CPU."""
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3)
    for step in range(steps):
        idx = torch.randint(len(x), (batch,))
        logits = net(x[idx])
        ce = sum(F.cross_entropy(logits[:, t], y[idx, t]) for t in range(3))
        K = net.couplings()[0]
        d = (sqdist_fn(net.pos, net.pos) + 1e-9).sqrt()
        repel = (F.relu(net.r_min - d).triu(1) ** 2).sum() / net.N
        ramp = min(1.0, max(0.0, (step - steps * 0.2) / (steps * 0.4)))
        loss = ce + lam * ramp * K.sum() / net.N + repel
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
        with torch.no_grad():
            for q in (net.pos, net.qin, net.qout):
                q.clamp_(-net.box, net.box)


@torch.no_grad()
def run(net, x, mask=None, source_states=None):
    """Exact copy of iia_bridge.py run()."""
    B = x.shape[0]
    K, Kin, Kout = net.couplings()
    port = torch.stack([net.emb[i][x[:, i]] for i in range(net.n_in)], 1)
    u = torch.einsum("ik,bkd->bid", Kin / (Kin.sum(0, keepdim=True) + 1e-6), port) * float(net.n_in)
    h = torch.zeros(B, net.N, net.D)
    states = []
    for t in range(net.T_MP):
        m = torch.einsum("ij,bjd->bid", K, net.msg(h)) / 2.0
        h = net.cell(
            torch.cat([m, u], -1).reshape(B * net.N, 2 * net.D),
            h.reshape(B * net.N, net.D),
        ).reshape(B, net.N, net.D)
        if mask is not None:
            h = torch.where(mask[None, :, None], source_states[t], h)
        states.append(h)
    r = torch.einsum("ti,bid->btd", Kout / (Kout.sum(1, keepdim=True) + 1e-6), h) * 3.0
    return torch.einsum("btd,tdp->btp", r, net.head) + net.bias, states


@torch.no_grad()
def iia(net, x, y, regions, n_pairs=2000, seed=0):
    """Exact copy of iia_bridge.py iia()."""
    g = torch.Generator().manual_seed(seed)
    base = torch.randint(len(x), (n_pairs,), generator=g)
    src = torch.randint(len(x), (n_pairs,), generator=g)
    _, src_states = run(net, x[src])
    ya, yb, yc = y.T
    out = []
    for role, mask in enumerate(regions):
        pred = run(net, x[base], mask, src_states)[0].argmax(-1)
        if role == 0:
            want = torch.stack([ya[src], yb[base], (ya[src] + yb[base]) % 5], 1)
        elif role == 1:
            want = torch.stack([ya[base], yb[src], (ya[base] + yb[src]) % 5], 1)
        else:
            want = torch.stack([ya[base], yb[base], yc[src]], 1)
        informative = want[:, 2] != yc[base]
        out.append((pred[informative] == want[informative]).all(1).float().mean().item())
    return out


def best_assignment(net, x, y, groups) -> Tuple[List[float], List[int]]:
    """Exact iia_bridge.py best_assignment (6 permutations, best sum), also returning winning permutation."""
    table = {}
    for g_idx in range(3):
        scores = iia(net, x, y, [groups[g_idx]] * 3)
        for role in range(3):
            table[(g_idx, role)] = scores[role]
    best_perm = max(
        itertools.permutations(range(3)),
        key=lambda p: sum(table[(p[r], r)] for r in range(3)),
    )
    return [table[(best_perm[r], r)] for r in range(3)], list(best_perm)


@torch.no_grad()
def boundary_r2(net, x, mask, labels) -> float:
    """Exact iia_bridge.py boundary_r2 with empty-region NaN guard."""
    if int(mask.sum().item()) == 0 or int((~mask).sum().item()) == 0:
        return float("nan")
    K = net.couplings()[0]
    _, states = run(net, x)
    out = torch.cat(
        [torch.einsum("ij,bjd->bid", K[~mask][:, mask], net.msg(h[:, mask])).flatten(1) for h in states],
        1,
    )
    total = ((out - out.mean(0)) ** 2).sum()
    if float(total.item()) <= 1e-18:
        return float("nan")
    within = sum(((out[labels == c] - out[labels == c].mean(0)) ** 2).sum() for c in labels.unique())
    return 1.0 - (within / total).item()


# ---------------------------------------------------------------------
# New Graph-Based Partitions (Methods 5 & 6)
# ---------------------------------------------------------------------

@torch.no_grad()
def spectral_partition_K(
    K: torch.Tensor,
    k: int = 3,
    n_starts: int = 32,
    max_iter: int = 100,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Method 5: Port-free spectral clustering strictly from internal coupling K only.
    Uses ZERO pos, qin, qout, Kin, or Kout.
    """
    K_det = K.detach().float()
    W = 0.5 * (K_det + K_det.T)
    W.fill_diagonal_(0.0)
    W.clamp_(min=0.0)
    N = W.shape[0]
    d = W.sum(1)
    inv_sqrt_d = (d + 1e-8).rsqrt()
    L_sym = torch.eye(N, dtype=W.dtype) - (inv_sqrt_d[:, None] * W * inv_sqrt_d[None, :])
    L_sym = 0.5 * (L_sym + L_sym.T)

    eigvals, eigvecs = torch.linalg.eigh(L_sym)
    U = eigvecs[:, :k]
    U_norm = U / (U.norm(dim=1, keepdim=True) + 1e-12)

    best_sse: Optional[float] = None
    best_labels: Optional[torch.Tensor] = None
    valid_starts = 0
    best_start_seed = -1

    for s in range(n_starts):
        g = torch.Generator().manual_seed(s)
        perm = torch.randperm(N, generator=g)
        centers = U_norm[perm[:k]].clone()
        labels = torch.full((N,), -1, dtype=torch.long)
        has_empty = False
        for _ in range(max_iter):
            new_labels = torch.cdist(U_norm, centers).argmin(1)
            counts = torch.bincount(new_labels, minlength=k)
            if int((counts == 0).sum().item()) > 0:
                has_empty = True
                break
            if torch.equal(new_labels, labels):
                break
            labels = new_labels
            for j in range(k):
                centers[j] = U_norm[labels == j].mean(0)
        if has_empty:
            continue
        if int((torch.bincount(labels, minlength=k) == 0).sum().item()) > 0:
            continue
        for j in range(k):
            centers[j] = U_norm[labels == j].mean(0)
        sse = float(((U_norm - centers[labels]) ** 2).sum().item())
        valid_starts += 1
        if best_sse is None or sse < best_sse:
            best_sse = sse
            best_labels = labels.clone()
            best_start_seed = s

    if best_labels is None:
        raise RuntimeError("All 32 spectral_K k-means starts produced an empty cluster.")

    meta = {
        "eigvals_top6": [round(float(v), 6) for v in eigvals[:6].tolist()],
        "valid_starts": valid_starts,
        "best_start_seed": best_start_seed,
        "best_sse": round(float(best_sse), 6),
    }
    return best_labels, meta


@torch.no_grad()
def k_flow_out_partition(
    K: torch.Tensor,
    Kout: torch.Tensor,
    t_mp: int,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Method 6: Output-anchored multi-hop graph conduction using ONLY W (from K) and Kout.
    Uses ZERO qin, Kin, pos, or human circuit label map [0,0,1,1,0,1,2].
    Direct role assignment [A, B, C] = F.argmax(0) without best_assignment permutation search.
    """
    K_det = K.detach().float()
    W = 0.5 * (K_det + K_det.T)
    W.fill_diagonal_(0.0)
    W.clamp_(min=0.0)

    P = W / (W.sum(1, keepdim=True) + 1e-8)
    Kout_f = Kout.detach().float()
    Kout_norm = Kout_f / (Kout_f.sum(1, keepdim=True) + 1e-6)  # (3, N)

    F_mat = torch.zeros_like(Kout_norm)
    for t in range(t_mp):
        F_mat = F_mat + (Kout_norm @ torch.linalg.matrix_power(P, t))
    F_mat = F_mat / (F_mat.sum(1, keepdim=True) + 1e-8)
    roles = F_mat.argmax(0)

    # Margin diagnostics (top1 - top2)
    top2 = torch.topk(F_mat, k=2, dim=0).values
    mean_margin = float((top2[0] - top2[1]).mean().item())
    return roles, {"mean_top1_top2_margin": round(mean_margin, 6)}


def partition_agreement(a: torch.Tensor, b: torch.Tensor, best_perm: bool = False) -> float:
    """Element-wise agreement fraction between two 3-way partitions."""
    a_np = a.detach().cpu().numpy()
    b_np = b.detach().cpu().numpy()
    if not best_perm:
        return float(np.mean(a_np == b_np))
    best = 0.0
    for perm in itertools.permutations(range(3)):
        mapped = np.array([perm[int(v)] for v in a_np])
        acc = float(np.mean(mapped == b_np))
        if acc > best:
            best = acc
    return best


# ---------------------------------------------------------------------
# Statistics Helpers
# ---------------------------------------------------------------------

def mean_sd(vals: Sequence[float]) -> Dict[str, Any]:
    clean = [float(v) for v in vals if not math.isnan(float(v))]
    n = len(clean)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "sd": float("nan"), "median": float("nan"), "min": float("nan"), "max": float("nan")}
    arr = np.array(clean, dtype=np.float64)
    return {
        "n": n,
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if n >= 2 else 0.0,
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def paired_wilcoxon(x_vals: Sequence[float], y_vals: Sequence[float]) -> Dict[str, Any]:
    """Paired two-sided Wilcoxon signed-rank test (x - y) using scipy.stats.wilcoxon."""
    x = np.array(x_vals, dtype=np.float64)
    y = np.array(y_vals, dtype=np.float64)
    diff = x - y
    n = int(len(diff))
    n_pos = int(np.sum(diff > 1e-12))
    n_neg = int(np.sum(diff < -1e-12))
    n_zero = n - n_pos - n_neg
    delta_mean = float(np.mean(diff)) if n > 0 else float("nan")
    delta_sd = float(np.std(diff, ddof=1)) if n >= 2 else 0.0

    if n == 0 or (n_pos == 0 and n_neg == 0):
        return {
            "n": n,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "n_zero": n_zero,
            "delta_mean": delta_mean,
            "delta_sd": delta_sd,
            "statistic": 0.0,
            "p_value": 1.0,
            "method": "all_zero_diff",
        }

    if scipy_wilcoxon is not None:
        # Exact distribution for small n when no ties/zeros; scipy auto-selects safely
        res = scipy_wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
        return {
            "n": n,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "n_zero": n_zero,
            "delta_mean": delta_mean,
            "delta_sd": delta_sd,
            "statistic": float(res.statistic),
            "p_value": float(res.pvalue),
            "method": "scipy.stats.wilcoxon",
        }

    # Exact fallback if scipy unavailable (exact sign test)
    m = n_pos + n_neg
    k = min(n_pos, n_neg)
    p = min(1.0, 2.0 * sum(math.comb(m, i) for i in range(k + 1)) / (2 ** m))
    return {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_zero": n_zero,
        "delta_mean": delta_mean,
        "delta_sd": delta_sd,
        "statistic": float(k),
        "p_value": float(p),
        "method": "exact_sign_test_fallback",
    }


def aggregate_subset(records: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "label": label,
        "n_seeds": len(records),
        "seeds": [r["seed"] for r in records],
        "acc": {
            role: mean_sd([r["acc"][idx] for r in records])
            for idx, role in enumerate(("A", "B", "C"))
        },
        "acc_min": mean_sd([r["min_acc"] for r in records]),
        "methods": {},
        "wilcoxon_macro": {},
        "wilcoxon_by_role": {},
        "boundary_r2": {},
    }

    for m in METHODS:
        role_stats = {
            role: mean_sd([r[m][idx] for r in records])
            for idx, role in enumerate(("A", "B", "C"))
        }
        macro_stats = mean_sd([r["macro_iia"][m] for r in records])
        size_stats = {
            role: mean_sd([r["sizes"][m][idx] for r in records])
            for idx, role in enumerate(("A", "B", "C"))
        }
        out["methods"][m] = {
            "A": role_stats["A"],
            "B": role_stats["B"],
            "C": role_stats["C"],
            "macro": macro_stats,
            "sizes": size_stats,
        }

    for m1, m2 in WILCOXON_PAIRS:
        key = f"{m1}_vs_{m2}"
        out["wilcoxon_macro"][key] = paired_wilcoxon(
            [r["macro_iia"][m1] for r in records],
            [r["macro_iia"][m2] for r in records],
        )
        out["wilcoxon_by_role"][key] = {
            role: paired_wilcoxon(
                [r[m1][idx] for r in records],
                [r[m2][idx] for r in records],
            )
            for idx, role in enumerate(("A", "B", "C"))
        }

    for part in ("voronoi", "allport", "k_flow_out"):
        out["boundary_r2"][part] = {
            "A_by_yA": mean_sd([r["boundary_all"][part]["A"][0] for r in records]),
            "A_by_a1a2": mean_sd([r["boundary_all"][part]["A"][1] for r in records]),
            "A_gap_raw_minus_y": mean_sd([
                r["boundary_all"][part]["A"][1] - r["boundary_all"][part]["A"][0]
                for r in records
            ]),
            "B_by_yB": mean_sd([r["boundary_all"][part]["B"][0] for r in records]),
            "B_by_b1b2": mean_sd([r["boundary_all"][part]["B"][1] for r in records]),
            "B_gap_raw_minus_y": mean_sd([
                r["boundary_all"][part]["B"][1] - r["boundary_all"][part]["B"][0]
                for r in records
            ]),
        }

    return out


# ---------------------------------------------------------------------
# Single-Seed Evaluation (Strict CPU Execution)
# ---------------------------------------------------------------------

def evaluate_seed(
    seed: int,
    steps: int,
    out_dir: Path,
    GeoNetMultiPort,
    make_data_83b,
    kmeans_nd,
    sqdist_fn,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    x, y = make_data_83b("bridge", seed)
    ckpt = out_dir / f"bridge_s{seed}.pt"
    net = GeoNetMultiPort(n_elem=48, d_hidden=20, t_mp=6, n_in=4, n_out=3)
    assert next(net.parameters()).device.type == "cpu", "Must run strictly on CPU!"

    loaded_ckpt = False
    if ckpt.exists():
        net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        loaded_ckpt = True
    else:
        train(net, x, y, steps, sqdist_fn)
        with open(ckpt, "wb") as f:
            torch.save(net.state_dict(), f)
            f.flush()
            os.fsync(f.fileno())

    with torch.no_grad():
        logits_run, _ = run(net, x)
        logits_fwd = net(x)
        max_fwd_diff = float((logits_run - logits_fwd).abs().max().item())
        assert torch.allclose(logits_run, logits_fwd, atol=1e-5), f"Forward mismatch: {max_fwd_diff}"

        acc = (logits_fwd.argmax(-1) == y).float().mean(0).tolist()
        min_acc = float(min(acc))
        solved_gate = bool(min_acc >= 0.95)

        pos = net.pos.detach()
        K, Kin, Kout = net.couplings()

        # 1. voronoi (output ports Euclidean)
        voronoi = torch.cdist(pos, net.qout).argmin(1)

        # 2. allport (input + output ports Euclidean + circuit role map)
        nearest = torch.cdist(pos, torch.cat([net.qin, net.qout])).argmin(1)
        allport = torch.tensor([0, 0, 1, 1, 0, 1, 2])[nearest]

        # 3. kmeans (3D pos only)
        km = kmeans_nd(pos, 3)

        # 5. spectral_K (internal K only, zero port info)
        spec_raw, spec_meta = spectral_partition_K(K, k=3, n_starts=32, max_iter=100)

        # 6. k_flow_out (W and Kout only, direct [A, B, C] without permutation search)
        kflow, kflow_meta = k_flow_out_partition(K, Kout, net.T_MP)

    # Evaluate IIA for all 6 methods
    iia_voronoi = iia(net, x, y, [voronoi == r for r in range(3)])
    iia_allport = iia(net, x, y, [allport == r for r in range(3)])
    iia_kmeans, km_perm = best_assignment(net, x, y, [km == r for r in range(3)])

    # 4. random (10 size-matched permutations of voronoi, seeds 100..109)
    rand_trials = []
    for k in range(10):
        perm = voronoi[torch.randperm(net.N, generator=torch.Generator().manual_seed(100 + k))]
        scores_k, _ = best_assignment(net, x, y, [perm == r for r in range(3)])
        rand_trials.append(scores_k)
    iia_random = [sum(c) / len(c) for c in zip(*rand_trials)]

    iia_spectral, spec_perm = best_assignment(net, x, y, [spec_raw == r for r in range(3)])
    iia_kflow = iia(net, x, y, [kflow == r for r in range(3)])

    # Sizes in [A, B, C] role order
    sizes = {
        "voronoi": [int((voronoi == r).sum().item()) for r in range(3)],
        "allport": [int((allport == r).sum().item()) for r in range(3)],
        "kmeans": [int((km == km_perm[r]).sum().item()) for r in range(3)],
        "random": [int((voronoi == r).sum().item()) for r in range(3)],
        "spectral_K": [int((spec_raw == spec_perm[r]).sum().item()) for r in range(3)],
        "k_flow_out": [int((kflow == r).sum().item()) for r in range(3)],
    }

    # boundary_r2 for voronoi, allport, and k_flow_out
    ya, yb = y[:, 0], y[:, 1]
    a_pair = x[:, 0] * 5 + x[:, 1]
    b_pair = x[:, 2] * 5 + x[:, 3]
    boundary_all = {}
    for pname, part in (("voronoi", voronoi), ("allport", allport), ("k_flow_out", kflow)):
        boundary_all[pname] = {
            "A": [boundary_r2(net, x, part == 0, ya), boundary_r2(net, x, part == 0, a_pair)],
            "B": [boundary_r2(net, x, part == 1, yb), boundary_r2(net, x, part == 1, b_pair)],
        }

    # Partition overlaps for mechanistic interpretation
    overlaps = {
        "k_flow_out_vs_voronoi_direct": round(partition_agreement(kflow, voronoi, best_perm=False), 4),
        "k_flow_out_vs_allport_direct": round(partition_agreement(kflow, allport, best_perm=False), 4),
        "voronoi_vs_allport_direct": round(partition_agreement(voronoi, allport, best_perm=False), 4),
        "spectral_K_vs_kmeans_perm": round(partition_agreement(spec_raw, km, best_perm=True), 4),
        "spectral_K_vs_voronoi_perm": round(partition_agreement(spec_raw, voronoi, best_perm=True), 4),
        "spectral_K_vs_allport_perm": round(partition_agreement(spec_raw, allport, best_perm=True), 4),
    }

    macro_iia = {
        "voronoi": float(sum(iia_voronoi) / 3.0),
        "allport": float(sum(iia_allport) / 3.0),
        "kmeans": float(sum(iia_kmeans) / 3.0),
        "random": float(sum(iia_random) / 3.0),
        "spectral_K": float(sum(iia_spectral) / 3.0),
        "k_flow_out": float(sum(iia_kflow) / 3.0),
    }

    elapsed = time.perf_counter() - t0
    rec: Dict[str, Any] = {
        "seed": seed,
        "steps": steps,
        "loaded_from_ckpt": loaded_ckpt,
        "elapsed_sec": round(elapsed, 2),
        "max_fwd_diff": max_fwd_diff,
        "acc": acc,
        "min_acc": min_acc,
        "solved_gate": solved_gate,
        "voronoi": iia_voronoi,
        "allport": iia_allport,
        "kmeans": iia_kmeans,
        "random": iia_random,
        "spectral_K": iia_spectral,
        "k_flow_out": iia_kflow,
        "macro_iia": macro_iia,
        "sizes": sizes,
        "permutations": {
            "kmeans_to_ABC": km_perm,
            "spectral_K_to_ABC": spec_perm,
        },
        "boundary": boundary_all["voronoi"],  # exact key parity with iia_bridge.py
        "boundary_all": boundary_all,
        "spectral_meta": spec_meta,
        "kflow_meta": kflow_meta,
        "overlaps": overlaps,
    }

    fsync_write_json(out_dir / f"iia_s{seed}.json", rec)

    def fmt3(v: Sequence[float]) -> str:
        return "/".join(f"{a:.2f}" for a in v)

    print(
        f"[seed {seed}] ({elapsed:.1f}s) acc={fmt3(acc)} (solved={solved_gate}) | "
        f"Macro IIA: vor={macro_iia['voronoi']:.3f} allp={macro_iia['allport']:.3f} "
        f"km={macro_iia['kmeans']:.3f} rnd={macro_iia['random']:.3f} "
        f"specK={macro_iia['spectral_K']:.3f} kflow={macro_iia['k_flow_out']:.3f}",
        flush=True,
    )
    return rec


# ---------------------------------------------------------------------
# Markdown Report Generator
# ---------------------------------------------------------------------

def fmt_ms(stat: Dict[str, Any]) -> str:
    if stat["n"] == 0 or math.isnan(stat["mean"]):
        return "N/A"
    return f"{stat['mean']:.3f} ± {stat['sd']:.3f}"


def fmt_p(p: float) -> str:
    if math.isnan(p):
        return "N/A"
    if p < 0.0001:
        return f"{p:.2e}"
    return f"{p:.4f}"


def build_markdown_report(summary: Dict[str, Any]) -> str:
    lines: List[str] = []
    repro = summary["repro_records"]
    new_recs = summary["new_records"]
    agg_all = summary["stats_new_all10"]
    agg_solved = summary["stats_new_solved"]
    unsolved = summary["unsolved_new_seeds"]
    repro_check = summary.get("repro_verification", {})

    lines.append("# Exp 83B Bridge Circuit: Pre-Registered 10-Seed IIA & Coupling-Graph (`K`) Partition Report")
    lines.append("")
    lines.append(f"- **Generated**: {summary['metadata']['generated_at']}")
    lines.append(f"- **Device / Runtime**: CPU-only (`torch {summary['metadata']['torch_version']}`, `threads={summary['metadata']['torch_num_threads']}`, `steps={summary['metadata']['steps']}`, `N=48, D=20, T_MP=6`)")
    lines.append(f"- **Reproducibility Seeds**: `{summary['metadata']['repro_seeds']}`")
    lines.append(f"- **Pre-Registered New Seeds**: `{summary['metadata']['new_seeds']}`")
    lines.append(f"- **Solved Gate (`min(acc_A, acc_B, acc_C) >= 0.95`)**: `{agg_solved['n_seeds']} / {agg_all['n_seeds']}` passed")
    if unsolved:
        u_str = ", ".join(
            f"seed {u['seed']} (acc={u['acc'][0]:.3f}/{u['acc'][1]:.3f}/{u['acc'][2]:.3f}, min={u['min_acc']:.3f})"
            for u in unsolved
        )
        lines.append(f"- **Unsolved New Seeds (< 0.95)**: {u_str}")
    else:
        lines.append("- **Unsolved New Seeds (< 0.95)**: None (10/10 solved)")
    lines.append("")

    # Section 1: Reproducibility check
    lines.append("## 1. Reproducibility Verification (`seeds 100–102`)")
    lines.append("")
    if repro_check and repro_check.get("reference_compared"):
        lines.append(
            f"Compared against untouched `sonnet_geonet/iia_bridge.py` reference run: "
            f"**max_abs_diff = `{repro_check['max_abs_diff']:.2e}`** "
            f"(all_exact_match = `{repro_check['all_exact_match']}` across `acc`, `voronoi`, `allport`, `kmeans`, `random`, and `boundary`)."
        )
        lines.append("")
    lines.append("| Seed | Acc (A/B/C) | voronoi (A/B/C, Macro) | allport (A/B/C, Macro) | kmeans (A/B/C, Macro) | random (A/B/C, Macro) | spectral_K (A/B/C, Macro) | k_flow_out (A/B/C, Macro) |")
    lines.append("|---:|---|---|---|---|---|---|---|")
    for r in repro:
        def cell(m: str) -> str:
            v = r[m]
            return f"{v[0]:.2f}/{v[1]:.2f}/{v[2]:.2f} (**{r['macro_iia'][m]:.3f}**)"
        acc_s = f"{r['acc'][0]:.2f}/{r['acc'][1]:.2f}/{r['acc'][2]:.2f}"
        lines.append(
            f"| {r['seed']} | {acc_s} | {cell('voronoi')} | {cell('allport')} | {cell('kmeans')} | "
            f"{cell('random')} | {cell('spectral_K')} | {cell('k_flow_out')} |"
        )
    lines.append("")

    # Section 2: Per-seed table for 110..119
    lines.append("## 2. Pre-Registered New 10 Seeds (`110–119`) Per-Seed Results")
    lines.append("")
    lines.append("| Seed | Acc (A/B/C) | Gate | voronoi (A/B/C, Macro) | allport (A/B/C, Macro) | kmeans (A/B/C, Macro) | random (A/B/C, Macro) | spectral_K (A/B/C, Macro) | k_flow_out (A/B/C, Macro) |")
    lines.append("|---:|---|:---:|---|---|---|---|---|---|")
    for r in new_recs:
        def cell(m: str) -> str:
            v = r[m]
            return f"{v[0]:.2f}/{v[1]:.2f}/{v[2]:.2f} (**{r['macro_iia'][m]:.3f}**)"
        acc_s = f"{r['acc'][0]:.2f}/{r['acc'][1]:.2f}/{r['acc'][2]:.2f}"
        gate_s = "PASS" if r["solved_gate"] else "FAIL"
        lines.append(
            f"| {r['seed']} | {acc_s} | {gate_s} | {cell('voronoi')} | {cell('allport')} | {cell('kmeans')} | "
            f"{cell('random')} | {cell('spectral_K')} | {cell('k_flow_out')} |"
        )
    lines.append("")

    # Sizes table for 110..119
    lines.append("### Region Sizes `[nA, nB, nC]` (`seeds 110–119`)")
    lines.append("")
    lines.append("| Seed | voronoi | allport | kmeans (matched) | spectral_K (matched) | k_flow_out | Overlap kflow==vor | Overlap kflow==allp | Overlap specK==km |")
    lines.append("|---:|---|---|---|---|---|---:|---:|---:|")
    for r in new_recs:
        def sz(m: str) -> str:
            s = r["sizes"][m]
            return f"{s[0]}/{s[1]}/{s[2]}"
        ov = r["overlaps"]
        lines.append(
            f"| {r['seed']} | {sz('voronoi')} | {sz('allport')} | {sz('kmeans')} | {sz('spectral_K')} | {sz('k_flow_out')} | "
            f"{ov['k_flow_out_vs_voronoi_direct']:.2f} | {ov['k_flow_out_vs_allport_direct']:.2f} | {ov['spectral_K_vs_kmeans_perm']:.2f} |"
        )
    lines.append("")

    # Section 3: Aggregate statistical tables (All 10 & Solved Gate)
    def append_agg_block(title: str, agg: Dict[str, Any]) -> None:
        lines.append(f"## {title} (`n = {agg['n_seeds']}`)")
        lines.append("")
        lines.append("### 3A. Method-wise IIA (`Mean ± SD`, sample SD `ddof=1`)")
        lines.append("")
        lines.append("| Method | Uses Ports / Labels | Role A | Role B | Role C | Macro IIA (A/B/C Mean) | Avg Sizes (A/B/C) |")
        lines.append("|---|---|---:|---:|---:|---:|---|")
        method_desc = {
            "voronoi": "`qout` only (direct)",
            "allport": "`qin+qout` + circuit map (direct)",
            "kmeans": "`pos` only (best 6-perm)",
            "random": "size-matched perm (best 6-perm)",
            "spectral_K": "`K` only, zero ports (best 6-perm)",
            "k_flow_out": "`W` + `Kout` only (direct)",
        }
        for m in METHODS:
            ms = agg["methods"][m]
            sz_m = ms["sizes"]
            sz_str = f"{sz_m['A']['mean']:.1f} / {sz_m['B']['mean']:.1f} / {sz_m['C']['mean']:.1f}"
            lines.append(
                f"| `{m}` | {method_desc[m]} | {fmt_ms(ms['A'])} | {fmt_ms(ms['B'])} | {fmt_ms(ms['C'])} | "
                f"**{fmt_ms(ms['macro'])}** | {sz_str} |"
            )
        lines.append("")

        lines.append("### 3B. Paired Wilcoxon Signed-Rank Tests (Two-Sided)")
        lines.append("")
        lines.append("| Comparison (`X vs Y`) | Macro Δ (`X - Y`, Mean ± SD) | Wins (`X>Y / X<Y / =`) | Macro Wilcoxon `p` | Role A `p` (Δ) | Role B `p` (Δ) | Role C `p` (Δ) |")
        lines.append("|---|---:|:---:|---:|---:|---:|---:|")
        for m1, m2 in WILCOXON_PAIRS:
            key = f"{m1}_vs_{m2}"
            wm = agg["wilcoxon_macro"][key]
            wr = agg["wilcoxon_by_role"][key]
            wins = f"{wm['n_pos']} / {wm['n_neg']} / {wm['n_zero']}"
            lines.append(
                f"| `{m1}` vs `{m2}` | {wm['delta_mean']:+.3f} ± {wm['delta_sd']:.3f} | {wins} | **{fmt_p(wm['p_value'])}** | "
                f"{fmt_p(wr['A']['p_value'])} ({wr['A']['delta_mean']:+.3f}) | "
                f"{fmt_p(wr['B']['p_value'])} ({wr['B']['delta_mean']:+.3f}) | "
                f"{fmt_p(wr['C']['p_value'])} ({wr['C']['delta_mean']:+.3f}) |"
            )
        lines.append("")

        lines.append("### 3C. Boundary Signal $R^2$ Comparison (`voronoi`, `allport`, `k_flow_out`)")
        lines.append("")
        lines.append("| Partition | Region A by `yA` | Region A by `(a1,a2)` | A Gap `(a1,a2)-yA` | Region B by `yB` | Region B by `(b1,b2)` | B Gap `(b1,b2)-yB` |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for part in ("voronoi", "allport", "k_flow_out"):
            br = agg["boundary_r2"][part]
            lines.append(
                f"| `{part}` | {fmt_ms(br['A_by_yA'])} | {fmt_ms(br['A_by_a1a2'])} | {fmt_ms(br['A_gap_raw_minus_y'])} | "
                f"{fmt_ms(br['B_by_yB'])} | {fmt_ms(br['B_by_b1b2'])} | {fmt_ms(br['B_gap_raw_minus_y'])} |"
            )
        lines.append("")

    append_agg_block("3. Statistical Summary — All 10 New Seeds (No Exclusions)", agg_all)
    if agg_solved["n_seeds"] == agg_all["n_seeds"]:
        lines.append("## 4. Statistical Summary — Solved-Gate Subset (`min_acc >= 0.95`)")
        lines.append("")
        lines.append(f"All 10 pre-registered new seeds (`110–119`) passed `min(acc_A, acc_B, acc_C) >= 0.95` (`n = 10/10`), so the solved-gate subset is identical to the all-10-seed summary in Section 3.")
        lines.append("")
    else:
        append_agg_block("4. Statistical Summary — Solved-Gate Subset (`min_acc >= 0.95`)", agg_solved)

    # Per-seed boundary_r2 table
    lines.append("## 5. Per-Seed Boundary Signal $R^2$ (`seeds 100–102` & `110–119`)")
    lines.append("")
    lines.append("| Seed | Group | voronoi A (`yA`/`a1,a2`) | voronoi B (`yB`/`b1,b2`) | allport A (`yA`/`a1,a2`) | allport B (`yB`/`b1,b2`) | k_flow_out A (`yA`/`a1,a2`) | k_flow_out B (`yB`/`b1,b2`) |")
    lines.append("|---:|:---:|---|---|---|---|---|---|")
    for grp, recs in (("repro", repro), ("new10", new_recs)):
        for r in recs:
            ba = r["boundary_all"]
            def bfmt(p: str, side: str) -> str:
                x0, x1 = ba[p][side]
                s0 = "NaN" if math.isnan(x0) else f"{x0:.3f}"
                s1 = "NaN" if math.isnan(x1) else f"{x1:.3f}"
                return f"{s0} / {s1}"
            lines.append(
                f"| {r['seed']} | {grp} | {bfmt('voronoi','A')} | {bfmt('voronoi','B')} | "
                f"{bfmt('allport','A')} | {bfmt('allport','B')} | {bfmt('k_flow_out','A')} | {bfmt('k_flow_out','B')} |"
            )
    lines.append("")

    # Section 6: Concise Japanese summary ready to paste to Sonnet
    ref_agg = agg_solved if agg_solved["n_seeds"] > 0 else agg_all
    m_all = agg_all["methods"]
    w_all = agg_all["wilcoxon_macro"]
    b_all = agg_all["boundary_r2"]
    lines.append("## 6. ソネット先生への報告用サマリー（日本語）")
    lines.append("")
    lines.append(f"- **実行条件**：`sonnet_geonet/iia_bridge.py` と完全同一の CPU 学習・乱数手順（`N=48, D=20, T_MP=6, steps=3500`）で、再現確認 3 seed（`100–102`）および事前確定の新規 10 seed（`110–119`）を実行しました。")
    if repro_check and repro_check.get("reference_compared"):
        lines.append(f"- **再現性検証（`100–102`）**：元スクリプト `iia_bridge.py` と `acc`・`voronoi`・`allport`・`kmeans`・`random`・`boundary` の全数値が一致しました（`max_abs_diff = {repro_check['max_abs_diff']:.2e}`）。")
    lines.append(f"- **課題収束ゲート（`min_acc >= 0.95`）**：新規 10 seed 中 **{agg_solved['n_seeds']}/10 seed** が通過しました" + (
        f"（未達：{', '.join(f'seed {u['seed']} [min={u['min_acc']:.3f}]' for u in unsolved)}）。"
        if unsolved else "（全10 seed 通過）。"
    ))
    lines.append("- **新規 10 seed（全10 seed 無除外）Macro IIA（3役割平均, `Mean ± SD`）**：")
    lines.append(f"  - `allport`（入出力口＋対応表）：**{fmt_ms(m_all['allport']['macro'])}**（A: {fmt_ms(m_all['allport']['A'])}, B: {fmt_ms(m_all['allport']['B'])}, C: {fmt_ms(m_all['allport']['C'])}）")
    lines.append(f"  - `voronoi`（出力口ユークリッド）：**{fmt_ms(m_all['voronoi']['macro'])}**（A: {fmt_ms(m_all['voronoi']['A'])}, B: {fmt_ms(m_all['voronoi']['B'])}, C: {fmt_ms(m_all['voronoi']['C'])}）")
    lines.append(f"  - `k_flow_out`（`W`＋`Kout` のみ・入力対応表なし・直接評価）：**{fmt_ms(m_all['k_flow_out']['macro'])}**（A: {fmt_ms(m_all['k_flow_out']['A'])}, B: {fmt_ms(m_all['k_flow_out']['B'])}, C: {fmt_ms(m_all['k_flow_out']['C'])}）")
    lines.append(f"  - `spectral_K`（`K` のみ・ポート情報完全ゼロ・6順列最大）：**{fmt_ms(m_all['spectral_K']['macro'])}**（A: {fmt_ms(m_all['spectral_K']['A'])}, B: {fmt_ms(m_all['spectral_K']['B'])}, C: {fmt_ms(m_all['spectral_K']['C'])}）")
    lines.append(f"  - `kmeans`（3D座標のみ・6順列最大）：**{fmt_ms(m_all['kmeans']['macro'])}**（A: {fmt_ms(m_all['kmeans']['A'])}, B: {fmt_ms(m_all['kmeans']['B'])}, C: {fmt_ms(m_all['kmeans']['C'])}）")
    lines.append(f"  - `random`（サイズ一致ランダム・6順列最大）：**{fmt_ms(m_all['random']['macro'])}**（A: {fmt_ms(m_all['random']['A'])}, B: {fmt_ms(m_all['random']['B'])}, C: {fmt_ms(m_all['random']['C'])}）")
    lines.append("- **主要ペア Wilcoxon 符号付順位検定（Macro IIA, 全10 seed）**：")
    for m1, m2 in WILCOXON_PAIRS:
        wm = w_all[f"{m1}_vs_{m2}"]
        lines.append(f"  - `{m1}` vs `{m2}`: Δ = `{wm['delta_mean']:+.3f} ± {wm['delta_sd']:.3f}`（{wm['n_pos']}/10勝）, `p = {fmt_p(wm['p_value'])}`")
    if agg_solved["n_seeds"] != agg_all["n_seeds"] and agg_solved["n_seeds"] > 0:
        ms_s = ref_agg["methods"]
        ws_s = ref_agg["wilcoxon_macro"]
        lines.append(f"- **課題解決ゲート通過 seed のみ（`n = {agg_solved['n_seeds']}`）Macro IIA**：")
        lines.append(
            f"  - `allport` {fmt_ms(ms_s['allport']['macro'])}, `voronoi` {fmt_ms(ms_s['voronoi']['macro'])}, "
            f"`k_flow_out` {fmt_ms(ms_s['k_flow_out']['macro'])}, `spectral_K` {fmt_ms(ms_s['spectral_K']['macro'])}, "
            f"`kmeans` {fmt_ms(ms_s['kmeans']['macro'])}, `random` {fmt_ms(ms_s['random']['macro'])}"
        )
        for m1, m2 in WILCOXON_PAIRS:
            wm = ws_s[f"{m1}_vs_{m2}"]
            lines.append(f"  - `{m1}` vs `{m2}`: Δ = `{wm['delta_mean']:+.3f}`, `p = {fmt_p(wm['p_value'])}`")
    lines.append("- **境界流出信号の説明分散比 `boundary_r2`（全10 seed 平均, `y` vs 入力ペア）**：")
    for part in ("voronoi", "allport", "k_flow_out"):
        br = b_all[part]
        lines.append(
            f"  - `{part}`: Region A `yA`={fmt_ms(br['A_by_yA'])} vs `(a1,a2)`={fmt_ms(br['A_by_a1a2'])} | "
            f"Region B `yB`={fmt_ms(br['B_by_yB'])} vs `(b1,b2)`={fmt_ms(br['B_by_b1b2'])}"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def compare_with_reference(repro_records: List[Dict[str, Any]], ref_dir: Optional[Path]) -> Dict[str, Any]:
    if ref_dir is None or not ref_dir.exists():
        return {"reference_compared": False}
    max_diff = 0.0
    per_seed = {}
    compared = 0
    for rec in repro_records:
        s = rec["seed"]
        rf = ref_dir / f"iia_s{s}.json"
        if not rf.exists():
            continue
        compared += 1
        ref = json.loads(rf.read_text(encoding="utf-8"))
        diffs = {}
        for k in ("acc", "voronoi", "allport", "kmeans", "random"):
            d = max(abs(float(a) - float(b)) for a, b in zip(rec[k], ref[k]))
            diffs[k] = d
            max_diff = max(max_diff, d)
        for side in ("A", "B"):
            d = max(abs(float(a) - float(b)) for a, b in zip(rec["boundary"][side], ref["boundary"][side]))
            diffs[f"boundary_{side}"] = d
            max_diff = max(max_diff, d)
        sizes_match = rec["sizes"]["voronoi"] == ref["sizes"]
        per_seed[str(s)] = {"diffs": diffs, "sizes_match": sizes_match}
    return {
        "reference_compared": compared == len(repro_records) and compared > 0,
        "n_compared": compared,
        "max_abs_diff": max_diff,
        "all_exact_match": bool(
            compared == len(repro_records)
            and max_diff <= 1e-6
            and all(v["sizes_match"] for v in per_seed.values())
        ),
        "per_seed": per_seed,
    }


def _worker_eval_seed(task: Tuple[int, int, str, str]) -> Dict[str, Any]:
    """Top-level picklable CPU worker for Windows spawn ProcessPoolExecutor."""
    seed, steps, repo_str, out_dir_str = task
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    from src.tnn_v18_whitebox.geonet_extended import GeoNetMultiPort, make_data_83b, kmeans_nd, sqdist
    return evaluate_seed(seed, steps, Path(out_dir_str), GeoNetMultiPort, make_data_83b, kmeans_nd, sqdist)


def run_seed_batch(
    seeds: Sequence[int],
    steps: int,
    repo_path: Path,
    out_dir: Path,
    workers: int,
) -> List[Dict[str, Any]]:
    tasks = [(int(s), int(steps), str(repo_path), str(out_dir)) for s in seeds]
    if workers <= 1 or len(tasks) <= 1:
        return [_worker_eval_seed(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=int(workers)) as ex:
        return list(ex.map(_worker_eval_seed, tasks))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(DEFAULT_REPO))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--repro-seeds", type=int, nargs="+", default=[100, 101, 102])
    ap.add_argument("--new-seeds", type=int, nargs="+", default=list(range(110, 120)))
    ap.add_argument("--steps", type=int, default=3500)
    ap.add_argument("--workers", type=int, default=1, help="Parallel independent CPU seed workers (preserves default torch threads)")
    ap.add_argument("--ref-dir", default="", help="Optional reference dir containing iia_s100..102.json from iia_bridge.py")
    args = ap.parse_args()

    repo_path = Path(args.repo).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(repo_path))

    print(
        f"=== IIA 10-Seed + Graph-Partition Verification (CPU-only) ===\n"
        f"repo={repo_path}\nout_dir={out_dir}\n"
        f"torch={torch.__version__} threads={torch.get_num_threads()} workers={args.workers} steps={args.steps}",
        flush=True,
    )

    t_all = time.perf_counter()
    repro_records = run_seed_batch(args.repro_seeds, args.steps, repo_path, out_dir, args.workers)
    ref_dir = Path(args.ref_dir).resolve() if args.ref_dir else None
    repro_verif = compare_with_reference(repro_records, ref_dir)
    if repro_verif.get("reference_compared"):
        print(
            f"=== Reproducibility Gate (100-102 vs iia_bridge.py): "
            f"max_abs_diff={repro_verif['max_abs_diff']:.2e}, exact={repro_verif['all_exact_match']} ===",
            flush=True,
        )
        assert repro_verif["all_exact_match"], f"Reproducibility mismatch: {repro_verif}"

    new_records = run_seed_batch(args.new_seeds, args.steps, repo_path, out_dir, args.workers)

    solved_new = [r for r in new_records if r["solved_gate"]]
    unsolved_new = [
        {"seed": r["seed"], "acc": r["acc"], "min_acc": r["min_acc"]}
        for r in new_records
        if not r["solved_gate"]
    ]

    summary: Dict[str, Any] = {
        "metadata": {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "repo": str(repo_path),
            "out_dir": str(out_dir),
            "device": "cpu",
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "torch_num_threads": int(torch.get_num_threads()),
            "scipy_available": scipy_wilcoxon is not None,
            "steps": int(args.steps),
            "repro_seeds": list(args.repro_seeds),
            "new_seeds": list(args.new_seeds),
            "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
        },
        "repro_verification": repro_verif,
        "unsolved_new_seeds": unsolved_new,
        "stats_repro": aggregate_subset(repro_records, "repro_100_102"),
        "stats_new_all10": aggregate_subset(new_records, "new_110_119_all10"),
        "stats_new_solved": aggregate_subset(solved_new, "new_110_119_solved_ge_0.95"),
        "repro_records": repro_records,
        "new_records": new_records,
    }

    json_path = out_dir / "summary_iia_10seed_graph.json"
    md_path = out_dir / "summary_iia_10seed_graph.md"

    fsync_write_json(json_path, summary)
    fsync_write_text(md_path, build_markdown_report(summary))

    print(
        f"=== COMPLETED in {summary['metadata']['total_elapsed_sec']:.1f}s ===\n"
        f"Saved & fsynced: {json_path} ({json_path.stat().st_size} B)\n"
        f"Saved & fsynced: {md_path} ({md_path.stat().st_size} B)\n"
        f"Solved new seeds: {len(solved_new)}/{len(new_records)} | "
        f"Repro exact match: {repro_verif.get('all_exact_match', 'not_compared')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
