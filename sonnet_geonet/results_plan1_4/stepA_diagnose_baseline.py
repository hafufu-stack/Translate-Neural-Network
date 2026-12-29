"""
Step A: Zero-retraining forensics & Plan 4 (coordinate-free, port-free functional clustering)
baseline on the existing 10 pre-registered checkpoints (sonnet_geonet/results_10seed/bridge_s110..119.pt).

Strictly read-only on results_10seed/; writes all outputs to sonnet_geonet/results_plan1_4/.
"""
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    from scipy.stats import wilcoxon as scipy_wilcoxon
except Exception:
    scipy_wilcoxon = None

OUT_DIR = Path(__file__).resolve().parent
SONNET_DIR = OUT_DIR.parent
REPO_DIR = SONNET_DIR.parent
BASE_DIR = SONNET_DIR / "results_10seed"
sys.path.insert(0, str(REPO_DIR))

from src.tnn_v18_whitebox.geonet_extended import GeoNetMultiPort, make_data_83b, kmeans_nd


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


@torch.no_grad()
def run_net(net, x, mask=None, source_states=None):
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
def iia_decomposed(net, x, y, regions, n_pairs=2000, seed=0) -> Dict[str, Any]:
    """
    Returns both joint IIA (exact match to iia_bridge.py) AND per-output decomposed match rates
    (outA, outB, outC) plus outC_stayed_base / self_stayed_base for failure-mode diagnosis.
    """
    g = torch.Generator().manual_seed(seed)
    base = torch.randint(len(x), (n_pairs,), generator=g)
    src = torch.randint(len(x), (n_pairs,), generator=g)
    _, src_states = run_net(net, x[src])
    ya, yb, yc = y.T

    joint = []
    per_role = {}
    role_names = ("A", "B", "C")
    for role, mask in enumerate(regions):
        pred = run_net(net, x[base], mask, src_states)[0].argmax(-1)
        if role == 0:
            want = torch.stack([ya[src], yb[base], (ya[src] + yb[base]) % 5], 1)
        elif role == 1:
            want = torch.stack([ya[base], yb[src], (ya[base] + yb[src]) % 5], 1)
        else:
            want = torch.stack([ya[base], yb[base], yc[src]], 1)
        inf = want[:, 2] != yc[base]
        p_inf = pred[inf]
        w_inf = want[inf]
        j_acc = float((p_inf == w_inf).all(1).float().mean().item())
        joint.append(j_acc)
        per_role[role_names[role]] = {
            "joint": j_acc,
            "outA_want": float((p_inf[:, 0] == w_inf[:, 0]).float().mean().item()),
            "outB_want": float((p_inf[:, 1] == w_inf[:, 1]).float().mean().item()),
            "outC_want": float((p_inf[:, 2] == w_inf[:, 2]).float().mean().item()),
            "outA_base": float((p_inf[:, 0] == ya[base][inf]).float().mean().item()),
            "outB_base": float((p_inf[:, 1] == yb[base][inf]).float().mean().item()),
            "outC_base": float((p_inf[:, 2] == yc[base][inf]).float().mean().item()),
        }
    return {"joint": joint, "macro": float(sum(joint) / 3.0), "per_role": per_role}


def best_assignment_decomposed(net, x, y, groups) -> Tuple[Dict[str, Any], List[int]]:
    """6-permutation best assignment maximizing joint Macro IIA (exact iia_bridge.py rule)."""
    table = {}
    for g_idx in range(3):
        dec = iia_decomposed(net, x, y, [groups[g_idx]] * 3)
        for role in range(3):
            table[(g_idx, role)] = dec["joint"][role]
    best_perm = list(
        max(
            itertools.permutations(range(3)),
            key=lambda p: sum(table[(p[r], r)] for r in range(3)),
        )
    )
    final_dec = iia_decomposed(net, x, y, [groups[best_perm[r]] for r in range(3)])
    return final_dec, best_perm


def adjusted_rand_index(a: np.ndarray, b: np.ndarray) -> float:
    """Exact closed-form Adjusted Rand Index (zero external dependency)."""
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    n = len(a)
    if n < 2:
        return 1.0
    ua = np.unique(a)
    ub = np.unique(b)
    cont = np.zeros((len(ua), len(ub)), dtype=np.int64)
    for i, va in enumerate(ua):
        for j, vb in enumerate(ub):
            cont[i, j] = int(np.sum((a == va) & (b == vb)))
    def comb2(v):
        return v * (v - 1) / 2.0
    sum_comb_c = float(comb2(cont).sum())
    sum_comb_a = float(comb2(cont.sum(axis=1)).sum())
    sum_comb_b = float(comb2(cont.sum(axis=0)).sum())
    tot = float(comb2(n))
    expected = (sum_comb_a * sum_comb_b) / max(tot, 1e-12)
    max_idx = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_idx - expected
    if abs(denom) < 1e-12:
        return 1.0 if abs(sum_comb_c - expected) < 1e-12 else 0.0
    return float((sum_comb_c - expected) / denom)


def perm_overlap(a: np.ndarray, b: np.ndarray) -> Tuple[float, List[int]]:
    best_acc = -1.0
    best_p = [0, 1, 2]
    for p in itertools.permutations(range(3)):
        mapped = np.array([p[int(v)] for v in a])
        acc = float(np.mean(mapped == b))
        if acc > best_acc:
            best_acc = acc
            best_p = list(p)
    return best_acc, best_p


@torch.no_grad()
def functional_cka_clustering(
    states: List[torch.Tensor],
    k: int = 3,
    n_starts: int = 32,
    max_iter: int = 100,
    steps_slice: slice = slice(None),
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Plan 4: Strictly coordinate-free, port-free, label-free functional clustering.
    Uses ONLY hidden state trajectories h(x) across all B=625 inputs.
    Computes exact linear CKA between every pair of elements (rotation/sign invariant),
    then applies normalized spectral clustering (k=3, 32 deterministic starts, no empty clusters).
    """
    # Stack selected MP steps: (B, N, T_sel * D)
    H_all = torch.cat(states[steps_slice], dim=-1).float()  # (B, N, F)
    B, N, Fdim = H_all.shape
    # Center across B inputs per element
    H_c = H_all - H_all.mean(dim=0, keepdim=True)  # (B, N, F)

    # Linear CKA(i, j) = ||H_i^T H_j||_F^2 / (||H_i^T H_i||_F * ||H_j^T H_j||_F)
    # Using H_n: (N, B, F)
    Hn = H_c.permute(1, 0, 2).contiguous()  # (N, B, F)
    # Compute pairwise cross-covariance Frobenius norms via batched matmul:
    # For each i, self_norm[i] = ||H_i^T H_i||_F
    gram_self = torch.einsum("nbf,nbg->nfg", Hn, Hn)  # (N, F, F)
    self_norm = torch.linalg.norm(gram_self.reshape(N, -1), dim=1)  # (N,)

    S = torch.zeros((N, N), dtype=torch.float32)
    for i in range(N):
        # Cross with all j >= i: (N-i, F, F)
        cross = torch.einsum("bf,mbg->mfg", Hn[i], Hn[i:])  # (N-i, F, F)
        num = (cross * cross).sum(dim=(1, 2))  # ||H_i^T H_j||_F^2
        denom = self_norm[i] * self_norm[i:] + 1e-12
        vals = num / denom
        S[i, i:] = vals
        S[i:, i] = vals

    W = 0.5 * (S + S.T)
    W.fill_diagonal_(0.0)
    W.clamp_(min=0.0)

    d = W.sum(1)
    inv_sqrt_d = (d + 1e-8).rsqrt()
    L_sym = torch.eye(N) - (inv_sqrt_d[:, None] * W * inv_sqrt_d[None, :])
    L_sym = 0.5 * (L_sym + L_sym.T)
    eigvals, eigvecs = torch.linalg.eigh(L_sym)
    U = eigvecs[:, :k]
    U_norm = U / (U.norm(dim=1, keepdim=True) + 1e-12)

    best_sse = None
    best_labels = None
    valid_starts = 0
    for s in range(n_starts):
        g = torch.Generator().manual_seed(s)
        perm = torch.randperm(N, generator=g)
        centers = U_norm[perm[:k]].clone()
        labels = torch.full((N,), -1, dtype=torch.long)
        empty = False
        for _ in range(max_iter):
            new_labels = torch.cdist(U_norm, centers).argmin(1)
            if int((torch.bincount(new_labels, minlength=k) == 0).sum().item()) > 0:
                empty = True
                break
            if torch.equal(new_labels, labels):
                break
            labels = new_labels
            for j in range(k):
                centers[j] = U_norm[labels == j].mean(0)
        if empty or int((torch.bincount(labels, minlength=k) == 0).sum().item()) > 0:
            continue
        for j in range(k):
            centers[j] = U_norm[labels == j].mean(0)
        sse = float(((U_norm - centers[labels]) ** 2).sum().item())
        valid_starts += 1
        if best_sse is None or sse < best_sse:
            best_sse = sse
            best_labels = labels.clone()
    if best_labels is None:
        best_labels = kmeans_nd(U_norm, k, n_init=32, max_iter=100)

    # Also compute a direct row-k-means on S (non-spectral sanity check)
    S_row = W / (W.norm(dim=1, keepdim=True) + 1e-12)
    row_km = kmeans_nd(S_row, k, n_init=32, max_iter=100)

    meta = {
        "eigvals_top6": [round(float(v), 5) for v in eigvals[:6].tolist()],
        "valid_starts": valid_starts,
        "mean_offdiag_cka": round(float(W.sum().item() / (N * (N - 1))), 5),
        "row_km_labels": row_km.tolist(),
    }
    return best_labels, meta


@torch.no_grad()
def inspect_physics(net, voronoi: torch.Tensor) -> Dict[str, Any]:
    K, Kin, Kout = net.couplings()
    pos = net.pos.detach()
    qin = net.qin.detach()
    qout = net.qout.detach()

    d_in_out = torch.cdist(qin, qout)  # (4, 3): rows [a1, a2, b1, b2], cols [A, B, C]
    d_out_out = torch.cdist(qout, qout)  # (3, 3)

    # Fraction of each input port's normalized Kin landing in Voronoi A, B, C
    kin_norm = Kin / (Kin.sum(0, keepdim=True) + 1e-6)  # (N, 4)
    in_to_vor = {}
    in_names = ("a1", "a2", "b1", "b2")
    for k_idx, nm in enumerate(in_names):
        in_to_vor[nm] = [round(float(kin_norm[voronoi == r, k_idx].sum().item()), 4) for r in range(3)]

    # Fraction of each output port's normalized Kout coming from Voronoi A, B, C
    kout_norm = Kout / (Kout.sum(1, keepdim=True) + 1e-6)  # (3, N)
    out_from_vor = {}
    out_names = ("A", "B", "C")
    for o_idx, nm in enumerate(out_names):
        out_from_vor[nm] = [round(float(kout_norm[o_idx, voronoi == r].sum().item()), 4) for r in range(3)]

    # Effective support size (perplexity = exp(entropy)) of Kin and Kout
    kin_ent = -(kin_norm * (kin_norm + 1e-12).log()).sum(0)
    kout_ent = -(kout_norm * (kout_norm + 1e-12).log()).sum(1)

    # Inter-region coupling mass in K
    k_reg = [[round(float(K[voronoi == r1][:, voronoi == r2].sum().item()), 3) for r2 in range(3)] for r1 in range(3)]

    return {
        "d_in_out": [[round(float(v), 3) for v in row] for row in d_in_out.tolist()],
        "d_out_AB_AC_BC": [
            round(float(d_out_out[0, 1].item()), 3),
            round(float(d_out_out[0, 2].item()), 3),
            round(float(d_out_out[1, 2].item()), 3),
        ],
        "in_to_vor_frac": in_to_vor,
        "out_from_vor_frac": out_from_vor,
        "kin_eff_n": [round(float(v), 2) for v in kin_ent.exp().tolist()],
        "kout_eff_n": [round(float(v), 2) for v in kout_ent.exp().tolist()],
        "K_sum_per_N": round(float(K.sum().item() / net.N), 4),
        "Kin_sum_per_in": round(float(Kin.sum().item() / net.n_in), 4),
        "Kout_sum_per_out": round(float(Kout.sum().item() / net.n_out), 4),
        "K_region_mass": k_reg,
    }


def main():
    t0 = time.perf_counter()
    seeds = list(range(110, 120))
    records = []

    print("=== Step A: Baseline Forensics + Plan 4 (Function-Only CKA Clustering) on seeds 110-119 ===")
    for seed in seeds:
        ckpt = BASE_DIR / f"bridge_s{seed}.pt"
        assert ckpt.exists(), f"Missing baseline checkpoint: {ckpt}"
        x, y = make_data_83b("bridge", seed)
        net = GeoNetMultiPort(n_elem=48, d_hidden=20, t_mp=6, n_in=4, n_out=3)
        net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))

        with torch.no_grad():
            logits, states = run_net(net, x)
            acc = (logits.argmax(-1) == y).float().mean(0).tolist()
            pos = net.pos.detach()
            vor = torch.cdist(pos, net.qout).argmin(1)
            nearest = torch.cdist(pos, torch.cat([net.qin, net.qout])).argmin(1)
            allp = torch.tensor([0, 0, 1, 1, 0, 1, 2])[nearest]

        # Decomposed IIA for voronoi & allport
        dec_vor = iia_decomposed(net, x, y, [vor == r for r in range(3)])
        dec_allp = iia_decomposed(net, x, y, [allp == r for r in range(3)])

        # Plan 4: Pure function CKA clustering (all MP steps, zero pos/ports/labels)
        func_labels, func_meta = functional_cka_clustering(states, k=3, n_starts=32)
        dec_func, func_perm = best_assignment_decomposed(net, x, y, [func_labels == r for r in range(3)])

        # Also late-step CKA (t=2..5) diagnostic
        func_late, _ = functional_cka_clustering(states, k=3, n_starts=32, steps_slice=slice(2, None))
        dec_func_late, _ = best_assignment_decomposed(net, x, y, [func_late == r for r in range(3)])

        # Row-kmeans on CKA
        row_km = torch.tensor(func_meta["row_km_labels"], dtype=torch.long)
        dec_rowkm, _ = best_assignment_decomposed(net, x, y, [row_km == r for r in range(3)])

        # Shape-Function alignment (voronoi & allport vs func_labels)
        vor_np = vor.numpy()
        allp_np = allp.numpy()
        func_np = func_labels.numpy()
        ov_vor, _ = perm_overlap(func_np, vor_np)
        ari_vor = adjusted_rand_index(func_np, vor_np)
        ov_allp, _ = perm_overlap(func_np, allp_np)
        ari_allp = adjusted_rand_index(func_np, allp_np)

        phys = inspect_physics(net, vor)

        rec = {
            "seed": seed,
            "acc": acc,
            "voronoi": dec_vor,
            "allport": dec_allp,
            "func_cka_spec": dec_func,
            "func_cka_late": dec_func_late,
            "func_cka_rowkm": dec_rowkm,
            "func_perm": func_perm,
            "func_sizes_ABC": [int((func_labels == func_perm[r]).sum().item()) for r in range(3)],
            "vor_sizes_ABC": [int((vor == r).sum().item()) for r in range(3)],
            "shape_func_alignment": {
                "overlap_func_vs_voronoi": round(ov_vor, 4),
                "ari_func_vs_voronoi": round(ari_vor, 4),
                "overlap_func_vs_allport": round(ov_allp, 4),
                "ari_func_vs_allport": round(ari_allp, 4),
            },
            "func_meta": {k: v for k, v in func_meta.items() if k != "row_km_labels"},
            "physics": phys,
        }
        records.append(rec)

        va = dec_vor["per_role"]["A"]
        vb = dec_vor["per_role"]["B"]
        inC = phys["in_to_vor_frac"]
        print(
            f"[s{seed}] vor={dec_vor['macro']:.3f} allp={dec_allp['macro']:.3f} "
            f"funcCKA={dec_func['macro']:.3f} (late={dec_func_late['macro']:.3f}) | "
            f"A(j={va['joint']:.2f} outA={va['outA_want']:.2f} outC_w={va['outC_want']:.2f} outC_b={va['outC_base']:.2f}) "
            f"B(j={vb['joint']:.2f} outB={vb['outB_want']:.2f} outC_w={vb['outC_want']:.2f} outC_b={vb['outC_base']:.2f}) | "
            f"ov(F,V)={ov_vor:.2f} ARI={ari_vor:.2f} | in->C(a1,a2,b1,b2)={inC['a1'][2]:.2f},{inC['a2'][2]:.2f},{inC['b1'][2]:.2f},{inC['b2'][2]:.2f}",
            flush=True,
        )

    def msd(vals):
        arr = np.array(vals, dtype=np.float64)
        return f"{arr.mean():.3f} +/- {arr.std(ddof=1):.3f}"

    print("\n=== Step A Summary (Baseline 10 seeds 110-119) ===")
    print(f"voronoi Macro IIA      : {msd([r['voronoi']['macro'] for r in records])}")
    print(f"allport Macro IIA      : {msd([r['allport']['macro'] for r in records])}")
    print(f"func_cka_spec Macro IIA: {msd([r['func_cka_spec']['macro'] for r in records])}")
    print(f"func_cka_late Macro IIA: {msd([r['func_cka_late']['macro'] for r in records])}")
    print(f"func_cka_rowkm Macro   : {msd([r['func_cka_rowkm']['macro'] for r in records])}")
    print(f"Overlap(func, voronoi) : {msd([r['shape_func_alignment']['overlap_func_vs_voronoi'] for r in records])}")
    print(f"ARI(func, voronoi)     : {msd([r['shape_func_alignment']['ari_func_vs_voronoi'] for r in records])}")
    print(f"Overlap(func, allport) : {msd([r['shape_func_alignment']['overlap_func_vs_allport'] for r in records])}")
    print(f"ARI(func, allport)     : {msd([r['shape_func_alignment']['ari_func_vs_allport'] for r in records])}")
    print(f"Elapsed: {time.perf_counter() - t0:.1f}s")

    fsync_write_json(OUT_DIR / "stepA_baseline_forensics.json", {"records": records})
    print(f"Saved: {OUT_DIR / 'stepA_baseline_forensics.json'}")


if __name__ == "__main__":
    main()
