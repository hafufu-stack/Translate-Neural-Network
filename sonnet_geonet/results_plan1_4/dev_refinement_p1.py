"""
Dev-only refinement (seeds 100, 101, 102 ONLY — zero touch of test seeds 110-119):
  - Re-saves P1a (lam_wire=0.15*ramp, r_out=2.2) + tests P1b (0.20*ramp, r_out=2.4) & P1c (0.30*ramp, r_out=2.2)
  - Also evaluates 3 strictly port-free, coordinate-free, label-free Plan 4 functional clusterings:
      (1) func_cka_rowkm : k-means on L2-normalized rows of linear CKA matrix S
      (2) func_hsic_km   : k-means on unnormalized centered Gram similarity (variance-aware, suppresses dead spectators)
      (3) func_corr_ward : agglomerative / spectral on variance-weighted CKA (S_ij * sqrt(v_i * v_j))
"""
from concurrent.futures import ProcessPoolExecutor
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

OUT_DIR = Path(__file__).resolve().parent
REPO_DIR = OUT_DIR.parent.parent
sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(OUT_DIR))

from stepA_diagnose_baseline import (
    fsync_write_json,
    run_net,
    iia_decomposed,
    best_assignment_decomposed,
    perm_overlap,
    adjusted_rand_index,
    inspect_physics,
)
from dev_pilot_physics import train_symmetric_physics

DEV_VARIANTS = {
    "P1a_w015_r22": {"lam_wire": 0.15, "wire_ramped": True, "lam_ent": 0.0, "r_out": 2.2, "lam_out_repel": 1.0},
    "P1b_w020_r24": {"lam_wire": 0.20, "wire_ramped": True, "lam_ent": 0.0, "r_out": 2.4, "lam_out_repel": 1.0},
    "P1c_w030_r22": {"lam_wire": 0.30, "wire_ramped": True, "lam_ent": 0.0, "r_out": 2.2, "lam_out_repel": 1.0},
}


@torch.no_grad()
def plan4_functional_clusterings(states: List[torch.Tensor], kmeans_nd_fn) -> Dict[str, Any]:
    """
    Strictly coordinate-free, port-free, label-free functional clusterings using ONLY h(x) over B=625 inputs.
    Computes exact linear CKA matrix S (N x N) and element activity variance v (N,):
      - cka_rowkm  : k-means on L2-normalized rows of S (with diagonal included = 1.0, standard affinity profile)
      - cka_gramkm : k-means on variance-aware Gram features (each element i represented by its centered Gram vector
                     G_i / ||G_i||_F -> exact spherical k-means in linear-CKA Hilbert space!
                     Note: ||u_i - u_j||^2 = 2 - 2*CKA(i,j) EXACTLY!)
      - cka_spec   : normalized spectral clustering on S (diagonal zeroed)
    """
    H_all = torch.cat(states, dim=-1).float()  # (B, N, T*D)
    B, N, Fdim = H_all.shape
    H_c = H_all - H_all.mean(dim=0, keepdim=True)
    Hn = H_c.permute(1, 0, 2).contiguous()  # (N, B, F)

    # Activity variance per element (purely from h, zero ports/coords/labels)
    node_var = (Hn * Hn).mean(dim=(1, 2))  # (N,)

    # Exact linear CKA matrix S[i,j] = ||H_i^T H_j||_F^2 / (||H_i^T H_i||_F * ||H_j^T H_j||_F)
    gram_self = torch.einsum("nbf,nbg->nfg", Hn, Hn)  # (N, F, F)
    self_norm = torch.linalg.norm(gram_self.reshape(N, -1), dim=1)  # (N,)

    S = torch.zeros((N, N), dtype=torch.float32)
    for i in range(N):
        cross = torch.einsum("bf,mbg->mfg", Hn[i], Hn[i:])
        num = (cross * cross).sum(dim=(1, 2))
        denom = self_norm[i] * self_norm[i:] + 1e-12
        vals = num / denom
        S[i, i:] = vals
        S[i:, i] = vals
    S = 0.5 * (S + S.T)
    S.clamp_(min=0.0, max=1.0)

    # Method A: cka_rowkm (L2-normalized rows of S with diagonal=1 kept — avoids zero-row collapse)
    S_row_full = S / (S.norm(dim=1, keepdim=True) + 1e-12)
    lbl_rowkm = kmeans_nd_fn(S_row_full, 3, n_init=32, max_iter=100)

    # Method B: cka_mds_km (exact Euclidean embedding of CKA kernel S via top PSD eigendecomposition:
    # S = V diag(lam_+) V^T => X = V sqrt(lam_+), so ||X_i - X_j||^2 = S_ii + S_jj - 2 S_ij = 2(1 - CKA(i,j))!
    # Pure kernel k-means in CKA space — zero Laplacian degree amplification of noisy low-degree nodes!)
    ev, evec = torch.linalg.eigh(S)
    ev_pos = ev.clamp(min=0.0)
    X_cka = evec * ev_pos.sqrt()[None, :]  # (N, N) exact isometric embedding of CKA!
    lbl_ckakm = kmeans_nd_fn(X_cka, 3, n_init=32, max_iter=100)

    # Method C: cka_spec (normalized Laplacian on zero-diag S)
    W = S.clone()
    W.fill_diagonal_(0.0)
    d = W.sum(1)
    inv_sd = (d + 1e-8).rsqrt()
    L_sym = torch.eye(N) - (inv_sd[:, None] * W * inv_sd[None, :])
    L_sym = 0.5 * (L_sym + L_sym.T)
    _, spec_vecs = torch.linalg.eigh(L_sym)
    U = spec_vecs[:, :3]
    U_norm = U / (U.norm(dim=1, keepdim=True) + 1e-12)
    lbl_spec = kmeans_nd_fn(U_norm, 3, n_init=32, max_iter=100)

    return {
        "cka_rowkm": lbl_rowkm,
        "cka_kernel_km": lbl_ckakm,
        "cka_spec": lbl_spec,
        "node_var_min_med_max": [
            round(float(node_var.min().item()), 5),
            round(float(node_var.median().item()), 5),
            round(float(node_var.max().item()), 5),
        ],
        "n_low_var_lt1e3": int((node_var < 1e-3).sum().item()),
    }


def _run_dev(task: Tuple[str, int, int]) -> Dict[str, Any]:
    cname, seed, steps = task
    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))
    from src.tnn_v18_whitebox.geonet_extended import GeoNetMultiPort, make_data_83b, kmeans_nd, sqdist

    cfg = DEV_VARIANTS[cname]
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    x, y = make_data_83b("bridge", seed)
    net = GeoNetMultiPort(n_elem=48, d_hidden=20, t_mp=6, n_in=4, n_out=3)
    train_symmetric_physics(net, x, y, steps, sqdist, cfg)

    with torch.no_grad():
        logits, states = run_net(net, x)
        acc = (logits.argmax(-1) == y).float().mean(0).tolist()
        pos = net.pos.detach()
        vor = torch.cdist(pos, net.qout).argmin(1)
        nearest = torch.cdist(pos, torch.cat([net.qin, net.qout])).argmin(1)
        allp = torch.tensor([0, 0, 1, 1, 0, 1, 2])[nearest]

    dec_vor = iia_decomposed(net, x, y, [vor == r for r in range(3)])
    dec_allp = iia_decomposed(net, x, y, [allp == r for r in range(3)])
    p4 = plan4_functional_clusterings(states, kmeans_nd)

    p4_res = {}
    for mname in ("cka_rowkm", "cka_kernel_km", "cka_spec"):
        lbl = p4[mname]
        dec_m, _ = best_assignment_decomposed(net, x, y, [lbl == r for r in range(3)])
        ov, _ = perm_overlap(lbl.numpy(), vor.numpy())
        ari = adjusted_rand_index(lbl.numpy(), vor.numpy())
        p4_res[mname] = {"macro": dec_m["macro"], "ov_vor": round(ov, 4), "ari_vor": round(ari, 4)}

    phys = inspect_physics(net, vor)
    el = time.perf_counter() - t0
    print(
        f"[{cname} | s{seed}] ({el:.1f}s) acc={min(acc):.3f} | "
        f"vor={dec_vor['macro']:.3f} ({dec_vor['joint'][0]:.2f}/{dec_vor['joint'][1]:.2f}/{dec_vor['joint'][2]:.2f}) "
        f"allp={dec_allp['macro']:.3f} | "
        f"kerKM={p4_res['cka_kernel_km']['macro']:.3f} (ov={p4_res['cka_kernel_km']['ov_vor']:.2f} ARI={p4_res['cka_kernel_km']['ari_vor']:.2f}) "
        f"rowKM={p4_res['cka_rowkm']['macro']:.3f} | "
        f"in->C={[round(phys['in_to_vor_frac'][k][2], 2) for k in ('a1','a2','b1','b2')]} | lowVar={p4['n_low_var_lt1e3']}",
        flush=True,
    )
    return {
        "candidate": cname,
        "seed": seed,
        "min_acc": float(min(acc)),
        "vor_macro": dec_vor["macro"],
        "vor_joint": dec_vor["joint"],
        "allp_macro": dec_allp["macro"],
        "p4": p4_res,
        "in_to_C": [phys["in_to_vor_frac"][k][2] for k in ("a1", "a2", "b1", "b2")],
        "low_var": p4["n_low_var_lt1e3"],
    }


def main():
    dev_seeds = [100, 101, 102]
    tasks = [(c, s, 3500) for c in DEV_VARIANTS for s in dev_seeds]
    t0 = time.perf_counter()
    print("=== Dev-Only P1 Refinement + Plan 4 Kernel-CKA Check (seeds 100-102, workers=3) ===", flush=True)
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(_run_dev, tasks))

    summary = {}
    print("\n=== Dev Refinement Summary (seeds 100-102; baseline vor = 0.824) ===")
    for c in DEV_VARIANTS:
        sub = [r for r in res if r["candidate"] == c]
        summary[c] = {
            "cfg": DEV_VARIANTS[c],
            "min_acc_min": min(r["min_acc"] for r in sub),
            "vor_mean": float(np.mean([r["vor_macro"] for r in sub])),
            "vor_min": float(np.min([r["vor_macro"] for r in sub])),
            "allp_mean": float(np.mean([r["allp_macro"] for r in sub])),
            "kerkm_mean": float(np.mean([r["p4"]["cka_kernel_km"]["macro"] for r in sub])),
            "kerkm_ov": float(np.mean([r["p4"]["cka_kernel_km"]["ov_vor"] for r in sub])),
            "kerkm_ari": float(np.mean([r["p4"]["cka_kernel_km"]["ari_vor"] for r in sub])),
            "rowkm_mean": float(np.mean([r["p4"]["cka_rowkm"]["macro"] for r in sub])),
            "records": sub,
        }
        s = summary[c]
        print(
            f"{c:15s} | acc_min={s['min_acc_min']:.3f} | "
            f"vor={s['vor_mean']:.3f} (min={s['vor_min']:.3f}) | allp={s['allp_mean']:.3f} | "
            f"kerKM={s['kerkm_mean']:.3f} (ov={s['kerkm_ov']:.3f} ARI={s['kerkm_ari']:.3f}) | rowKM={s['rowkm_mean']:.3f}"
        )
    print(f"Elapsed: {time.perf_counter() - t0:.1f}s")
    fsync_write_json(OUT_DIR / "dev_refinement_100_102.json", summary)


if __name__ == "__main__":
    main()
