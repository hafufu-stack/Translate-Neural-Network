"""
Dev-only pilot (seeds 100, 101, 102 ONLY — zero touch of test seeds 110-119)
comparing 3 strictly task-agnostic, port-symmetric physical constraints:
  - P1_wire015_rep22     : L_port_wire (0.15, ramped) + L_out_repel (r=2.2, w=1.0)
  - P2_wire030_rep22     : L_port_wire (0.30, from step 0) + L_out_repel (r=2.2, w=1.0)
  - P3_wire030_ent005_r24: L_port_wire (0.30, from step 0) + L_port_ent (0.05) + L_out_repel (r=2.4, w=1.0)

Every term is 100% invariant under any permutation of input ports, output ports, or internal elements.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

OUT_DIR = Path(__file__).resolve().parent
REPO_DIR = OUT_DIR.parent.parent
sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(OUT_DIR))

from stepA_diagnose_baseline import (
    fsync_write_json,
    run_net,
    iia_decomposed,
    best_assignment_decomposed,
    functional_cka_clustering,
    perm_overlap,
    adjusted_rand_index,
    inspect_physics,
)

CANDIDATES = {
    "P1_wire015_rep22": {
        "lam_wire": 0.15,
        "wire_ramped": True,
        "lam_ent": 0.0,
        "r_out": 2.2,
        "lam_out_repel": 1.0,
    },
    "P2_wire030_rep22": {
        "lam_wire": 0.30,
        "wire_ramped": False,
        "lam_ent": 0.0,
        "r_out": 2.2,
        "lam_out_repel": 1.0,
    },
    "P3_wire030_ent005_r24": {
        "lam_wire": 0.30,
        "wire_ramped": False,
        "lam_ent": 0.05,
        "r_out": 2.4,
        "lam_out_repel": 1.0,
    },
}


def train_symmetric_physics(net, x, y, steps, sqdist_fn, cfg: Dict[str, Any], batch=128, lam=0.03):
    """
    Strictly symmetric, task-agnostic physical loss added to baseline GeoNet training:
      1. L_port_wire = 0.5 * (E_{p_in}[||pos - qin||^2] + E_{p_out}[||pos - qout||^2])
      2. L_port_ent  = 0.5 * (mean_k H(p_in[:,k]) + mean_o H(p_out[o,:]))  (if lam_ent > 0)
      3. L_out_repel = mean_{o1<o2} ReLU(r_out - ||qout[o1] - qout[o2]||)^2
    Zero task labels in geometry losses; 100% invariant to port/element index permutations.
    """
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3)
    lam_wire = float(cfg["lam_wire"])
    wire_ramped = bool(cfg["wire_ramped"])
    lam_ent = float(cfg["lam_ent"])
    r_out = float(cfg["r_out"])
    lam_or = float(cfg["lam_out_repel"])

    for step in range(steps):
        idx = torch.randint(len(x), (batch,))
        logits = net(x[idx])
        ce = sum(F.cross_entropy(logits[:, t], y[idx, t]) for t in range(3))

        K, Kin, Kout = net.couplings()
        d_ee = (sqdist_fn(net.pos, net.pos) + 1e-9).sqrt()
        repel = (F.relu(net.r_min - d_ee).triu(1) ** 2).sum() / net.N
        ramp = min(1.0, max(0.0, (step - steps * 0.2) / (steps * 0.4)))

        # Symmetric port-to-element expected squared physical wire length
        p_in = Kin / (Kin.sum(0, keepdim=True) + 1e-6)       # (N, n_in)
        p_out = Kout / (Kout.sum(1, keepdim=True) + 1e-6)    # (n_out, N)
        d2_in = sqdist_fn(net.pos, net.qin)                   # (N, n_in)
        d2_out = sqdist_fn(net.qout, net.pos)                 # (n_out, N)
        l_in_wire = (p_in * d2_in).sum(0).mean()
        l_out_wire = (p_out * d2_out).sum(1).mean()
        l_port_wire = 0.5 * (l_in_wire + l_out_wire)

        # Symmetric output-terminal volume exclusion (all pairs o1 < o2)
        d_oo = (sqdist_fn(net.qout, net.qout) + 1e-9).sqrt()
        n_pairs_out = net.n_out * (net.n_out - 1) / 2.0
        l_out_repel = (F.relu(r_out - d_oo).triu(1) ** 2).sum() / max(1.0, n_pairs_out)

        # Optional symmetric port entropy (encourages compact receptor/readout patch)
        l_port_ent = torch.tensor(0.0)
        if lam_ent > 0.0:
            h_in = -(p_in * (p_in + 1e-12).log()).sum(0).mean()
            h_out = -(p_out * (p_out + 1e-12).log()).sum(1).mean()
            l_port_ent = 0.5 * (h_in + h_out)

        w_wire = lam_wire * (ramp if wire_ramped else 1.0)
        loss = (
            ce
            + lam * ramp * K.sum() / net.N
            + repel
            + w_wire * l_port_wire
            + lam_or * l_out_repel
            + lam_ent * l_port_ent
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
        with torch.no_grad():
            for q in (net.pos, net.qin, net.qout):
                q.clamp_(-net.box, net.box)


def _run_one(task: Tuple[str, int, int]) -> Dict[str, Any]:
    cname, seed, steps = task
    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))
    from src.tnn_v18_whitebox.geonet_extended import GeoNetMultiPort, make_data_83b, sqdist

    cfg = CANDIDATES[cname]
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
    func_spec, func_meta = functional_cka_clustering(states, k=3, n_starts=32)
    row_km = torch.tensor(func_meta["row_km_labels"], dtype=torch.long)
    dec_rowkm, _ = best_assignment_decomposed(net, x, y, [row_km == r for r in range(3)])

    ov_vor, _ = perm_overlap(row_km.numpy(), vor.numpy())
    ari_vor = adjusted_rand_index(row_km.numpy(), vor.numpy())
    phys = inspect_physics(net, vor)

    el = time.perf_counter() - t0
    print(
        f"[{cname} | s{seed}] ({el:.1f}s) acc={min(acc):.3f} | "
        f"vor={dec_vor['macro']:.3f} ({dec_vor['joint'][0]:.2f}/{dec_vor['joint'][1]:.2f}/{dec_vor['joint'][2]:.2f}) "
        f"allp={dec_allp['macro']:.3f} funcRowKM={dec_rowkm['macro']:.3f} | "
        f"ov(F,V)={ov_vor:.2f} ARI={ari_vor:.2f} | "
        f"in->C={phys['in_to_vor_frac']['a1'][2]:.2f},{phys['in_to_vor_frac']['a2'][2]:.2f},"
        f"{phys['in_to_vor_frac']['b1'][2]:.2f},{phys['in_to_vor_frac']['b2'][2]:.2f}",
        flush=True,
    )
    return {
        "candidate": cname,
        "seed": seed,
        "elapsed_sec": round(el, 2),
        "acc": acc,
        "min_acc": float(min(acc)),
        "vor_macro": dec_vor["macro"],
        "vor_joint": dec_vor["joint"],
        "allp_macro": dec_allp["macro"],
        "func_rowkm_macro": dec_rowkm["macro"],
        "ov_func_vor": round(ov_vor, 4),
        "ari_func_vor": round(ari_vor, 4),
        "in_to_C": [phys["in_to_vor_frac"][k][2] for k in ("a1", "a2", "b1", "b2")],
    }


def main():
    dev_seeds = [100, 101, 102]
    tasks = [(c, s, 3500) for c in CANDIDATES for s in dev_seeds]
    t0 = time.perf_counter()
    print("=== Dev-Only Physics Pilot (seeds 100-102, 3 candidates, CPU workers=3) ===", flush=True)
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(_run_one, tasks))

    summary = {}
    print("\n=== Dev Pilot Summary (seeds 100-102; baseline voronoi mean = 0.824) ===")
    for c in CANDIDATES:
        sub = [r for r in res if r["candidate"] == c]
        summary[c] = {
            "cfg": CANDIDATES[c],
            "min_acc_min": min(r["min_acc"] for r in sub),
            "vor_mean": float(np.mean([r["vor_macro"] for r in sub])),
            "vor_min": float(np.min([r["vor_macro"] for r in sub])),
            "allp_mean": float(np.mean([r["allp_macro"] for r in sub])),
            "func_rowkm_mean": float(np.mean([r["func_rowkm_macro"] for r in sub])),
            "ov_mean": float(np.mean([r["ov_func_vor"] for r in sub])),
            "ari_mean": float(np.mean([r["ari_func_vor"] for r in sub])),
            "records": sub,
        }
        s = summary[c]
        print(
            f"{c:24s} | min_acc={s['min_acc_min']:.3f} | "
            f"vor={s['vor_mean']:.3f} (min={s['vor_min']:.3f}) | "
            f"allp={s['allp_mean']:.3f} | func={s['func_rowkm_mean']:.3f} | "
            f"ov={s['ov_mean']:.3f} ARI={s['ari_mean']:.3f}"
        )
    print(f"Total dev pilot elapsed: {time.perf_counter() - t0:.1f}s")
    fsync_write_json(OUT_DIR / "dev_pilot_100_102.json", summary)


if __name__ == "__main__":
    main()
