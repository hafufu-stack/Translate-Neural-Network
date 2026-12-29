"""
Stage 0 (Per-Output Switch-Rate Table from Phase 1) &
Stage 1 (Fixed sigma=0.6 + Top-8 MAC-Matched Sparse Showdown on seeds 200..209, task_seed=2026).

Strictly read-only on existing result folders; writes all checkpoints and outputs under
sonnet_geonet/results_grafting_and_topk/ with flush + os.fsync.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT_DIR = Path(__file__).resolve().parent
SONNET_DIR = OUT_DIR.parent
REPO_DIR = SONNET_DIR.parent
PLANAB_DIR = SONNET_DIR / "results_planAB_transplant"
PLAN12_DIR = SONNET_DIR / "results_plan12_fair_showdown"

for p in (str(REPO_DIR), str(PLANAB_DIR), str(PLAN12_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from core_planAB import (
    make_data_83b,
    sqdist,
    run_net_masked,
    iia_decomposed,
    func_cka_auto_partition,
    make_stratified_pair_split,
    evaluate_cross_network_transplant,
    fsync_write_json,
    fsync_save_state,
    mean_sd,
    paired_wilcoxon,
)
from models_plan12 import sample_disjoint_mask, adjusted_rand_index

TASK_SEED = 2026
TEST_SEEDS = list(range(200, 210))
RING_PAIRS = [(200 + i, 200 + ((i + 1) % 10)) for i in range(10)]
STEPS = 3500


# ---------------------------------------------------------------------
# Stage 0: Per-Output Switch-Rate Re-Aggregation (Zero Retraining)
# ---------------------------------------------------------------------

def run_stage0_switch_rates() -> Dict[str, Any]:
    p1_path = PLAN12_DIR / "phase1_results.json"
    assert p1_path.exists(), f"Missing read-only Phase 1 JSON: {p1_path}"
    p1 = json.loads(p1_path.read_text(encoding="utf-8"))

    conds = (
        "D_corr_to_R_corr",
        "D_wrong_to_R_corr",
        "D_disjoint_rand_to_R_corr",
        "D_any_rand_to_R_corr",
        "D_corr_to_R_wrong",
        "D_corr_to_R_disjoint_rand",
        "D_corr_to_R_any_rand",
    )

    out: Dict[str, Any] = {}
    for arch in ("geonet", "densegru"):
        prs = p1["localization_and_probes"][arch]["pair_records"]
        arch_tbl: Dict[str, Any] = {}
        for cn in conds:
            rA = [p["roles"]["A"]["conditions"][cn] for p in prs]
            rB = [p["roles"]["B"]["conditions"][cn] for p in prs]

            # Role A: target=outA, nontarget=outB, bridge=outC, joint=heldout_test
            # Role B: target=outB, nontarget=outA, bridge=outC, joint=heldout_test
            ab_target = [0.5 * (a["outA"] + b["outB"]) for a, b in zip(rA, rB)]
            ab_nontarget = [0.5 * (a["outB"] + b["outA"]) for a, b in zip(rA, rB)]
            ab_bridge = [0.5 * (a["outC"] + b["outC"]) for a, b in zip(rA, rB)]
            ab_joint = [0.5 * (a["heldout_test"] + b["heldout_test"]) for a, b in zip(rA, rB)]

            arch_tbl[cn] = {
                "roleA": {
                    "target_outA": mean_sd([x["outA"] for x in rA]),
                    "preserve_outB": mean_sd([x["outB"] for x in rA]),
                    "bridge_outC": mean_sd([x["outC"] for x in rA]),
                    "joint": mean_sd([x["heldout_test"] for x in rA]),
                },
                "roleB": {
                    "target_outB": mean_sd([x["outB"] for x in rB]),
                    "preserve_outA": mean_sd([x["outA"] for x in rB]),
                    "bridge_outC": mean_sd([x["outC"] for x in rB]),
                    "joint": mean_sd([x["heldout_test"] for x in rB]),
                },
                "AB_mean": {
                    "target_switch": mean_sd(ab_target),
                    "nontarget_preserve": mean_sd(ab_nontarget),
                    "bridge_follow": mean_sd(ab_bridge),
                    "joint": mean_sd(ab_joint),
                },
                "_ab_target_raw": ab_target,
            }

        # Paired Wilcoxon vs Main on primary Target Output Switch Rate
        main_ts = arch_tbl["D_corr_to_R_corr"]["_ab_target_raw"]
        wilc_ts = {}
        for cn in conds:
            if cn != "D_corr_to_R_corr":
                wilc_ts[f"Main_vs_{cn}"] = paired_wilcoxon(main_ts, arch_tbl[cn]["_ab_target_raw"])
            del arch_tbl[cn]["_ab_target_raw"]

        out[arch] = {"conditions": arch_tbl, "wilcoxon_target_switch_vs_main": wilc_ts}
    return out


# ---------------------------------------------------------------------
# Stage 1 Models: GeoNetTopK8 (165p, 384 edges) & DenseGRUTopK8 (2592p, 384 edges)
# ---------------------------------------------------------------------

class GeoNetTopK(nn.Module):
    """
    Zero-hyperparameter-tuning sparse GeoNet: exact GeoNet-Base (box=1.5, sigma=0.6, 165 coupling params)
    except each element i receives messages ONLY from its k=8 closest other elements (384 active edges,
    83.0% reduction in internal communication MACs vs dense 2,256 edges).
    """
    def __init__(
        self,
        n_elem: int = 48,
        d_hidden: int = 20,
        t_mp: int = 6,
        n_in: int = 4,
        n_out: int = 3,
        p_mod: int = 5,
        sigma: float = 0.6,
        r_min: float = 0.35,
        box: float = 1.5,
        top_k: int = 8,
    ):
        super().__init__()
        self.N = int(n_elem)
        self.D = int(d_hidden)
        self.T_MP = int(t_mp)
        self.n_in = int(n_in)
        self.n_out = int(n_out)
        self.P = int(p_mod)
        self.sigma = float(sigma)
        self.r_min = float(r_min)
        self.box = float(box)
        self.top_k = int(top_k)

        self.pos = nn.Parameter((torch.rand(self.N, 3) * 2.0 - 1.0) * 1.2)
        self.qin = nn.Parameter((torch.rand(self.n_in, 3) * 2.0 - 1.0) * 1.2)
        self.qout = nn.Parameter((torch.rand(self.n_out, 3) * 2.0 - 1.0) * 1.2)

        self.emb = nn.Parameter(torch.randn(self.n_in, self.P, self.D) * 0.5)
        self.msg = nn.Linear(self.D, self.D, bias=False)
        self.cell = nn.GRUCell(2 * self.D, self.D)
        self.head = nn.Parameter(torch.randn(self.n_out, self.D, self.P) * 0.3)
        self.bias = nn.Parameter(torch.zeros(self.n_out, self.P))
        self.register_buffer("_eye", torch.eye(self.N), persistent=False)

    def couplings(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        inv_2s2 = 1.0 / (2.0 * self.sigma ** 2)
        d2 = sqdist(self.pos, self.pos)
        k_full = torch.exp(-d2 * inv_2s2) * (1.0 - self._eye)
        # Keep strictly top_k closest other elements per receiver row i
        d2_masked = d2 + self._eye * 1e9
        _, topk_idx = torch.topk(d2_masked, k=self.top_k, dim=1, largest=False)
        mask = torch.zeros_like(k_full)
        mask.scatter_(1, topk_idx, 1.0)
        k_ee = k_full * mask

        k_in = torch.exp(-sqdist(self.pos, self.qin) * inv_2s2)
        k_out = torch.exp(-sqdist(self.qout, self.pos) * inv_2s2)
        return k_ee, k_in, k_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        K, Kin, Kout = self.couplings()
        port = torch.stack([self.emb[i][x[:, i]] for i in range(self.n_in)], dim=1)
        u = torch.einsum("ik,bkd->bid", Kin / (Kin.sum(0, keepdim=True) + 1e-6), port) * float(self.n_in)
        h = x.new_zeros((B, self.N, self.D), dtype=torch.float32)
        for _ in range(self.T_MP):
            m = torch.einsum("ij,bjd->bid", K, self.msg(h)) / 2.0
            h = self.cell(
                torch.cat([m, u], dim=-1).reshape(B * self.N, 2 * self.D),
                h.reshape(B * self.N, self.D),
            ).reshape(B, self.N, self.D)
        r = torch.einsum("ti,bid->btd", Kout / (Kout.sum(1, keepdim=True) + 1e-6), h) * 3.0
        return torch.einsum("btd,tdp->btp", r, self.head) + self.bias


class DenseGRUTopK(nn.Module):
    """
    MAC-matched non-spatial control for GeoNet-TopK8: 2,592 active coupling params,
    strictly top-k=8 largest off-diagonal entries per row of logit_K pass through sigmoid -> 384 active edges.
    """
    def __init__(
        self,
        n_elem: int = 48,
        d_hidden: int = 20,
        t_mp: int = 6,
        n_in: int = 4,
        n_out: int = 3,
        p_mod: int = 5,
        top_k: int = 8,
    ):
        super().__init__()
        self.N = int(n_elem)
        self.D = int(d_hidden)
        self.T_MP = int(t_mp)
        self.n_in = int(n_in)
        self.n_out = int(n_out)
        self.P = int(p_mod)
        self.top_k = int(top_k)

        self.logit_K = nn.Parameter(torch.randn(self.N, self.N) * 0.5 - 1.5)
        self.logit_Kin = nn.Parameter(torch.randn(self.N, self.n_in) * 0.5 - 1.0)
        self.logit_Kout = nn.Parameter(torch.randn(self.n_out, self.N) * 0.5 - 1.0)

        self.emb = nn.Parameter(torch.randn(self.n_in, self.P, self.D) * 0.5)
        self.msg = nn.Linear(self.D, self.D, bias=False)
        self.cell = nn.GRUCell(2 * self.D, self.D)
        self.head = nn.Parameter(torch.randn(self.n_out, self.D, self.P) * 0.3)
        self.bias = nn.Parameter(torch.zeros(self.n_out, self.P))
        self.register_buffer("_eye", torch.eye(self.N), persistent=False)

    def couplings(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits_masked = self.logit_K - self._eye * 1e9
        _, topk_idx = torch.topk(logits_masked, k=self.top_k, dim=1, largest=True)
        mask = torch.zeros_like(self.logit_K)
        mask.scatter_(1, topk_idx, 1.0)
        K = torch.sigmoid(self.logit_K) * mask
        Kin = F.softplus(self.logit_Kin)
        Kout = F.softplus(self.logit_Kout)
        return K, Kin, Kout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        K, Kin, Kout = self.couplings()
        port = torch.stack([self.emb[i][x[:, i]] for i in range(self.n_in)], dim=1)
        u = torch.einsum("ik,bkd->bid", Kin / (Kin.sum(0, keepdim=True) + 1e-6), port) * float(self.n_in)
        h = x.new_zeros((B, self.N, self.D), dtype=torch.float32)
        for _ in range(self.T_MP):
            m = torch.einsum("ij,bjd->bid", K, self.msg(h)) / 2.0
            h = self.cell(
                torch.cat([m, u], dim=-1).reshape(B * self.N, 2 * self.D),
                h.reshape(B * self.N, self.D),
            ).reshape(B, self.N, self.D)
        r = torch.einsum("ti,bid->btd", Kout / (Kout.sum(1, keepdim=True) + 1e-6), h) * 3.0
        return torch.einsum("btd,tdp->btp", r, self.head) + self.bias


def _train_stage1_model(task: Tuple[str, int]) -> Dict[str, Any]:
    arch, seed = task
    t0 = time.perf_counter()
    x, y = make_data_83b("bridge", TASK_SEED)
    torch.manual_seed(seed)

    if arch == "GeoNet-TopK8":
        net = GeoNetTopK(n_elem=48, d_hidden=20, t_mp=6, n_in=4, n_out=3, top_k=8)
        ckpt = OUT_DIR / "ckpts_stage1" / f"geonet_topk8_s{seed}.pt"
    elif arch == "DenseGRU-TopK8":
        net = DenseGRUTopK(n_elem=48, d_hidden=20, t_mp=6, n_in=4, n_out=3, top_k=8)
        ckpt = OUT_DIR / "ckpts_stage1" / f"densegru_topk8_s{seed}.pt"
    else:
        raise ValueError(arch)

    loaded = False
    if ckpt.exists():
        net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        loaded = True
    else:
        opt = torch.optim.Adam(net.parameters(), lr=1e-2)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=1e-3)
        for step in range(STEPS):
            idx = torch.randint(len(x), (128,))
            logits = net(x[idx])
            ce = sum(F.cross_entropy(logits[:, t], y[idx, t]) for t in range(3))
            K = net.couplings()[0]
            ramp = min(1.0, max(0.0, (step - STEPS * 0.2) / (STEPS * 0.4)))
            loss = ce + 0.03 * ramp * K.sum() / net.N
            if isinstance(net, GeoNetTopK):
                d = (sqdist(net.pos, net.pos) + 1e-9).sqrt()
                loss = loss + (F.relu(net.r_min - d).triu(1) ** 2).sum() / net.N
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sch.step()
            if isinstance(net, GeoNetTopK):
                with torch.no_grad():
                    for q in (net.pos, net.qin, net.qout):
                        q.clamp_(-net.box, net.box)
        fsync_save_state(ckpt, net.state_dict())

    with torch.no_grad():
        lg_r, _ = run_net_masked(net, x)
        lg_f = net(x)
        assert torch.allclose(lg_r, lg_f, atol=1e-5)
        acc = (lg_f.argmax(-1) == y).float().mean(0).tolist()
        K = net.couplings()[0]
        active_edges = int((K > 0).sum().item())
        assert active_edges == 48 * 8, f"Expected 384 active edges, got {active_edges}"
        k_per_n = float(K.sum().item() / net.N)

    el = time.perf_counter() - t0
    print(
        f"[Stage1-Train {arch:14s} s{seed}] ({el:.1f}s, ld={loaded}) "
        f"acc={acc[0]:.3f}/{acc[1]:.3f}/{acc[2]:.3f} edges={active_edges} K/N={k_per_n:.3f}",
        flush=True,
    )
    return {
        "arch": arch,
        "seed": seed,
        "acc": acc,
        "min_acc": float(min(acc)),
        "solved_gate": bool(min(acc) >= 0.95),
        "active_edges": active_edges,
        "K_sum_per_N": round(k_per_n, 4),
    }


@torch.no_grad()
def evaluate_stage1_arch(arch: str, x: torch.Tensor, y: torch.Tensor, split_A, split_B) -> Dict[str, Any]:
    models, states_map, auto_map = {}, {}, {}
    indiv = []
    for s in TEST_SEEDS:
        if arch == "GeoNet-TopK8":
            net = GeoNetTopK(48, 20, 6, 4, 3, top_k=8)
            ckpt = OUT_DIR / "ckpts_stage1" / f"geonet_topk8_s{s}.pt"
        else:
            net = DenseGRUTopK(48, 20, 6, 4, 3, top_k=8)
            ckpt = OUT_DIR / "ckpts_stage1" / f"densegru_topk8_s{s}.pt"
        net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        lg, st = run_net_masked(net, x)
        acc = (lg.argmax(-1) == y).float().mean(0).tolist()
        K, Kin, _ = net.couplings()
        Kin_norm = Kin / (Kin.sum(0, keepdim=True) + 1e-6)
        p4 = func_cka_auto_partition(net, x, states=st)
        lbl = p4["role_labels"]

        models[s] = net
        states_map[s] = st
        auto_map[s] = p4

        auto_macro = iia_decomposed(net, x, y, [lbl == r for r in range(3)], seed=0)["macro"]
        entry = {
            "seed": s,
            "acc": acc,
            "min_acc": float(min(acc)),
            "solved_gate": bool(min(acc) >= 0.95),
            "active_edges": int((K > 0).sum().item()),
            "K_sum_per_N": round(float(K.sum().item() / net.N), 4),
            "leak_autoC_max": round(float(max(Kin_norm[lbl == 2, k].sum().item() for k in range(4))), 4),
            "func_cka_auto_macro": auto_macro,
            "voronoi_macro": float("nan"),
            "allport_macro": float("nan"),
            "ari_func_vor": float("nan"),
        }
        if isinstance(net, GeoNetTopK):
            pos = net.pos.detach()
            vor = torch.cdist(pos, net.qout.detach()).argmin(1)
            near = torch.cdist(pos, torch.cat([net.qin.detach(), net.qout.detach()])).argmin(1)
            allp = torch.tensor([0, 0, 1, 1, 0, 1, 2])[near]
            entry["voronoi_macro"] = iia_decomposed(net, x, y, [vor == r for r in range(3)], seed=0)["macro"]
            entry["allport_macro"] = iia_decomposed(net, x, y, [allp == r for r in range(3)], seed=0)["macro"]
            entry["ari_func_vor"] = round(adjusted_rand_index(lbl.numpy(), vor.numpy()), 4)
        indiv.append(entry)

    # Ring-10 Held-out Transplantation (Main, D_disjoint, R_disjoint)
    splits = {0: split_A, 1: split_B}
    rnames = {0: "A", 1: "B"}
    pair_recs = []
    for idx, (s_don, s_rec) in enumerate(RING_PAIRS):
        don, rec = models[s_don], models[s_rec]
        d_lbl, r_lbl = auto_map[s_don]["role_labels"], auto_map[s_rec]["role_labels"]
        r_tr = {}
        for r in (0, 1):
            sp = splits[r]
            m_dc, m_rc = (d_lbl == r), (r_lbl == r)
            m_dd = sample_disjoint_mask(m_dc, seed=2100 + idx * 10 + r)
            m_rd = sample_disjoint_mask(m_rc, seed=2300 + idx * 10 + r)
            ev_m = evaluate_cross_network_transplant(don, rec, x, y, m_dc, m_rc, r, sp, states_map[s_don], states_map[s_rec], eval_seed=100 + idx * 10 + r)
            ev_d = evaluate_cross_network_transplant(don, rec, x, y, m_dd, m_rc, r, sp, states_map[s_don], states_map[s_rec], eval_seed=100 + idx * 10 + r)
            ev_r = evaluate_cross_network_transplant(don, rec, x, y, m_dc, m_rd, r, sp, states_map[s_don], states_map[s_rec], eval_seed=100 + idx * 10 + r)
            r_tr[rnames[r]] = {
                "D_corr_to_R_corr": ev_m["heldout_test"]["joint"],
                "D_disjoint_to_R_corr": ev_d["heldout_test"]["joint"],
                "D_corr_to_R_disjoint": ev_r["heldout_test"]["joint"],
            }
        m_ab = 0.5 * (r_tr["A"]["D_corr_to_R_corr"] + r_tr["B"]["D_corr_to_R_corr"])
        d_ab = 0.5 * (r_tr["A"]["D_disjoint_to_R_corr"] + r_tr["B"]["D_disjoint_to_R_corr"])
        r_ab = 0.5 * (r_tr["A"]["D_corr_to_R_disjoint"] + r_tr["B"]["D_corr_to_R_disjoint"])
        pair_recs.append({
            "pair_idx": idx, "donor_seed": s_don, "recipient_seed": s_rec,
            "roles": r_tr, "ab_main": m_ab, "ab_donor_disjoint": d_ab, "ab_recip_disjoint": r_ab,
            "donor_specificity_gap": m_ab - d_ab, "recip_specificity_gap": m_ab - r_ab,
        })

    c_params = 165 if arch == "GeoNet-TopK8" else 2592
    tot_params = 5000 if arch == "GeoNet-TopK8" else 7475
    summary = {
        "arch": arch,
        "coupling_params": c_params,
        "total_params": tot_params,
        "active_edges": 384,
        "comm_macs_per_step": 384 * 20,  # 7,680 MACs/step vs dense 2,256*20 = 45,120 (-83.0%)
        "n_solved": sum(1 for e in indiv if e["solved_gate"]),
        "K_sum_per_N": mean_sd([e["K_sum_per_N"] for e in indiv]),
        "func_cka_auto_macro": mean_sd([e["func_cka_auto_macro"] for e in indiv]),
        "voronoi_macro": mean_sd([e["voronoi_macro"] for e in indiv]),
        "allport_macro": mean_sd([e["allport_macro"] for e in indiv]),
        "ari_func_vor": mean_sd([e["ari_func_vor"] for e in indiv]),
        "transplant_main_AB": mean_sd([p["ab_main"] for p in pair_recs]),
        "transplant_donor_disjoint_AB": mean_sd([p["ab_donor_disjoint"] for p in pair_recs]),
        "transplant_recip_disjoint_AB": mean_sd([p["ab_recip_disjoint"] for p in pair_recs]),
        "donor_specificity_gap": mean_sd([p["donor_specificity_gap"] for p in pair_recs]),
        "recip_specificity_gap": mean_sd([p["recip_specificity_gap"] for p in pair_recs]),
    }
    print(
        f"[Stage1-Eval {arch:14s}] solved={summary['n_solved']}/10 edges=384 K/N={summary['K_sum_per_N']['mean']:.2f} | "
        f"autoIIA={summary['func_cka_auto_macro']['mean']:.3f} vorIIA={summary['voronoi_macro']['mean']:.3f} "
        f"ARI={summary['ari_func_vor']['mean']:.3f} | Main={summary['transplant_main_AB']['mean']:.3f} "
        f"D_disj={summary['transplant_donor_disjoint_AB']['mean']:.3f} R_disj={summary['transplant_recip_disjoint_AB']['mean']:.3f}",
        flush=True,
    )
    return {"summary": summary, "individuals": indiv, "pair_records": pair_recs}


def main():
    t0 = time.perf_counter()
    print("=== Stage 0: Per-Output Switch-Rate Re-Aggregation ===", flush=True)
    stage0 = run_stage0_switch_rates()

    x, y = make_data_83b("bridge", TASK_SEED)
    split_A = make_stratified_pair_split(x, y, role=0, split_seed=777, n_cal_per_class=3)
    split_B = make_stratified_pair_split(x, y, role=1, split_seed=778, n_cal_per_class=3)

    print("\n=== Stage 1: Training GeoNet-TopK8 & DenseGRU-TopK8 (20 CPU runs, max_workers=2) ===", flush=True)
    tasks = [("GeoNet-TopK8", s) for s in TEST_SEEDS] + [("DenseGRU-TopK8", s) for s in TEST_SEEDS]
    with ProcessPoolExecutor(max_workers=2) as ex:
        train_logs = list(ex.map(_train_stage1_model, tasks))

    geo_tk8 = evaluate_stage1_arch("GeoNet-TopK8", x, y, split_A, split_B)
    dgr_tk8 = evaluate_stage1_arch("DenseGRU-TopK8", x, y, split_A, split_B)

    # Load read-only Test-10 reference architectures from Plan 12
    p2_ref = json.loads((PLAN12_DIR / "phase2_results.json").read_text(encoding="utf-8"))["test10_architectures"]
    geo_base = p2_ref["GeoNet-Base"]
    lr_match = p2_ref["LowRankGRU-Matched"]
    dgr_full = p2_ref["DenseGRU-2592"]

    def cmp(a: Dict[str, Any], b: Dict[str, Any], has_vor: bool) -> Dict[str, Any]:
        res = {
            "func_cka_auto_macro": paired_wilcoxon(
                [e["func_cka_auto_macro"] for e in a["individuals"]],
                [e["func_cka_auto_macro"] for e in b["individuals"]],
            ),
            "transplant_main_AB": paired_wilcoxon(
                [p["ab_main"] for p in a["pair_records"]],
                [p["ab_main"] for p in b["pair_records"]],
            ),
            "donor_specificity_gap": paired_wilcoxon(
                [p["donor_specificity_gap"] for p in a["pair_records"]],
                [p["donor_specificity_gap"] for p in b["pair_records"]],
            ),
        }
        if has_vor:
            res["voronoi_macro"] = paired_wilcoxon(
                [e["voronoi_macro"] for e in a["individuals"]],
                [e["voronoi_macro"] for e in b["individuals"]],
            )
            res["ari_func_vor"] = paired_wilcoxon(
                [e["ari_func_vor"] for e in a["individuals"]],
                [e["ari_func_vor"] for e in b["individuals"]],
            )
        return res

    stage1_wilcoxon = {
        "GeoNetTopK8_vs_GeoNetBase": cmp(geo_tk8, geo_base, has_vor=True),
        "GeoNetTopK8_vs_DenseGRUTopK8": cmp(geo_tk8, dgr_tk8, has_vor=False),
        "GeoNetTopK8_vs_LowRankGRU": cmp(geo_tk8, lr_match, has_vor=True),
        "DenseGRUTopK8_vs_DenseGRU2592": cmp(dgr_tk8, dgr_full, has_vor=False),
    }

    payload = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "stage0_switch_rates": stage0,
        "stage1_topk8": {
            "train_logs": train_logs,
            "GeoNet-TopK8": geo_tk8,
            "DenseGRU-TopK8": dgr_tk8,
            "reference_summaries": {
                "GeoNet-Base": geo_base["summary"],
                "LowRankGRU-Matched": lr_match["summary"],
                "DenseGRU-2592": dgr_full["summary"],
            },
            "wilcoxon": stage1_wilcoxon,
        },
    }
    out_path = OUT_DIR / "stage0_stage1_results.json"
    fsync_write_json(out_path, payload)
    print(f"\n=== Stage 0 & Stage 1 DONE in {payload['elapsed_sec']:.1f}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
