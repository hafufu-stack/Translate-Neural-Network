"""
Experiment 73 Core (`src/tnn_v16_mosaic/mosaic_3d_atlas.py`):
  - Fast GPU/Closed-Form Ridge Layer-Quantile Register Probing across all 5 depths (`0%, 25%, 50%, 75%, 100%`)
  - Causal 4-Type Cognitive Deficit Taxonomy Classifier:
      Type-1: Knowledge/Representation Deficit (no layer decodes answer or operands)
      Type-2: Output Suppression (Aletheia L10 Oracle: mid-layer 50%/75% decodes correct answer, output fails!)
      Type-3: Compute Register Deficit (OPCODE & operands decoded, carry/answer fails to form)
      Type-4: Instruction Decode Failure (early/mid OPCODE probe mispredicts task class)
  - Born-White-Box 3D Cognitive Deficit Atlas TNN (`Mosaic3DDeficitAtlasTNN`, ~64K +/- 1.0%,
    Aux-Loss-Free 3D Steric Voronoi Tiles + Inertial-Asymmetry N=16, bit-exact CUDA Graph!)
    vs Parameter-Matched Coord-Free Deficit Router (`CoordFreeDeficitMLP`, ~64K +/- 1.0%)!
"""
import math
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn_v8.stats_v8 import assert_param_budget, count_params, orthogonal_unit_init
from src.tnn_v8.tnn_guard import RMSNorm
from src.tnn_v10.exp44_tile_morpho import fourier_pos_3d


# ==============================================================================
# Layer-Quantile Ridge Register Probing & 4-Type Deficit Taxonomy
# ==============================================================================

def fit_eval_ridge_probe(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ev: np.ndarray,
    y_ev: np.ndarray,
    n_classes: int,
    l2: float = 10.0,
) -> Dict[str, Any]:
    """
    Fast, exact, leakage-free L2-regularized multi-class linear probe in float32 using
    dual/primal solve (handles both D > N and N >= D cleanly in milliseconds!).
    """
    X_tr_f = X_tr.astype(np.float32)
    X_ev_f = X_ev.astype(np.float32)
    mu = X_tr_f.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr_f.std(axis=0, keepdims=True), 1e-4)
    Xtr = (X_tr_f - mu) / sd
    Xev = (X_ev_f - mu) / sd
    # Append bias column
    N_tr, D = Xtr.shape
    Xtr_b = np.concatenate([Xtr, np.ones((N_tr, 1), dtype=np.float32)], axis=1)
    Xev_b = np.concatenate([Xev, np.ones((Xev.shape[0], 1), dtype=np.float32)], axis=1)

    Y_oh = np.zeros((N_tr, n_classes), dtype=np.float32)
    Y_oh[np.arange(N_tr), y_tr] = 1.0

    # Dual form when D+1 > N_tr (fast for D=3072, N_tr=432!), primal form otherwise
    if D + 1 > N_tr:
        K = Xtr_b @ Xtr_b.T + float(l2) * np.eye(N_tr, dtype=np.float32)
        alpha = np.linalg.solve(K, Y_oh)
        scores = (Xev_b @ Xtr_b.T) @ alpha
    else:
        A = Xtr_b.T @ Xtr_b + float(l2) * np.eye(D + 1, dtype=np.float32)
        W = np.linalg.solve(A, Xtr_b.T @ Y_oh)
        scores = Xev_b @ W

    # Softmax probabilities for margin & suppression detection
    s_sh = scores - scores.max(axis=-1, keepdims=True)
    probs = np.exp(s_sh)
    probs = probs / np.maximum(1e-8, probs.sum(axis=-1, keepdims=True))
    preds = np.argmax(scores, axis=-1)
    acc = float((preds == y_ev).mean() * 100.0)
    return {
        "acc_pct": round(acc, 3),
        "preds": preds,
        "probs": probs,
        "correct_mask": (preds == y_ev),
    }


def probe_model_registers_and_deficits(
    h_anchors: np.ndarray,        # (N, 5, D) float16
    correct_cand: np.ndarray,     # (N,) bool (final output correctness!)
    items: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Runs 5-depth (`0%, 25%, 50%, 75%, 100%`) linear probes for:
      - OPCODE (6-class), Operand A (8-class), Operand B (8-class), Carry/State (2-class), Answer (4-class)
    and classifies every misclassified `test` sample into Type-1 / Type-2 / Type-3 / Type-4!
    Also computes per-task mid-layer probe accuracy vs output accuracy (detecting Type-2 L10 Oracle suppression!).
    """
    tr_idx = np.array([i for i, it in enumerate(items) if it["split"] == "train"], dtype=np.int64)
    va_idx = np.array([i for i, it in enumerate(items) if it["split"] == "val"], dtype=np.int64)
    te_idx = np.array([i for i, it in enumerate(items) if it["split"] == "test"], dtype=np.int64)

    reg_specs = [
        ("opcode", "reg_opcode", 6),
        ("op_a", "reg_op_a", 8),
        ("op_b", "reg_op_b", 8),
        ("carry_state", "reg_carry_state", 2),
        ("answer", "reg_ans_cls", 4),
    ]
    depth_labels = ["0%", "25%", "50%", "75%", "100%"]
    probe_acc_by_depth: Dict[str, List[float]] = {r[0]: [] for r in reg_specs}
    te_correct_by_reg: Dict[str, List[np.ndarray]] = {r[0]: [] for r in reg_specs}
    te_ans_probs_mid: List[np.ndarray] = []

    # Also evaluate answer probe per-task on val+test so we can detect task-level Type-2 suppression cleanly
    # Fit answer probe inside each task too (because answer candidate semantics are task-specific!)
    task_ids = np.array([int(it["task_id"]) for it in items], dtype=np.int64)
    y_ans_all = np.array([int(it["reg_ans_cls"]) for it in items], dtype=np.int64)

    for qi in range(5):
        H_q = h_anchors[:, qi, :]
        for r_name, r_key, n_cls in reg_specs:
            y_all = np.array([int(it[r_key]) for it in items], dtype=np.int64)
            res = fit_eval_ridge_probe(H_q[tr_idx], y_all[tr_idx], H_q[te_idx], y_all[te_idx], n_cls, l2=25.0)
            probe_acc_by_depth[r_name].append(res["acc_pct"])
            te_correct_by_reg[r_name].append(res["correct_mask"])
            if r_name == "answer" and qi in (2, 3):  # 50% and 75% mid-depths
                te_ans_probs_mid.append(res["probs"])

    # Task-conditioned mid-layer answer probe (gives sharp Type-2 L10 Oracle detection per task!)
    te_mid_ans_ok = np.zeros(len(te_idx), dtype=np.bool_)
    va_mid_ans_ok = np.zeros(len(va_idx), dtype=np.bool_)
    task_mid_probe_acc_val: Dict[int, float] = {}
    task_mid_probe_acc_test: Dict[int, float] = {}

    for tid in range(6):
        tr_t = tr_idx[task_ids[tr_idx] == tid]
        va_t = va_idx[task_ids[va_idx] == tid]
        te_t = te_idx[task_ids[te_idx] == tid]
        # Concatenate 50% and 75% mid-layer anchor states -> single mid-layer readout probe
        best_va_acc = -1.0
        best_va_mask = np.zeros(len(va_t), dtype=np.bool_)
        best_te_mask = np.zeros(len(te_t), dtype=np.bool_)
        for qi in (2, 3):
            Hq = h_anchors[:, qi, :]
            r_va = fit_eval_ridge_probe(Hq[tr_t], y_ans_all[tr_t], Hq[va_t], y_ans_all[va_t], 4, l2=20.0)
            r_te = fit_eval_ridge_probe(Hq[tr_t], y_ans_all[tr_t], Hq[te_t], y_ans_all[te_t], 4, l2=20.0)
            if r_va["acc_pct"] > best_va_acc:
                best_va_acc = r_va["acc_pct"]
                best_va_mask = r_va["correct_mask"]
                best_te_mask = r_te["correct_mask"]
        task_mid_probe_acc_val[tid] = round(float(best_va_mask.mean() * 100.0), 3)
        task_mid_probe_acc_test[tid] = round(float(best_te_mask.mean() * 100.0), 3)
        va_mid_ans_ok[task_ids[va_idx] == tid] = best_va_mask
        te_mid_ans_ok[task_ids[te_idx] == tid] = best_te_mask

    # Classify every misclassified TEST item into exact 4 Deficit Types:
    #   0 = Correct (no deficit)
    #   1 = Type-1 Knowledge/Representation Deficit
    #   2 = Type-2 Output Suppression (L10 Oracle: mid-layer knows answer, final output fails!)
    #   3 = Type-3 Compute Register Deficit (opcode & operand readable, compute/answer register fails)
    #   4 = Type-4 Instruction Decode Failure (early/mid OPCODE probe fails)
    te_out_ok = correct_cand[te_idx]
    op_ok_early_mid = te_correct_by_reg["opcode"][1] | te_correct_by_reg["opcode"][2]
    operand_ok = (
        te_correct_by_reg["op_a"][1] | te_correct_by_reg["op_a"][2]
        | te_correct_by_reg["op_b"][1] | te_correct_by_reg["op_b"][2]
    )
    deficit_types = np.zeros(len(te_idx), dtype=np.int64)
    for k in range(len(te_idx)):
        if te_out_ok[k]:
            deficit_types[k] = 0
        elif not op_ok_early_mid[k]:
            deficit_types[k] = 4
        elif te_mid_ans_ok[k]:
            deficit_types[k] = 2
        elif operand_ok[k]:
            deficit_types[k] = 3
        else:
            deficit_types[k] = 1

    n_err = int((deficit_types > 0).sum())
    type_counts = {f"Type{t}": int((deficit_types == t).sum()) for t in (1, 2, 3, 4)}
    type_fracs = {f"Type{t}_pct": round(type_counts[f"Type{t}"] / max(1, n_err) * 100.0, 2) for t in (1, 2, 3, 4)}

    return {
        "depth_labels": depth_labels,
        "probe_acc_by_depth": probe_acc_by_depth,
        "task_mid_probe_acc_val": task_mid_probe_acc_val,
        "task_mid_probe_acc_test": task_mid_probe_acc_test,
        "n_test_errors": n_err,
        "deficit_type_counts": type_counts,
        "deficit_type_fracs_of_errors": type_fracs,
        "test_deficit_types": deficit_types.tolist(),
    }


# ==============================================================================
# Born-White-Box 3D Cognitive Deficit Atlas TNN (~64K) vs Coord-Free MLP (~64K)
# ==============================================================================

class Mosaic3DDeficitAtlasTNN(nn.Module):
    """
    ~64K (+/- 1.0%) Born-White-Box 3D Cognitive Deficit Atlas TNN (Bit-Exact CUDA Graph safe!):
      - Takes ONLY the fast backbone model's anchor state + confidence features (zero oracle!).
      - Projects every query directly into NATIVE 3D coordinates `p3 in [-2.0, 2.0]^3` (ZERO PCA/UMAP!).
      - Routes through N=16 Aux-Loss-Free 3D Steric Voronoi Tiles with Inertial-Asymmetry
        (8 heavy domain anchors `m=0.90` + 8 light deficit-boundary scouts `m=0.12`).
      - Predicts per-model solvability logits `P(model_m solves query)` across all M pool models
        AND auxiliary task/deficit-type diagnostics!
    """

    def __init__(self, in_dim: int, n_models: int, n_tiles: int = 16, d_lat: int = 44, ffn_h: int = 96):
        super().__init__()
        self.n_tiles = n_tiles
        self.d_lat = d_lat
        self.n_models = n_models

        self.in_proj = nn.Linear(in_dim, d_lat)
        self.in_norm = RMSNorm(d_lat)
        self.p3_proj = nn.Sequential(nn.Linear(d_lat, d_lat), nn.SiLU(), nn.Linear(d_lat, 3))

        # 16 3D Voronoi tiles on sphere + asymmetric inertia spectrum (8 heavy anchors + 8 light scouts!)
        i_arr = torch.arange(n_tiles, dtype=torch.float32) + 0.5
        phi = torch.acos(1.0 - 2.0 * i_arr / float(n_tiles))
        theta = math.pi * (1.0 + math.sqrt(5.0)) * i_arr
        init_pos = torch.stack([
            1.2 * torch.sin(phi) * torch.cos(theta),
            1.2 * torch.sin(phi) * torch.sin(theta),
            1.2 * torch.cos(phi),
        ], dim=-1)
        self.tile_pos = nn.Parameter(init_pos)
        mass_vec = torch.cat([torch.full((n_tiles // 2, 1), 0.90), torch.full((n_tiles - n_tiles // 2, 1), 0.12)], dim=0)
        self.register_buffer("tile_mass", mass_vec)

        self.field_net = nn.Sequential(nn.Linear(21, ffn_h), nn.SiLU(), nn.Linear(ffn_h, d_lat))
        self.q_proj = nn.Linear(d_lat, d_lat // 2, bias=False)
        self.k_proj = nn.Linear(d_lat, d_lat // 2, bias=False)
        self.v_proj = nn.Linear(d_lat, d_lat, bias=False)
        self.out_norm = RMSNorm(d_lat)
        self.solv_head = nn.Linear(d_lat + 3, n_models)
        self.task_head = nn.Linear(d_lat + 3, 6)
        orthogonal_unit_init(self)

    def steric_loss(self) -> torch.Tensor:
        pos = self.tile_pos.clamp(-2.2, 2.2)
        d2 = (pos.unsqueeze(1) - pos.unsqueeze(0)).pow(2).sum(dim=-1) + torch.eye(self.n_tiles, device=pos.device) * 10.0
        return torch.exp(-d2 / 0.45).mean()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: (B, in_dim) -> (solv_logits [B, M], task_logits [B, 6], p3 [B, 3])
        z = F.silu(self.in_norm(self.in_proj(x)))  # (B, D)
        p3 = 2.0 * torch.tanh(self.p3_proj(z))     # (B, 3) native 3D deficit coordinate!

        pos = self.tile_pos.clamp(-2.2, 2.2)       # (N, 3)
        t_feat = self.field_net(fourier_pos_3d(pos))  # (N, D)
        # Inertial-asymmetry 3D spatial tile coupling (scouts adapt sharply to boundary gradients!)
        diff = pos.unsqueeze(1) - pos.unsqueeze(0)
        dist = torch.sqrt(diff.pow(2).sum(dim=-1) + 1e-5)
        att = F.softmax(
            torch.matmul(self.q_proj(t_feat), self.k_proj(t_feat).T) * (1.0 / math.sqrt(self.d_lat // 2)) - 0.35 * dist,
            dim=-1,
        )
        t_upd = torch.matmul(att, self.v_proj(t_feat))
        t_ctx = t_feat + (1.0 - self.tile_mass) * t_upd  # (N, D)

        # Voronoi spatial routing from native 3D query coordinate p3 -> 16 tiles
        d2_q = (p3.unsqueeze(1) - pos.unsqueeze(0)).pow(2).sum(dim=-1)  # (B, N)
        w_q = F.softmax(-d2_q / (2.0 * 0.70 * 0.70), dim=-1)
        h_out = self.out_norm(z + torch.matmul(w_q, t_ctx))
        cat = torch.cat([h_out, p3], dim=-1)
        return self.solv_head(cat), self.task_head(cat), p3


class CoordFreeDeficitMLP(nn.Module):
    """Parameter-matched (~64K +/- 1.0%) Coord-Free MLP baseline router (NO 3D coordinates)."""

    def __init__(self, in_dim: int, n_models: int, d_hid: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, d_hid),
            RMSNorm(d_hid),
            nn.SiLU(),
            nn.Linear(d_hid, d_hid),
            RMSNorm(d_hid),
            nn.SiLU(),
        )
        self.solv_head = nn.Linear(d_hid, n_models)
        self.task_head = nn.Linear(d_hid, 6)
        orthogonal_unit_init(self)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.solv_head(h), self.task_head(h), h[:, :3]


def build_exp73_atlas_model(variant: str, in_dim: int, n_models: int, target_params: int = 64000) -> Tuple[nn.Module, int, float]:
    best_m, best_err, best_n = None, 1e9, 0
    if variant == "Mosaic3D_Atlas_TNN":
        for dl in (48, 64, 76, 88, 96, 108, 120, 132):
            for fh in range(32, 640, 2):
                m = Mosaic3DDeficitAtlasTNN(in_dim=in_dim, n_models=n_models, n_tiles=16, d_lat=dl, ffn_h=fh)
                n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
    elif variant == "CoordFree_MLP_Router":
        for dh in range(40, 340, 1):
            m = CoordFreeDeficitMLP(in_dim=in_dim, n_models=n_models, d_hid=dh)
            n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
    else:
        raise ValueError(variant)
    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name=f"Exp73/{variant}")
    return best_m, best_n, best_err
