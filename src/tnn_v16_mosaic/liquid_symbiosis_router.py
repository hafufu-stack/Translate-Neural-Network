"""
Experiment 75 Core (`src/tnn_v16_mosaic/liquid_symbiosis_router.py`):
Compute-Matched (Equal-FLOPs) Liquid Symbiosis — T-1000 "Organ" Routing across Frozen Heterogeneous LLMs:
  Compares 7 strictly defined systems under exact length-normalized Sequence Log-Prob & real FLOPs/latency:
    1. M1_Fast_Backbone_Single           : Fast lightweight backbone (`<= 0.6B`)
    2. M2_Largest_Single_Model           : Largest single model in the cached pool (`Llama-3.2-3B`)
    3. M3_Confidence_Cascade_EqualFLOPs  : Non-spatial entropy cascade (`M1 -> M2`), matched to M6's EXACT mean FLOPs!
    4. M4_CoordFree_MLPRouter_EqualFLOPs : Parameter-matched (~64K) Coord-Free MLP router, matched to M6's EXACT mean FLOPs!
    5. M5_Full_Pool_SeqLogProb_Ensemble  : Runs ALL pool models on every query and averages candidate log-probs
    6. M6_Mosaic_3D_Liquid_Symbiosis     : Native 3D Deficit Atlas TNN (~64K) + Inertial-Asymmetry Tiles (N=16)
                                           + HGv4 Do-No-Harm deadband dispatching ONLY when M1 enters a deficit Voronoi basin!
    7. M7_Oracle_Upper_Bound             : Ideal per-query organ selection upper bound

Key Metrics:
  - Test Accuracy (%)
  - % of Oracle Gap Closed over M1 AND over M2
  - Mean FLOPs (GFLOPs/query) & Real Measured Latency (ms/query) & FLOPs Reduction vs M2 / M5
  - Do-No-Harm Regression Rate (%): P(system wrong | M1 was right)
"""
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn_v16_mosaic.mosaic_3d_atlas import build_exp73_atlas_model


def build_backbone_routing_features(
    h_bb: np.ndarray,      # (N, 5, D_bb) float16
    ent_bb: np.ndarray,    # (N,) float32
    mar_bb: np.ndarray,    # (N,) float32
    tr_idx: np.ndarray,
    pca_dim: int = 24,
) -> Tuple[np.ndarray, int]:
    """
    Constructs leakage-free routing input features ONLY from the fast backbone's own
    50%/75%/100% hidden states (projected via train-split SVD to compact signal-only `k <= 24`
    with isotropic RMS scaling so weak tail singular vectors are NEVER noise-whitened!)
    plus its own scalar entropy and top-2 logit margin! ZERO oracle or other-LLM leakage!
    """
    H_cat = np.concatenate(
        [h_bb[:, 2, :].astype(np.float32), h_bb[:, 3, :].astype(np.float32), h_bb[:, 4, :].astype(np.float32)],
        axis=-1,
    )
    mu = H_cat[tr_idx].mean(axis=0, keepdims=True)
    Hc = H_cat - mu
    # Compact SVD strictly on train split, capped at N_tr // 6 to prevent tail-noise overfitting!
    _, _, Vt = np.linalg.svd(Hc[tr_idx], full_matrices=False)
    k = min(pca_dim, Vt.shape[0], max(8, len(tr_idx) // 6))
    Z = Hc @ Vt[:k].T  # (N, k)
    rms = max(1e-4, float(np.sqrt(np.mean(Z[tr_idx] ** 2))))
    Z = (Z / rms).astype(np.float32)

    # Append normalized backbone entropy & top-2 margin (2 scalar non-oracle confidence cues)
    e_n = (ent_bb - ent_bb[tr_idx].mean()) / max(1e-4, float(ent_bb[tr_idx].std()))
    m_n = (mar_bb - mar_bb[tr_idx].mean()) / max(1e-4, float(mar_bb[tr_idx].std()))
    feats = np.concatenate([Z, e_n[:, None], m_n[:, None]], axis=-1).astype(np.float32)
    return feats, int(feats.shape[1])


def calibrate_cost_aware_routing(
    solv_probs: np.ndarray,      # (N, M) predicted P(model_m solves query)
    bb_idx: int,
    gflops_vec: np.ndarray,      # (M,) GFLOPs per model
    target_gflops: float,
    use_hgv4_deadband: bool = False,
    hgv4_tau_bb: float = 0.72,
    fixed_lam: float = None,
) -> Tuple[np.ndarray, float]:
    """
    Selects the organ `m* = argmax_m [ P_hat(m solves x) - lam * extra_cost(m) ]`
    where `extra_cost(bb) = 0` and `extra_cost(m != bb) = gflops_vec[m] / max(gflops_vec)`.
    If `use_hgv4_deadband=True`, stays on backbone `bb_idx` whenever `P_hat(bb solves x) >= hgv4_tau_bb`
    (Do-No-Harm protection against overwriting a healthy backbone answer!).
    When `fixed_lam` is None, binary-searches `lam` on validation data to match `target_gflops` cleanly!
    """
    M = len(gflops_vec)
    norm_cost = gflops_vec / max(1e-5, float(np.max(gflops_vec)))
    extra_cost = norm_cost.copy()
    extra_cost[bb_idx] = 0.0

    def _route_with_lam(lam: float) -> Tuple[np.ndarray, float]:
        util = solv_probs - lam * extra_cost[None, :]
        choice = np.argmax(util, axis=-1)
        if use_hgv4_deadband:
            best_spec_gain = np.max(solv_probs, axis=-1) - solv_probs[:, bb_idx]
            stay_bb = (solv_probs[:, bb_idx] >= hgv4_tau_bb) & (best_spec_gain < 0.12)
            choice = np.where(stay_bb, bb_idx, choice)
        # Real compute spent: always pay backbone M1 + specialist cost ONLY if choice != bb_idx!
        total_fl = gflops_vec[bb_idx] + np.where(choice == bb_idx, 0.0, gflops_vec[choice])
        return choice, float(total_fl.mean())

    if fixed_lam is not None:
        ch, _ = _route_with_lam(fixed_lam)
        return ch, float(fixed_lam)

    lo, hi = 0.0, 2.5
    best_lam, best_gap = 0.15, 1e9
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        _, fl = _route_with_lam(mid)
        if abs(fl - target_gflops) < best_gap:
            best_gap, best_lam = abs(fl - target_gflops), mid
        if fl > target_gflops:
            lo = mid
        else:
            hi = mid
    ch, _ = _route_with_lam(best_lam)
    return ch, float(best_lam)


def evaluate_routing_choices(
    choice_te: np.ndarray,        # (N_te,) chosen model index in 0..M-1
    correct_mat_te: np.ndarray,   # (N_te, M) bool
    bb_idx: int,
    largest_idx: int,
    gflops_vec: np.ndarray,       # (M,)
    lat_ms_vec: np.ndarray,       # (M,)
    pay_bb_always: bool = True,
) -> Dict[str, float]:
    """Computes exact test accuracy, Oracle Gap Closed, FLOPs, real latency, and Do-No-Harm regression rate."""
    N_te = len(choice_te)
    sys_ok = correct_mat_te[np.arange(N_te), choice_te]
    bb_ok = correct_mat_te[:, bb_idx]
    lg_ok = correct_mat_te[:, largest_idx]
    oracle_ok = correct_mat_te.any(axis=-1)

    acc = float(sys_ok.mean() * 100.0)
    acc_bb = float(bb_ok.mean() * 100.0)
    acc_lg = float(lg_ok.mean() * 100.0)
    acc_or = float(oracle_ok.mean() * 100.0)

    gap_bb = max(1e-5, acc_or - acc_bb)
    gap_lg = max(1e-5, acc_or - acc_lg)
    gap_closed_bb = (acc - acc_bb) / gap_bb * 100.0
    gap_closed_lg = (acc - acc_lg) / gap_lg * 100.0

    # Do-No-Harm Regression Rate: fraction of queries where backbone was RIGHT but router made it WRONG!
    n_bb_right = int(bb_ok.sum())
    reg_rate = float(((bb_ok) & (~sys_ok)).sum() / max(1, n_bb_right) * 100.0)
    rescue_rate = float(((~bb_ok) & (sys_ok)).sum() / max(1, int((~bb_ok).sum())) * 100.0)

    if pay_bb_always:
        fl = gflops_vec[bb_idx] + np.where(choice_te == bb_idx, 0.0, gflops_vec[choice_te])
        ms = lat_ms_vec[bb_idx] + np.where(choice_te == bb_idx, 0.0, lat_ms_vec[choice_te])
    else:
        fl = gflops_vec[choice_te]
        ms = lat_ms_vec[choice_te]

    return {
        "acc_pct": round(acc, 4),
        "oracle_gap_closed_vs_m1_pct": round(float(gap_closed_bb), 3),
        "oracle_gap_closed_vs_m2_pct": round(float(gap_closed_lg), 3),
        "mean_gflops": round(float(fl.mean()), 3),
        "mean_latency_ms": round(float(ms.mean()), 3),
        "flops_vs_m2_ratio": round(float(fl.mean() / max(1e-5, gflops_vec[largest_idx])), 4),
        "bb_regression_rate_pct": round(reg_rate, 3),
        "bb_rescue_rate_pct": round(rescue_rate, 3),
        "specialist_call_rate_pct": round(float((choice_te != bb_idx).mean() * 100.0), 2),
    }


def train_symbiosis_router_seed(
    variant: str,
    feats: np.ndarray,
    correct_mat: np.ndarray,
    task_ids: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    seed: int,
    device: torch.device,
    epochs: int = 45,
    target_params: int = 64000,
) -> Tuple[nn.Module, np.ndarray, np.ndarray, int, float]:
    """
    Trains either `Mosaic3D_Atlas_TNN` or `CoordFree_MLP_Router` (~64K +/- 1.0%) strictly on `tr_idx`
    to predict per-model solvability `P(m solves x)` and returns `(model, va_probs, te_probs, n_p, err)`.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    in_dim = feats.shape[1]
    n_models = correct_mat.shape[1]
    model, n_p, err = build_exp73_atlas_model(variant, in_dim, n_models, target_params)
    model.to(device)

    X_tr = torch.from_numpy(feats[tr_idx]).to(device)
    Y_tr = torch.from_numpy(correct_mat[tr_idx].astype(np.float32)).to(device)
    T_tr = torch.from_numpy(task_ids[tr_idx]).to(device)
    X_va = torch.from_numpy(feats[va_idx]).to(device)
    Y_va = torch.from_numpy(correct_mat[va_idx].astype(np.float32)).to(device)
    X_te = torch.from_numpy(feats[te_idx]).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    best_va_loss = 1e9
    best_state = None

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(X_tr.shape[0], device=device)
        for st in range(0, X_tr.shape[0], 64):
            idx = perm[st : st + 64]
            opt.zero_grad(set_to_none=True)
            s_lg, t_lg, p3 = model(X_tr[idx])
            loss = F.binary_cross_entropy_with_logits(s_lg, Y_tr[idx]) + 0.55 * F.cross_entropy(t_lg, T_tr[idx])
            if hasattr(model, "steric_loss"):
                # Direct native 3D Voronoi basin geometry: intra-task cohesion + inter-task centroid margin!
                tb = T_tr[idx]
                c_list = []
                l_coh = p3.new_tensor(0.0)
                n_c = 0
                for tc in range(6):
                    mt = tb == tc
                    if mt.sum() >= 2:
                        cent = p3[mt].mean(dim=0)
                        c_list.append(cent)
                        l_coh = l_coh + (p3[mt] - cent.unsqueeze(0)).pow(2).sum(dim=-1).mean()
                        n_c += 1
                l_sep = p3.new_tensor(0.0)
                if len(c_list) >= 2:
                    C_mat = torch.stack(c_list, dim=0)
                    cd = torch.sqrt((C_mat.unsqueeze(1) - C_mat.unsqueeze(0)).pow(2).sum(dim=-1) + 1e-5)
                    eye_c = torch.eye(len(c_list), device=p3.device)
                    l_sep = (F.relu(2.2 - cd) * (1.0 - eye_c)).sum() / max(1.0, len(c_list) * (len(c_list) - 1))
                loss = loss + 0.10 * model.steric_loss() + 0.65 * (l_coh / max(1, n_c)) + 1.20 * l_sep
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sch.step()

        model.eval()
        if ep >= max(1, epochs // 3):
            with torch.no_grad():
                va_lg, va_tlg, _ = model(X_va)
                T_va = torch.from_numpy(task_ids[va_idx]).to(device)
                va_l = float((F.binary_cross_entropy_with_logits(va_lg, Y_va) + 0.35 * F.cross_entropy(va_tlg, T_va)).item())
                if va_l < best_va_loss:
                    best_va_loss = va_l
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        va_probs = torch.sigmoid(model(X_va)[0]).cpu().numpy()
        te_probs = torch.sigmoid(model(X_te)[0]).cpu().numpy()
    return model, va_probs, te_probs, n_p, err
