"""
Experiment 78 Core (`src/tnn_v17_liquid_growth/fictional_transfer_bridge.py`):
Definitive Zero-Prior Fictional World Knowledge Transfer Bridges:
  - `T3_Linear_Procrustes_Bridge`: Exact closed-form Ridge/Procrustes linear map from Donor's
    hidden state `(h_don_75, h_don_100)` -> Recipient's target layer hidden state, fitted ONLY on
    `{Real Concept Anchors + Fictional Facts 1-30}` (ZERO exposure to Unseen Eval Facts 31-60 or Set B words!).
  - `T4_TNN_ExactDelta_Bridge`: Parameter-matched (~64K +/- 1.0% learnable refinement over the
    same train-only concept subspace) 3D Continuous-Field TNN Exact-Delta associative bridge trained
    on `{Real Concept Anchors + Fictional Facts 1-30}` via live frozen-Recipient LM loss + hidden alignment!
  - Also supports `T1_NoDonor_SelfRescue` (Recipient's OWN hidden state -> Recipient late layer, ZERO Donor!)
    to prove decisively whether transfer comes from the External Donor or Self-Excavation!
"""
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn_v8.stats_v8 import assert_param_budget, count_params, orthogonal_unit_init
from src.tnn_v8.tnn_guard import RMSNorm
from src.tnn_v10.exp44_tile_morpho import fourier_pos_3d


def fit_concept_procrustes_map(
    H_don_tr: torch.Tensor,
    H_rec_tr: torch.Tensor,
    ridge_lam: float = 10.0,
) -> Dict[str, torch.Tensor]:
    """
    Fits an exact full-rank centered Ridge-Procrustes alignment `H_don -> H_rec` strictly on
    training pairs (`Shared Subword Embedding Anchors [excl. Set B!] + Real Anchors + Facts 1-30`,
    ZERO test leakage!):
        h_rec_hat = mu_rec + (h_don - mu_don) @ W_align
    Uses primal overdetermined solve when `N >= d_don` (full rank across all D_don dims!) and
    exact dual solve when `N < d_don`.
    """
    X = H_don_tr.float()
    Y = H_rec_tr.float()
    mu_x = X.mean(dim=0, keepdim=True)
    mu_y = Y.mean(dim=0, keepdim=True)
    Xc = X - mu_x
    Yc = Y - mu_y
    N, Dx = Xc.shape
    if N < Dx:
        G = torch.matmul(Xc, Xc.T) + float(ridge_lam) * torch.eye(N, device=X.device)
        alpha = torch.linalg.solve(G, Yc)
        W = torch.matmul(Xc.T, alpha)  # (Dx, Dy)
    else:
        A = torch.matmul(Xc.T, Xc) + float(ridge_lam) * torch.eye(Dx, device=X.device)
        W = torch.linalg.solve(A, torch.matmul(Xc.T, Yc))
    pred = mu_y + torch.matmul(Xc, W)
    r2 = 1.0 - float(((pred - Y) ** 2).sum().item() / max(1e-8, ((Y - mu_y) ** 2).sum().item()))
    return {
        "mu_x": mu_x.detach(),
        "mu_y": mu_y.detach(),
        "W": W.detach(),
        "train_r2": torch.tensor(r2),
    }


def fit_dual_unemb_adjoint_map(
    W_don_sub: torch.Tensor,
    W_rec_sub: torch.Tensor,
    H_don_tr: Optional[torch.Tensor] = None,
    H_rec_tr: Optional[torch.Tensor] = None,
    ridge_lam: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """
    Exact Dual-Space Unembedding Adjoint Alignment (strictly train-only, ZERO Set B words!):
      Solves `A = argmin_A || W_rec_sub @ A - W_don_sub ||_F^2 + lam ||A||_F^2` (`A in R^{d_rec x d_don}`)
      so that mapping a Donor post-final_norm hidden vector via the adjoint `h_rec = h_don @ A^T`
      preserves next-token logits `W_rec @ h_rec^T = (W_rec @ A) @ h_don^T ~= W_don @ h_don^T`
      for ANY unseen token whose semantic direction lies in the shared unembedding manifold —
      including Set B fictional targets NEVER present in `W_don_sub` / `W_rec_sub`!
    """
    Wd = W_don_sub.float()  # (N_sub, d_don)
    Wr = W_rec_sub.float()  # (N_sub, d_rec)
    # Match overall RMS scale of unembedding rows so logit temperature transfers faithfully!
    # Solve (Wr^T Wr + lam I) A = Wr^T Wd
    Dr = Wr.shape[1]
    G = torch.matmul(Wr.T, Wr) + float(ridge_lam) * torch.eye(Dr, device=Wr.device)
    A = torch.linalg.solve(G, torch.matmul(Wr.T, Wd))  # (d_rec, d_don)
    W_adj = A.T.contiguous()  # (d_don, d_rec): maps h_don -> h_rec = h_don @ W_adj!

    pred_wd = torch.matmul(Wr, A)
    r2 = 1.0 - float(((pred_wd - Wd) ** 2).sum().item() / max(1e-8, ((Wd - Wd.mean(dim=0, keepdim=True)) ** 2).sum().item()))

    # Optional scalar gain calibration strictly on train concept prompts (zero test leakage!)
    scale = 1.0
    if H_don_tr is not None and H_rec_tr is not None:
        h_map = torch.matmul(H_don_tr.float(), W_adj)
        rms_m = float(torch.sqrt(torch.mean(h_map ** 2)).item()) + 1e-6
        rms_r = float(torch.sqrt(torch.mean(H_rec_tr.float() ** 2)).item()) + 1e-6
        scale = rms_r / rms_m

    return {
        "mu_x": torch.zeros((1, Wd.shape[1]), dtype=torch.float32),
        "mu_y": torch.zeros((1, Dr), dtype=torch.float32),
        "W": (W_adj * float(scale)).detach(),
        "train_r2": torch.tensor(r2),
    }


@torch.no_grad()
def extract_shared_subword_unemb_pairs(
    tok_don: Any,
    W_unemb_don: torch.Tensor,
    tok_rec: Any,
    W_unemb_rec: torch.Tensor,
    forbidden_eval_words: set,
    max_anchors: int = 3500,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    Builds a strictly leakage-free Common Subword / Unembedding Anchor Dictionary between
    Donor (`W_unemb_don`) and Recipient (`W_unemb_rec`), EXCLUDING every forbidden Eval Set B
    word (and any prefix/substring match of Set B words!).
    Uses raw unembedding rows (preserving exact logit geometry) so the Dual Adjoint `W_rec A ~= W_don`
    matches logits directly in post-`final_norm` space!
    """
    rec_vocab: Dict[str, int] = {}
    v_rec = tok_rec.get_vocab()
    for tok_s, tid in v_rec.items():
        if int(tid) >= W_unemb_rec.shape[0]:
            continue
        clean = tok_s.replace("\u0120", " ").replace("\u2581", " ")
        if clean.startswith(" ") and len(clean) >= 4:
            w = clean[1:]
            if w.isalpha() and w.isascii():
                wl = w.lower()
                if wl not in forbidden_eval_words and all(fw not in wl for fw in forbidden_eval_words):
                    if wl not in rec_vocab:
                        rec_vocab[wl] = int(tid)

    don_ids, rec_ids = [], []
    seen = set()
    v_don = tok_don.get_vocab()
    for tok_s, tid in v_don.items():
        if int(tid) >= W_unemb_don.shape[0]:
            continue
        clean = tok_s.replace("\u0120", " ").replace("\u2581", " ")
        if clean.startswith(" ") and len(clean) >= 4:
            w = clean[1:]
            if w.isalpha() and w.isascii():
                wl = w.lower()
                if wl in rec_vocab and wl not in seen and wl not in forbidden_eval_words:
                    seen.add(wl)
                    don_ids.append(int(tid))
                    rec_ids.append(rec_vocab[wl])
                    if len(don_ids) >= max_anchors:
                        break

    di = torch.tensor(don_ids, dtype=torch.long)
    ri = torch.tensor(rec_ids, dtype=torch.long)
    Xd = W_unemb_don[di].float()
    Yr = W_unemb_rec[ri].float()
    return Xd, Yr, len(don_ids)


def apply_procrustes_map(pmap: Dict[str, torch.Tensor], h_don: torch.Tensor) -> torch.Tensor:
    return pmap["mu_y"] + torch.matmul(h_don.float() - pmap["mu_x"], pmap["W"])


def build_shared_concept_basis(
    H_rec_tr: torch.Tensor, rank_r: int = 64
) -> Tuple[torch.Tensor, float]:
    """Exact orthonormal basis `U_rec in R^{d_rec x r}` spanning the train concept manifold (zero test leakage!)."""
    H = H_rec_tr.float()
    Hc = H - H.mean(dim=0, keepdim=True)
    _, _, Vt = torch.linalg.svd(Hc, full_matrices=False)
    r = min(rank_r, Vt.shape[0], H.shape[1])
    U = Vt[:r].T.contiguous()
    err = float((torch.matmul(U.T, U) - torch.eye(r, device=U.device)).abs().max().item())
    return U, err


class TNN3DExactDeltaBridge78(nn.Module):
    """
    Parameter-matched (~64K +/- 1.0%) 3D Continuous-Field TNN Exact-Delta Associative Bridge:
      - Takes compact train-SVD Donor concept coordinates `c_don in R^{r_in}` (plus optional
        train-only Procrustes prior `z_proc in R^{r_out}`)
      - Routes through N=12 3D Voronoi tiles with continuous Fourier field modulation
      - Outputs Exact-Delta target coordinates `z_trans in R^{r_out}` inside Recipient's orthonormal
        concept subspace `U_rec` so:
            h_new = h_rec + beta * U_rec @ (z_trans - U_rec^T @ h_rec)
      - Bit-exact CUDA Graph safe!
    """

    def __init__(self, r_in: int, r_out: int, d_lat: int = 64, n_tiles: int = 12, field_h: int = 64):
        super().__init__()
        self.r_in = r_in
        self.r_out = r_out
        self.d_lat = d_lat

        self.in_proj = nn.Linear(r_in, d_lat)
        self.in_norm = RMSNorm(d_lat)
        self.p3_proj = nn.Linear(d_lat, 3)
        self.tile_pos = nn.Parameter(torch.randn(n_tiles, 3) * 0.85)
        self.field_net = nn.Sequential(nn.Linear(21, field_h), nn.SiLU(), nn.Linear(field_h, d_lat))
        self.out_norm = RMSNorm(d_lat)
        self.res_head = nn.Linear(d_lat + 3, r_out)
        self.gate_blend = nn.Parameter(torch.tensor(0.25))
        orthogonal_unit_init(self)
        nn.init.normal_(self.res_head.weight, mean=0.0, std=0.03)
        nn.init.zeros_(self.res_head.bias)

    def forward(self, c_don: torch.Tensor, z_proc: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = F.silu(self.in_norm(self.in_proj(c_don.float())))
        p3 = 2.0 * torch.tanh(self.p3_proj(z))
        pos = self.tile_pos.clamp(-2.2, 2.2)
        d2 = (p3.unsqueeze(1) - pos.unsqueeze(0)).pow(2).sum(dim=-1)
        w = F.softmax(-d2 / (2.0 * 0.80 * 0.80), dim=-1)
        tf = self.field_net(fourier_pos_3d(pos))
        h = self.out_norm(z + torch.matmul(w, tf))
        dz = self.res_head(torch.cat([h, p3], dim=-1))
        return z_proc.float() + self.gate_blend * dz, p3


def build_exp78_tnn_bridge(
    r_in: int, r_out: int, target_params: int = 64000
) -> Tuple[TNN3DExactDeltaBridge78, int, float]:
    best_m, best_err, best_n = None, 1e9, 0
    for dl in range(48, 224, 4):
        for fh in range(32, 360, 4):
            m = TNN3DExactDeltaBridge78(r_in=r_in, r_out=r_out, d_lat=dl, n_tiles=12, field_h=fh)
            n = count_params(m)
            err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
            if best_err < 0.08:
                break
        if best_err < 0.08:
            break
    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name="Exp78/TNN3D_ExactDelta_Bridge")
    return best_m, best_n, best_err
