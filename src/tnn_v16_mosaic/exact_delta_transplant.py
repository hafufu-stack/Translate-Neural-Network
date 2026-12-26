"""
Experiment 74 Core (`src/tnn_v16_mosaic/exact_delta_transplant.py`):
Exact-Delta (P209) Orthogonal Subspace Erasure & Replacement Translator + Crystallized <100 KB Patch
+ Type-2 Intra-Model Self-Unsuppression (Zero External Donor!).

Core Mathematical Law (Preserving Recipient Orthogonal Complement `(I - U U^T) h`):
    h_new^(l) = h_rec^(l) + beta * U_rec^(l) * ( z_trans^(l) - (U_rec^(l))^T h_rec^(l) )
where:
  - `U_rec^(l)` in R^{d_rec x r} is an exact orthonormal basis (`U^T U = I_r`, verified < 1e-5)
    extracted via SVD/QR from recipient's training register subspace + answer unembedding directions.
  - `beta` in [0, 1] is the non-oracle `HGv4` clean-calibrated Do-No-Harm gate (`beta -> 0` on
    out-of-domain clean WikiText-2 prose, preventing PPL regression!).
  - Supports 6 strictly matched interventions (~64K +/- 1.0% translator parameters):
      I0_Recipient_Unmodified
      I1_Additive_Steering_Exp68Style      (h + alpha * Delta_h, no subspace erasure, no HGv4 deadband)
      I2_Shuffled_Donor_Replacement        (same I5 translator fed shuffled donor -> causal proof!)
      I3_Matched_Linear_P209_SingleLayer   (matched ~64K linear map at single target layer)
      I4_TNN3D_ExactDelta_SingleLayer      (matched ~64K 3D TNN at single target layer + HGv4)
      I5_TNN3D_ExactDelta_PathwayBand      (matched ~64K 3D TNN synchronized across 2-3 layer band + HGv4,
                                            plus Exp 69A crystallized low-rank BFP16-TMR solid patch <100 KB!)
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
from src.tnn_v14.gpt2_bfp16_vs_ecc import _decode_sm16, _encode_sm16


def build_orthonormal_register_basis(
    h_rec_train: torch.Tensor,
    y_train: torch.Tensor,
    rank_r: int = 32,
    unemb_dirs: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, float]:
    """
    Constructs an exact orthonormal register subspace basis `U in R^{d_rec x r}` (`U^T U = I_r`)
    spanning recipient answer unembedding directions (train candidates only) + task-discriminative
    class means + top principal directions of `h_rec_train`. Zero test-set leakage!
    Returns `(U, max_ortho_err)`.
    """
    H = h_rec_train.float()  # (N, D)
    N, D = H.shape
    r = min(rank_r, D, max(4, N - 1))
    Hc = H - H.mean(dim=0, keepdim=True)

    # Combine supervised class-centroid differences + answer unembedding directions + top SVD directions
    vecs = []
    if unemb_dirs is not None and unemb_dirs.numel() > 0:
        un_c = unemb_dirs.float()
        un_c = un_c - un_c.mean(dim=0, keepdim=True)
        _, _, Vt_u = torch.linalg.svd(un_c, full_matrices=False)
        k_u = min(max(2, r // 2), Vt_u.shape[0])
        vecs.append(Vt_u[:k_u])
    for c in torch.unique(y_train).tolist():
        m = y_train == int(c)
        if m.sum() > 0:
            vecs.append(F.normalize(Hc[m].mean(dim=0, keepdim=True), dim=-1))
    _, _, Vt = torch.linalg.svd(Hc, full_matrices=False)
    basis_cand = torch.cat(vecs + [Vt[:r]], dim=0).T  # (D, K)
    Q, _ = torch.linalg.qr(basis_cand, mode="reduced")
    U = Q[:, :r].contiguous()  # (D, r)
    ortho_err = float((torch.matmul(U.T, U) - torch.eye(r, device=U.device)).abs().max().item())
    return U, ortho_err


class HGv4DomainGate(nn.Module):
    """
    Clean-calibrated Do-No-Harm Domain Gate (`HGv4`):
    Computes Mahalanobis / cosine distance from the target task's training distribution centroid
    vs clean WikiText-2 activations so `beta -> 0` on out-of-domain prose (preserving PPL!)
    while `beta -> 1` inside the target cognitive task manifold!
    """

    def __init__(self, d_rec: int):
        super().__init__()
        self.register_buffer("task_dir", torch.zeros(d_rec))
        self.register_buffer("tau_cos", torch.tensor(0.35, dtype=torch.float32))
        self.register_buffer("sharpness", torch.tensor(48.0, dtype=torch.float32))

    @torch.no_grad()
    def calibrate(self, h_task_tr: torch.Tensor, h_wt2_clean: torch.Tensor) -> Dict[str, float]:
        # Optimal linear domain discriminant direction between task prompts & WikiText-2 prose!
        ht = F.normalize(h_task_tr.float(), dim=-1)
        hw = F.normalize(h_wt2_clean.float(), dim=-1)
        d_vec = ht.mean(dim=0) - hw.mean(dim=0)
        d_vec = d_vec / d_vec.norm().clamp(min=1e-6)
        self.task_dir.copy_(d_vec)

        s_task = torch.matmul(ht, d_vec)
        s_wt2 = torch.matmul(hw, d_vec)
        # Set deadband safely above 99.9th percentile of calibration WikiText-2 prose so clean prose gets beta ~= 0!
        q999_w = float(torch.quantile(s_wt2, 0.999).item())
        q10_t = float(torch.quantile(s_task, 0.10).item())
        tau = max(q999_w + 0.14, 0.60 * q999_w + 0.40 * q10_t)
        self.tau_cos.fill_(tau)
        return {
            "hgv4_tau": round(tau, 4),
            "wt2_q999": round(q999_w, 4),
            "task_q10": round(q10_t, 4),
        }

    def forward(self, h_rec: torch.Tensor) -> torch.Tensor:
        hn = F.normalize(h_rec.float(), dim=-1)
        score = torch.matmul(hn, self.task_dir)
        return torch.sigmoid((score - self.tau_cos) * self.sharpness).unsqueeze(-1)  # (B, 1)


class AdditiveSteeringTranslator74(nn.Module):
    """I1: Parameter-matched (~64K) legacy additive steering (`h + alpha * Delta`, Exp 68 style)."""

    def __init__(self, d_don: int, d_rec: int, d_bot: int = 24):
        super().__init__()
        self.enc = nn.Linear(d_don, d_bot)
        self.norm = RMSNorm(d_bot)
        self.dec = nn.Linear(d_bot, d_rec, bias=False)
        self.alpha = nn.Parameter(torch.tensor(0.8))
        orthogonal_unit_init(self)

    def forward(self, h_don: torch.Tensor, h_rec: torch.Tensor) -> torch.Tensor:
        z = F.silu(self.norm(self.enc(h_don.float())))
        return h_rec.float() + self.alpha * self.dec(z)


class LinearP209Translator74(nn.Module):
    """I3: Parameter-matched (~64K) linear map for single-layer P209 Exact-Delta subspace replacement."""

    def __init__(self, d_don: int, rank_r: int = 32, d_mid: int = 36):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_don, d_mid),
            RMSNorm(d_mid),
            nn.SiLU(),
            nn.Linear(d_mid, rank_r),
        )
        orthogonal_unit_init(self)

    def forward(self, h_don: torch.Tensor) -> torch.Tensor:
        return self.net(h_don.float())


class TNN3DExactDeltaTranslator74(nn.Module):
    """
    I4 (Single-Layer) & I5 (Pathway Band, n_bands=2..3):
    ~64K (+/- 1.0%) 3D Continuous-Field TNN Subspace Translator (Bit-Exact CUDA Graph safe!):
      - Projects Donor hidden state `h_don` into native 3D semantic coordinates `p3 in R^3`
      - Routes through N=12 3D Voronoi tiles with continuous Fourier field modulation
      - Outputs target register coordinates `z_trans` of shape `(B, n_bands, rank_r)`
      - Executes EXACT-DELTA orthogonal subspace erasure & replacement:
            h_new = h_rec + beta * U_rec @ (z_trans - U_rec^T @ h_rec)
      - Supports algebraic crystallization (`crystallize_to_bfp16_solid_patch`) into a compact
        `< 100 KB` low-rank BFP16-TMR solid matrix patch for ultra-fast runtime deployment!
    """

    def __init__(self, d_don: int, rank_r: int = 32, n_bands: int = 1, n_tiles: int = 12, d_lat: int = 32):
        super().__init__()
        self.d_don = d_don
        self.rank_r = rank_r
        self.n_bands = n_bands
        self.n_tiles = n_tiles
        self.d_lat = d_lat

        self.in_proj = nn.Linear(d_don, d_lat)
        self.in_norm = RMSNorm(d_lat)
        self.p3_proj = nn.Linear(d_lat, 3)
        self.tile_pos = nn.Parameter(torch.randn(n_tiles, 3) * 0.85)
        self.field_net = nn.Sequential(nn.Linear(21, d_lat), nn.SiLU(), nn.Linear(d_lat, d_lat))
        self.out_norm = RMSNorm(d_lat)
        self.band_heads = nn.Linear(d_lat + 3, n_bands * rank_r)
        orthogonal_unit_init(self)
        nn.init.normal_(self.band_heads.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.band_heads.bias)

    def forward(self, h_don: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Returns (z_trans [B, n_bands, rank_r], p3 [B, 3])
        z = F.silu(self.in_norm(self.in_proj(h_don.float())))
        p3 = 2.0 * torch.tanh(self.p3_proj(z))
        pos = self.tile_pos.clamp(-2.2, 2.2)
        d2 = (p3.unsqueeze(1) - pos.unsqueeze(0)).pow(2).sum(dim=-1)
        w = F.softmax(-d2 / (2.0 * 0.80 * 0.80), dim=-1)
        tf = self.field_net(fourier_pos_3d(pos))
        h = self.out_norm(z + torch.matmul(w, tf))
        out = self.band_heads(torch.cat([h, p3], dim=-1)).view(-1, self.n_bands, self.rank_r)
        return out, p3

    @torch.no_grad()
    def crystallize_to_bfp16_solid_patch(
        self, H_don_cal: torch.Tensor, l2: float = 5.0
    ) -> Dict[str, Any]:
        """
        Exp 69A-style algebraic crystallization of the 3D TNN translator into a compact,
        single-GEMM low-rank Solid Patch (`W_down [d_don, r_c]`, `W_up [r_c, n_bands * rank_r]`, `bias`)
        quantized to Block-256 Sign-Magnitude BFP16-TMR (< 100 KB total)!
        """
        self.eval()
        dev = H_don_cal.device
        X = H_don_cal.float()  # (N, d_don)
        Y, _ = self.forward(X)  # (N, n_bands, rank_r)
        Y_flat = Y.reshape(X.shape[0], -1)  # (N, K)

        # Fit low-rank solid operator X -> Y_flat via Ridge + truncated SVD (rank r_c = 16 -> ~64 KB in BFP16!)
        mu_x = X.mean(dim=0, keepdim=True)
        Xc = X - mu_x
        N, D = Xc.shape
        K = Y_flat.shape[1]
        mu_y = Y_flat.mean(dim=0, keepdim=True)
        Yc = Y_flat - mu_y
        # Dual ridge solve for exact linear solid matrix W_full (D, K)
        G = torch.matmul(Xc, Xc.T) + float(l2) * torch.eye(N, device=dev)
        alpha = torch.linalg.solve(G, Yc)
        W_full = torch.matmul(Xc.T, alpha)  # (D, K)

        # Factorize W_full = W1 @ W2 with rank r_c = min(16, K, D) so size < 100 KB even for D=3072!
        r_c = min(16, K, D)
        U_s, S_s, Vt_s = torch.linalg.svd(W_full, full_matrices=False)
        sq = torch.sqrt(S_s[:r_c].clamp(min=1e-8))
        W1 = U_s[:, :r_c] * sq.unsqueeze(0)        # (D, r_c)
        W2 = sq.unsqueeze(1) * Vt_s[:r_c, :]       # (r_c, K)
        b_solid = (mu_y - torch.matmul(mu_x, torch.matmul(W1, W2))).squeeze(0)  # (K,)

        # Quantize W1, W2 to Block-256 Sign-Magnitude BFP16-TMR & compute exact byte size!
        def _quant_bfp16_tmr(t: torch.Tensor) -> Tuple[torch.Tensor, int]:
            arr = t.detach().cpu().float().numpy().reshape(-1)
            n_el = arr.size
            n_blk = (n_el + 255) // 256
            pad = n_blk * 256 - n_el
            ap = np.pad(arr, (0, pad)) if pad else arr
            blk = ap.reshape(n_blk, 256)
            mx = np.maximum(np.max(np.abs(blk), axis=1), 1e-6)
            exp2 = np.clip(np.ceil(np.log2(mx)).astype(np.int32), -16, 5)
            sc = np.power(2.0, exp2).astype(np.float32)[:, None]
            q16 = _encode_sm16(blk / sc)
            rec = (_decode_sm16(q16) * sc).reshape(-1)[:n_el]
            n_bytes = n_el * 2 + n_blk * 3  # 16-bit sm16 + 3-copy TMR int8 block exponent!
            return torch.from_numpy(rec).to(dev).view(t.shape), n_bytes

        W1_q, b1 = _quant_bfp16_tmr(W1)
        W2_q, b2 = _quant_bfp16_tmr(W2)
        total_bytes = b1 + b2 + b_solid.numel() * 2
        return {
            "W1": W1_q,
            "W2": W2_q,
            "bias": b_solid,
            "n_bands": self.n_bands,
            "rank_r": self.rank_r,
            "patch_bytes": int(total_bytes),
            "patch_kb": round(total_bytes / 1024.0, 2),
        }


def apply_solid_patch(patch: Dict[str, Any], h_don: torch.Tensor) -> torch.Tensor:
    z = torch.matmul(torch.matmul(h_don.float(), patch["W1"]), patch["W2"]) + patch["bias"].unsqueeze(0)
    return z.view(-1, patch["n_bands"], patch["rank_r"])


def exact_delta_subspace_replace(
    h_rec: torch.Tensor,
    U_rec: torch.Tensor,
    z_hat: torch.Tensor,
    beta: torch.Tensor,
    z_mu: Optional[torch.Tensor] = None,
    z_sd: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Scale-Calibrated Exact-Delta (P209) Orthogonal Subspace Erasure & Replacement:
      z_trans = z_mu + z_sd * z_hat   (matches Recipient's native register norm scale from Epoch 0!)
      h_new   = h_rec + beta * U_rec @ (z_trans - U_rec^T @ h_rec)
    Guaranteed to leave the orthogonal complement `(I - U U^T) h_rec` 100% invariant!
    """
    h_f = h_rec.float()
    z_trans = z_hat.float()
    if z_mu is not None and z_sd is not None:
        z_trans = z_mu.unsqueeze(0) + z_sd.unsqueeze(0) * z_trans
    z_cur = torch.matmul(h_f, U_rec)              # (B, r)
    delta_r = z_trans - z_cur                     # (B, r) exact erasure + write!
    return h_f + beta.float() * torch.matmul(delta_r, U_rec.T)


def project_donor_states_svd(
    h_don_tr: np.ndarray,
    h_don_te: np.ndarray,
    max_dim: int = 24,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Leakage-free train-split SVD denoising of Donor hidden states (`[75%, 100%]` depths) to
    compact signal-only dimension `k <= min(max_dim, N_tr // 3)` with isotropic global RMS
    scaling (avoids amplifying tail singular noise on test prompts; zero test leakage!).
    """
    Xtr = h_don_tr.astype(np.float32)
    Xte = h_don_te.astype(np.float32)
    mu = Xtr.mean(axis=0, keepdims=True)
    Xc_tr = Xtr - mu
    Xc_te = Xte - mu
    _, _, Vt = np.linalg.svd(Xc_tr, full_matrices=False)
    k = min(max_dim, Vt.shape[0], max(4, Xtr.shape[0] // 3))
    Ztr = Xc_tr @ Vt[:k].T
    Zte = Xc_te @ Vt[:k].T
    rms = float(np.sqrt(np.mean(Ztr ** 2))) + 1e-4
    return torch.from_numpy((Ztr / rms).astype(np.float32)), torch.from_numpy((Zte / rms).astype(np.float32))


def build_exp74_translator(
    variant: str, d_don: int, d_rec: int, rank_r: int = 32, n_bands: int = 1, target_params: int = 64000
) -> Tuple[nn.Module, int, float]:
    """Builds strictly parameter-matched (~64K +/- 1.0%) Exp 74 translator across I1/I3/I4/I5."""
    best_m, best_err, best_n = None, 1e9, 0
    if variant == "I1_Additive_Steering_Exp68Style":
        for db in range(8, 128, 1):
            m = AdditiveSteeringTranslator74(d_don=d_don, d_rec=d_rec, d_bot=db)
            n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
        # If step size of (d_don + d_rec) > 1280 makes pure 1-layer jump > 1%, refine with tiny residual!
        if best_err > 1.0:
            # Fine-tune cleanly by adding a tiny bottleneck MLP inside I1
            class _FineAdditive(nn.Module):
                def __init__(self, d_d, d_r, db, mh):
                    super().__init__()
                    self.enc = nn.Linear(d_d, db)
                    self.mid = nn.Sequential(nn.Linear(db, mh), nn.SiLU(), nn.Linear(mh, db))
                    self.norm = RMSNorm(db)
                    self.dec = nn.Linear(db, d_r, bias=False)
                    self.alpha = nn.Parameter(torch.tensor(0.8))
                    orthogonal_unit_init(self)

                def forward(self, h_d, h_r):
                    z0 = F.silu(self.enc(h_d.float()))
                    z = self.norm(z0 + 0.5 * self.mid(z0))
                    return h_r.float() + self.alpha * self.dec(z)

            best_err = 1e9
            base_db = max(8, int(target_params // max(1, (d_don + d_rec))) - 2)
            for db in range(max(8, base_db - 4), base_db + 5):
                for mh in range(4, 160, 2):
                    m = _FineAdditive(d_don, d_rec, db, mh)
                    n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
                    if err < best_err:
                        best_err, best_m, best_n = err, m, n
    elif variant == "I3_Matched_Linear_P209_SingleLayer":
        base_dm = max(8, int(round((target_params - rank_r) / float(max(1, d_don + rank_r + 2)))))
        for dm in range(max(6, base_dm - 24), base_dm + 25):
            m = LinearP209Translator74(d_don=d_don, rank_r=rank_r, d_mid=dm)
            n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
        if best_err > 1.0:
            class _FineLin(nn.Module):
                def __init__(self, d_d, r_r, dm, mh):
                    super().__init__()
                    self.p1 = nn.Linear(d_d, dm)
                    self.mid = nn.Sequential(nn.Linear(dm, mh), nn.SiLU(), nn.Linear(mh, dm))
                    self.norm = RMSNorm(dm)
                    self.p2 = nn.Linear(dm, r_r)
                    orthogonal_unit_init(self)

                def forward(self, h_d):
                    z = F.silu(self.p1(h_d.float()))
                    return self.p2(self.norm(z + 0.5 * self.mid(z)))

            best_err = 1e9
            for dm in range(max(8, base_dm - 4), base_dm + 5):
                for mh in range(4, 160, 2):
                    m = _FineLin(d_don, rank_r, dm, mh)
                    n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
                    if err < best_err:
                        best_err, best_m, best_n = err, m, n
    elif variant in ("I4_TNN3D_ExactDelta_SingleLayer", "I5_TNN3D_ExactDelta_PathwayBand"):
        nb = 1 if variant == "I4_TNN3D_ExactDelta_SingleLayer" else n_bands
        b_lin = float(d_don + nb * rank_r + 30)
        base_dl = max(12, int(round((-b_lin + math.sqrt(b_lin * b_lin + 4.0 * float(target_params))) * 0.5)))
        for dl in range(max(10, base_dl - 12), base_dl + 16):
            for nt in (10, 12, 16):
                m = TNN3DExactDeltaTranslator74(d_don=d_don, rank_r=rank_r, n_bands=nb, n_tiles=nt, d_lat=dl)
                n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
        if best_err > 1.0:
            # Fine-tune via field_net hidden width!
            class _FineTNN(TNN3DExactDeltaTranslator74):
                def __init__(self, d_d, r_r, n_b, n_t, d_l, fh):
                    super().__init__(d_d, r_r, n_b, n_t, d_l)
                    self.field_net = nn.Sequential(nn.Linear(21, fh), nn.SiLU(), nn.Linear(fh, d_l))
                    orthogonal_unit_init(self)

            best_err = 1e9
            for dl in range(max(12, base_dl - 24), base_dl + 8, 2):
                for fh in range(16, 420, 2):
                    m = _FineTNN(d_don, rank_r, nb, 12, dl, fh)
                    n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
                    if err < best_err:
                        best_err, best_m, best_n = err, m, n
    else:
        raise ValueError(variant)
    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name=f"Exp74/{variant}")
    return best_m, best_n, best_err
