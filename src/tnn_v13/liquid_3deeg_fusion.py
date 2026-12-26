"""
Experiment 59 Core (`src/tnn_v13/liquid_3deeg_fusion.py`):
Real-World 3D Scalp Electrode Network (`PhysioNet eegmmidb`: 64-Channel International 10-10 3D (x,y,z) EEG)
Unified A+B Autonomous Loop:
  - Non-Oracle `LiquidRepairGuard (HGv4)` quarantines unlabeled stealth-poisoned / silent electrodes
  - 3D Continuous-Field Liquid TNN flows healthy rim tiles into the vacated 3D scalp crater to
    spatially interpolate the cortical potential field!

5 Strictly Parameter-Matched Models (~64,000 +/- 1.0%, 100% bit-exact CUDA Graph compatible):
  - E1_Spatial3D_GNN                  : 3D electrode distance GCN + temporal Conv/GRU (unprotected graph)
  - E2_Spatial3D_Transformer          : 3D scalp Fourier pos embeddings + Multi-Head Spatial Transformer
  - E3_CoordFree_Set_Rebalance_HGv4   : Coordinate-free N=16 tiles + HGv4 quarantine + port rebalancing
  - E4_LiquidTNN_3D_HealOFF_HGv4      : 3D scalp continuous-field tiles + HGv4 quarantine ONLY (frozen)
  - E5_LiquidTNN_3D_HealON_HGv4       : EXACT SAME checkpoint as E4 with 3D liquid crater inflow!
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
from .liquid_sensor_metrla import CACHE_V13_DIR

MODELS_59_TRAIN = [
    "E1_Spatial3D_GNN",
    "E2_Spatial3D_Transformer",
    "E3_CoordFree_Set_Rebalance_HGv4",
    "E4_LiquidTNN_3D_Base_HGv4",  # Evaluated as E4_HealOFF AND E5_HealON on EXACT SAME checkpoint!
]

MODELS_59_EVAL = [
    "E1_Spatial3D_GNN",
    "E2_Spatial3D_Transformer",
    "E3_CoordFree_Set_Rebalance_HGv4",
    "E4_LiquidTNN_3D_HealOFF_HGv4",
    "E5_LiquidTNN_3D_HealON_HGv4",
]

SHORT_59 = {
    "E1_Spatial3D_GNN": "E1 3D-GNN",
    "E2_Spatial3D_Transformer": "E2 3D-TF",
    "E3_CoordFree_Set_Rebalance_HGv4": "E3 Set+HG4",
    "E4_LiquidTNN_3D_HealOFF_HGv4": "E4 3D-OFF",
    "E5_LiquidTNN_3D_HealON_HGv4": "E5 3D-ON",
}


def load_physionet_3deeg() -> Dict[str, Any]:
    """Loads real offline-cached 64ch 3D scalp EEG (11 subjects, 3 motor classes, 64 real 3D coords)."""
    d = np.load(CACHE_V13_DIR / "physionet_eeg_64ch_3d.npz")
    coords_3d = d["coords_3d"].astype(np.float32)  # (64, 3)
    dist_3d = d["dist_3d"].astype(np.float32)      # (64, 64)
    adj_3d = d["adj_3d"].astype(np.float32)        # (64, 64)

    # 4 contiguous 3D scalp craters (16/64 = 25% nearest electrodes to 4 canonical 3D cortical poles!)
    # Left Motor (-1.06, 0, 1.06), Right Motor (+1.06, 0, 1.06), Frontal (0, 1.06, 1.06), Parietal (0, -1.06, 1.06)
    poles = np.array([
        [-1.06, 0.0, 1.06],
        [1.06, 0.0, 1.06],
        [0.0, 1.06, 1.06],
        [0.0, -1.06, 1.06],
    ], dtype=np.float32)
    craters_16: List[List[int]] = []
    for p in poles:
        dists = np.sqrt(((coords_3d - p[None, :]) ** 2).sum(axis=-1))
        craters_16.append(np.argsort(dists)[:16].tolist())

    return {
        "X_train": torch.from_numpy(d["X_train"].astype(np.float32)),  # (M, 40, 64, 2)
        "y_train": torch.from_numpy(d["y_train"].astype(np.int64)),
        "X_val": torch.from_numpy(d["X_val"].astype(np.float32)),
        "y_val": torch.from_numpy(d["y_val"].astype(np.int64)),
        "X_test": torch.from_numpy(d["X_test"].astype(np.float32)),
        "y_test": torch.from_numpy(d["y_test"].astype(np.int64)),
        "coords_3d": torch.from_numpy(coords_3d),
        "dist_3d": torch.from_numpy(dist_3d),
        "adj_3d": torch.from_numpy(adj_3d),
        "craters_16": craters_16,
        "n_classes": 3,
    }


def apply_3deeg_crater(
    x: torch.Tensor,
    crater_mode: str,
    crater_ch: List[int],
    clean_q75: torch.Tensor,
    seed: int = 42,
) -> torch.Tensor:
    """
    Applies strictly UNLABELED 3D scalp craters to `x` (B, T=40, C=64, 2) (NO oracle mask passed to model!):
      - `intact`        : unmodified real 64ch EEG
      - `silent_crater` : 16 contiguous 3D electrodes completely zeroed (silent beacon-free dropout)
      - `stealth_crater`: 16 contiguous 3D electrodes poisoned WITHOUT any disconnect flag:
                          1/3 frozen in-range at clean q75, 1/3 slow low-freq drift in normal range,
                          1/3 high-amplitude spike artifact!
    """
    if crater_mode == "intact":
        return x
    B, T, C, Fdim = x.shape
    xc = x.clone()
    idx = torch.tensor(crater_ch, device=x.device, dtype=torch.long)

    if crater_mode == "silent_crater":
        xc[:, :, idx, :] = 0.0
        return xc

    if crater_mode == "stealth_crater":
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        t_ax = torch.linspace(0.0, 1.0, T, device=x.device).view(1, T, 1)
        q75 = clean_q75.to(x.device)  # (64, 2)
        for k, ch in enumerate(crater_ch):
            sub_type = k % 3
            if sub_type == 0:
                # Strictly in-range freeze at clean q75 (invisible to range-only clipping!)
                xc[:, :, ch, :] = q75[ch].view(1, 1, 2)
            elif sub_type == 1:
                # Smooth low-frequency electrode-gel drift strictly inside normal amplitude range
                drift = 0.85 * torch.sin(math.pi * t_ax + 0.4 * k) + 0.45 * t_ax
                xc[:, :, ch, 0] = drift.squeeze(-1)
                xc[:, :, ch, 1] = 0.65 + 0.15 * t_ax.squeeze(-1)
            else:
                # Intermittent scalp contact spike artifact
                sp = (torch.randn((B, T, 2), generator=g) * 2.8 + 1.8).to(x.device)
                xc[:, :, ch, :] = sp
        return xc

    raise ValueError(f"Unknown crater_mode: {crater_mode}")


# ==============================================================================
# Non-Oracle Electrode-Level HGv4 Sensor Guard (Calibrated ONLY on Clean X_val!)
# ==============================================================================

class ElectrodeHGv4Guard(nn.Module):
    """
    Zero-trainable-parameter non-oracle scalp electrode health detector (`HGv4` front-end):
    Calibrated strictly on clean validation EEG `(M, T=40, 64, 2)`:
      Detects (1) silent zero-variance channels, (2) in-range frozen channels (`var < var_q01`),
      (3) smooth low-frequency drift (`d2 < i2_q01` while displacement high), and (4) contact spikes
      (`|x| > q_hi` or `d1 > i1_q99`). Outputs continuous electrode health `e_ok in [0, 1]` of shape (B, 64).
    100% deterministic, static-shape, bit-exact CUDA Graph compatible (`max_abs_diff == 0.0`).
    """

    def __init__(self, n_ch: int = 64):
        super().__init__()
        self.n_ch = n_ch
        self.register_buffer("q_lo", torch.full((n_ch,), -3.0))
        self.register_buffer("q_hi", torch.full((n_ch,), 3.0))
        self.register_buffer("q_75", torch.full((n_ch, 2), 0.5))
        self.register_buffer("var_q01", torch.full((n_ch,), 1e-3))
        self.register_buffer("i1_q99", torch.full((n_ch,), 2.0))
        self.register_buffer("i2_q01", torch.full((n_ch,), 1e-2))
        self.register_buffer("tau_trip", torch.tensor(0.08, dtype=torch.float32))

    @torch.no_grad()
    def fit_from_clean_eeg(self, X_val: torch.Tensor) -> Dict[str, float]:
        # X_val: (M, T=40, 64, 2)
        dev = self.q_lo.device
        xv = X_val.detach().float()
        x0 = xv[..., 0]  # (M, T, 64) potential trace
        flat0 = x0.reshape(-1, self.n_ch)
        q_lo = torch.quantile(flat0, 0.001, dim=0)
        q_hi = torch.quantile(flat0, 0.999, dim=0)
        q_75 = torch.quantile(xv.reshape(-1, self.n_ch, 2), 0.75, dim=0)  # (64, 2)

        ep_var = x0.var(dim=1, unbiased=False)  # (M, 64)
        d1 = (x0[:, 1:] - x0[:, :-1]).abs().mean(dim=1)  # (M, 64)
        d2 = (x0[:, 2:] - 2.0 * x0[:, 1:-1] + x0[:, :-2]).abs().mean(dim=1)  # (M, 64)

        self.q_lo.copy_(q_lo.to(dev))
        self.q_hi.copy_(q_hi.to(dev))
        self.q_75.copy_(q_75.to(dev))
        self.var_q01.copy_(torch.quantile(ep_var, 0.01, dim=0).clamp(min=1e-4).to(dev))
        self.i1_q99.copy_(torch.quantile(d1, 0.99, dim=0).clamp(min=0.35).to(dev))
        self.i2_q01.copy_(torch.quantile(d2, 0.01, dim=0).clamp(min=1e-3).to(dev))

        h_clean = self._raw_electrode_health(xv.to(dev))
        af = (h_clean < 0.5).float().mean(dim=-1)
        q99 = float(torch.quantile(af, 0.99).item())
        tau = min(0.18, max(0.05, q99 + 0.03))
        self.tau_trip.fill_(tau)
        return {"eeg_guard_tau_trip": round(tau, 4), "clean_q99_anom": round(q99, 4)}

    def _raw_electrode_health(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, 64, 2) -> (B, 64) health in [0, 1]
        x0 = x[..., 0]
        x1 = x[..., 1]
        fin = (torch.isfinite(x0).all(dim=1) & torch.isfinite(x1).all(dim=1)).float()
        x0 = torch.where(torch.isfinite(x0), x0, torch.zeros_like(x0))

        # 1. Silent / Frozen channel detector (zero or sub-q01 temporal variance)
        ep_var = x0.var(dim=1, unbiased=False)  # (B, 64)
        v_thr = 0.08 * self.var_q01.unsqueeze(0)
        h_var = torch.sigmoid((ep_var - v_thr) / (0.25 * v_thr + 1e-6))

        # 2. Smooth low-frequency drift detector (tiny 2nd diff relative to clean i2_q01!)
        d1 = (x0[:, 1:] - x0[:, :-1]).abs().mean(dim=1)
        d2 = (x0[:, 2:] - 2.0 * x0[:, 1:-1] + x0[:, :-2]).abs().mean(dim=1)
        d2_thr = 0.22 * self.i2_q01.unsqueeze(0)
        h_drift = torch.sigmoid((d2 - d2_thr) / (0.25 * d2_thr + 1e-5))

        # 3. Spike / Out-of-Range contact artifact detector
        q_lo = self.q_lo.unsqueeze(0)
        q_hi = self.q_hi.unsqueeze(0)
        span = (q_hi - q_lo).clamp(min=0.5)
        oor_ex = ((x0.amax(dim=1) - (q_hi + 0.25 * span)).clamp(min=0.0) + ((q_lo - 0.25 * span) - x0.amin(dim=1)).clamp(min=0.0)) / span
        h_oor = torch.sigmoid(4.0 - 12.0 * oor_ex)
        j_ex = (d1 - 1.45 * self.i1_q99.unsqueeze(0)).clamp(min=0.0) / self.i1_q99.unsqueeze(0)
        h_jit = torch.sigmoid(4.0 - 8.0 * j_ex)

        return (fin * h_var * h_drift * h_oor * h_jit).clamp(0.0, 1.0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (x_clamped, e_ok [B, 64]) with Do-No-Harm deadband on intact epochs."""
        h_raw = self._raw_electrode_health(x)
        anom_frac = (h_raw < 0.5).float().mean(dim=-1, keepdim=True)  # (B, 1)
        trip = (anom_frac > self.tau_trip).float()  # 0.0 on clean intact EEG!
        e_ok = trip * h_raw + (1.0 - trip) * torch.ones_like(h_raw)
        lim = torch.maximum(self.q_hi.abs(), self.q_lo.abs()).view(1, 1, -1, 1).clamp(min=2.0) * 1.4
        x_safe = torch.clamp(torch.where(torch.isfinite(x), x, torch.zeros_like(x)), -lim, lim)
        return x_safe, e_ok


def _farthest_point_3d(coords: torch.Tensor, n_tiles: int) -> torch.Tensor:
    c_np = coords.detach().cpu().numpy()
    chosen = [0]
    d2 = ((c_np - c_np[0]) ** 2).sum(axis=-1)
    for _ in range(1, n_tiles):
        nxt = int(np.argmax(d2))
        chosen.append(nxt)
        d2 = np.minimum(d2, ((c_np - c_np[nxt]) ** 2).sum(axis=-1))
    return torch.from_numpy(c_np[chosen].astype(np.float32))


# ==============================================================================
# 1. E1: Spatial 3D GNN (Unprotected Fixed Scalp Graph — Propagates Unlabeled Poison!)
# ==============================================================================

class Spatial3DGNN59(nn.Module):
    def __init__(self, adj_3d: torch.Tensor, n_classes: int = 3, d_hid: int = 44, head_h: Optional[int] = None):
        super().__init__()
        self.d_hid = d_hid
        hh = d_hid if head_h is None else int(head_h)
        a_norm = adj_3d / adj_3d.sum(dim=-1, keepdim=True).clamp(min=1e-5)
        self.register_buffer("adj", a_norm)
        self.temp_conv = nn.Sequential(
            nn.Conv1d(2, d_hid, kernel_size=5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv1d(d_hid, d_hid, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
        )
        self.gcn1 = nn.Linear(2 * d_hid, d_hid)
        self.n1 = RMSNorm(d_hid)
        self.gcn2 = nn.Linear(2 * d_hid, d_hid)
        self.n2 = RMSNorm(d_hid)
        self.gru = nn.GRU(d_hid, d_hid, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.Linear(2 * d_hid, hh), nn.SiLU(), nn.Linear(hh, n_classes))
        orthogonal_unit_init(self)

    def forward(self, x: torch.Tensor, heal_on: bool = False) -> torch.Tensor:
        # x: (B, T=40, C=64, 2)
        B, T, C, _ = x.shape
        D = self.d_hid
        xt = x.permute(0, 2, 3, 1).reshape(B * C, 2, T)
        h = self.temp_conv(xt)  # (B*C, D, S=10)
        S = h.shape[-1]
        h = h.view(B, C, D, S).permute(0, 3, 1, 2)  # (B, S, C, D)

        g1 = torch.einsum("ij,bsjd->bsid", self.adj, h)
        h = self.n1(h + F.silu(self.gcn1(torch.cat([h, g1], dim=-1))))
        g2 = torch.einsum("ij,bsjd->bsid", self.adj, h)
        h = self.n2(h + F.silu(self.gcn2(torch.cat([h, g2], dim=-1))))

        # Pool across 64 scalp electrodes then run temporal GRU
        hp = h.mean(dim=2)  # (B, S, D)
        out, _ = self.gru(hp)
        return self.head(torch.cat([out.mean(dim=1), out[:, -1]], dim=-1))


# ==============================================================================
# 2. E2: Spatial 3D Transformer with 3D Scalp Coordinates
# ==============================================================================

class Spatial3DTransformer59(nn.Module):
    def __init__(self, coords_3d: torch.Tensor, n_classes: int = 3, d_model: int = 48, n_heads: int = 4, d_ff: int = 128):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.register_buffer("coords_3d", coords_3d.clone())
        self.temp_conv = nn.Sequential(
            nn.Conv1d(2, d_model, kernel_size=5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
        )
        self.pos_enc = nn.Linear(21, d_model)
        self.n1 = RMSNorm(d_model)
        self.qkv1 = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o1 = nn.Linear(d_model, d_model, bias=False)
        self.n2 = RMSNorm(d_model)
        self.ff1 = nn.Sequential(nn.Linear(d_model, d_ff), nn.SiLU(), nn.Linear(d_ff, d_model))
        self.n3 = RMSNorm(d_model)
        self.qkv2 = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o2 = nn.Linear(d_model, d_model, bias=False)
        self.n4 = RMSNorm(d_model)
        self.ff2 = nn.Sequential(nn.Linear(d_model, d_ff), nn.SiLU(), nn.Linear(d_ff, d_model))
        self.head = nn.Linear(d_model, n_classes)
        orthogonal_unit_init(self)

    def _attn(self, x: torch.Tensor, qkv: nn.Linear, o_proj: nn.Linear) -> torch.Tensor:
        B, C, D = x.shape
        H, Hd = self.n_heads, self.head_dim
        q, k, v = qkv(x).chunk(3, dim=-1)
        q = q.view(B, C, H, Hd).transpose(1, 2)
        k = k.view(B, C, H, Hd).transpose(1, 2)
        v = v.view(B, C, H, Hd).transpose(1, 2)
        att = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(Hd)), dim=-1)
        return o_proj(torch.matmul(att, v).transpose(1, 2).contiguous().view(B, C, D))

    def forward(self, x: torch.Tensor, heal_on: bool = False) -> torch.Tensor:
        B, T, C, _ = x.shape
        h = self.temp_conv(x.permute(0, 2, 3, 1).reshape(B * C, 2, T)).mean(dim=-1).view(B, C, self.d_model)
        h = h + self.pos_enc(fourier_pos_3d(self.coords_3d)).unsqueeze(0)
        h = h + self._attn(self.n1(h), self.qkv1, self.o1)
        h = h + self.ff1(self.n2(h))
        h = h + self._attn(self.n3(h), self.qkv2, self.o2)
        h = h + self.ff2(self.n4(h))
        return self.head(h.mean(dim=1))


# ==============================================================================
# 3. E3: Coordinate-Free Set Tiles + Symmetric HGv4 Quarantine + Port Rebalance
# ==============================================================================

class CoordFreeSetEEG59(nn.Module):
    def __init__(self, n_ch: int = 64, n_tiles: int = 16, n_classes: int = 3, d_tile: int = 36, ffn_h: int = 144):
        super().__init__()
        self.n_ch = n_ch
        self.n_tiles = n_tiles
        self.d_tile = d_tile
        self.eeg_guard = ElectrodeHGv4Guard(n_ch)
        self.temp_conv = nn.Sequential(
            nn.Conv1d(2, d_tile, kernel_size=5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv1d(d_tile, d_tile, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
        )
        self.assign_logits = nn.Parameter(torch.randn(n_tiles, n_ch) * 0.6)
        self.slot_bias = nn.Parameter(torch.randn(n_tiles, d_tile) * 0.2)
        self.q_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.k_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.v_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.cell = nn.GRUCell(2 * d_tile, d_tile)
        self.ffn = nn.Sequential(nn.Linear(d_tile, ffn_h), nn.SiLU(), nn.Linear(ffn_h, d_tile))
        self.out_norm = RMSNorm(d_tile)
        self.head = nn.Sequential(nn.Linear(d_tile, ffn_h), nn.SiLU(), nn.Linear(ffn_h, n_classes))
        orthogonal_unit_init(self)

    def forward(self, x: torch.Tensor, heal_on: bool = True) -> torch.Tensor:
        B, T, C, _ = x.shape
        N, D = self.n_tiles, self.d_tile
        xs, e_ok = self.eeg_guard(x)  # Non-oracle quarantine! (B, 64)
        hf = self.temp_conv(xs.permute(0, 2, 3, 1).reshape(B * C, 2, T))
        S = hf.shape[-1]
        hf = hf.view(B, C, D, S).permute(0, 3, 1, 2)  # (B, S, 64, D)

        rf_w = F.softmax(self.assign_logits, dim=-1).unsqueeze(0) * e_ok.unsqueeze(1)  # (B, N, 64)
        t_cov = rf_w.sum(dim=-1)  # (B, N)
        t_ok = (t_cov > 0.12).float()
        rf_norm = rf_w / t_cov.unsqueeze(-1).clamp(min=1e-4)

        h = x.new_zeros((B, N, D))
        for s in range(S):
            obs = torch.einsum("bnc,bcd->bnd", rf_norm, hf[:, s]) + self.slot_bias.unsqueeze(0)
            logits = torch.bmm(self.q_proj(h), self.k_proj(h).transpose(1, 2)) * (1.0 / math.sqrt(D))
            logits = logits + torch.log(t_ok.unsqueeze(1).clamp(min=1e-4))
            msg = torch.bmm(F.softmax(logits, dim=-1), self.v_proj(h))
            h_new = self.cell(torch.cat([obs, msg], dim=-1).reshape(B * N, 2 * D), h.reshape(B * N, D)).view(B, N, D)
            h = (h_new + 0.25 * self.ffn(h_new)) * t_ok.unsqueeze(-1)

        tl = self.head(self.out_norm(h))
        w = t_ok / t_ok.sum(dim=-1, keepdim=True).clamp(min=1.0)
        return (tl * w.unsqueeze(-1)).sum(dim=1)


# ==============================================================================
# 4. E4 (HealOFF) & E5 (HealON, SAME Ckpt): Unified A+B 3D Liquid EEG + HGv4
# ==============================================================================

class LiquidTNN3DEEG59(nn.Module):
    """
    Unified A+B Architecture on real 3D 64ch Scalp EEG (`PhysioNet eegmmidb`):
      - `eeg_guard` (`HGv4`): non-oracularly identifies and quarantines silent OR stealth-poisoned
        3D scalp electrodes without any disconnect flag or oracle mask!
      - `E4 (heal_on=False)`: quarantines poisoned electrodes & dead tiles, keeping tile coords frozen.
      - `E5 (heal_on=True, EXACT SAME checkpoint!)`:
          (1) Computes the 3D scalp density void directly from live tile coverage;
          (2) Healthy rim tiles expand their 3D Gaussian RF onto intact surrounding motor/frontal/parietal
              electrodes AND physically flow across the 3D scalp sphere into the quarantined crater;
          (3) Updates tile functional parameters via the continuous 3D Fourier field `field_net(p_i(t))`,
              interpolating the missing cortical region cleanly!
    """

    def __init__(self, coords_3d: torch.Tensor, n_tiles: int = 16, n_classes: int = 3, d_tile: int = 36, field_h: int = 160):
        super().__init__()
        self.n_ch = coords_3d.shape[0]
        self.n_tiles = n_tiles
        self.d_tile = d_tile
        self.sigma_rf = 0.55

        self.register_buffer("elec_xyz", coords_3d.clone())                      # (64, 3)
        self.register_buffer("init_tile_xyz", _farthest_point_3d(coords_3d, n_tiles))  # (16, 3)

        self.eeg_guard = ElectrodeHGv4Guard(self.n_ch)
        self.temp_conv = nn.Sequential(
            nn.Conv1d(2, d_tile, kernel_size=5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv1d(d_tile, d_tile, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
        )
        self.field_net = nn.Sequential(
            nn.Linear(21, field_h),
            nn.SiLU(),
            nn.Linear(field_h, 2 * d_tile + 1),  # in_scale, in_bias, mass
        )
        self.q_proj = nn.Linear(d_tile, d_tile // 2, bias=False)
        self.k_proj = nn.Linear(d_tile, d_tile // 2, bias=False)
        self.v_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.cell = nn.GRUCell(2 * d_tile, d_tile)
        self.move_net = nn.Linear(2 * d_tile + 1, 3)
        self.out_norm = RMSNorm(d_tile)
        self.head = nn.Sequential(nn.Linear(d_tile, field_h // 2), nn.SiLU(), nn.Linear(field_h // 2, n_classes))
        orthogonal_unit_init(self)

    def forward(self, x: torch.Tensor, heal_on: bool = True) -> torch.Tensor:
        B, T, C, _ = x.shape
        N, D = self.n_tiles, self.d_tile
        e_xyz = self.elec_xyz.to(x.device)  # (64, 3)
        pos = self.init_tile_xyz.to(x.device).unsqueeze(0).expand(B, N, 3).clone()

        xs, e_ok = self.eeg_guard(x)  # Non-oracle electrode quarantine (B, 64)
        hf = self.temp_conv(xs.permute(0, 2, 3, 1).reshape(B * C, 2, T))
        S = hf.shape[-1]
        hf = hf.view(B, C, D, S).permute(0, 3, 1, 2)  # (B, S, 64, D)

        h = x.new_zeros((B, N, D))
        tile_conf = x.new_ones((B, N))

        for s in range(S):
            d2_e = (pos.unsqueeze(2) - e_xyz.view(1, 1, C, 3)).pow(2).sum(dim=-1)  # (B, N, 64)
            rf_base = torch.exp(-d2_e / (2.0 * self.sigma_rf * self.sigma_rf))
            base_cov = rf_base.sum(dim=-1).clamp(min=1e-4)
            live_cov = (rf_base * e_ok.unsqueeze(1)).sum(dim=-1)
            tile_conf = (live_cov / base_cov).clamp(0.0, 1.0)

            if heal_on:
                # Expand continuous 3D RF bandwidth smoothly across crater boundary onto healthy electrodes!
                sig_eff = self.sigma_rf * (1.0 + 1.10 * (1.0 - tile_conf))
                rf_w = torch.exp(-d2_e / (2.0 * sig_eff.unsqueeze(-1).pow(2))) * e_ok.unsqueeze(1)
                rf_w = rf_w / rf_w.sum(dim=-1, keepdim=True).clamp(min=1e-4)
            else:
                rf_w = (rf_base * e_ok.unsqueeze(1)) / live_cov.unsqueeze(-1).clamp(min=1e-4)

            obs_raw = torch.einsum("bnc,bcd->bnd", rf_w, hf[:, s])
            f_out = self.field_net(fourier_pos_3d(pos))
            in_sc = 1.0 + 0.50 * torch.tanh(f_out[..., :D])
            in_bi = 0.35 * torch.tanh(f_out[..., D : 2 * D])
            mass = torch.sigmoid(f_out[..., 2 * D : 2 * D + 1])
            obs = obs_raw * in_sc + in_bi

            diff = pos.unsqueeze(2) - pos.unsqueeze(1)
            dist = torch.sqrt(diff.pow(2).sum(dim=-1) + 1e-5)
            aff_l = torch.bmm(self.q_proj(h), self.k_proj(h).transpose(1, 2)) * (1.0 / math.sqrt(D // 2))
            aff_l = aff_l - 0.30 * dist + torch.log(tile_conf.unsqueeze(1).clamp(min=0.05 if heal_on else 1e-4))
            msg = torch.bmm(F.softmax(aff_l, dim=-1), self.v_proj(h))

            h_new = self.cell(torch.cat([obs, msg], dim=-1).reshape(B * N, 2 * D), h.reshape(B * N, D)).view(B, N, D)
            leak = (1.0 - mass) * 0.80 + 0.20
            if heal_on:
                h = h + leak * (h_new - h)
            else:
                t_alive = (tile_conf > 0.20).float().unsqueeze(-1)
                h = (h + leak * (h_new - h)) * t_alive

            if heal_on:
                # Non-oracle 3D scalp crater liquid inflow: healthy rim tiles flow along 3D scalp surface
                # into the quarantined crater cavity!
                void_w = (1.0 - tile_conf).clamp(min=0.0)
                void_gate = ((void_w.mean(dim=-1, keepdim=True) - 0.05) / 0.15).clamp(0.0, 1.0)
                void_c = (pos * (void_w / void_w.sum(dim=-1, keepdim=True).clamp(min=1e-4)).unsqueeze(-1)).sum(dim=1, keepdim=True)
                to_v = void_c - pos
                dv = torch.sqrt(to_v.pow(2).sum(dim=-1, keepdim=True) + 1e-4)
                rim_pull = void_gate.unsqueeze(-1) * (tile_conf > 0.45).float().unsqueeze(-1) * torch.exp(-dv / 1.2) * (to_v / dv.clamp(min=0.3)) * 0.14
                steric = (diff / (dist.unsqueeze(-1).pow(3) + 0.25)).sum(dim=2) * 0.02
                dp = 0.05 * torch.tanh(self.move_net(torch.cat([obs, msg, (1.0 - tile_conf).unsqueeze(-1)], dim=-1)))
                pos_n = pos + (1.0 - mass) * dp + steric + rim_pull
                # Project smoothly back onto the 3D scalp radius (r = 1.5)
                r_n = torch.sqrt(pos_n.pow(2).sum(dim=-1, keepdim=True) + 1e-5)
                pos = pos_n / r_n * 1.5

        tl = self.head(self.out_norm(h))
        if heal_on:
            w = torch.ones_like(tile_conf) / float(N)
        else:
            t_alive = (tile_conf > 0.20).float()
            w = t_alive / t_alive.sum(dim=-1, keepdim=True).clamp(min=1.0)
        return (tl * w.unsqueeze(-1)).sum(dim=1)


def build_exp59_model(variant: str, adj_3d: torch.Tensor, coords_3d: torch.Tensor, target_params: int = 64000) -> Tuple[nn.Module, int, float]:
    best_m, best_err, best_n = None, 1e9, 0
    if variant == "E1_Spatial3D_GNN":
        for dh in range(56, 74):
            for hh in range(32, 128, 4):
                m = Spatial3DGNN59(adj_3d=adj_3d, n_classes=3, d_hid=dh, head_h=hh)
                n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
    elif variant == "E2_Spatial3D_Transformer":
        for dm in (44, 48, 56, 64):
            for dff in range(64, 240, 4):
                m = Spatial3DTransformer59(coords_3d=coords_3d, n_classes=3, d_model=dm, n_heads=4, d_ff=dff)
                n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
    elif variant == "E3_CoordFree_Set_Rebalance_HGv4":
        for fh in range(120, 480, 4):
            m = CoordFreeSetEEG59(n_ch=64, n_tiles=16, n_classes=3, d_tile=36, ffn_h=fh)
            n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
    elif variant == "E4_LiquidTNN_3D_Base_HGv4":
        for fh in range(140, 560, 4):
            m = LiquidTNN3DEEG59(coords_3d=coords_3d, n_tiles=16, n_classes=3, d_tile=36, field_h=fh)
            n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
    else:
        raise ValueError(variant)
    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name=f"Exp59/{variant}")
    return best_m, best_n, best_err
