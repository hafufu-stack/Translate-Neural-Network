"""
Experiment 58 Core (`src/tnn_v13/liquid_sensor_metrla.py`):
Real-World 2D Traffic Sensor Network (`METR-LA`: 207 Los Angeles Highway Sensors with Real Lat/Lon)
Short-Term Forecasting (12-step history -> 3/6/12-step future horizons) & Zero-Retraining Fault Tests:
  1. Regional Crater Blackout (20% = 41 contiguous sensors & 30% = 62 contiguous sensors across 4 LA hubs)
  2. Random 25% Sensor Dropout
  3. Progressive Degradation (ramping dropout + drift across time)

5 Strictly Parameter-Matched Models (~80,000 +/- 1.0%, 100% bit-exact CUDA Graph compatible):
  - G1_GraphWaveNet_AdaptiveAdj  : Real distance adj + learned adaptive adj + Dilated TCN + Graph Diffusion
  - G2_SpatialMasked_Transformer : 2D lat/lon Fourier embeddings + Multi-Head Spatial Self-Attention
  - G3_CoordFree_Set_PortRebalance: Coordinate-free M=32 tiles + non-oracle port coverage rebalancing
  - G4_LiquidTNN_2D_HealOFF      : Real 2D (x,y) continuous-field M=32 tiles, frozen during blackout
  - G5_LiquidTNN_2D_HealON       : EXACT SAME checkpoint as G4 with non-oracle 2D liquid crater inflow
                                   & continuous spatial Gaussian field interpolation!
"""
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn_v8.stats_v8 import assert_param_budget, count_params, orthogonal_unit_init
from src.tnn_v8.tnn_guard import RMSNorm

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_V13_DIR = REPO_ROOT / "data" / "real_spatial_v13"

MODELS_58_TRAIN = [
    "G1_GraphWaveNet_AdaptiveAdj",
    "G2_SpatialMasked_Transformer",
    "G3_CoordFree_Set_PortRebalance",
    "G4_LiquidTNN_2D_Base",  # Evaluated as G4_HealOFF AND G5_HealON on the EXACT SAME checkpoint!
]

MODELS_58_EVAL = [
    "G1_GraphWaveNet_AdaptiveAdj",
    "G2_SpatialMasked_Transformer",
    "G3_CoordFree_Set_PortRebalance",
    "G4_LiquidTNN_2D_HealOFF",
    "G5_LiquidTNN_2D_HealON",
]

SHORT_58 = {
    "G1_GraphWaveNet_AdaptiveAdj": "G1 GraphWNet",
    "G2_SpatialMasked_Transformer": "G2 SpatTF",
    "G3_CoordFree_Set_PortRebalance": "G3 SetRebal",
    "G4_LiquidTNN_2D_HealOFF": "G4 Liq2D-OFF",
    "G5_LiquidTNN_2D_HealON": "G5 Liq2D-ON",
}

HORIZONS_58 = (3, 6, 12)  # 15 min, 30 min, 60 min ahead


def verify_v13_cache_ready() -> Dict[str, Any]:
    mpath = CACHE_V13_DIR / "manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"Missing real spatial V13 manifest: {mpath}")
    man = json.loads(mpath.read_text(encoding="utf-8"))
    for ds_name, info in man["datasets"].items():
        fp = CACHE_V13_DIR / info["file"]
        if not fp.exists():
            raise FileNotFoundError(f"Missing cached real dataset {fp}")
    return man


def load_metrla_windows(
    max_train: int = 3600,
    max_val: int = 512,
    max_test: int = 640,
    in_steps: int = 12,
) -> Dict[str, Any]:
    """
    Loads real METR-LA 207-sensor windows strictly offline from `data/real_spatial_v13/metr_la_207.npz`.
    Chronological train (70%) / val (10%) / test (20%) with zero future leakage.
    Returns X (M, 12, 207, 2) [z_speed, tod], Y (M, 3, 207) [raw mph at h=3,6,12], Y_mask (M, 3, 207).
    """
    d = np.load(CACHE_V13_DIR / "metr_la_207.npz")
    sp_raw = d["speed_raw"].astype(np.float32)       # (T, 207)
    sp_fill = d["speed_filled"].astype(np.float32)   # (T, 207)
    vmask = d["valid_mask"].astype(np.float32)       # (T, 207)
    tod = d["tod"].astype(np.float32)                # (T,)
    coords_norm = d["coords_norm"].astype(np.float32)  # (207, 2) in [-1.5, 1.5]^2
    dist_km = d["dist_km"].astype(np.float32)        # (207, 207)
    adj = d["adj"].astype(np.float32)                # (207, 207)
    mu = float(d["speed_mean"][0])
    sd = float(d["speed_std"][0])
    t_tr_end, t_va_end, T_all = [int(x) for x in d["split_bounds"]]

    z_fill = (sp_fill - mu) / max(1e-5, sd)
    max_h = max(HORIZONS_58)

    def _slice_windows(t_start: int, t_end: int, max_n: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        starts = np.arange(t_start, t_end - in_steps - max_h, dtype=np.int64)
        if len(starts) > max_n:
            idx_sub = np.linspace(0, len(starts) - 1, max_n, dtype=np.int64)
            starts = starts[idx_sub]
        M = len(starts)
        X = np.zeros((M, in_steps, 207, 2), dtype=np.float32)
        Y = np.zeros((M, len(HORIZONS_58), 207), dtype=np.float32)
        Ym = np.zeros((M, len(HORIZONS_58), 207), dtype=np.float32)
        for i, st in enumerate(starts):
            X[i, :, :, 0] = z_fill[st : st + in_steps]
            X[i, :, :, 1] = tod[st : st + in_steps, None]
            for hi, h in enumerate(HORIZONS_58):
                tgt = st + in_steps - 1 + h
                Y[i, hi] = sp_raw[tgt]
                Ym[i, hi] = vmask[tgt]
        return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(Ym)

    X_tr, Y_tr, M_tr = _slice_windows(0, t_tr_end, max_train)
    X_va, Y_va, M_va = _slice_windows(t_tr_end, t_va_end, max_val)
    X_te, Y_te, M_te = _slice_windows(t_va_end, T_all, max_test)

    # Precompute 4 geographically distinct regional crater centers on real LA freeway coordinates!
    # Pick 4 well-separated real sensors via farthest-point seeding (West, Central, North-West, East)
    centers_idx = [int(np.argmin(coords_norm[:, 0]))]
    for _ in range(3):
        dmin = np.min(dist_km[:, centers_idx], axis=1)
        centers_idx.append(int(np.argmax(dmin)))

    craters_20 = [np.argsort(dist_km[c])[:41].tolist() for c in centers_idx]  # 41/207 ~= 20% contiguous
    craters_30 = [np.argsort(dist_km[c])[:62].tolist() for c in centers_idx]  # 62/207 ~= 30% contiguous

    return {
        "X_train": X_tr, "Y_train": Y_tr, "M_train": M_tr,
        "X_val": X_va, "Y_val": Y_va, "M_val": M_va,
        "X_test": X_te, "Y_test": Y_te, "M_test": M_te,
        "coords_norm": torch.from_numpy(coords_norm),
        "dist_km": torch.from_numpy(dist_km),
        "adj": torch.from_numpy(adj),
        "speed_mean": mu,
        "speed_std": sd,
        "craters_20": craters_20,
        "craters_30": craters_30,
    }


def apply_metrla_fault(
    x: torch.Tensor,
    fault_mode: str,
    crater_nodes: Optional[List[int]] = None,
    seed: int = 42,
    speed_mean: float = 58.58,
    speed_std: float = 12.82,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Applies real-world sensor faults to METR-LA input `x` (B, T=12, N=207, 2) WITHOUT passing
    any oracle mask to the model!
    Returns (x_corrupted, gt_fault_mask [N] where 1 = faulty node, used ONLY for metric slicing!).
    Note: physical blackout sets raw speed = 0 mph -> z_zero = (0 - mean)/std ~= -4.57!
    """
    B, T, N, _ = x.shape
    xc = x.clone()
    z_zero = -float(speed_mean) / max(1e-5, float(speed_std))
    gt_mask = torch.zeros((N,), device=x.device, dtype=torch.bool)

    if fault_mode == "intact":
        return xc, gt_mask
    if fault_mode in ("crater_20", "crater_30"):
        assert crater_nodes is not None
        idx = torch.tensor(crater_nodes, device=x.device, dtype=torch.long)
        gt_mask[idx] = True
        # Total regional telemetry blackout: speed drops to 0 mph (z_zero) across entire crater!
        xc[:, :, idx, 0] = z_zero
        return xc, gt_mask
    if fault_mode == "random_25":
        rng = np.random.default_rng(int(seed))
        drop = rng.choice(N, size=52, replace=False)  # 52/207 ~= 25%
        idx = torch.tensor(drop, device=x.device, dtype=torch.long)
        gt_mask[idx] = True
        xc[:, :, idx, 0] = z_zero
        return xc, gt_mask
    if fault_mode == "progressive_drift":
        rng = np.random.default_rng(int(seed))
        perm = rng.permutation(N)
        # Ramps from 10% degraded at t=0 up to 35% degraded/blacked-out by t=11
        n_max = 72
        gt_mask[torch.tensor(perm[:n_max], device=x.device, dtype=torch.long)] = True
        for t in range(T):
            frac = 0.10 + 0.25 * (t / max(1, T - 1))
            k = int(round(N * frac))
            bad = torch.tensor(perm[:k], device=x.device, dtype=torch.long)
            half = k // 2
            # Half blackout, half drifting downward
            xc[:, t, bad[:half], 0] = z_zero
            xc[:, t, bad[half:], 0] = xc[:, t, bad[half:], 0] - 1.6 * ((t + 1) / float(T))
        return xc, gt_mask
    raise ValueError(f"Unknown METR-LA fault_mode: {fault_mode}")


def _fourier_pos_2d(pos: torch.Tensor) -> torch.Tensor:
    """2D Fourier positional features: (..., 2) -> (..., 14)."""
    freqs = [1.0, 2.0, 4.0]
    parts = [pos]
    for f in freqs:
        parts.append(torch.sin(f * pos))
        parts.append(torch.cos(f * pos))
    return torch.cat(parts, dim=-1)  # 2 + 12 = 14


def _farthest_point_2d(coords: torch.Tensor, n_tiles: int) -> torch.Tensor:
    """Deterministic farthest-point covering of real 207 LA sensor locations by M tiles."""
    c_np = coords.detach().cpu().numpy()
    N = c_np.shape[0]
    chosen = [0]
    d2 = ((c_np - c_np[0]) ** 2).sum(axis=-1)
    for _ in range(1, n_tiles):
        nxt = int(np.argmax(d2))
        chosen.append(nxt)
        d2 = np.minimum(d2, ((c_np - c_np[nxt]) ** 2).sum(axis=-1))
    return torch.from_numpy(c_np[chosen].astype(np.float32))


def _non_oracle_sensor_health(x: torch.Tensor, z_zero_thr: float = -3.8) -> torch.Tensor:
    """
    Strictly NON-ORACLE live sensor health detector on METR-LA input `x` (B, T, N, 2):
    Flags sensors whose readings are pinned at physical dropout zero (`z < -3.8`) or
    non-finite. Returns live sensor health `s_ok` in [0, 1] of shape (B, T, N).
    """
    sp = x[..., 0]
    fin = torch.isfinite(sp).float()
    sp_f = torch.where(torch.isfinite(sp), sp, torch.zeros_like(sp))
    # Smooth step above physical 0-mph dropout floor (~ -4.57 z-score)
    not_blackout = torch.sigmoid((sp_f - z_zero_thr) * 8.0)
    return (fin * not_blackout).clamp(0.0, 1.0)


# ==============================================================================
# 1. G1: Graph WaveNet (Real Distance Adj + Learned Adaptive Adj + Dilated TCN)
# ==============================================================================

class GraphWaveNet58(nn.Module):
    def __init__(self, adj: torch.Tensor, d_hid: int = 44, n_layers: int = 3, emb_dim: int = 10):
        super().__init__()
        N = adj.shape[0]
        self.n_nodes = N
        self.d_hid = d_hid
        # Row-normalized real forward/backward geodesic adjacency buffers
        a_f = adj / adj.sum(dim=-1, keepdim=True).clamp(min=1e-5)
        a_b = adj.T / adj.T.sum(dim=-1, keepdim=True).clamp(min=1e-5)
        self.register_buffer("adj_f", a_f)
        self.register_buffer("adj_b", a_b)

        # Learned adaptive adjacency embeddings (Graph WaveNet hallmark)
        self.node_e1 = nn.Parameter(torch.randn(N, emb_dim) * 0.1)
        self.node_e2 = nn.Parameter(torch.randn(N, emb_dim) * 0.1)

        self.in_proj = nn.Linear(2, d_hid)
        self.tcn_f = nn.ModuleList([nn.Conv1d(d_hid, d_hid, kernel_size=2, dilation=2 ** i) for i in range(n_layers)])
        self.tcn_g = nn.ModuleList([nn.Conv1d(d_hid, d_hid, kernel_size=2, dilation=2 ** i) for i in range(n_layers)])
        self.gcn_w = nn.ModuleList([nn.Linear(4 * d_hid, d_hid) for _ in range(n_layers)])
        self.norms = nn.ModuleList([RMSNorm(d_hid) for _ in range(n_layers)])
        self.head = nn.Sequential(nn.Linear(d_hid, d_hid), nn.SiLU(), nn.Linear(d_hid, len(HORIZONS_58)))
        orthogonal_unit_init(self)

    def forward(self, x: torch.Tensor, heal_on: bool = False) -> torch.Tensor:
        # x: (B, T=12, N=207, 2) -> (B, 3, N) normalized speed deltas/predictions
        B, T, N, _ = x.shape
        D = self.d_hid
        a_adp = F.softmax(F.relu(torch.matmul(self.node_e1, self.node_e2.T)), dim=-1)  # (N, N)
        h = self.in_proj(x)  # (B, T, N, D)

        for i in range(len(self.tcn_f)):
            dil = 2 ** i
            ht = h.permute(0, 2, 3, 1).reshape(B * N, D, T)
            hp = F.pad(ht, (dil, 0))
            z = torch.tanh(self.tcn_f[i](hp)) * torch.sigmoid(self.tcn_g[i](hp))
            z = z.view(B, N, D, T).permute(0, 3, 1, 2)  # (B, T, N, D)
            # 3-support Graph Diffusion: self, real fwd, real bwd, learned adaptive adj
            g_f = torch.einsum("nm,btmd->btnd", self.adj_f, z)
            g_b = torch.einsum("nm,btmd->btnd", self.adj_b, z)
            g_a = torch.einsum("nm,btmd->btnd", a_adp, z)
            h = self.norms[i](h + self.gcn_w[i](torch.cat([z, g_f, g_b, g_a], dim=-1)))

        out = self.head(h[:, -1])  # (B, N, 3)
        return out.transpose(1, 2).contiguous()


# ==============================================================================
# 2. G2: Spatial-Masked Transformer with 2D Lat/Lon Fourier Embeddings
# ==============================================================================

class SpatialTransformer58(nn.Module):
    def __init__(self, coords_norm: torch.Tensor, d_model: int = 56, n_heads: int = 4, d_ff: int = 128):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.register_buffer("coords_2d", coords_norm.clone())

        self.temp_conv = nn.Sequential(
            nn.Conv1d(2, d_model, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
        )
        self.pos_enc = nn.Linear(14, d_model)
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
        self.head = nn.Linear(d_model, len(HORIZONS_58))
        orthogonal_unit_init(self)

    def _spat_attn(self, x: torch.Tensor, qkv: nn.Linear, o_proj: nn.Linear, key_ok: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        H, Hd = self.n_heads, self.head_dim
        q, k, v = qkv(x).chunk(3, dim=-1)
        q = q.view(B, N, H, Hd).transpose(1, 2)
        k = k.view(B, N, H, Hd).transpose(1, 2)
        v = v.view(B, N, H, Hd).transpose(1, 2)
        att = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(Hd))
        # Non-oracle down-weighting of dead blackout keys
        att = att + torch.log(key_ok.view(B, 1, 1, N).clamp(min=1e-4))
        y = torch.matmul(F.softmax(att, dim=-1), v).transpose(1, 2).contiguous().view(B, N, D)
        return o_proj(y)

    def forward(self, x: torch.Tensor, heal_on: bool = False) -> torch.Tensor:
        B, T, N, _ = x.shape
        s_ok = _non_oracle_sensor_health(x).mean(dim=1)  # (B, N)
        # Temporal summarization per node
        xt = x.permute(0, 2, 3, 1).reshape(B * N, 2, T)
        h = self.temp_conv(xt).mean(dim=-1).view(B, N, self.d_model)
        h = h * s_ok.unsqueeze(-1) + self.pos_enc(_fourier_pos_2d(self.coords_2d)).unsqueeze(0)

        h = h + self._spat_attn(self.n1(h), self.qkv1, self.o1, s_ok)
        h = h + self.ff1(self.n2(h))
        h = h + self._spat_attn(self.n3(h), self.qkv2, self.o2, s_ok)
        h = h + self.ff2(self.n4(h))
        return self.head(h).transpose(1, 2).contiguous()


# ==============================================================================
# 3. G3: Coordinate-Free Set Tiles + Non-Oracle Port Rebalancing (ZERO 2D Space!)
# ==============================================================================

class CoordFreeSetMetrLA58(nn.Module):
    def __init__(self, n_nodes: int = 207, n_tiles: int = 32, d_tile: int = 44, ffn_h: int = 128):
        super().__init__()
        self.n_nodes = n_nodes
        self.n_tiles = n_tiles
        self.d_tile = d_tile
        self.temp_enc = nn.Conv1d(2, d_tile, kernel_size=3, padding=1)
        # Abstract permutation-invariant slot assignments (ZERO 2D lat/lon!)
        self.assign_logits = nn.Parameter(torch.randn(n_tiles, n_nodes) * 0.4)
        self.slot_bias = nn.Parameter(torch.randn(n_tiles, d_tile) * 0.2)
        self.q_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.k_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.v_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.cell = nn.GRUCell(2 * d_tile, d_tile)
        self.ffn = nn.Sequential(nn.Linear(d_tile, ffn_h), nn.SiLU(), nn.Linear(ffn_h, d_tile))
        self.out_norm = RMSNorm(d_tile)
        self.decode_logits = nn.Parameter(torch.randn(n_nodes, n_tiles) * 0.4)
        self.head = nn.Linear(d_tile, len(HORIZONS_58))
        orthogonal_unit_init(self)

    def forward(self, x: torch.Tensor, heal_on: bool = True) -> torch.Tensor:
        B, T, N, _ = x.shape
        M, D = self.n_tiles, self.d_tile
        s_ok = _non_oracle_sensor_health(x)  # (B, T, N)
        xf = F.silu(self.temp_enc(x.permute(0, 2, 3, 1).reshape(B * N, 2, T))).view(B, N, D, T).permute(0, 3, 1, 2)

        rf_w = F.softmax(self.assign_logits, dim=-1).unsqueeze(0).expand(B, M, N)  # (B, M, N)
        h = x.new_zeros((B, M, D))
        for t in range(T):
            # Non-oracle port rebalancing: shift weight away from dead sensors onto surviving ports
            w_eff = rf_w * s_ok[:, t].unsqueeze(1)
            w_sum = w_eff.sum(dim=-1, keepdim=True)
            t_alive = (w_sum.squeeze(-1) > 0.10).float()
            w_norm = w_eff / w_sum.clamp(min=1e-4)
            obs = torch.einsum("bmn,bnd->bmd", w_norm, xf[:, t]) + self.slot_bias.unsqueeze(0)

            logits = torch.bmm(self.q_proj(h), self.k_proj(h).transpose(1, 2)) * (1.0 / math.sqrt(D))
            logits = logits + torch.log(t_alive.unsqueeze(1).clamp(min=1e-4))
            msg = torch.bmm(F.softmax(logits, dim=-1), self.v_proj(h))
            h_new = self.cell(torch.cat([obs, msg], dim=-1).reshape(B * M, 2 * D), h.reshape(B * M, D)).view(B, M, D)
            h = h_new + 0.25 * self.ffn(h_new)

        t_ok_f = (rf_w * s_ok.mean(dim=1).unsqueeze(1)).sum(dim=-1).clamp(0.05, 1.0)
        dec_w = F.softmax(self.decode_logits.unsqueeze(0) + torch.log(t_ok_f.unsqueeze(1)), dim=-1)  # (B, N, M)
        node_h = torch.einsum("bnm,bmd->bnd", dec_w, self.out_norm(h))
        return self.head(node_h).transpose(1, 2).contiguous()


# ==============================================================================
# 4. G4 (HealOFF) & G5 (HealON, SAME Ckpt): 2D Continuous-Field Liquid TNN
# ==============================================================================

class LiquidTNN2DMetrLA58(nn.Module):
    """
    Continuous-Field 2D Liquid Sensor Network on real Los Angeles (lat, lon) coordinates!
      - M=32 liquid tiles live at continuous 2D coordinates `p_m(t)` initialized across the 207 sensors.
      - Each tile reads the highway field strictly through a local 2D Gaussian RF over the 207 sensors,
        and generates its local functional parameters via the index-free 2D Fourier field `field_net(p_m)`.
      - When a regional geographic crater blacks out 20-30% of contiguous LA freeway sensors:
        * `heal_on=False` (G4): tile coordinates stay frozen at `p_m(0)` and decoder reads frozen RFs
                                -> cratered corridor receives degraded dead-tile readouts!
        * `heal_on=True`  (G5, EXACT SAME checkpoint!):
            (1) Non-oracle sensor health detects the contiguous 2D signal void purely from live readings;
            (2) Rim tiles adjacent to the 2D void expand their continuous RF aperture onto healthy
                boundary freeway corridors AND migrate smoothly toward the vacated 2D void;
            (3) The continuous 2D Gaussian decoder interpolates every sensor `g_n` (including all 41-62
                sensors INSIDE the crater!) smoothly from the migrated healthy tiles using real 2D
                physical distance + live tile confidence!
    """

    def __init__(self, coords_norm: torch.Tensor, n_tiles: int = 32, d_tile: int = 44, field_h: int = 160):
        super().__init__()
        self.n_nodes = coords_norm.shape[0]
        self.n_tiles = n_tiles
        self.d_tile = d_tile
        self.sigma_rf = 0.28
        self.sigma_dec = 0.34

        self.register_buffer("sensor_xy", coords_norm.clone())               # (207, 2)
        self.register_buffer("init_tile_xy", _farthest_point_2d(coords_norm, n_tiles))  # (32, 2)

        self.temp_enc = nn.Conv1d(2, d_tile, kernel_size=3, padding=1)
        self.field_net = nn.Sequential(
            nn.Linear(14, field_h),
            nn.SiLU(),
            nn.Linear(field_h, 2 * d_tile + 2),  # in_scale, in_bias, mass, speed
        )
        self.q_proj = nn.Linear(d_tile, d_tile // 2, bias=False)
        self.k_proj = nn.Linear(d_tile, d_tile // 2, bias=False)
        self.v_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.cell = nn.GRUCell(2 * d_tile, d_tile)
        self.move_net = nn.Linear(2 * d_tile + 1, 2)
        self.out_norm = RMSNorm(d_tile)
        self.dec_pos_enc = nn.Linear(14, d_tile)
        self.head = nn.Sequential(nn.Linear(2 * d_tile, d_tile), nn.SiLU(), nn.Linear(d_tile, len(HORIZONS_58)))
        orthogonal_unit_init(self)

    def forward(self, x: torch.Tensor, heal_on: bool = True) -> torch.Tensor:
        B, T, N, _ = x.shape
        M, D = self.n_tiles, self.d_tile
        s_xy = self.sensor_xy.to(x.device)  # (N, 2)
        pos = self.init_tile_xy.to(x.device).unsqueeze(0).expand(B, M, 2).clone()

        s_ok = _non_oracle_sensor_health(x)  # (B, T, N) non-oracle live sensor health
        xf = F.silu(self.temp_enc(x.permute(0, 2, 3, 1).reshape(B * N, 2, T))).view(B, N, D, T).permute(0, 3, 1, 2)

        h = x.new_zeros((B, M, D))
        tile_conf = x.new_ones((B, M))

        for t in range(T):
            st_ok = s_ok[:, t]  # (B, N)
            # 2D continuous distance from every tile p_m(t) to every real freeway sensor g_n
            d2_s = (pos.unsqueeze(2) - s_xy.view(1, 1, N, 2)).pow(2).sum(dim=-1)  # (B, M, N)
            # Local alive-sensor coverage per tile
            rf_base = torch.exp(-d2_s / (2.0 * self.sigma_rf * self.sigma_rf))
            raw_cov = (rf_base * st_ok.unsqueeze(1)).sum(dim=-1)  # (B, M)
            base_cov = rf_base.sum(dim=-1).clamp(min=1e-4)
            tile_conf = (raw_cov / base_cov).clamp(0.0, 1.0)

            if heal_on:
                # Homeostatic aperture expansion on low-coverage boundary tiles to bridge across crater!
                sig_eff = self.sigma_rf * (1.0 + 1.15 * (1.0 - tile_conf))  # (B, M)
                rf_w = torch.exp(-d2_s / (2.0 * sig_eff.unsqueeze(-1).pow(2))) * st_ok.unsqueeze(1)
                rf_w = rf_w / rf_w.sum(dim=-1, keepdim=True).clamp(min=1e-4)
            else:
                rf_w = rf_base / base_cov.unsqueeze(-1)

            obs_raw = torch.einsum("bmn,bnd->bmd", rf_w, xf[:, t])
            f_out = self.field_net(_fourier_pos_2d(pos))
            in_sc = 1.0 + 0.50 * torch.tanh(f_out[..., :D])
            in_bi = 0.35 * torch.tanh(f_out[..., D : 2 * D])
            mass = torch.sigmoid(f_out[..., 2 * D : 2 * D + 1])
            obs = obs_raw * in_sc + in_bi

            diff = pos.unsqueeze(2) - pos.unsqueeze(1)
            dist = torch.sqrt(diff.pow(2).sum(dim=-1) + 1e-5)  # (B, M, M)
            aff_l = torch.bmm(self.q_proj(h), self.k_proj(h).transpose(1, 2)) * (1.0 / math.sqrt(D // 2))
            aff_l = aff_l - 0.35 * dist
            if heal_on:
                aff_l = aff_l + torch.log(tile_conf.unsqueeze(1).clamp(min=0.02))
            msg = torch.bmm(F.softmax(aff_l, dim=-1), self.v_proj(h))

            h_new = self.cell(torch.cat([obs, msg], dim=-1).reshape(B * M, 2 * D), h.reshape(B * M, D)).view(B, M, D)
            leak = (1.0 - mass) * 0.80 + 0.20
            h = h + leak * (h_new - h)

            if heal_on:
                # Non-oracle 2D spatial void migration: healthy boundary tiles flow smoothly toward
                # low-confidence void regions while maintaining steric spacing!
                void_w = (1.0 - tile_conf).clamp(min=0.0)  # (B, M)
                void_mass = void_w.mean(dim=-1, keepdim=True)  # (B, 1)
                void_gate = ((void_mass - 0.05) / 0.15).clamp(0.0, 1.0)
                void_center = (pos * (void_w / void_w.sum(dim=-1, keepdim=True).clamp(min=1e-4)).unsqueeze(-1)).sum(dim=1, keepdim=True)
                to_void = void_center - pos  # (B, M, 2)
                dist_v = torch.sqrt(to_void.pow(2).sum(dim=-1, keepdim=True) + 1e-4)
                # Rim healthy tiles (tile_conf > 0.5 and close to void) flow inward to bridge crater!
                rim_pull = void_gate.unsqueeze(-1) * (tile_conf > 0.45).float().unsqueeze(-1) * torch.exp(-dist_v / 0.9) * (to_void / dist_v.clamp(min=0.25)) * 0.09
                rep_vec = diff / (dist.unsqueeze(-1).pow(3) + 0.15)
                steric = rep_vec.sum(dim=2) * 0.008
                dp = 0.04 * torch.tanh(self.move_net(torch.cat([obs, msg, (1.0 - tile_conf).unsqueeze(-1)], dim=-1)))
                pos = (pos + (1.0 - mass) * dp + steric + rim_pull).clamp(-1.7, 1.7)

        # Continuous 2D Gaussian field decoding to ALL 207 real lat/lon sensor locations!
        d2_dec = (s_xy.view(1, N, 1, 2) - pos.unsqueeze(1)).pow(2).sum(dim=-1)  # (B, N, M)
        if heal_on:
            # Smoothly expand decoding kernel onto healthy tiles -> interpolates cratered corridor!
            sig_d = self.sigma_dec * (1.0 + 0.85 * (1.0 - s_ok.mean(dim=1)).unsqueeze(-1))  # (B, N, 1)
            k_dec = torch.exp(-d2_dec / (2.0 * sig_d.pow(2))) * tile_conf.unsqueeze(1).clamp(min=0.01)
            # Also blend in live healthy boundary sensor state directly for crisp 15-min anchoring
            w_dec = k_dec / k_dec.sum(dim=-1, keepdim=True).clamp(min=1e-5)
        else:
            k_dec = torch.exp(-d2_dec / (2.0 * self.sigma_dec * self.sigma_dec))
            w_dec = k_dec / k_dec.sum(dim=-1, keepdim=True).clamp(min=1e-5)

        node_h = torch.einsum("bnm,bmd->bnd", w_dec, self.out_norm(h))
        node_pos = self.dec_pos_enc(_fourier_pos_2d(s_xy)).unsqueeze(0).expand(B, N, D)
        out = self.head(torch.cat([node_h, node_pos], dim=-1))  # (B, N, 3)
        return out.transpose(1, 2).contiguous()


def build_exp58_model(variant: str, adj: torch.Tensor, coords_norm: torch.Tensor, target_params: int = 80000) -> Tuple[nn.Module, int, float]:
    best_m, best_err, best_n = None, 1e9, 0
    if variant == "G1_GraphWaveNet_AdaptiveAdj":
        for emb in (8, 10, 12):
            for dh in range(36, 80):
                m = GraphWaveNet58(adj=adj, d_hid=dh, n_layers=3, emb_dim=emb)
                n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
    elif variant == "G2_SpatialMasked_Transformer":
        for dm in (48, 56, 64):
            for dff in range(96, 280, 4):
                m = SpatialTransformer58(coords_norm=coords_norm, d_model=dm, n_heads=4, d_ff=dff)
                n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
    elif variant == "G3_CoordFree_Set_PortRebalance":
        for fh in range(120, 460, 4):
            m = CoordFreeSetMetrLA58(n_nodes=coords_norm.shape[0], n_tiles=32, d_tile=44, ffn_h=fh)
            n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
    elif variant == "G4_LiquidTNN_2D_Base":
        for fh in range(140, 560, 4):
            m = LiquidTNN2DMetrLA58(coords_norm=coords_norm, n_tiles=32, d_tile=44, field_h=fh)
            n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
    else:
        raise ValueError(variant)
    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name=f"Exp58/{variant}")
    return best_m, best_n, best_err
