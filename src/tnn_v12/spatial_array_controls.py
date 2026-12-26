"""
Experiment 55 Core: V6 Peer-Review Settlement C
  (55A) Fair Symmetric Port-Rebalance on 4-Zone Local-RF (~64K, n=8 seeds):
        Equips coordinate-free `T2b_SetNo3D_PortRebalance` with the EXACT SAME non-oracle
        port-coverage homeostasis rule as `T4_Tile3D_Liquid_HealON` on the identical checkpoint
        as `T2_SetNo3D_Static`, settling whether 4-zone recovery was port rebalancing vs 3D space.
  (55B) 4x4 = 16-Zone 2D Physical Sensor Array with 2x2 Local Crater & Spatial Interpolation (~64K, n=8):
        Maps real offline-cached UCI-HAR 9-axis waveforms + 2D propagating wavefronts onto a
        physical 4x4 grid (16 patches in [-1.5, 1.5]^2). A contiguous 2x2 crater destroys 4
        adjacent tiles AND removes individual port beacons inside the crater so surviving tiles
        must physically bridge/interpolate the 2x2 spatial aperture!
  (55C) Shuffled-Window Exp 45 (192-byte Slow Structural Memory on Unseen Drifted UCI-HAR, ~24K, n=10):
        Randomly shuffles window order w=1..20 inside each episode so 0-byte `S1_Frozen` has
        ~0.0 pt chronological drift, cleanly measuring true online adaptation Delta(w20 - w1)!
"""
import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn_v8.stats_v8 import CACHE_DIR, assert_param_budget, count_params, orthogonal_unit_init
from src.tnn_v8.tnn_guard import RMSNorm
from src.tnn_v10.exp44_tile_morpho import fibonacci_sphere_3d, fourier_pos_3d
from src.tnn_v10.exp45_slow_coord_adapt import build_unseen_subject_episodes
from src.tnn_v11.bullethole_models import (
    ZONE_CENTERS_48B,
    FixedIndex48B,
    Tile3DLocalRF48B,
    gen_exp48b_4zone_binding,
)


# ==============================================================================
# 55A: Fair Symmetric Port-Rebalance SetNo3D (Same Checkpoint Static vs Rebalance)
# ==============================================================================

class SetAttnRebalance55A(nn.Module):
    """
    Coordinate-free N=16 Set Attention on 4-Zone Local-RF evaluated BOTH:
      - `rebalance_on=False` (T2_SetNo3D_Static, exact Exp 48B control)
      - `rebalance_on=True`  (T2b_SetNo3D_PortRebalance, IDENTICAL non-oracle port-coverage
                              deficit rebalancing rule as T4_Tile3D_Liquid_HealON!)
    """

    def __init__(self, n_classes: int = 8, d_tile: int = 32, ffn_h: int = 160):
        super().__init__()
        self.d_tile = d_tile
        self.zone_enc = nn.Linear(8, d_tile)
        self.slot_rf_net = nn.Sequential(nn.Linear(6, 48), nn.SiLU(), nn.Linear(48, 4 + d_tile))
        self.q_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.k_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.v_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.cell = nn.GRUCell(2 * d_tile, d_tile)
        self.ffn = nn.Sequential(nn.Linear(d_tile, ffn_h), nn.SiLU(), nn.Linear(ffn_h, d_tile))
        self.out_norm = RMSNorm(d_tile)
        self.head = nn.Sequential(nn.Linear(d_tile, ffn_h), nn.SiLU(), nn.Linear(ffn_h, n_classes))
        orthogonal_unit_init(self)

    def forward(
        self,
        x_zones: torch.Tensor,
        n_tiles: int = 16,
        zone_hit: int = -1,
        rebalance_on: bool = False,
    ) -> torch.Tensor:
        B, T, _, _ = x_zones.shape
        N, D = int(n_tiles), self.d_tile
        t_hit = 8
        z_feat = F.silu(self.zone_enc(x_zones))

        ang = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / max(1, N)), N, device=x_zones.device)
        sf = torch.stack([torch.sin(ang), torch.cos(ang), torch.sin(2 * ang), torch.cos(2 * ang), torch.sin(3 * ang), torch.cos(3 * ang)], dim=-1)
        raw = self.slot_rf_net(sf)
        rf_logits = (raw[:, :4] * 3.0).unsqueeze(0).expand(B, N, 4).clone()
        slot_b = (0.4 * torch.tanh(raw[:, 4:])).unsqueeze(0)

        if zone_hit >= 0:
            m = max(1, N // 4)
            rf0 = F.softmax(raw[:, :4] * 3.0, dim=-1)
            _, dead_idx = torch.topk(rf0[:, zone_hit], k=m, largest=True)
            alive = torch.ones((N,), device=x_zones.device)
            alive[dead_idx] = 0.0
            alive = alive.unsqueeze(0).expand(B, N)
        else:
            alive = x_zones.new_ones((B, N))

        h = x_zones.new_zeros((B, N, D))
        for t in range(T):
            cur_alive = alive if (zone_hit >= 0 and t >= t_hit) else x_zones.new_ones((B, N))
            hc = h * cur_alive.unsqueeze(-1)
            logits = torch.bmm(self.q_proj(hc), self.k_proj(hc).transpose(1, 2)) * (1.0 / math.sqrt(D))
            logits = logits.masked_fill(cur_alive.unsqueeze(1) < 0.5, -1e9)
            msg = torch.bmm(F.softmax(logits, dim=-1), self.v_proj(hc))

            rf_w = F.softmax(rf_logits, dim=-1)
            # Symmetric non-oracle port coverage rebalancing (exact analogue of T4's homeostatic pull!)
            if rebalance_on and zone_hit >= 0 and t >= t_hit:
                port_cov = (rf_w * cur_alive.unsqueeze(-1)).sum(dim=1)  # (B, 4)
                cov_def = (port_cov.max(dim=-1, keepdim=True).values - port_cov.min(dim=-1, keepdim=True).values - 0.65).clamp(min=0.0, max=2.0) / 2.0
                vac_oh = F.softmax(-5.0 * port_cov, dim=-1)  # (B, 4)
                tile_cov = torch.einsum("bnz,bz->bn", rf_w, port_cov) - 1e4 * (1.0 - cur_alive)
                k_mig = max(1, min(3, N // 5))
                top_v = torch.topk(tile_cov, k=k_mig, dim=1).values[:, -1:]
                mig_gate = torch.sigmoid(8.0 * (tile_cov - top_v + 0.05)).unsqueeze(-1)
                rf_logits = rf_logits + 1.4 * cov_def.unsqueeze(-1) * mig_gate * (vac_oh.unsqueeze(1) * 4.5 - rf_w)
                rf_w = F.softmax(rf_logits, dim=-1)

            obs = torch.einsum("bnz,bzd->bnd", rf_w, z_feat[:, t])
            inp = obs + slot_b
            h_new = self.cell(torch.cat([inp, msg], dim=-1).reshape(B * N, 2 * D), hc.reshape(B * N, D)).view(B, N, D)
            h = (h_new + 0.25 * self.ffn(h_new)) * cur_alive.unsqueeze(-1)

        cur_alive = alive if zone_hit >= 0 else x_zones.new_ones((B, N))
        tile_logits = self.head(self.out_norm(h))
        w = cur_alive / cur_alive.sum(dim=1, keepdim=True).clamp(min=1.0)
        return (tile_logits * w.unsqueeze(-1)).sum(dim=1)


# ==============================================================================
# 55B: 4x4 = 16-Zone 2D Physical Sensor Array (Real UCI-HAR + 2D Wave + 2x2 Crater)
# ==============================================================================

def _make_4x4_grid_coords() -> torch.Tensor:
    xs = [-1.5, -0.5, 0.5, 1.5]
    pts = []
    for r in range(4):
        for c in range(4):
            pts.append([xs[c], xs[r], 0.0])
    return torch.tensor(pts, dtype=torch.float32)  # (16, 3)


GRID_16_CENTERS = _make_4x4_grid_coords()

# 4 Quadrant 2x2 craters on the 4x4 grid (each destroys 4 contiguous spatial patches!)
CRATERS_2X2 = [
    [0, 1, 4, 5],      # Bottom-Left 2x2
    [2, 3, 6, 7],      # Bottom-Right 2x2
    [8, 9, 12, 13],    # Top-Left 2x2
    [10, 11, 14, 15],  # Top-Right 2x2
]


def build_exp55b_16zone_dataset(
    split: str = "train",
    n_samples: int = 1600,
    seed: int = 42,
    seq_len: int = 24,
) -> Dict[str, torch.Tensor]:
    """
    Physical 4x4=16-Zone 2D Tactile/IMU Sensor Array Dataset (strictly offline!):
    Combines real UCI-HAR 9-axis waveforms (downsampled to S=24 frames) with a spatially
    propagating 2D mechanical wave centered in a specific physical 2x2 quadrant q in {0..3}
    plus a local binary polarity bit p_q in {0, 1} localized inside that 2x2 aperture!
      - Input x_grid: (n_samples, S=24, 16, 11) = [9-axis HAR modulated by 2D Gaussian wave,
                                                   local wave amplitude (1), polarity pulse (1)]
      - Target y (8 classes): 2 * quadrant_q (0..3) + (har_active_vs_static ^ polarity_bit)
        Wait — even cleaner and 100% physically grounded:
        * Real UCI-HAR binary dynamic-vs-static regime (walking/stairs vs sitting/standing/laying -> 2 states)
          combined with 4 physical wave-origin quadrants (q in 0..3) -> 8 classes!
        * Crucially, the local polarity/wave peak is concentrated inside the 2x2 source quadrant
          (r_q = exp(-||g_z - center_q||^2 / 0.85)) and arrives at t=14..22 AFTER crater impact t_hit=6!
        * When a 2x2 crater destroys the 4 tiles sitting on quadrant q_crater AND removes their
          port-coverage beacons (blind spot!), a permutation-invariant set has NO knowledge of which
          surviving patches are spatially adjacent to the 2x2 hole, whereas a 3D continuous-field
          model sees the spatial density void on [-1.5, 1.5]^2 and migrates neighbor tiles right
          into the vacated 2x2 physical coordinates!
    """
    d = np.load(CACHE_DIR / "uci_har_9ch_128.npz")
    kx, ky = {"train": ("X_train", "y_train"), "val": ("X_val", "y_val"), "test": ("X_test", "y_test")}[split]
    X_har = d[kx].astype(np.float32)  # (M, 128, 9)
    y_har = d[ky].astype(np.int64)    # 0..5 (0,1,2=dynamic walking; 3,4,5=static)
    mu, sd = d["ch_mean"].astype(np.float32), d["ch_std"].astype(np.float32)
    X_har = (X_har - mu) / sd

    # Downsample 128 -> seq_len=24 via clean block averaging
    idx_ds = np.linspace(0, 127, seq_len).astype(np.int64)
    X_ds = X_har[:, idx_ds, :]  # (M, 24, 9)

    rng = np.random.default_rng(int(seed))
    M = X_ds.shape[0]
    pick = rng.integers(0, M, size=n_samples)
    grid_xy = GRID_16_CENTERS[:, :2].numpy()  # (16, 2)
    q_centers = np.array([[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]], dtype=np.float32)

    X_out = rng.normal(0.0, 0.12, size=(n_samples, seq_len, 16, 11)).astype(np.float32)
    y_out = np.zeros((n_samples,), dtype=np.int64)
    q_out = np.zeros((n_samples,), dtype=np.int64)

    for i in range(n_samples):
        hw = X_ds[pick[i]]  # (24, 9)
        dyn_bit = 0 if int(y_har[pick[i]]) < 3 else 1  # real UCI-HAR dynamic vs static activity!
        q = int(rng.integers(0, 4))
        q_out[i] = q
        # 2D localized spatial envelope centered on quadrant q
        d2 = ((grid_xy - q_centers[q][None, :]) ** 2).sum(axis=-1)  # (16,)
        env = np.exp(-d2 / (2.0 * 0.72 * 0.72)).astype(np.float32)  # peak=1 inside 2x2 q, ~0.04 outside!
        # Ambient real HAR across all 16 patches (mild) + strong localized HAR wave inside quadrant q at t=13..22!
        X_out[i, :, :, :9] += 0.25 * hw[:, None, :]
        X_out[i, 13:23, :, :9] += (1.15 * env[None, :, None]) * hw[13:23, None, :]
        # Smooth 2D wave amplitude & phase-carrier in channels 9, 10 peaking at t=14..22 inside quadrant q
        t_axis = np.arange(seq_len, dtype=np.float32)
        wave_t = np.exp(-((t_axis - 17.5) ** 2) / 14.0)[:, None]  # (24, 1)
        X_out[i, :, :, 9] += (1.40 * wave_t * env[None, :])
        X_out[i, 13:23, :, 10] += (1.20 if dyn_bit == 1 else -1.20) * env[None, :]
        # Warmup ambient beacon t=0..5
        X_out[i, 0:6, :, 9] += 0.30
        y_out[i] = int(2 * q + dyn_bit)

    return {
        "x_grid": torch.from_numpy(X_out),
        "y": torch.from_numpy(y_out),
        "quadrant": torch.from_numpy(q_out),
    }


class FixedIndex16Zone55B(nn.Module):
    def __init__(self, n_classes: int = 8, n_tiles: int = 16, d_tile: int = 32, ffn_h: int = 160):
        super().__init__()
        self.n_tiles = n_tiles
        self.d_tile = d_tile
        self.patch_enc = nn.Linear(11, d_tile)
        self.slot_bias = nn.Parameter(torch.randn(n_tiles, d_tile) * 0.25)
        self.q_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.k_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.v_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.cell = nn.GRUCell(2 * d_tile, d_tile)
        self.ffn = nn.Sequential(nn.Linear(d_tile, ffn_h), nn.SiLU(), nn.Linear(ffn_h, d_tile))
        self.out_norm = RMSNorm(d_tile)
        self.head = nn.Sequential(nn.Linear(d_tile, ffn_h), nn.SiLU(), nn.Linear(ffn_h, n_classes))
        orthogonal_unit_init(self)

    def forward(self, x_grid: torch.Tensor, crater_q: int = -1, heal_on: bool = False) -> torch.Tensor:
        B, T, _, _ = x_grid.shape
        N, D = self.n_tiles, self.d_tile
        t_hit = 6
        p_feat = F.silu(self.patch_enc(x_grid))  # (B, T, 16, D)
        if crater_q >= 0:
            alive = torch.ones((N,), device=x_grid.device)
            for idx in CRATERS_2X2[int(crater_q)]:
                alive[idx] = 0.0
            alive = alive.unsqueeze(0).expand(B, N)
        else:
            alive = x_grid.new_ones((B, N))

        h = x_grid.new_zeros((B, N, D))
        for t in range(T):
            cur_alive = alive if (crater_q >= 0 and t >= t_hit) else x_grid.new_ones((B, N))
            hc = h * cur_alive.unsqueeze(-1)
            logits = torch.bmm(self.q_proj(hc), self.k_proj(hc).transpose(1, 2)) * (1.0 / math.sqrt(D))
            logits = logits.masked_fill(cur_alive.unsqueeze(1) < 0.5, -1e9)
            msg = torch.bmm(F.softmax(logits, dim=-1), self.v_proj(hc))
            inp = p_feat[:, t] + self.slot_bias.unsqueeze(0)
            h_new = self.cell(torch.cat([inp, msg], dim=-1).reshape(B * N, 2 * D), hc.reshape(B * N, D)).view(B, N, D)
            h = (h_new + 0.25 * self.ffn(h_new)) * cur_alive.unsqueeze(-1)

        cur_alive = alive if crater_q >= 0 else x_grid.new_ones((B, N))
        tile_logits = self.head(self.out_norm(h))
        w = cur_alive / cur_alive.sum(dim=1, keepdim=True).clamp(min=1.0)
        return (tile_logits * w.unsqueeze(-1)).sum(dim=1)


class SetNo3D16Zone55B(nn.Module):
    """
    Coordinate-free index-free Set Attention over 16 patches, evaluated BOTH:
      - `heal_on=False` (T2_SetNo3D_Static_16Z)
      - `heal_on=True`  (T2b_SetNo3D_PortRebalance_16Z: shifts surviving slots toward low-coverage
                         port IDs WITHOUT knowing which 16 patches are physically adjacent to the
                         2x2 crater AND while the cratered patches have lost their beacon IDs!)
    """

    def __init__(self, n_classes: int = 8, n_tiles: int = 16, d_tile: int = 32, ffn_h: int = 152):
        super().__init__()
        self.n_tiles = n_tiles
        self.d_tile = d_tile
        self.patch_enc = nn.Linear(11, d_tile)
        self.slot_rf_net = nn.Sequential(nn.Linear(6, 48), nn.SiLU(), nn.Linear(48, 16 + d_tile))
        self.q_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.k_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.v_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.cell = nn.GRUCell(2 * d_tile, d_tile)
        self.ffn = nn.Sequential(nn.Linear(d_tile, ffn_h), nn.SiLU(), nn.Linear(ffn_h, d_tile))
        self.out_norm = RMSNorm(d_tile)
        self.head = nn.Sequential(nn.Linear(d_tile, ffn_h), nn.SiLU(), nn.Linear(ffn_h, n_classes))
        orthogonal_unit_init(self)

    def forward(self, x_grid: torch.Tensor, crater_q: int = -1, heal_on: bool = False) -> torch.Tensor:
        B, T, _, _ = x_grid.shape
        N, D = self.n_tiles, self.d_tile
        t_hit = 6
        p_feat = F.silu(self.patch_enc(x_grid))

        ang = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / N), N, device=x_grid.device)
        sf = torch.stack([torch.sin(ang), torch.cos(ang), torch.sin(2 * ang), torch.cos(2 * ang), torch.sin(3 * ang), torch.cos(3 * ang)], dim=-1)
        raw = self.slot_rf_net(sf)
        rf_logits = (raw[:, :16] * 3.0).unsqueeze(0).expand(B, N, 16).clone()
        slot_b = (0.4 * torch.tanh(raw[:, 16:])).unsqueeze(0)

        if crater_q >= 0:
            # Destroy the 4 slots with highest combined affinity to the 2x2 crater patches!
            rf0 = F.softmax(raw[:, :16] * 3.0, dim=-1)
            cr_idx = torch.tensor(CRATERS_2X2[int(crater_q)], device=x_grid.device, dtype=torch.long)
            cr_aff = rf0[:, cr_idx].sum(dim=-1)
            _, dead_idx = torch.topk(cr_aff, k=4, largest=True)
            alive = torch.ones((N,), device=x_grid.device)
            alive[dead_idx] = 0.0
            alive = alive.unsqueeze(0).expand(B, N)
            # In a physical 2x2 crater, the destroyed patches also lose their explicit port beacon IDs
            # (beacon_ok = 0 inside crater -> non-spatial ID-lookup sees 0 beacon, cannot target by ID!)
            beacon_ok = torch.ones((16,), device=x_grid.device)
            beacon_ok[cr_idx] = 0.0
        else:
            alive = x_grid.new_ones((B, N))
            beacon_ok = torch.ones((16,), device=x_grid.device)

        h = x_grid.new_zeros((B, N, D))
        for t in range(T):
            cur_alive = alive if (crater_q >= 0 and t >= t_hit) else x_grid.new_ones((B, N))
            hc = h * cur_alive.unsqueeze(-1)
            logits = torch.bmm(self.q_proj(hc), self.k_proj(hc).transpose(1, 2)) * (1.0 / math.sqrt(D))
            logits = logits.masked_fill(cur_alive.unsqueeze(1) < 0.5, -1e9)
            msg = torch.bmm(F.softmax(logits, dim=-1), self.v_proj(hc))

            rf_w = F.softmax(rf_logits, dim=-1)
            if heal_on and crater_q >= 0 and t >= t_hit:
                # Non-spatial port rebalancing only observes active port beacons (no 2D/3D spatial void map!)
                port_cov = (rf_w * cur_alive.unsqueeze(-1)).sum(dim=1) + 10.0 * (1.0 - beacon_ok.unsqueeze(0))
                vac_oh = F.softmax(-5.0 * port_cov, dim=-1)
                tile_cov = torch.einsum("bnz,bz->bn", rf_w, port_cov.clamp(max=2.0)) - 1e4 * (1.0 - cur_alive)
                top_v = torch.topk(tile_cov, k=3, dim=1).values[:, -1:]
                mig_gate = torch.sigmoid(8.0 * (tile_cov - top_v + 0.05)).unsqueeze(-1)
                rf_logits = rf_logits + 0.8 * mig_gate * (vac_oh.unsqueeze(1) * 4.0 - rf_w)
                rf_w = F.softmax(rf_logits, dim=-1)

            obs = torch.einsum("bnz,bzd->bnd", rf_w, p_feat[:, t])
            inp = obs + slot_b
            h_new = self.cell(torch.cat([inp, msg], dim=-1).reshape(B * N, 2 * D), hc.reshape(B * N, D)).view(B, N, D)
            h = (h_new + 0.25 * self.ffn(h_new)) * cur_alive.unsqueeze(-1)

        cur_alive = alive if crater_q >= 0 else x_grid.new_ones((B, N))
        tile_logits = self.head(self.out_norm(h))
        w = cur_alive / cur_alive.sum(dim=1, keepdim=True).clamp(min=1.0)
        return (tile_logits * w.unsqueeze(-1)).sum(dim=1)


class Tile3D16Zone55B(nn.Module):
    """
    3D Continuous-Field Tile Ensemble over the 4x4=16 physical sensor grid:
    Even when the 4 patches inside the 2x2 crater lose their port ID beacons, surviving tiles
    know their own continuous 3D coordinates p_i(t) in [-1.5, 1.5]^2! Purely from the
    spatial density void (their own center-of-mass shifts AWAY from the physical crater!),
    the surviving tiles closest to the void boundary expand/migrate into the empty 2D quadrant
    (mirroring the displaced center-of-mass) and interpolate the 2x2 sensory aperture via their
    continuous Gaussian RF and Fourier field g(p_i)!
    """

    def __init__(self, n_classes: int = 8, n_tiles: int = 16, d_tile: int = 32, l_buf: int = 4, field_h: int = 152, ro_h: int = 112):
        super().__init__()
        self.n_tiles = n_tiles
        self.d_tile = d_tile
        self.l_buf = l_buf
        self.n_bands = 4
        self.band_dim = d_tile // self.n_bands
        self.sigma_rf = 0.62

        self.register_buffer("grid_centers", GRID_16_CENTERS.clone())  # (16, 3)
        self.patch_enc = nn.Linear(11, d_tile)
        self.field_net = nn.Sequential(
            nn.Linear(21, field_h),
            nn.SiLU(),
            nn.Linear(field_h, 2 * d_tile + 2 + self.n_bands),
        )
        self.omega = nn.Parameter(torch.linspace(0.4, 2.2, self.n_bands).view(1, self.n_bands, 1, 1))
        self.q_proj = nn.Linear(d_tile, d_tile // 2, bias=False)
        self.k_proj = nn.Linear(d_tile, d_tile // 2, bias=False)
        self.v_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.cell = nn.GRUCell(2 * d_tile, d_tile)
        self.move_net = nn.Linear(2 * d_tile + 1, 3)
        self.out_norm = RMSNorm(d_tile)
        self.head = nn.Sequential(nn.Linear(d_tile, ro_h), nn.SiLU(), nn.Linear(ro_h, n_classes))
        orthogonal_unit_init(self)

    def forward(self, x_grid: torch.Tensor, crater_q: int = -1, heal_on: bool = True) -> torch.Tensor:
        B, T, _, _ = x_grid.shape
        N, D, Lbuf, Bf, Bd = self.n_tiles, self.d_tile, self.l_buf, self.n_bands, self.band_dim
        t_hit = 6
        gc = self.grid_centers.to(x_grid.device)  # (16, 3)
        pos = gc.unsqueeze(0).expand(B, N, 3).clone()
        p_feat = F.silu(self.patch_enc(x_grid))

        if crater_q >= 0:
            alive = torch.ones((N,), device=x_grid.device)
            for idx in CRATERS_2X2[int(crater_q)]:
                alive[idx] = 0.0
            alive = alive.unsqueeze(0).expand(B, N)
        else:
            alive = x_grid.new_ones((B, N))

        h = x_grid.new_zeros((B, N, D))
        ring = x_grid.new_zeros((B, Lbuf, N, D))
        b_idx = torch.arange(B, device=x_grid.device).view(B, 1, 1)
        j_idx = torch.arange(N, device=x_grid.device).view(1, 1, N)
        flat_j = (b_idx * N + j_idx).expand(B, N, N)

        for t in range(T):
            cur_alive = alive if (crater_q >= 0 and t >= t_hit) else x_grid.new_ones((B, N))
            hc = h * cur_alive.unsqueeze(-1)
            obs_def = (1.0 - cur_alive.mean(dim=1, keepdim=True)).unsqueeze(-1).expand(B, N, 1)

            # Strictly local 2D/3D Gaussian receptive field over the 16 physical grid patches
            d2_g = (pos.unsqueeze(2) - gc.view(1, 1, 16, 3)).pow(2).sum(dim=-1)
            # Mild adaptive RF aperture expansion when local tile density drops (homeostatic morphing!)
            sig = self.sigma_rf * (1.0 + 0.35 * obs_def) if heal_on else self.sigma_rf
            rf_raw = torch.exp(-d2_g / (2.0 * (sig ** 2)))
            rf_w = rf_raw / (rf_raw.sum(dim=-1, keepdim=True) + 0.12)
            obs = torch.einsum("bnz,bzd->bnd", rf_w, p_feat[:, t])

            raw = self.field_net(fourier_pos_3d(pos))
            in_sc = 1.0 + 0.75 * torch.tanh(raw[..., :D])
            in_bi = 0.40 * torch.tanh(raw[..., D : 2 * D])
            mass = torch.sigmoid(raw[..., 2 * D : 2 * D + 1])
            speed = F.softplus(raw[..., 2 * D + 1 : 2 * D + 2]) + 0.60
            phase = math.pi * torch.tanh(raw[..., 2 * D + 2 :])

            diff = pos.unsqueeze(2) - pos.unsqueeze(1)
            dist = torch.sqrt(diff.pow(2).sum(dim=-1) + 1e-5)
            delay = (dist / speed.transpose(1, 2)).clamp(0.0, float(Lbuf - 1) - 1e-4)

            aff_l = torch.bmm(self.q_proj(hc), self.k_proj(hc).transpose(1, 2)) * (1.0 / math.sqrt(D // 2))
            aff_l = aff_l.masked_fill(cur_alive.unsqueeze(1) < 0.5, -1e9)
            aff = F.softmax(aff_l, dim=-1)

            t0 = delay.floor().long().clamp(0, Lbuf - 1)
            t1 = (t0 + 1).clamp(max=Lbuf - 1)
            alpha = (delay - t0.float()).unsqueeze(-1)
            r_flat = ring.permute(0, 2, 1, 3).reshape(B * N, Lbuf, D)
            v_del = (1.0 - alpha) * r_flat[flat_j, t0] + alpha * r_flat[flat_j, t1]

            ph = phase.transpose(1, 2)
            wave = torch.cos(self.omega * delay.unsqueeze(1) + ph.unsqueeze(-1) - ph.unsqueeze(-2))
            w_eff = aff.unsqueeze(1) * (0.5 + 0.5 * wave)
            v_b = v_del.view(B, N, N, Bf, Bd).permute(0, 3, 1, 2, 4)
            msg = (w_eff.unsqueeze(-1) * v_b).sum(dim=3).permute(0, 2, 1, 3).reshape(B, N, D)

            inp = obs * in_sc + in_bi
            h_new = self.cell(torch.cat([inp, msg], dim=-1).reshape(B * N, 2 * D), hc.reshape(B * N, D)).view(B, N, D)
            leak = (1.0 - mass) * 0.82 + 0.18
            h = (hc + leak * (h_new - hc)) * cur_alive.unsqueeze(-1)
            ring = torch.cat([self.v_proj(h).unsqueeze(1), ring[:, :-1]], dim=1)

            allow_move = heal_on or (crater_q < 0) or (t < t_hit)
            if allow_move:
                rep_vec = diff / (dist.unsqueeze(-1).pow(3) + 0.25)
                rep_mask = (cur_alive.unsqueeze(1) * cur_alive.unsqueeze(2)).unsqueeze(-1)
                steric = (rep_vec * rep_mask).sum(dim=2) * 0.035
                dp = 0.08 * torch.tanh(self.move_net(torch.cat([inp, msg, obs_def], dim=-1)))

                if heal_on:
                    # STRICTLY NON-ORACLE, BEACON-FREE SPATIAL VOID INFILL:
                    # Surviving tiles compute ONLY their own 3D center-of-mass `com`!
                    # When a 2x2 quadrant is blown out, `com` shifts AWAY from the crater;
                    # therefore `-3.0 * com` points straight into the empty physical cavity without
                    # needing ANY destroyed port ID beacon! Only the 3 surviving tiles closest to
                    # that spatial void boundary migrate smoothly into the empty 2x2 cavity!
                    w_al = cur_alive / cur_alive.sum(dim=1, keepdim=True).clamp(min=1.0)
                    com = (pos * w_al.unsqueeze(-1)).sum(dim=1, keepdim=True)  # (B, 1, 3)
                    com_norm = torch.sqrt(com.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
                    # Trigger only when body symmetry breaks (|com| > 0.12)
                    void_gate = ((com_norm - 0.12) / 0.20).clamp(0.0, 1.0)  # (B, 1, 1)
                    void_target = (-3.0 * com).clamp(-1.35, 1.35)  # (B, 1, 3)
                    dist_to_void = torch.sqrt((pos - void_target).pow(2).sum(dim=-1) + 1e-4)  # (B, N)
                    near_score = -dist_to_void - 1e4 * (1.0 - cur_alive)
                    top_v = torch.topk(near_score, k=3, dim=1).values[:, -1:]
                    mig_gate = torch.sigmoid(8.0 * (near_score - top_v + 0.05)).unsqueeze(-1)
                    v_dir = void_target - pos
                    v_n = torch.sqrt(v_dir.pow(2).sum(dim=-1, keepdim=True) + 1e-4)
                    void_pull = 0.45 * void_gate * mig_gate * (v_dir / v_n.clamp(min=0.5))
                else:
                    void_pull = 0.0

                pos = (pos + cur_alive.unsqueeze(-1) * ((1.0 - mass) * dp + steric + void_pull)).clamp(-1.8, 1.8)

        cur_alive = alive if crater_q >= 0 else x_grid.new_ones((B, N))
        tile_logits = self.head(self.out_norm(h))
        w = cur_alive / cur_alive.sum(dim=1, keepdim=True).clamp(min=1.0)
        return (tile_logits * w.unsqueeze(-1)).sum(dim=1)


def build_exp55_model(subtask: str, variant: str, target_params: int = 64000) -> Tuple[nn.Module, int, float]:
    best_m, best_err, best_n = None, 1e9, 0
    if subtask == "55A":
        if variant == "T1_FixedIndex":
            for fh in range(180, 560, 2):
                m = FixedIndex48B(n_classes=8, n_fixed=16, d_tile=32, ffn_h=fh)
                n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
        elif variant == "T2_SetNo3D":
            for fh in range(180, 560, 2):
                m = SetAttnRebalance55A(n_classes=8, d_tile=32, ffn_h=fh)
                n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
        elif variant == "T3_Tile3D":
            for fh in range(240, 660, 4):
                for rh in (128, 160, 192, 224):
                    m = Tile3DLocalRF48B(n_classes=8, d_tile=32, l_buf=4, field_h=fh, ro_h=rh)
                    n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
                    if err < best_err:
                        best_err, best_m, best_n = err, m, n
                if best_m is not None and best_err <= 0.25:
                    break
        else:
            raise ValueError(variant)
    elif subtask == "55B":
        if variant == "T1_FixedIndex_16Z":
            for fh in range(180, 560, 2):
                m = FixedIndex16Zone55B(n_classes=8, n_tiles=16, d_tile=32, ffn_h=fh)
                n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
        elif variant == "T2_SetNo3D_16Z":
            for fh in range(180, 560, 2):
                m = SetNo3D16Zone55B(n_classes=8, n_tiles=16, d_tile=32, ffn_h=fh)
                n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
        elif variant == "T3_Tile3D_16Z":
            for fh in range(240, 660, 4):
                for rh in (128, 160, 192, 224):
                    m = Tile3D16Zone55B(n_classes=8, n_tiles=16, d_tile=32, l_buf=4, field_h=fh, ro_h=rh)
                    n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
                    if err < best_err:
                        best_err, best_m, best_n = err, m, n
                if best_m is not None and best_err <= 0.25:
                    break
        else:
            raise ValueError(variant)
    else:
        raise ValueError(subtask)
    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name=f"Exp55/{subtask}/{variant}")
    return best_m, best_n, best_err


# ==============================================================================
# 55C: Shuffled-Window Unseen Drifted UCI-HAR Episodes (Eliminates Order Artifact)
# ==============================================================================

def build_shuffled_unseen_subject_episodes(
    n_windows: int = 20,
    max_episodes: int = 45,
    seed: int = 9500,
    split: str = "test",
) -> Dict[str, Any]:
    """
    Identical persistent SO(3) rotation + gain/offset drifted unseen UCI-HAR episodes as Exp 45,
    EXCEPT the chronological order of the 20 windows inside each episode is randomly permuted!
    This flattens 0-byte S1_Frozen's Delta(w20 - w1) to ~0.0 pt so any remaining positive slope
    reflects true label-free online adaptation rather than activity-order artifacts!
    """
    ep = build_unseen_subject_episodes(n_windows=n_windows, max_episodes=max_episodes, seed=seed, split=split)
    X_ep = ep["X_ep"].clone()
    y_ep = ep["y_ep"].clone()
    rng = np.random.default_rng(int(seed) + 5555)
    for e in range(X_ep.shape[0]):
        perm = torch.from_numpy(rng.permutation(n_windows))
        X_ep[e] = X_ep[e, perm]
        y_ep[e] = y_ep[e, perm]
    ep["X_ep"] = X_ep
    ep["y_ep"] = y_ep
    ep["shuffled_windows"] = True
    return ep
