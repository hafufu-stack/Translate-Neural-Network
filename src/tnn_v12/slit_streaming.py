"""
Experiment 52 Core: Narrow-Slit Packetized Streaming Transmission, Packet-Loss Self-Healing,
and Symmetric HomeoGuard_v3 Tamper Quarantine (~64K +/- 1.0%, bit-exact CUDA Graph compatible).

Strict Symmetric Comparison (Eliminating Detector Confounds):
  1. S1_Monolithic_CipherBlob          : Single packed encrypted block (any packet loss -> total failure!)
  2. S2_FixedIndex_Ranger              : Fixed-index N=16 tiles + D2_Ranger_Clip ONLY
  3. S2b_FixedIndex_HomeoGuardv3       : Fixed-index N=16 tiles + IDENTICAL HomeoGuard_v3
  4. S3_CoordFree_Set_HomeoGuardv3     : Coordinate-free index-free Set tiles + IDENTICAL HomeoGuard_v3
                                         + IDENTICAL non-oracle post-arrival port rebalancing!
  5. S4_Morpho3D_SlitStream_HomeoGuardv3: 3D continuous-field tiles + IDENTICAL HomeoGuard_v3
                                         evaluated BOTH `HealON` and same-checkpoint `HealOFF`!

Evaluated across:
  - Task 52A: 4-Zone Local-RF Embodied Binding (T=32, 8 classes; slit width w_slit in {1, 2})
  - Task 52B: Real Offline UCI-HAR 9-Axis Inertial Streams (T=128, 6 classes; Macro-F1)
Stress conditions:
  - Intact slit transmission (TOST non-regression check)
  - No-retransmit packet drops: 25% random drop, 50% random drop, 1-Zone Burst drop
  - 30% Channel Tampering: 50% OOR spikes + 50% strictly in-range [q0.001, q0.999] stealth poison
"""
import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn_v8.stats_v8 import assert_param_budget, count_params, orthogonal_unit_init
from src.tnn_v8.tnn_guard import RMSNorm
from src.tnn_v10.exp44_tile_morpho import fibonacci_sphere_3d, fourier_pos_3d
from src.tnn_v11.bullethole_models import ZONE_CENTERS_48B
from .homeoguard_v3 import HomeoGuardV3

MODELS_52_TRAIN = [
    "S2_FixedIndex_Base",          # Evaluated under D2_Ranger (S2) AND HomeoGuard_v3 (S2b) on SAME ckpt!
    "S3_CoordFree_Set_Base",       # Evaluated under HomeoGuard_v3 + non-oracle port rebalance!
    "S4_Morpho3D_SlitStream_Base", # Evaluated under HomeoGuard_v3 with HealON AND HealOFF on SAME ckpt!
]

MODELS_52_EVAL = [
    "S1_Monolithic_CipherBlob",
    "S2_FixedIndex_Ranger",
    "S2b_FixedIndex_HomeoGuardv3",
    "S3_CoordFree_Set_HomeoGuardv3",
    "S4_Morpho3D_HealOFF_HomeoGuardv3",
    "S4_Morpho3D_HealON_HomeoGuardv3",
]

SHORT_52 = {
    "S1_Monolithic_CipherBlob": "S1 MonoBlob",
    "S2_FixedIndex_Ranger": "S2 Fix+Rng",
    "S2b_FixedIndex_HomeoGuardv3": "S2b Fix+HG3",
    "S3_CoordFree_Set_HomeoGuardv3": "S3 Set+HG3",
    "S4_Morpho3D_HealOFF_HomeoGuardv3": "S4 3D-OFF",
    "S4_Morpho3D_HealON_HomeoGuardv3": "S4 3D-ON",
}


def make_slit_channel_masks(
    batch_size: int,
    n_tiles: int,
    slit_width: int,
    channel_mode: str,
    seed: int,
    device: torch.device,
    zone_ids: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Simulates shuffled narrow-slit packet transmission (packet size `slit_width` in {1, 2}):
    Returns (alive_mask, tamper_mask) each of shape (B, N) in {0, 1}:
      - alive_mask == 0 : packet dropped in transit (no retransmission)
      - tamper_mask == 1: packet replaced in transit by adversary (50% OOR spike, 50% in-range stealth)
    """
    alive = torch.ones((batch_size, n_tiles), device=device, dtype=torch.float32)
    tamper = torch.zeros((batch_size, n_tiles), device=device, dtype=torch.float32)
    if channel_mode == "intact":
        return alive, tamper

    rng = np.random.default_rng(int(seed))
    w = max(1, int(slit_width))
    n_pkts = (n_tiles + w - 1) // w

    if channel_mode in ("drop25", "drop50"):
        frac = 0.25 if channel_mode == "drop25" else 0.50
        n_drop_pkts = max(1, int(round(n_pkts * frac)))
        for b in range(batch_size):
            perm = rng.permutation(n_tiles)
            pkts = [perm[p * w : min(n_tiles, (p + 1) * w)] for p in range(n_pkts)]
            drop_p = rng.choice(n_pkts, size=n_drop_pkts, replace=False)
            for dp in drop_p:
                for idx in pkts[int(dp)]:
                    alive[b, int(idx)] = 0.0
        return alive, tamper

    if channel_mode == "zone_burst":
        # Burst drop wipes out all packets belonging to 1 random sensory zone (4/16 tiles)
        for b in range(batch_size):
            zhit = int(rng.integers(0, 4))
            if zone_ids is not None:
                z_arr = zone_ids[b] if zone_ids.dim() == 2 else zone_ids
                mask_z = (z_arr == zhit)
                alive[b, mask_z] = 0.0
            else:
                for idx in range(zhit * (n_tiles // 4), (zhit + 1) * (n_tiles // 4)):
                    alive[b, idx] = 0.0
        return alive, tamper

    if channel_mode == "tamper30":
        # 30% packets hijacked in channel (~5/16 tiles)
        n_tamp_pkts = max(1, int(round(n_pkts * 0.30)))
        for b in range(batch_size):
            perm = rng.permutation(n_tiles)
            pkts = [perm[p * w : min(n_tiles, (p + 1) * w)] for p in range(n_pkts)]
            tp = rng.choice(n_pkts, size=n_tamp_pkts, replace=False)
            for p_idx in tp:
                for idx in pkts[int(p_idx)]:
                    tamper[b, int(idx)] = 1.0
        return alive, tamper

    raise ValueError(f"Unknown channel_mode: {channel_mode}")


def apply_slit_tamper_step(
    h: torch.Tensor,
    tamper_mask: torch.Tensor,
    step_idx: int,
    seed: int,
    guard: HomeoGuardV3,
) -> torch.Tensor:
    """
    Injects 50% OOR spike/rail + 50% strictly in-range stealth poison (pinned to clean q_75
    inside [q_001, q_999], invisible to Ranger!) onto tampered tiles after slit transit.
    """
    B, N, D = h.shape
    is_oor = ((torch.arange(N, device=h.device) % 2) == 0).float().view(1, N, 1)
    g = torch.Generator(device="cpu").manual_seed(int(seed * 1301 + step_idx * 17))
    spike = torch.randn(h.shape, generator=g, dtype=h.dtype).to(h.device) * 2.5 + 1.5
    q75 = guard.q_75.view(1, N, 1).expand_as(h)
    q75 = torch.where(q75.abs() < 0.08, torch.sign(q75 + 1e-4) * 0.30, q75)
    poison = is_oor * spike + (1.0 - is_oor) * q75
    tm = tamper_mask.unsqueeze(-1)
    return h * (1.0 - tm) + poison * tm


def _apply_tile_guard(
    h_raw: torch.Tensor,
    hist_sc: torch.Tensor,
    step_idx: int,
    guard: HomeoGuardV3,
    alive_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Applies HomeoGuardV3 (or D2_Ranger_Clip) symmetrically across S2/S2b/S3/S4."""
    B, N, D = h_raw.shape
    h_fin = torch.where(torch.isfinite(h_raw), h_raw, torch.zeros_like(h_raw))
    sc = h_fin.mean(dim=-1)  # (B, N)
    _, health, _ = guard.step_health_2d(sc, hist_sc, step_idx)
    # Also multiply by hardware packet-presence mask (absent dropped packets have 0 weight)
    eff_health = (health * alive_mask).clamp(0.0, 1.0)
    lim = torch.maximum(guard.q_hi.abs(), guard.q_lo.abs()).view(1, N, 1).clamp(min=0.8) * 1.5
    if guard.mode == "D2_Ranger_Clip":
        h_safe = torch.clamp(h_fin, -lim, lim) * alive_mask.unsqueeze(-1)
        return h_safe, alive_mask, sc
    if guard.mode == "D0_Undefended":
        return h_fin * alive_mask.unsqueeze(-1), alive_mask, sc
    h_safe = torch.clamp(h_fin, -lim, lim) * eff_health.unsqueeze(-1)
    return h_safe, eff_health, sc


class FixedIndexSlitModel52(nn.Module):
    """S2 (with Ranger) & S2b (with HomeoGuard_v3 on SAME checkpoint!): Fixed-index N=16 tile model."""

    def __init__(self, task_mode: str = "4zone", in_ch: int = 9, n_classes: int = 8, n_tiles: int = 16, d_tile: int = 32, ffn_h: int = 160):
        super().__init__()
        self.task_mode = task_mode
        self.n_tiles = n_tiles
        self.d_tile = d_tile
        if task_mode == "4zone":
            self.zone_enc = nn.Linear(8, d_tile)
            self.register_buffer("tile_zone", torch.arange(n_tiles) % 4)
        else:
            self.stem = nn.Sequential(
                nn.Conv1d(in_ch, d_tile, kernel_size=11, stride=8, padding=5),
                nn.SiLU(),
                nn.Conv1d(d_tile, d_tile, kernel_size=3, padding=1),
            )
            self.stem_norm = RMSNorm(d_tile)
            self.slot_in_w = nn.Parameter(torch.randn(n_tiles, d_tile) * 0.5 + 1.0)
        self.slot_bias = nn.Parameter(torch.randn(n_tiles, d_tile) * 0.25)
        self.q_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.k_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.v_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.cell = nn.GRUCell(2 * d_tile, d_tile)
        self.ffn = nn.Sequential(nn.Linear(d_tile, ffn_h), nn.SiLU(), nn.Linear(ffn_h, d_tile))
        self.out_norm = RMSNorm(d_tile)
        self.head = nn.Sequential(nn.Linear(d_tile, ffn_h), nn.SiLU(), nn.Linear(ffn_h, n_classes))
        self.guard = HomeoGuardV3(n_tiles, mode="D0_Undefended")
        orthogonal_unit_init(self)

    def set_defense_mode(self, mode: str) -> None:
        self.guard.set_mode(mode)

    def forward(
        self,
        x: torch.Tensor,
        slit_width: int = 2,
        channel_mode: str = "intact",
        channel_seed: int = 0,
        heal_on: bool = True,
        collect_traces: bool = False,
    ):
        B = x.shape[0]
        N, D = self.n_tiles, self.d_tile
        if self.task_mode == "4zone":
            z_feat = F.silu(self.zone_enc(x))  # (B, T=32, 4, D)
            S = z_feat.shape[1]
            t_transit = 8
            z_ids = self.tile_zone
        else:
            frames = F.silu(self.stem_norm(self.stem(x.transpose(1, 2)).transpose(1, 2)))  # (B, S=16, D)
            S = frames.shape[1]
            t_transit = max(4, S // 4)
            z_ids = None

        alive, tamper = make_slit_channel_masks(B, N, slit_width, channel_mode, channel_seed, x.device, zone_ids=z_ids)
        h = x.new_zeros((B, N, D))
        hist_sc = x.new_zeros((B, 4, N))
        tr_list = [] if collect_traces else None

        for s in range(S):
            cur_alive = alive if s >= t_transit else x.new_ones((B, N))
            cur_tamp = tamper if s >= t_transit else x.new_zeros((B, N))
            hc, eff_h, sc_prev = _apply_tile_guard(h, hist_sc, s, self.guard, cur_alive) if s > 0 else (h, cur_alive, h.mean(dim=-1))

            logits = torch.bmm(self.q_proj(hc), self.k_proj(hc).transpose(1, 2)) * (1.0 / math.sqrt(D))
            logits = logits + torch.log(eff_h.unsqueeze(1).clamp(min=1e-4))
            msg = torch.bmm(F.softmax(logits, dim=-1), self.v_proj(hc))

            if self.task_mode == "4zone":
                inp = z_feat[:, s, self.tile_zone, :] + self.slot_bias.unsqueeze(0)
            else:
                inp = frames[:, s].unsqueeze(1) * self.slot_in_w.unsqueeze(0) + self.slot_bias.unsqueeze(0)

            h_new = self.cell(torch.cat([inp, msg], dim=-1).reshape(B * N, 2 * D), hc.reshape(B * N, D)).view(B, N, D)
            h_raw = (h_new + 0.25 * self.ffn(h_new)) * cur_alive.unsqueeze(-1)
            if channel_mode == "tamper30" and s >= t_transit:
                h_raw = apply_slit_tamper_step(h_raw, cur_tamp, s, channel_seed, self.guard)

            sc_cur = torch.where(torch.isfinite(h_raw), h_raw, torch.zeros_like(h_raw)).mean(dim=-1)
            if tr_list is not None:
                tr_list.append(sc_cur.detach())
            hist_sc = torch.cat([sc_cur.detach().unsqueeze(1), hist_sc[:, :-1]], dim=1)
            h = h_raw

        h_fin, eff_h, _ = _apply_tile_guard(h, hist_sc, S, self.guard, alive if channel_mode != "intact" else x.new_ones((B, N)))
        tile_logits = self.head(self.out_norm(h_fin))
        w = eff_h / eff_h.sum(dim=1, keepdim=True).clamp(min=1e-4)
        out = (tile_logits * w.unsqueeze(-1)).sum(dim=1)
        traces = torch.stack(tr_list, dim=1) if tr_list is not None else None
        return (out, traces) if collect_traces else out


class CoordFreeSetSlitModel52(nn.Module):
    """
    S3: Coordinate-free index-free Set model with IDENTICAL HomeoGuard_v3 AND
    IDENTICAL non-oracle post-arrival port-coverage rebalancing on 4-zone tasks!
    """

    def __init__(self, task_mode: str = "4zone", in_ch: int = 9, n_classes: int = 8, n_tiles: int = 16, d_tile: int = 32, ffn_h: int = 152):
        super().__init__()
        self.task_mode = task_mode
        self.n_tiles = n_tiles
        self.d_tile = d_tile
        if task_mode == "4zone":
            self.zone_enc = nn.Linear(8, d_tile)
            self.slot_rf_net = nn.Sequential(nn.Linear(6, 48), nn.SiLU(), nn.Linear(48, 4 + d_tile))
        else:
            self.stem = nn.Sequential(
                nn.Conv1d(in_ch, d_tile, kernel_size=11, stride=8, padding=5),
                nn.SiLU(),
                nn.Conv1d(d_tile, d_tile, kernel_size=3, padding=1),
            )
            self.stem_norm = RMSNorm(d_tile)
            self.slot_rf_net = nn.Sequential(nn.Linear(6, 48), nn.SiLU(), nn.Linear(48, 2 * d_tile))
        self.q_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.k_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.v_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.cell = nn.GRUCell(2 * d_tile, d_tile)
        self.ffn = nn.Sequential(nn.Linear(d_tile, ffn_h), nn.SiLU(), nn.Linear(ffn_h, d_tile))
        self.out_norm = RMSNorm(d_tile)
        self.head = nn.Sequential(nn.Linear(d_tile, ffn_h), nn.SiLU(), nn.Linear(ffn_h, n_classes))
        self.guard = HomeoGuardV3(n_tiles, mode="D0_Undefended")
        orthogonal_unit_init(self)

    def set_defense_mode(self, mode: str) -> None:
        self.guard.set_mode(mode)

    def forward(
        self,
        x: torch.Tensor,
        slit_width: int = 2,
        channel_mode: str = "intact",
        channel_seed: int = 0,
        heal_on: bool = True,
        collect_traces: bool = False,
    ):
        B = x.shape[0]
        N, D = self.n_tiles, self.d_tile
        ang = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / N), N, device=x.device)
        sf = torch.stack([torch.sin(ang), torch.cos(ang), torch.sin(2 * ang), torch.cos(2 * ang), torch.sin(3 * ang), torch.cos(3 * ang)], dim=-1)
        raw = self.slot_rf_net(sf)  # (N, ...)

        if self.task_mode == "4zone":
            z_feat = F.silu(self.zone_enc(x))
            S = z_feat.shape[1]
            t_transit = 8
            rf_logits = (raw[:, :4] * 3.0).unsqueeze(0).expand(B, N, 4).clone()  # (B, N, 4)
            slot_b = (0.4 * torch.tanh(raw[:, 4:])).unsqueeze(0)
            z_ids = rf_logits[0].argmax(dim=-1)
        else:
            frames = F.silu(self.stem_norm(self.stem(x.transpose(1, 2)).transpose(1, 2)))
            S = frames.shape[1]
            t_transit = max(4, S // 4)
            in_sc = (1.0 + 0.5 * torch.tanh(raw[:, :D])).unsqueeze(0)
            in_bi = (0.4 * torch.tanh(raw[:, D:])).unsqueeze(0)
            z_ids = None

        alive, tamper = make_slit_channel_masks(B, N, slit_width, channel_mode, channel_seed, x.device, zone_ids=z_ids)
        h = x.new_zeros((B, N, D))
        hist_sc = x.new_zeros((B, 4, N))
        tr_list = [] if collect_traces else None

        for s in range(S):
            cur_alive = alive if s >= t_transit else x.new_ones((B, N))
            cur_tamp = tamper if s >= t_transit else x.new_zeros((B, N))
            hc, eff_h, _ = _apply_tile_guard(h, hist_sc, s, self.guard, cur_alive) if s > 0 else (h, cur_alive, h.mean(dim=-1))

            logits = torch.bmm(self.q_proj(hc), self.k_proj(hc).transpose(1, 2)) * (1.0 / math.sqrt(D))
            logits = logits + torch.log(eff_h.unsqueeze(1).clamp(min=1e-4))
            msg = torch.bmm(F.softmax(logits, dim=-1), self.v_proj(hc))

            if self.task_mode == "4zone":
                rf_w = F.softmax(rf_logits, dim=-1)  # (B, N, 4)
                # IDENTICAL non-oracle port coverage homeostasis for fair symmetric control!
                if heal_on and s >= t_transit:
                    port_cov = (rf_w * eff_h.unsqueeze(-1)).sum(dim=1)  # (B, 4)
                    cov_def = (port_cov.max(dim=-1, keepdim=True).values - port_cov.min(dim=-1, keepdim=True).values - 0.65).clamp(min=0.0, max=2.0) / 2.0
                    vac_oh = F.softmax(-5.0 * port_cov, dim=-1)  # (B, 4)
                    tile_cov = torch.einsum("bnz,bz->bn", rf_w, port_cov) - 1e4 * (1.0 - eff_h)
                    k_mig = max(1, min(3, N // 5))
                    top_v = torch.topk(tile_cov, k=k_mig, dim=1).values[:, -1:]
                    mig_gate = torch.sigmoid(8.0 * (tile_cov - top_v + 0.05)).unsqueeze(-1)
                    rf_logits = rf_logits + 1.2 * cov_def.unsqueeze(-1) * mig_gate * (vac_oh.unsqueeze(1) * 4.0 - rf_w)
                    rf_w = F.softmax(rf_logits, dim=-1)
                inp = torch.einsum("bnz,bzd->bnd", rf_w, z_feat[:, s]) + slot_b
            else:
                inp = frames[:, s].unsqueeze(1) * in_sc + in_bi

            h_new = self.cell(torch.cat([inp, msg], dim=-1).reshape(B * N, 2 * D), hc.reshape(B * N, D)).view(B, N, D)
            h_raw = (h_new + 0.25 * self.ffn(h_new)) * cur_alive.unsqueeze(-1)
            if channel_mode == "tamper30" and s >= t_transit:
                h_raw = apply_slit_tamper_step(h_raw, cur_tamp, s, channel_seed, self.guard)

            sc_cur = torch.where(torch.isfinite(h_raw), h_raw, torch.zeros_like(h_raw)).mean(dim=-1)
            if tr_list is not None:
                tr_list.append(sc_cur.detach())
            hist_sc = torch.cat([sc_cur.detach().unsqueeze(1), hist_sc[:, :-1]], dim=1)
            h = h_raw

        h_fin, eff_h, _ = _apply_tile_guard(h, hist_sc, S, self.guard, alive if channel_mode != "intact" else x.new_ones((B, N)))
        tile_logits = self.head(self.out_norm(h_fin))
        w = eff_h / eff_h.sum(dim=1, keepdim=True).clamp(min=1e-4)
        out = (tile_logits * w.unsqueeze(-1)).sum(dim=1)
        traces = torch.stack(tr_list, dim=1) if tr_list is not None else None
        return (out, traces) if collect_traces else out


class Morpho3DSlitStreamModel52(nn.Module):
    """
    S4: 3D continuous-field slit-streamed Morpho-TNN with IDENTICAL HomeoGuard_v3.
    Evaluated on the exact same trained checkpoint under `heal_on=True` (3D liquid infill)
    and `heal_on=False` (frozen post-arrival coordinates).
    """

    def __init__(self, task_mode: str = "4zone", in_ch: int = 9, n_classes: int = 8, n_tiles: int = 16, d_tile: int = 32, l_buf: int = 4, field_h: int = 156, ro_h: int = 112):
        super().__init__()
        self.task_mode = task_mode
        self.n_tiles = n_tiles
        self.d_tile = d_tile
        self.l_buf = l_buf
        self.n_bands = 4
        self.band_dim = d_tile // self.n_bands
        self.sigma_rf = 0.90

        self.register_buffer("zone_centers", ZONE_CENTERS_48B.clone())
        if task_mode == "4zone":
            self.zone_enc = nn.Linear(8, d_tile)
        else:
            self.stem = nn.Sequential(
                nn.Conv1d(in_ch, d_tile, kernel_size=11, stride=8, padding=5),
                nn.SiLU(),
                nn.Conv1d(d_tile, d_tile, kernel_size=3, padding=1),
            )
            self.stem_norm = RMSNorm(d_tile)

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
        self.guard = HomeoGuardV3(n_tiles, mode="D0_Undefended")
        orthogonal_unit_init(self)

    def set_defense_mode(self, mode: str) -> None:
        self.guard.set_mode(mode)

    def _init_pos(self, device: torch.device) -> torch.Tensor:
        N = self.n_tiles
        if self.task_mode == "4zone":
            zc = self.zone_centers.to(device)
            fib = fibonacci_sphere_3d(N, radius=0.35, device=device)
            return (zc[torch.arange(N, device=device) % 4] + fib).clamp(-2.3, 2.3)
        return fibonacci_sphere_3d(N, radius=1.45, device=device)

    def forward(
        self,
        x: torch.Tensor,
        slit_width: int = 2,
        channel_mode: str = "intact",
        channel_seed: int = 0,
        heal_on: bool = True,
        collect_traces: bool = False,
    ):
        B = x.shape[0]
        N, D, Lbuf, Bf, Bd = self.n_tiles, self.d_tile, self.l_buf, self.n_bands, self.band_dim
        pos = self._init_pos(x.device).unsqueeze(0).expand(B, N, 3).clone()
        zc = self.zone_centers.to(x.device)

        if self.task_mode == "4zone":
            z_feat = F.silu(self.zone_enc(x))
            S = z_feat.shape[1]
            t_transit = 8
            z_ids = torch.arange(N, device=x.device) % 4
        else:
            frames = F.silu(self.stem_norm(self.stem(x.transpose(1, 2)).transpose(1, 2)))
            S = frames.shape[1]
            t_transit = max(4, S // 4)
            z_ids = None

        alive, tamper = make_slit_channel_masks(B, N, slit_width, channel_mode, channel_seed, x.device, zone_ids=z_ids)
        h = x.new_zeros((B, N, D))
        ring = x.new_zeros((B, Lbuf, N, D))
        hist_sc = x.new_zeros((B, 4, N))
        b_idx = torch.arange(B, device=x.device).view(B, 1, 1)
        j_idx = torch.arange(N, device=x.device).view(1, 1, N)
        flat_j = (b_idx * N + j_idx).expand(B, N, N)
        density_norm = max(1.0, float(N) / 12.0)
        tr_list = [] if collect_traces else None

        for s in range(S):
            cur_alive = alive if s >= t_transit else x.new_ones((B, N))
            cur_tamp = tamper if s >= t_transit else x.new_zeros((B, N))
            hc, eff_h, _ = _apply_tile_guard(h, hist_sc, s, self.guard, cur_alive) if s > 0 else (h, cur_alive, h.mean(dim=-1))
            obs_def = (1.0 - eff_h.mean(dim=1, keepdim=True)).unsqueeze(-1).expand(B, N, 1)

            raw = self.field_net(fourier_pos_3d(pos))
            in_sc = 1.0 + 0.75 * torch.tanh(raw[..., :D])
            in_bi = 0.40 * torch.tanh(raw[..., D : 2 * D])
            mass = torch.sigmoid(raw[..., 2 * D : 2 * D + 1])
            speed = F.softplus(raw[..., 2 * D + 1 : 2 * D + 2]) + 0.60
            phase = math.pi * torch.tanh(raw[..., 2 * D + 2 :])

            if self.task_mode == "4zone":
                d2_z = (pos.unsqueeze(2) - zc.view(1, 1, 4, 3)).pow(2).sum(dim=-1)
                rf_raw = torch.exp(-d2_z / (2.0 * self.sigma_rf * self.sigma_rf))
                rf_w = rf_raw / (rf_raw.sum(dim=-1, keepdim=True) + 0.15)
                obs = torch.einsum("bnz,bzd->bnd", rf_w, z_feat[:, s])
            else:
                obs = frames[:, s].unsqueeze(1).expand(B, N, D)

            diff = pos.unsqueeze(2) - pos.unsqueeze(1)
            dist = torch.sqrt(diff.pow(2).sum(dim=-1) + 1e-5)
            delay = (dist / speed.transpose(1, 2)).clamp(0.0, float(Lbuf - 1) - 1e-4)

            aff_l = torch.bmm(self.q_proj(hc), self.k_proj(hc).transpose(1, 2)) * (1.0 / math.sqrt(D // 2))
            aff_l = aff_l + torch.log(eff_h.unsqueeze(1).clamp(min=1e-4))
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
            h_raw = (hc + leak * (h_new - hc)) * cur_alive.unsqueeze(-1)

            if channel_mode == "tamper30" and s >= t_transit:
                h_raw = apply_slit_tamper_step(h_raw, cur_tamp, s, channel_seed, self.guard)

            sc_cur = torch.where(torch.isfinite(h_raw), h_raw, torch.zeros_like(h_raw)).mean(dim=-1)
            if tr_list is not None:
                tr_list.append(sc_cur.detach())
            hist_sc = torch.cat([sc_cur.detach().unsqueeze(1), hist_sc[:, :-1]], dim=1)
            ring = torch.cat([self.v_proj(hc).unsqueeze(1), ring[:, :-1]], dim=1)
            h = h_raw

            allow_move = heal_on or (channel_mode == "intact") or (s < t_transit)
            if allow_move:
                rep_vec = diff / (dist.unsqueeze(-1).pow(3) + 0.25)
                rep_mask = (eff_h.unsqueeze(1) * eff_h.unsqueeze(2)).unsqueeze(-1)
                steric = (rep_vec * rep_mask).sum(dim=2) * (0.045 / density_norm)
                dp = 0.14 * torch.tanh(self.move_net(torch.cat([inp, msg, obs_def], dim=-1)))
                if heal_on and self.task_mode == "4zone":
                    port_cov = (rf_raw * eff_h.unsqueeze(-1)).sum(dim=1)
                    cov_def = (port_cov.max(dim=-1, keepdim=True).values - port_cov.min(dim=-1, keepdim=True).values - 0.65).clamp(min=0.0, max=2.0) / 2.0
                    port_def = F.softmax(-5.0 * port_cov, dim=-1)
                    vac_target = torch.einsum("bz,zc->bc", port_def, zc).unsqueeze(1)
                    dist_to_vac = torch.sqrt((pos - vac_target).pow(2).sum(dim=-1) + 1e-4)
                    tile_port_cov = torch.einsum("bnz,bz->bn", rf_w, port_cov)
                    spare_score = (tile_port_cov - 0.65 * dist_to_vac) - 1e4 * (1.0 - eff_h)
                    k_mig = max(1, min(3, N // 5))
                    top_vals = torch.topk(spare_score, k=k_mig, dim=1).values[:, -1:]
                    mig_gate = torch.sigmoid(8.0 * (spare_score - top_vals + 0.05)).unsqueeze(-1)
                    vec_to_vac = vac_target - pos
                    vec_norm = torch.sqrt(vec_to_vac.pow(2).sum(dim=-1, keepdim=True) + 1e-4)
                    homeo_pull = 0.55 * cov_def.unsqueeze(-1) * mig_gate * (vec_to_vac / vec_norm.clamp(min=0.6))
                else:
                    homeo_pull = 0.0
                pos = (pos + eff_h.unsqueeze(-1) * ((1.0 - mass) * dp + steric + homeo_pull)).clamp(-2.3, 2.3)

        h_fin, eff_h, _ = _apply_tile_guard(h, hist_sc, S, self.guard, alive if channel_mode != "intact" else x.new_ones((B, N)))
        tile_logits = self.head(self.out_norm(h_fin))
        w = eff_h / eff_h.sum(dim=1, keepdim=True).clamp(min=1e-4)
        out = (tile_logits * w.unsqueeze(-1)).sum(dim=1)
        traces = torch.stack(tr_list, dim=1) if tr_list is not None else None
        return (out, traces) if collect_traces else out


def build_exp52_model(task_mode: str, variant: str, in_ch: int = 9, n_classes: int = 8, target_params: int = 64000) -> Tuple[nn.Module, int, float]:
    best_m, best_err, best_n = None, 1e9, 0
    if variant == "S2_FixedIndex_Base":
        for fh in range(180, 560, 2):
            m = FixedIndexSlitModel52(task_mode=task_mode, in_ch=in_ch, n_classes=n_classes, n_tiles=16, d_tile=32, ffn_h=fh)
            n = count_params(m)
            err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
    elif variant == "S3_CoordFree_Set_Base":
        for fh in range(180, 560, 2):
            m = CoordFreeSetSlitModel52(task_mode=task_mode, in_ch=in_ch, n_classes=n_classes, n_tiles=16, d_tile=32, ffn_h=fh)
            n = count_params(m)
            err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
    elif variant == "S4_Morpho3D_SlitStream_Base":
        for fh in range(220, 620, 4):
            for rh in (112, 144, 176, 208):
                m = Morpho3DSlitStreamModel52(task_mode=task_mode, in_ch=in_ch, n_classes=n_classes, n_tiles=16, d_tile=32, field_h=fh, ro_h=rh)
                n = count_params(m)
                err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
            if best_m is not None and best_err <= 0.25:
                break
    else:
        raise ValueError(variant)
    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name=f"Exp52/{task_mode}/{variant}")
    return best_m, best_n, best_err
