"""
Experiment 62 Core (`src/tnn_v14/zeroshot_transplantation.py`):
T-1000 Zero-Shot Cross-Body Transplantation (ZERO Retraining, ZERO Fine-Tuning):

  - (62A) High-SNR 64ch 3D Scalp EEG -> Commercial/Clinical/Unseen Headsets (~64K +/- 1.0%, n=8):
      Train ONLY on 64ch International 10-10 (`eeg_highsnr_64ch_3d.npz`, Eyes-Open vs Eyes-Closed).
      Zero-shot test on:
        1. `64ch_Original` (intact verification >= 80-95%)
        2. `19ch_Clinical_10_20` (standard 19-electrode clinical montage)
        3. `8ch_Wearable_BCI` (commercial 8-electrode consumer headset)
        4. `16ch_Unseen_Rot15_Shuffled` (brand-new unseen intermediate scalp coordinates +
           15-degree rigid scalp rotation tilt + shuffled channel order = ZERO index hints!)
      Models: X1_FixedChannel_3DGNN, X2_FixedChannel_Transformer, X3_CoordFree_SetAttn,
              X4_Liquid3D_Field_Static, X5_Liquid3D_Field_MorphON (SAME checkpoint as X4!).

  - (62B) Cross-Region & Cross-City Traffic Zero-Shot Transplantation (~64K +/- 1.0%, n=8):
      1. `METR-LA West (103 sensors) -> METR-LA East (104 sensors)`
      2. `METR-LA (207 sensors, LA Dist 7) -> PeMS08 (170 sensors, San Bernardino Dist 8)`
      Models: T1_FixedGraph_GWN_Fallback, T2_CoordFree_SetAttn, T3_LiquidField_Static,
              T4_LiquidField_MorphON (SAME checkpoint as T3!).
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
from src.tnn_v13.liquid_sensor_metrla import CACHE_V13_DIR, HORIZONS_58
from src.tnn_v13.liquid_3deeg_fusion import _farthest_point_3d
from .rev9_road_manifold import CACHE_V14_DIR

MODELS_62A_TRAIN = [
    "X1_FixedChannel_3DGNN",
    "X2_FixedChannel_Transformer",
    "X3_CoordFree_SetAttn",
    "X4_Liquid3D_Field_Base",  # Evaluated as X4_Static AND X5_MorphON on EXACT SAME checkpoint!
]
MODELS_62A_EVAL = [
    "X1_FixedChannel_3DGNN",
    "X2_FixedChannel_Transformer",
    "X3_CoordFree_SetAttn",
    "X4_Liquid3D_Field_Static",
    "X5_Liquid3D_Field_MorphON",
]

MODELS_62B_TRAIN = [
    "T1_FixedGraph_GWN_Fallback",
    "T2_CoordFree_SetAttn",
    "T3_LiquidField_Base",  # Evaluated as T3_Static AND T4_MorphON on EXACT SAME checkpoint!
]
MODELS_62B_EVAL = [
    "T1_FixedGraph_GWN_Fallback",
    "T2_CoordFree_SetAttn",
    "T3_LiquidField_Static",
    "T4_LiquidField_MorphON",
]


def load_highsnr_eeg_62a() -> Dict[str, Any]:
    d = np.load(CACHE_V14_DIR / "eeg_highsnr_64ch_3d.npz")
    coords_64 = d["coords_3d"].astype(np.float32)
    unseen_16 = d["unseen_coords_3d"].astype(np.float32)

    # Rigid 15-degree scalp mounting tilt (around Z and slight X tilt) + deterministic channel shuffle
    ang_z = math.radians(15.0)
    ang_x = math.radians(5.0)
    rz = np.array([[math.cos(ang_z), -math.sin(ang_z), 0.0], [math.sin(ang_z), math.cos(ang_z), 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(ang_x), -math.sin(ang_x)], [0.0, math.sin(ang_x), math.cos(ang_x)]], dtype=np.float32)
    rot_m = rz @ rx
    unseen_rot15 = (unseen_16 @ rot_m.T).astype(np.float32)
    rng = np.random.default_rng(202662)
    shuf_16 = rng.permutation(16)
    shuf_19 = rng.permutation(19)
    shuf_8 = rng.permutation(8)

    return {
        "X_train": torch.from_numpy(d["X_train"].astype(np.float32)),  # (M, 8, 64, 6)
        "y_train": torch.from_numpy(d["y_train"].astype(np.int64)),
        "X_val": torch.from_numpy(d["X_val"].astype(np.float32)),
        "y_val": torch.from_numpy(d["y_val"].astype(np.int64)),
        "X_test": torch.from_numpy(d["X_test"].astype(np.float32)),
        "y_test": torch.from_numpy(d["y_test"].astype(np.int64)),
        "X_unseen_test": torch.from_numpy(d["X_unseen_test"][:, :, shuf_16, :].astype(np.float32)),
        "coords_64": torch.from_numpy(coords_64),
        "adj_64": torch.from_numpy(d["adj_3d"].astype(np.float32)),
        "idx_19ch": d["idx_19ch"].astype(np.int64),
        "idx_8ch": d["idx_8ch"].astype(np.int64),
        "shuf_19": shuf_19,
        "shuf_8": shuf_8,
        "unseen_rot15_shuf_coords": torch.from_numpy(unseen_rot15[shuf_16]),
        "n_features": int(d["X_train"].shape[-1]),
        "n_classes": 2,
    }


def _slice_traffic_sub(
    sp_raw: np.ndarray, sp_fill: np.ndarray, vmask: np.ndarray, tod: np.ndarray,
    mu: float, sd: float, t0: int, t1: int, max_n: int, in_steps: int = 12,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N = sp_raw.shape[1]
    z_fill = (sp_fill - mu) / max(1e-5, sd)
    max_h = max(HORIZONS_58)
    starts = np.arange(t0, t1 - in_steps - max_h, dtype=np.int64)
    if len(starts) > max_n:
        starts = starts[np.linspace(0, len(starts) - 1, max_n, dtype=np.int64)]
    M = len(starts)
    X = np.zeros((M, in_steps, N, 2), dtype=np.float32)
    Y = np.zeros((M, len(HORIZONS_58), N), dtype=np.float32)
    Ym = np.zeros((M, len(HORIZONS_58), N), dtype=np.float32)
    for i, st in enumerate(starts):
        X[i, :, :, 0] = z_fill[st : st + in_steps]
        X[i, :, :, 1] = tod[st : st + in_steps, None]
        for hi, h in enumerate(HORIZONS_58):
            tgt = st + in_steps - 1 + h
            Y[i, hi] = sp_raw[tgt]
            Ym[i, hi] = vmask[tgt]
    return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(Ym)


def load_cross_city_traffic_62b(max_train: int = 2400, max_val: int = 384, max_test: int = 480) -> Dict[str, Any]:
    """Loads (1) METR-LA West (103) -> East (104) AND (2) METR-LA (207) -> PeMS08 (170)."""
    d13 = np.load(CACHE_V13_DIR / "metr_la_207.npz")
    d14 = np.load(CACHE_V14_DIR / "metr_la_road_manifold.npz")
    dp8 = np.load(CACHE_V14_DIR / "pems08_sanbernardino_170.npz")

    sp_raw = d13["speed_raw"].astype(np.float32)
    sp_fill = d13["speed_filled"].astype(np.float32)
    vmask = d13["valid_mask"].astype(np.float32)
    tod = d13["tod"].astype(np.float32)
    mu_la, sd_la = float(d13["speed_mean"][0]), float(d13["speed_std"][0])
    t_tr, t_va, T_la = [int(x) for x in d13["split_bounds"]]

    west = d14["west_103_idx"].astype(np.int64)
    east = d14["east_104_idx"].astype(np.int64)
    road_adj_la = d14["road_adj"].astype(np.float32)

    # West (103) train/val/test & East (104) zero-shot test
    Xw_tr, Yw_tr, Mw_tr = _slice_traffic_sub(sp_raw[:, west], sp_fill[:, west], vmask[:, west], tod, mu_la, sd_la, 0, t_tr, max_train)
    Xw_va, Yw_va, Mw_va = _slice_traffic_sub(sp_raw[:, west], sp_fill[:, west], vmask[:, west], tod, mu_la, sd_la, t_tr, t_va, max_val)
    Xw_te, Yw_te, Mw_te = _slice_traffic_sub(sp_raw[:, west], sp_fill[:, west], vmask[:, west], tod, mu_la, sd_la, t_va, T_la, max_test)
    Xe_te, Ye_te, Me_te = _slice_traffic_sub(sp_raw[:, east], sp_fill[:, east], vmask[:, east], tod, mu_la, sd_la, t_va, T_la, max_test)

    # Full LA (207) train/val/test & PeMS08 San Bernardino (170) cross-city zero-shot test
    Xla_tr, Yla_tr, Mla_tr = _slice_traffic_sub(sp_raw, sp_fill, vmask, tod, mu_la, sd_la, 0, t_tr, max_train)
    Xla_va, Yla_va, Mla_va = _slice_traffic_sub(sp_raw, sp_fill, vmask, tod, mu_la, sd_la, t_tr, t_va, max_val)
    Xla_te, Yla_te, Mla_te = _slice_traffic_sub(sp_raw, sp_fill, vmask, tod, mu_la, sd_la, t_va, T_la, max_test)

    p8_raw = dp8["speed_raw"].astype(np.float32)
    p8_fill = dp8["speed_filled"].astype(np.float32)
    p8_vm = dp8["valid_mask"].astype(np.float32)
    p8_tod = dp8["tod"].astype(np.float32)
    mu_p8, sd_p8 = float(dp8["speed_mean"][0]), float(dp8["speed_std"][0])
    _, p8_va, T_p8 = [int(x) for x in dp8["split_bounds"]]
    # Use PeMS08 target z-score normalization (standard zero-shot sensor calibration) so model outputs z-speeds
    Xp8_te, Yp8_te, Mp8_te = _slice_traffic_sub(p8_raw, p8_fill, p8_vm, p8_tod, mu_p8, sd_p8, p8_va, T_p8, max_test)

    return {
        "west_to_east": {
            "X_train": Xw_tr, "Y_train": Yw_tr, "M_train": Mw_tr,
            "X_val": Xw_va, "Y_val": Yw_va, "M_val": Mw_va,
            "X_src_test": Xw_te, "Y_src_test": Yw_te, "M_src_test": Mw_te,
            "X_tgt_test": Xe_te, "Y_tgt_test": Ye_te, "M_tgt_test": Me_te,
            "src_coords": torch.from_numpy(d14["west_transfer_6d"].astype(np.float32)),
            "tgt_coords": torch.from_numpy(d14["east_transfer_6d"].astype(np.float32)),
            "src_adj": torch.from_numpy(road_adj_la[np.ix_(west, west)]),
            "tgt_adj": torch.from_numpy(road_adj_la[np.ix_(east, east)]),
            "src_mean": mu_la, "src_std": sd_la, "tgt_mean": mu_la, "tgt_std": sd_la,
        },
        "la_to_pems08": {
            "X_train": Xla_tr, "Y_train": Yla_tr, "M_train": Mla_tr,
            "X_val": Xla_va, "Y_val": Yla_va, "M_val": Mla_va,
            "X_src_test": Xla_te, "Y_src_test": Yla_te, "M_src_test": Mla_te,
            "X_tgt_test": Xp8_te, "Y_tgt_test": Yp8_te, "M_tgt_test": Mp8_te,
            "src_coords": torch.from_numpy(d14["transfer_coords_6d"].astype(np.float32)),
            "tgt_coords": torch.from_numpy(dp8["transfer_coords_6d"].astype(np.float32)),
            "src_adj": torch.from_numpy(road_adj_la),
            "tgt_adj": torch.from_numpy(dp8["road_adj"].astype(np.float32)),
            "src_mean": mu_la, "src_std": sd_la, "tgt_mean": mu_p8, "tgt_std": sd_p8,
        },
    }


# ==============================================================================
# (62A) High-SNR 3D EEG Zero-Shot Headset Transplantation Models (~64K +/- 1.0%)
# ==============================================================================

class FixedChannel3DGNN62A(nn.Module):
    def __init__(self, adj_64: torch.Tensor, in_feat: int = 6, n_classes: int = 2, d_hid: int = 56, head_h: int = 64):
        super().__init__()
        self.d_hid = d_hid
        a_n = adj_64 / adj_64.sum(dim=-1, keepdim=True).clamp(min=1e-5)
        self.register_buffer("adj", a_n)
        self.in_proj = nn.Linear(in_feat, d_hid)
        self.ch_emb = nn.Parameter(torch.randn(64, d_hid) * 0.1)
        self.gcn1 = nn.Linear(2 * d_hid, d_hid)
        self.n1 = RMSNorm(d_hid)
        self.gcn2 = nn.Linear(2 * d_hid, d_hid)
        self.n2 = RMSNorm(d_hid)
        self.gru = nn.GRU(d_hid, d_hid, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.Linear(2 * d_hid, head_h), nn.SiLU(), nn.Linear(head_h, n_classes))
        orthogonal_unit_init(self)

    def forward(self, x: torch.Tensor, coords: Optional[torch.Tensor] = None, morph_on: bool = False) -> torch.Tensor:
        # Expects fixed 64-slot tensor (caller zero-pads missing slots for 19ch/8ch/16ch)
        B, T, C, _ = x.shape
        h = F.silu(self.in_proj(x)) + self.ch_emb.view(1, 1, 64, self.d_hid)
        g1 = torch.einsum("ij,btjd->btid", self.adj, h)
        h = self.n1(h + F.silu(self.gcn1(torch.cat([h, g1], dim=-1))))
        g2 = torch.einsum("ij,btjd->btid", self.adj, h)
        h = self.n2(h + F.silu(self.gcn2(torch.cat([h, g2], dim=-1))))
        out, _ = self.gru(h.mean(dim=2))
        return self.head(torch.cat([out.mean(dim=1), out[:, -1]], dim=-1))


class FixedChannelTransformer62A(nn.Module):
    def __init__(self, in_feat: int = 6, n_classes: int = 2, d_model: int = 48, n_heads: int = 4, d_ff: int = 128):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.temp_conv = nn.Sequential(nn.Conv1d(in_feat, d_model, 3, padding=1), nn.SiLU(), nn.Conv1d(d_model, d_model, 3, padding=1))
        self.slot_pos = nn.Parameter(torch.randn(64, d_model) * 0.1)
        self.n1 = RMSNorm(d_model); self.qkv1 = nn.Linear(d_model, 3 * d_model, bias=False); self.o1 = nn.Linear(d_model, d_model, bias=False)
        self.n2 = RMSNorm(d_model); self.ff1 = nn.Sequential(nn.Linear(d_model, d_ff), nn.SiLU(), nn.Linear(d_ff, d_model))
        self.n3 = RMSNorm(d_model); self.qkv2 = nn.Linear(d_model, 3 * d_model, bias=False); self.o2 = nn.Linear(d_model, d_model, bias=False)
        self.n4 = RMSNorm(d_model); self.ff2 = nn.Sequential(nn.Linear(d_model, d_ff), nn.SiLU(), nn.Linear(d_ff, d_model))
        self.head = nn.Linear(d_model, n_classes)
        orthogonal_unit_init(self)

    def _attn(self, h: torch.Tensor, qkv: nn.Linear, o_p: nn.Linear) -> torch.Tensor:
        B, C, D = h.shape
        H, Hd = self.n_heads, self.head_dim
        q, k, v = qkv(h).chunk(3, dim=-1)
        q, k, v = [t.view(B, C, H, Hd).transpose(1, 2) for t in (q, k, v)]
        a = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(Hd)), dim=-1)
        return o_p(torch.matmul(a, v).transpose(1, 2).contiguous().view(B, C, D))

    def forward(self, x: torch.Tensor, coords: Optional[torch.Tensor] = None, morph_on: bool = False) -> torch.Tensor:
        B, T, C, Fdim = x.shape
        h = self.temp_conv(x.permute(0, 2, 3, 1).reshape(B * C, Fdim, T)).mean(dim=-1).view(B, C, self.d_model)
        h = h + self.slot_pos.unsqueeze(0)
        h = h + self._attn(self.n1(h), self.qkv1, self.o1)
        h = h + self.ff1(self.n2(h))
        h = h + self._attn(self.n3(h), self.qkv2, self.o2)
        h = h + self.ff2(self.n4(h))
        return self.head(h.mean(dim=1))


class CoordFreeSetAttn62A(nn.Module):
    """Variable-channel permutation-invariant Set Attention (accepts ANY C without coordinates!)."""

    def __init__(self, in_feat: int = 6, n_classes: int = 2, n_tiles: int = 16, d_tile: int = 44, ffn_h: int = 128):
        super().__init__()
        self.n_tiles = n_tiles
        self.d_tile = d_tile
        self.in_proj = nn.Linear(in_feat, d_tile)
        self.tile_queries = nn.Parameter(torch.randn(n_tiles, d_tile) * 0.25)
        self.k_in = nn.Linear(d_tile, d_tile, bias=False)
        self.v_in = nn.Linear(d_tile, d_tile, bias=False)
        self.q_t = nn.Linear(d_tile, d_tile, bias=False)
        self.k_t = nn.Linear(d_tile, d_tile, bias=False)
        self.v_t = nn.Linear(d_tile, d_tile, bias=False)
        self.cell = nn.GRUCell(2 * d_tile, d_tile)
        self.ffn = nn.Sequential(nn.Linear(d_tile, ffn_h), nn.SiLU(), nn.Linear(ffn_h, d_tile))
        self.out_norm = RMSNorm(d_tile)
        self.head = nn.Sequential(nn.Linear(2 * d_tile, ffn_h // 2), nn.SiLU(), nn.Linear(ffn_h // 2, n_classes))
        orthogonal_unit_init(self)

    def forward(self, x: torch.Tensor, coords: Optional[torch.Tensor] = None, morph_on: bool = False) -> torch.Tensor:
        # Works natively for ANY variable channel count C in {64, 19, 8, 16} (zero 3D spatial coords!)
        B, T, C, _ = x.shape
        M, D = self.n_tiles, self.d_tile
        xf = F.silu(self.in_proj(x))  # (B, T, C, D)
        q_lat = self.tile_queries.unsqueeze(0).expand(B, M, D)
        h = x.new_zeros((B, M, D))
        for t in range(T):
            att = F.softmax(torch.bmm(q_lat, self.k_in(xf[:, t]).transpose(1, 2)) * (1.0 / math.sqrt(D)), dim=-1)
            obs = torch.bmm(att, self.v_in(xf[:, t]))
            t_att = F.softmax(torch.bmm(self.q_t(h), self.k_t(h).transpose(1, 2)) * (1.0 / math.sqrt(D)), dim=-1)
            msg = torch.bmm(t_att, self.v_t(h))
            h_n = self.cell(torch.cat([obs, msg], dim=-1).reshape(B * M, 2 * D), h.reshape(B * M, D)).view(B, M, D)
            h = h_n + 0.25 * self.ffn(h_n)
        hn = self.out_norm(h)
        return self.head(torch.cat([hn.mean(dim=1), hn.amax(dim=1)], dim=-1))


class Liquid3DFieldEEG62A(nn.Module):
    """
    Zero-Index 3D Continuous-Field Liquid TNN for Zero-Shot Cross-Headset Transplantation:
      - Reads ANY arbitrary sensor array `{(x_c, q_c)}_{c=1}^C` purely via 3D scalp distance `||p_m - q_c||`
        and continuous 3D cortical field `field_net(fourier_pos_3d(p_m))` — ZERO channel-index weights!
      - `morph_on=False` (X4_Static): tiles stay fixed at 64ch training positions during zero-shot test.
      - `morph_on=True`  (X5_MorphON, EXACT SAME checkpoint!):
          When transplanted onto a sparse or tilted headset (19ch / 8ch / 16ch unseen rot15 shuffled),
          tiles compute the local 3D density of available electrodes, smoothly expand their 3D Gaussian
          RF bandwidth to bridge inter-electrode gaps, AND migrate along the 3D scalp sphere toward the
          supplied electrodes' support while preserving occipital/frontal cortical role via `field_net(p_m)`!
    """

    def __init__(self, coords_64: torch.Tensor, in_feat: int = 6, n_classes: int = 2, n_tiles: int = 16, d_tile: int = 44, field_h: int = 160):
        super().__init__()
        self.n_tiles = n_tiles
        self.d_tile = d_tile
        self.sigma_rf = 0.58
        self.register_buffer("sigma_rf_buf", torch.tensor(self.sigma_rf, dtype=torch.float32))
        self.register_buffer("init_tile_xyz", _farthest_point_3d(coords_64, n_tiles))  # (16, 3)

        self.in_proj = nn.Linear(in_feat, d_tile)
        self.elec_pos_enc = nn.Linear(21, d_tile)
        self.field_net = nn.Sequential(
            nn.Linear(21, field_h),
            nn.SiLU(),
            nn.Linear(field_h, 2 * d_tile + 1),
        )
        self.q_proj = nn.Linear(d_tile, d_tile // 2, bias=False)
        self.k_proj = nn.Linear(d_tile, d_tile // 2, bias=False)
        self.v_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.cell = nn.GRUCell(2 * d_tile, d_tile)
        self.move_net = nn.Linear(2 * d_tile + 1, 3)
        self.out_norm = RMSNorm(d_tile)
        self.head = nn.Sequential(nn.Linear(2 * d_tile, field_h // 2), nn.SiLU(), nn.Linear(field_h // 2, n_classes))
        orthogonal_unit_init(self)

    def forward(self, x: torch.Tensor, coords: torch.Tensor, morph_on: bool = True) -> torch.Tensor:
        # x: (B, T=8, C_any, 6), coords: (C_any, 3) real 3D scalp coordinates of whatever headset is attached!
        B, T, C, _ = x.shape
        M, D = self.n_tiles, self.d_tile
        dev = x.device
        e_xyz = coords.to(dev)  # (C, 3)
        pos = self.init_tile_xyz.to(dev).unsqueeze(0).expand(B, M, 3).clone()

        # Sensor feature + continuous 3D scalp position cue (invariant to channel ordering & count!)
        xf = F.silu(self.in_proj(x)) + 0.35 * self.elec_pos_enc(fourier_pos_3d(e_xyz)).view(1, 1, C, D)

        # Estimate sparsity factor purely from supplied electrode geometry (zero oracle!)
        d_ee = torch.sqrt((e_xyz.unsqueeze(1) - e_xyz.unsqueeze(0)).pow(2).sum(dim=-1) + 1e-6)
        d_ee = d_ee + torch.eye(C, device=dev) * 10.0
        nn_spacing = d_ee.amin(dim=-1).mean()  # ~0.35 for 64ch, ~0.65 for 19ch, ~1.05 for 8ch!
        # Smooth adaptive bandwidth matching electrode density when morph_on=True!
        sig_adapt = (0.95 * nn_spacing).clamp(min=self.sigma_rf, max=1.35) if morph_on else self.sigma_rf_buf

        h = x.new_zeros((B, M, D))
        tile_cov = x.new_ones((B, M))
        for t in range(T):
            d2_e = (pos.unsqueeze(2) - e_xyz.view(1, 1, C, 3)).pow(2).sum(dim=-1)  # (B, M, C)
            rf_raw = torch.exp(-d2_e / (2.0 * sig_adapt * sig_adapt))
            cov_s = rf_raw.sum(dim=-1)  # (B, M)
            tile_cov = (cov_s / (cov_s.mean(dim=-1, keepdim=True) + 1e-4)).clamp(0.05, 1.5)
            rf_w = rf_raw / cov_s.unsqueeze(-1).clamp(min=1e-5)

            obs_raw = torch.einsum("bmc,bcd->bmd", rf_w, xf[:, t])
            f_out = self.field_net(fourier_pos_3d(pos))
            in_sc = 1.0 + 0.50 * torch.tanh(f_out[..., :D])
            in_bi = 0.30 * torch.tanh(f_out[..., D : 2 * D])
            mass = torch.sigmoid(f_out[..., 2 * D : 2 * D + 1])
            obs = obs_raw * in_sc + in_bi

            diff = pos.unsqueeze(2) - pos.unsqueeze(1)
            dist = torch.sqrt(diff.pow(2).sum(dim=-1) + 1e-5)
            aff_l = torch.bmm(self.q_proj(h), self.k_proj(h).transpose(1, 2)) * (1.0 / math.sqrt(D // 2))
            aff_l = aff_l - 0.30 * dist + torch.log(tile_cov.unsqueeze(1).clamp(min=0.05))
            msg = torch.bmm(F.softmax(aff_l, dim=-1), self.v_proj(h))

            h_n = self.cell(torch.cat([obs, msg], dim=-1).reshape(B * M, 2 * D), h.reshape(B * M, D)).view(B, M, D)
            leak = (1.0 - mass) * 0.80 + 0.20
            h = h + leak * (h_n - h)

            if morph_on:
                # Autonomous T-1000 body adaptation: tiles pulled gently toward nearest live electrode
                # support while steric repulsion prevents collapse onto a single electrode!
                nearest_e = torch.einsum("bmc,ck->bmk", rf_w, e_xyz)  # (B, M, 3)
                sparse_gate = ((nn_spacing - 0.42) / 0.35).clamp(0.0, 1.0)
                attract = sparse_gate * 0.14 * (nearest_e - pos)
                steric = (diff / (dist.unsqueeze(-1).pow(3) + 0.25)).sum(dim=2) * 0.015
                dp = 0.04 * torch.tanh(self.move_net(torch.cat([obs, msg, (1.0 - tile_cov.clamp(0, 1)).unsqueeze(-1)], dim=-1)))
                pos_n = pos + (1.0 - mass) * dp + attract + steric
                pos = pos_n / torch.sqrt(pos_n.pow(2).sum(dim=-1, keepdim=True) + 1e-5) * 1.5

        hn = self.out_norm(h)
        w_t = tile_cov / tile_cov.sum(dim=-1, keepdim=True).clamp(min=1e-4)
        p_mean = (hn * w_t.unsqueeze(-1)).sum(dim=1)
        return self.head(torch.cat([p_mean, hn.amax(dim=1)], dim=-1))


# ==============================================================================
# (62B) Cross-Region & Cross-City Traffic Zero-Shot Transplantation Models (~64K)
# ==============================================================================

class FixedGraphGWNTransfer62B(nn.Module):
    """Fixed-node GraphWaveNet with honest zero-shot fallback when N_tgt != N_src."""

    def __init__(self, src_adj: torch.Tensor, d_hid: int = 44, n_layers: int = 3, emb_dim: int = 8, head_h: Optional[int] = None):
        super().__init__()
        N = src_adj.shape[0]
        self.src_n = N
        self.d_hid = d_hid
        hh = d_hid if head_h is None else int(head_h)
        self.node_e1 = nn.Parameter(torch.randn(N, emb_dim) * 0.1)
        self.node_e2 = nn.Parameter(torch.randn(N, emb_dim) * 0.1)
        self.in_proj = nn.Linear(2, d_hid)
        self.tcn_f = nn.ModuleList([nn.Conv1d(d_hid, d_hid, 2, dilation=2 ** i) for i in range(n_layers)])
        self.tcn_g = nn.ModuleList([nn.Conv1d(d_hid, d_hid, 2, dilation=2 ** i) for i in range(n_layers)])
        self.gcn_w = nn.ModuleList([nn.Linear(4 * d_hid, d_hid) for _ in range(n_layers)])
        self.norms = nn.ModuleList([RMSNorm(d_hid) for _ in range(n_layers)])
        self.head = nn.Sequential(nn.Linear(d_hid, hh), nn.SiLU(), nn.Linear(hh, len(HORIZONS_58)))
        orthogonal_unit_init(self)

    def forward(self, x: torch.Tensor, coords: torch.Tensor, adj: torch.Tensor, morph_on: bool = False) -> torch.Tensor:
        B, T, N, _ = x.shape
        D = self.d_hid
        a_f = adj / adj.sum(dim=-1, keepdim=True).clamp(min=1e-5)
        a_b = adj.T / adj.T.sum(dim=-1, keepdim=True).clamp(min=1e-5)
        # Honest fallback when N_tgt != N_src: slice or zero-pad learned node embeddings!
        if N <= self.src_n:
            e1, e2 = self.node_e1[:N], self.node_e2[:N]
        else:
            pad = N - self.src_n
            e1 = F.pad(self.node_e1, (0, 0, 0, pad))
            e2 = F.pad(self.node_e2, (0, 0, 0, pad))
        a_adp = F.softmax(F.relu(torch.matmul(e1, e2.T)), dim=-1)

        h = self.in_proj(x)
        for i in range(len(self.tcn_f)):
            dil = 2 ** i
            ht = h.permute(0, 2, 3, 1).reshape(B * N, D, T)
            hp = F.pad(ht, (dil, 0))
            z = (torch.tanh(self.tcn_f[i](hp)) * torch.sigmoid(self.tcn_g[i](hp))).view(B, N, D, T).permute(0, 3, 1, 2)
            g_f = torch.einsum("nm,btmd->btnd", a_f, z)
            g_b = torch.einsum("nm,btmd->btnd", a_b, z)
            g_a = torch.einsum("nm,btmd->btnd", a_adp, z)
            h = self.norms[i](h + self.gcn_w[i](torch.cat([z, g_f, g_b, g_a], dim=-1)))
        return self.head(h[:, -1]).transpose(1, 2).contiguous()


class CoordFreeSetTransfer62B(nn.Module):
    """Variable-N coordinate-free Set Attention (accepts ANY N without spatial coordinates!)."""

    def __init__(self, n_tiles: int = 24, d_tile: int = 44, ffn_h: int = 128):
        super().__init__()
        self.n_tiles = n_tiles
        self.d_tile = d_tile
        self.temp_enc = nn.Sequential(nn.Conv1d(2, d_tile, 3, padding=1), nn.SiLU(), nn.Conv1d(d_tile, d_tile, 3, padding=1))
        self.tile_q = nn.Parameter(torch.randn(n_tiles, d_tile) * 0.25)
        self.k_in = nn.Linear(d_tile, d_tile, bias=False)
        self.v_in = nn.Linear(d_tile, d_tile, bias=False)
        self.q_dec = nn.Linear(d_tile, d_tile, bias=False)
        self.k_dec = nn.Linear(d_tile, d_tile, bias=False)
        self.cell = nn.GRUCell(d_tile, d_tile)
        self.ffn = nn.Sequential(nn.Linear(d_tile, ffn_h), nn.SiLU(), nn.Linear(ffn_h, d_tile))
        self.out_norm = RMSNorm(d_tile)
        self.head = nn.Sequential(nn.Linear(2 * d_tile, d_tile), nn.SiLU(), nn.Linear(d_tile, len(HORIZONS_58)))
        orthogonal_unit_init(self)

    def forward(self, x: torch.Tensor, coords: torch.Tensor, adj: torch.Tensor, morph_on: bool = False) -> torch.Tensor:
        B, T, N, _ = x.shape
        M, D = self.n_tiles, self.d_tile
        xf = F.silu(self.temp_enc(x.permute(0, 2, 3, 1).reshape(B * N, 2, T))).view(B, N, D, T).permute(0, 3, 1, 2)
        ql = self.tile_q.unsqueeze(0).expand(B, M, D)
        h = x.new_zeros((B, M, D))
        for t in range(T):
            att = F.softmax(torch.bmm(ql, self.k_in(xf[:, t]).transpose(1, 2)) * (1.0 / math.sqrt(D)), dim=-1)
            obs = torch.bmm(att, self.v_in(xf[:, t]))
            h_n = self.cell(obs.reshape(B * M, D), h.reshape(B * M, D)).view(B, M, D)
            h = h_n + 0.25 * self.ffn(h_n)
        hn = self.out_norm(h)
        dec_a = F.softmax(torch.bmm(self.q_dec(xf[:, -1]), self.k_dec(hn).transpose(1, 2)) * (1.0 / math.sqrt(D)), dim=-1)
        node_h = torch.bmm(dec_a, hn)
        return self.head(torch.cat([node_h, xf[:, -1]], dim=-1)).transpose(1, 2).contiguous()


class LiquidFieldTransfer62B(nn.Module):
    """
    Zero-Index Continuous-Field Traffic TNN using domain-invariant 6D transfer coordinates:
      - `morph_on=False` (T3_Static): keeps training-city tile positions fixed on target city.
      - `morph_on=True`  (T4_MorphON, EXACT SAME checkpoint!): tiles adaptively migrate onto the
        target city's road-network manifold density with adaptive local bandwidth!
    """

    def __init__(self, src_coords: torch.Tensor, n_tiles: int = 24, d_tile: int = 44, field_h: int = 128):
        super().__init__()
        self.c_dim = src_coords.shape[-1]  # 6D common transfer coords
        self.n_tiles = n_tiles
        self.d_tile = d_tile
        # Farthest-point seeding on source 6D transfer coords
        c_np = src_coords.detach().cpu().numpy()
        chosen = [0]
        d2 = ((c_np - c_np[0]) ** 2).sum(axis=-1)
        for _ in range(1, n_tiles):
            nxt = int(np.argmax(d2))
            chosen.append(nxt)
            d2 = np.minimum(d2, ((c_np - c_np[nxt]) ** 2).sum(axis=-1))
        self.register_buffer("init_tile_c", torch.from_numpy(c_np[chosen].astype(np.float32)))

        self.log_sig = nn.Parameter(torch.tensor(math.log(1.1), dtype=torch.float32))
        self.temp_enc = nn.Sequential(nn.Conv1d(2, d_tile, 3, padding=1), nn.SiLU(), nn.Conv1d(d_tile, d_tile, 3, padding=1))
        self.field_net = nn.Sequential(nn.Linear(self.c_dim, field_h), nn.SiLU(), nn.Linear(field_h, 2 * d_tile + 1))
        self.q_proj = nn.Linear(d_tile, d_tile // 2, bias=False)
        self.k_proj = nn.Linear(d_tile, d_tile // 2, bias=False)
        self.v_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.cell = nn.GRUCell(2 * d_tile, d_tile)
        self.move_net = nn.Linear(2 * d_tile, self.c_dim)
        self.out_norm = RMSNorm(d_tile)
        self.head = nn.Sequential(nn.Linear(2 * d_tile, d_tile), nn.SiLU(), nn.Linear(d_tile, len(HORIZONS_58)))
        orthogonal_unit_init(self)

    def forward(self, x: torch.Tensor, coords: torch.Tensor, adj: torch.Tensor, morph_on: bool = True) -> torch.Tensor:
        B, T, N, _ = x.shape
        M, D = self.n_tiles, self.d_tile
        dev = x.device
        s_c = coords.to(dev)  # (N_any, 6)
        pos = self.init_tile_c.to(dev).unsqueeze(0).expand(B, M, self.c_dim).clone()
        sig = self.log_sig.exp().clamp(0.45, 2.8)
        xf = F.silu(self.temp_enc(x.permute(0, 2, 3, 1).reshape(B * N, 2, T))).view(B, N, D, T).permute(0, 3, 1, 2)

        h = x.new_zeros((B, M, D))
        for t in range(T):
            d2 = (pos.unsqueeze(2) - s_c.view(1, 1, N, self.c_dim)).pow(2).mean(dim=-1)
            rf_w = F.softmax(-d2 / (2.0 * sig * sig), dim=-1)
            obs_raw = torch.einsum("bmn,bnd->bmd", rf_w, xf[:, t])
            fo = self.field_net(pos)
            in_sc = 1.0 + 0.45 * torch.tanh(fo[..., :D])
            in_bi = 0.25 * torch.tanh(fo[..., D : 2 * D])
            mass = torch.sigmoid(fo[..., 2 * D : 2 * D + 1])
            obs = obs_raw * in_sc + in_bi

            diff = pos.unsqueeze(2) - pos.unsqueeze(1)
            dist = torch.sqrt(diff.pow(2).mean(dim=-1) + 1e-5)
            aff = F.softmax(torch.bmm(self.q_proj(h), self.k_proj(h).transpose(1, 2)) * (1.0 / math.sqrt(D // 2)) - 0.30 * dist, dim=-1)
            msg = torch.bmm(aff, self.v_proj(h))
            h_n = self.cell(torch.cat([obs, msg], dim=-1).reshape(B * M, 2 * D), h.reshape(B * M, D)).view(B, M, D)
            h = h + ((1.0 - mass) * 0.80 + 0.20) * (h_n - h)
            if morph_on:
                target_c = torch.einsum("bmn,nk->bmk", rf_w, s_c)
                dp = 0.05 * torch.tanh(self.move_net(torch.cat([obs, msg], dim=-1))) + 0.10 * (target_c - pos)
                pos = (pos + (1.0 - mass) * dp).clamp(-3.5, 3.5)

        d2_dec = (s_c.view(1, N, 1, self.c_dim) - pos.unsqueeze(1)).pow(2).mean(dim=-1)
        w_dec = F.softmax(-d2_dec / (2.0 * sig * sig), dim=-1)
        node_h = torch.einsum("bnm,bmd->bnd", w_dec, self.out_norm(h))
        return self.head(torch.cat([node_h, xf[:, -1]], dim=-1)).transpose(1, 2).contiguous()


def build_exp62a_model(variant: str, adj_64: torch.Tensor, coords_64: torch.Tensor, target_params: int = 64000) -> Tuple[nn.Module, int, float]:
    best_m, best_err, best_n = None, 1e9, 0
    if variant == "X1_FixedChannel_3DGNN":
        for dh in range(48, 72):
            for hh in range(32, 160, 4):
                m = FixedChannel3DGNN62A(adj_64=adj_64, in_feat=6, n_classes=2, d_hid=dh, head_h=hh)
                n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
    elif variant == "X2_FixedChannel_Transformer":
        for dm in (44, 48, 56):
            for dff in range(64, 240, 4):
                m = FixedChannelTransformer62A(in_feat=6, n_classes=2, d_model=dm, n_heads=4, d_ff=dff)
                n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
    elif variant == "X3_CoordFree_SetAttn":
        for fh in range(100, 720, 2):
            m = CoordFreeSetAttn62A(in_feat=6, n_classes=2, n_tiles=16, d_tile=44, ffn_h=fh)
            n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
    elif variant == "X4_Liquid3D_Field_Base":
        for fh in range(100, 720, 2):
            m = Liquid3DFieldEEG62A(coords_64=coords_64, in_feat=6, n_classes=2, n_tiles=16, d_tile=44, field_h=fh)
            n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
    else:
        raise ValueError(variant)
    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name=f"Exp62A/{variant}")
    return best_m, best_n, best_err


def build_exp62b_model(variant: str, src_adj: torch.Tensor, src_coords: torch.Tensor, target_params: int = 64000) -> Tuple[nn.Module, int, float]:
    best_m, best_err, best_n = None, 1e9, 0
    if variant == "T1_FixedGraph_GWN_Fallback":
        for dh in range(44, 56):
            for hh in range(32, 160, 4):
                m = FixedGraphGWNTransfer62B(src_adj=src_adj, d_hid=dh, n_layers=3, emb_dim=8, head_h=hh)
                n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
    elif variant == "T2_CoordFree_SetAttn":
        for fh in range(100, 720, 2):
            m = CoordFreeSetTransfer62B(n_tiles=24, d_tile=44, ffn_h=fh)
            n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
    elif variant == "T3_LiquidField_Base":
        for fh in range(100, 720, 2):
            m = LiquidFieldTransfer62B(src_coords=src_coords, n_tiles=24, d_tile=44, field_h=fh)
            n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
    else:
        raise ValueError(variant)
    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name=f"Exp62B/{variant}")
    return best_m, best_n, best_err
