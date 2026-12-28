"""
Core clean-settlement modules for Experiment 86 (Version 8 Post-Audit Verification):
  1. 86A (`SetNo3D16ZoneUnbiased86A`): Removes the artificial `+10.0 * (1 - beacon_ok)`
     crater-exclusion offset bug from `src/tnn_v12/spatial_array_controls.py:312`, evaluating
     the EXACT SAME trained `~64K` SetNo3D checkpoint under:
       - `off`            : `T2_SetNo3D_Static` (exact Exp 55B static control, ~72.88%)
       - `unbiased`       : `T2b_Fixed_UnbiasedRebalance` (pure non-oracle port coverage deficit
                            rebalancing across all 16 ports, zero crater penalty, exact Gate 2/3
                            identity when intact!)
       - `v7_buggy_plus10`: reproduces V7's exact `+10` offset bug (~27.00%) for transparent comparison.
  2. 86B (`compute_metrla_historical_tables` & `FairHistImputer86B`):
     Computes strictly training-set-only (`t < 23990`, zero test leakage) `DoW x ToD` (`B0`)
     and `ToD` (`B0b`) historical baselines on the exact 640 METR-LA test windows, and builds
     a strictly non-oracle historical imputer that substitutes training `DoW x ToD` z-scores
     into detected dead/stealth sensors instead of out-of-distribution `z = -4.57`!
  3. 86C (`DelayGRUV3Forensic86C`):
     Exact side-by-side verification on the SAME trained `DelayGRU` checkpoint comparing:
       - `buggy_v7_double_call` (`homeoguard_v3.py:673`, calling `step_health_2d(h, hist, t)`
         when `hist[:, 0] == h`, driving `h_stale -> 0.047` and `anom_frac = 1.0` on clean data!)
       - `fixed_single_call` (reusing `h_prev_safe` from step `t-1` as in Exp 47 `neuos_guard_v2.py:575`)!
"""
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn_v8.stats_v8 import assert_param_budget, count_params, orthogonal_unit_init
from src.tnn_v8.tnn_guard import RMSNorm, _make_unit_mask
from src.tnn_v12.homeoguard_v3 import HomeoGuardV3, apply_fault_v12_step
from src.tnn_v12.spatial_array_controls import CRATERS_2X2
from src.tnn_v13.liquid_sensor_metrla import CACHE_V13_DIR, HORIZONS_58
from src.tnn_v14.rev9_road_manifold import CACHE_V14_DIR, TrafficHGv4Guard


# ==============================================================================
# 86A: Fair Unbiased Port-Rebalance on 16-Zone Physical Sensor Array (Exp 55B Fix)
# ==============================================================================

class SetNo3D16ZoneUnbiased86A(nn.Module):
    """
    Exact architectural twin of `SetNo3D16Zone55B` (~64K +/- 1.0%) supporting 3 evaluation modes
    on the EXACT SAME trained checkpoint:
      - `rebalance_mode="off"`             -> `T2_SetNo3D_Static`
      - `rebalance_mode="unbiased"`        -> `T2b_Fixed_UnbiasedRebalance` (bug fixed!)
      - `rebalance_mode="v7_buggy_plus10"` -> reproduces V7 `spatial_array_controls.py:312` bug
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

    def forward(
        self,
        x_grid: torch.Tensor,
        crater_q: int = -1,
        rebalance_mode: str = "off",
    ) -> torch.Tensor:
        B, T, _, _ = x_grid.shape
        N, D = self.n_tiles, self.d_tile
        t_hit = 6
        p_feat = F.silu(self.patch_enc(x_grid))

        ang = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / N), N, device=x_grid.device)
        sf = torch.stack(
            [torch.sin(ang), torch.cos(ang), torch.sin(2 * ang), torch.cos(2 * ang), torch.sin(3 * ang), torch.cos(3 * ang)],
            dim=-1,
        )
        raw = self.slot_rf_net(sf)
        rf0_mat = F.softmax(raw[:, :16] * 3.0, dim=-1)
        rf_w_base = rf0_mat.unsqueeze(0).expand(B, N, 16)
        rf_logits = (raw[:, :16] * 3.0).unsqueeze(0).expand(B, N, 16).clone()
        slot_b = (0.4 * torch.tanh(raw[:, 16:])).unsqueeze(0)

        if crater_q >= 0:
            rf0 = rf0_mat
            cr_idx = torch.tensor(CRATERS_2X2[int(crater_q)], device=x_grid.device, dtype=torch.long)
            cr_aff = rf0[:, cr_idx].sum(dim=-1)
            _, dead_idx = torch.topk(cr_aff, k=4, largest=True)
            alive = torch.ones((N,), device=x_grid.device)
            alive[dead_idx] = 0.0
            alive = alive.unsqueeze(0).expand(B, N)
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
            if rebalance_mode == "unbiased" and t >= t_hit:
                # FAIR SYMMETRIC NON-ORACLE RELATIVE COVERAGE-DEFICIT REBALANCING:
                # Uses ONLY self-body `cur_alive` and intact baseline `port_cov0` (exact symmetric
                # information to Tile3D's center-of-mass shift, zero +10 bug, zero 3D coords,
                # zero unbounded 18-step overwrite, exact 0.0 Gate-2/3 identity when intact!).
                dead_frac = 1.0 - cur_alive.mean(dim=1, keepdim=True)
                active_gate = (dead_frac > 0.01).float().unsqueeze(-1)
                port_cov0 = rf_w_base.sum(dim=1)
                surv_cov = (rf_w_base * cur_alive.unsqueeze(-1)).sum(dim=1)
                deficit = (port_cov0 - surv_cov).clamp(min=0.0)
                def_dist = deficit / deficit.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                tile_red = torch.einsum("bnz,bz->bn", rf_w_base, surv_cov) - 1e4 * (1.0 - cur_alive)
                top4_idx = torch.topk(tile_red, k=4, dim=1).indices
                mig_mask = torch.zeros((B, N), device=x_grid.device)
                mig_mask.scatter_(1, top4_idx, 1.0)
                blend = active_gate * 0.50 * mig_mask.unsqueeze(-1)
                rf_w = (1.0 - blend) * rf_w_base + blend * def_dist.unsqueeze(1)
            elif rebalance_mode == "raw_cov_noplus10" and t >= t_hit:
                # Diagnostic: removes ONLY +10 offset while keeping raw unequal port_cov & 18-step overwrite
                dead_frac = 1.0 - cur_alive.mean(dim=1, keepdim=True)
                active_gate = (dead_frac > 0.01).float().unsqueeze(-1)
                port_cov = (rf_w * cur_alive.unsqueeze(-1)).sum(dim=1)
                vac_oh = F.softmax(-5.0 * port_cov, dim=-1)
                tile_cov = torch.einsum("bnz,bz->bn", rf_w, port_cov) - 1e4 * (1.0 - cur_alive)
                top_v = torch.topk(tile_cov, k=4, dim=1).values[:, -1:]
                mig_gate = torch.sigmoid(8.0 * (tile_cov - top_v + 0.05)).unsqueeze(-1)
                rf_logits = rf_logits + active_gate * 1.2 * mig_gate * (vac_oh.unsqueeze(1) * 4.5 - rf_w)
                rf_w = F.softmax(rf_logits, dim=-1)
            elif rebalance_mode == "v7_buggy_plus10" and crater_q >= 0 and t >= t_hit:
                # Exact reproduction of V7 spatial_array_controls.py:312 bug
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


def build_exp86a_setno3d(target_params: int = 64000) -> Tuple[SetNo3D16ZoneUnbiased86A, int, float]:
    best_m, best_err, best_n = None, 1e9, 0
    for fh in range(180, 560, 2):
        m = SetNo3D16ZoneUnbiased86A(n_classes=8, n_tiles=16, d_tile=32, ffn_h=fh)
        n = count_params(m)
        err = abs(n - target_params) / float(target_params) * 100.0
        if err < best_err:
            best_err, best_m, best_n = err, m, n
    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name="Exp86A/T2_SetNo3D_16Z")
    return best_m, best_n, best_err


# ==============================================================================
# 86B: METR-LA Historical DoW x ToD Baselines & Non-Oracle Fair Imputer
# ==============================================================================

def compute_metrla_historical_tables(
    max_train: int = 3600,
    max_val: int = 512,
    max_test: int = 640,
    in_steps: int = 12,
) -> Dict[str, Any]:
    """
    Computes strictly training-set-only (`t < t_tr_end = 23990`, valid_mask > 0.5, ZERO test leak):
      - `hist_dow_tod_mph`: shape (7, 288, 207) [Day-of-Week x Time-of-Day mean speed per sensor]
      - `hist_tod_mph`    : shape (288, 207)    [Time-of-Day mean speed per sensor]
      - Exact window start indices `test_starts` matching `load_metrla_windows` & `load_metrla_road_dataset`
        so every input-blind baseline and neural model is scored on the IDENTICAL 640 test windows!
    """
    d13 = np.load(CACHE_V13_DIR / "metr_la_207.npz")
    d14 = np.load(CACHE_V14_DIR / "metr_la_road_manifold.npz")
    sp_raw = d13["speed_raw"].astype(np.float32)    # (34272, 207)
    vmask = d13["valid_mask"].astype(np.float32)    # (34272, 207)
    dist_km = d13["dist_km"].astype(np.float32)
    coords_norm = d13["coords_norm"].astype(np.float32)
    road_dist_km = d14["road_dist_km"].astype(np.float32)
    road_coords_2d = d14["road_coords_10d"][:, :2].astype(np.float32)
    mu = float(d13["speed_mean"][0])
    sd = float(d13["speed_std"][0])
    t_tr_end, t_va_end, T_all = [int(x) for x in d13["split_bounds"]]

    # Strictly chronological training slice [0, t_tr_end)
    t_idx = np.arange(t_tr_end, dtype=np.int64)
    tod_slot = t_idx % 288
    dow_slot = (t_idx // 288) % 7

    # 1. Sensor-level global train mean (fallback)
    v_tr = vmask[:t_tr_end]
    sp_tr = sp_raw[:t_tr_end]
    sensor_mean = (sp_tr * v_tr).sum(axis=0) / np.maximum(1.0, v_tr.sum(axis=0))  # (207,)

    # 2. Time-of-Day mean: (288, 207)
    tod_sum = np.zeros((288, 207), dtype=np.float64)
    tod_cnt = np.zeros((288, 207), dtype=np.float64)
    np.add.at(tod_sum, tod_slot, sp_tr * v_tr)
    np.add.at(tod_cnt, tod_slot, v_tr)
    hist_tod = np.where(tod_cnt > 0.5, tod_sum / np.maximum(1.0, tod_cnt), sensor_mean[None, :]).astype(np.float32)

    # 3. Day-of-Week x Time-of-Day mean: (7, 288, 207)
    dow_sum = np.zeros((7, 288, 207), dtype=np.float64)
    dow_cnt = np.zeros((7, 288, 207), dtype=np.float64)
    np.add.at(dow_sum, (dow_slot, tod_slot), sp_tr * v_tr)
    np.add.at(dow_cnt, (dow_slot, tod_slot), v_tr)
    hist_dow_tod = np.where(dow_cnt > 0.5, dow_sum / np.maximum(1.0, dow_cnt), hist_tod[None, :, :]).astype(np.float32)

    # Exact test window start timestamps (matching Exp 58 & Exp 61 verbatim!)
    max_h = max(HORIZONS_58)
    starts_all = np.arange(t_va_end, T_all - in_steps - max_h, dtype=np.int64)
    if len(starts_all) > max_test:
        test_starts = starts_all[np.linspace(0, len(starts_all) - 1, max_test, dtype=np.int64)]
    else:
        test_starts = starts_all

    # Build matching historical z-score tensor for input windows (M_test, 12, 207)
    M_te = len(test_starts)
    X_hist_dow_z = np.zeros((M_te, in_steps, 207), dtype=np.float32)
    Y_hist_dow_mph = np.zeros((M_te, len(HORIZONS_58), 207), dtype=np.float32)
    Y_hist_tod_mph = np.zeros((M_te, len(HORIZONS_58), 207), dtype=np.float32)
    Y_true = np.zeros((M_te, len(HORIZONS_58), 207), dtype=np.float32)
    M_true = np.zeros((M_te, len(HORIZONS_58), 207), dtype=np.float32)

    for i, st in enumerate(test_starts):
        ts_in = np.arange(st, st + in_steps)
        X_hist_dow_z[i] = (hist_dow_tod[(ts_in // 288) % 7, ts_in % 288] - mu) / max(1e-5, sd)
        for hi, h in enumerate(HORIZONS_58):
            tgt = st + in_steps - 1 + h
            Y_hist_dow_mph[i, hi] = hist_dow_tod[(tgt // 288) % 7, tgt % 288]
            Y_hist_tod_mph[i, hi] = hist_tod[tgt % 288]
            Y_true[i, hi] = sp_raw[tgt]
            M_true[i, hi] = vmask[tgt]

    # Exact Exp 58 (Euclidean) & Exp 61 (Road-Geodesic) 30% regional craters
    c58 = [int(np.argmin(coords_norm[:, 0]))]
    for _ in range(3):
        c58.append(int(np.argmax(np.min(dist_km[:, c58], axis=1))))
    craters_30_exp58 = [np.argsort(dist_km[c])[:62].tolist() for c in c58]

    c61 = [int(np.argmin(road_coords_2d[:, 0]))]
    for _ in range(3):
        c61.append(int(np.argmax(np.min(road_dist_km[:, c61], axis=1))))
    craters_30_exp61 = [np.argsort(road_dist_km[c])[:62].tolist() for c in c61]

    return {
        "hist_dow_tod_mph": hist_dow_tod,
        "hist_tod_mph": hist_tod,
        "test_starts": test_starts,
        "X_hist_dow_z": torch.from_numpy(X_hist_dow_z),
        "Y_hist_dow_mph": torch.from_numpy(Y_hist_dow_mph),
        "Y_hist_tod_mph": torch.from_numpy(Y_hist_tod_mph),
        "Y_test": torch.from_numpy(Y_true),
        "M_test": torch.from_numpy(M_true),
        "craters_30_exp58": craters_30_exp58,
        "craters_30_exp61": craters_30_exp61,
        "speed_mean": mu,
        "speed_std": sd,
    }


def eval_historical_baselines_metrla(hist_pack: Dict[str, Any]) -> Dict[str, Any]:
    """
    Evaluates input-blind B0 (DoW x ToD Mean) and B0b (ToD Mean) on exact 640 test windows:
      - Intact (all 207 sensors)
      - Exp 58 Euclidean 30% regional crater slices (4 hubs avg)
      - Exp 61 Road-Geodesic 30% regional crater slices (4 hubs avg)
    """
    Y = hist_pack["Y_test"].numpy()  # (640, 3, 207)
    M = hist_pack["M_test"].numpy()

    def _score(pred: np.ndarray, crater_lists: Dict[str, List[List[int]]]) -> Dict[str, Any]:
        ae = np.abs(pred - Y) * M
        intact_mae = float(ae.sum() / max(1.0, M.sum()))
        h_maes = [float(ae[:, hi].sum() / max(1.0, M[:, hi].sum())) for hi in range(3)]
        out: Dict[str, Any] = {
            "intact_mean_mae": round(intact_mae, 4),
            "intact_mae_15m": round(h_maes[0], 4),
            "intact_mae_30m": round(h_maes[1], 4),
            "intact_mae_60m": round(h_maes[2], 4),
        }
        for cname, clist in crater_lists.items():
            c_vals = []
            for nodes in clist:
                idx = np.asarray(nodes, dtype=np.int64)
                c_vals.append(float(ae[:, :, idx].sum() / max(1.0, M[:, :, idx].sum())))
            out[cname] = round(float(np.mean(c_vals)), 4)
        return out

    clists = {
        "crater_30_exp58_mae": hist_pack["craters_30_exp58"],
        "crater_30_exp61_mae": hist_pack["craters_30_exp61"],
    }
    return {
        "B0_Historical_DoW_x_ToD_Mean": _score(hist_pack["Y_hist_dow_mph"].numpy(), clists),
        "B0b_Historical_ToD_Mean": _score(hist_pack["Y_hist_tod_mph"].numpy(), clists),
    }


class FairHistImputer86B(nn.Module):
    """
    Strictly NON-ORACLE historical-mean imputer for METR-LA blackout & stealth-freeze telemetry:
    Uses the calibrated `TrafficHGv4Guard` detector (zero ground-truth mask passed!) to identify
    dead (0-mph z < -3.55) or stealth-frozen contiguous sensor corridors, and replaces ONLY
    those detected abnormal sensor readings with training-set `DoW x ToD` historical z-scores
    instead of feeding out-of-distribution `z = -4.57` into GraphWaveNet or Rev-9!
    """

    def __init__(self, road_adj: torch.Tensor):
        super().__init__()
        self.guard = TrafficHGv4Guard(road_adj)

    def calibrate_from_clean(self, X_val: torch.Tensor) -> Dict[str, float]:
        return self.guard.calibrate_from_clean(X_val)

    def impute(self, x: torch.Tensor, x_hist_dow_z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, T=12, N=207, 2)
        x_hist_dow_z: (B, T=12, N=207) strictly from training set
        Returns (x_imputed, s_ok [B, N])
        """
        s_ok, _ = self.guard(x)  # (B, N) in [0, 1]; ~1.0 on intact traffic!
        # Hard deadband on clean nodes (s_ok >= 0.95 -> exact untouched x for Gate 2!)
        w_ok = torch.where(s_ok >= 0.95, torch.ones_like(s_ok), s_ok).unsqueeze(1)  # (B, 1, N)
        x_out = x.clone()
        x_out[..., 0] = w_ok * x[..., 0] + (1.0 - w_ok) * x_hist_dow_z
        return x_out, s_ok


# ==============================================================================
# 86C: Forensic Verification of HomeoGuard_v3 Duplicate-History Bug (Exp 54)
# ==============================================================================

class DelayGRUV3Forensic86C(nn.Module):
    """
    Exact replica of `DelayGRUV3` (`src/tnn_v12/homeoguard_v3.py:640`) adding a clean switch
    `fix_duplicate_hist_bug` that isolates the EXACT 1-line regression between Exp 47 & Exp 54:
      - `fix_duplicate_hist_bug=False`: reproduces `homeoguard_v3.py:673` (`step_health_2d(h, hist, t)`
        called AFTER `hist[:, 0]` already became `h` -> `hd - p1 == 0.0` -> `anom_frac = 1.0`!)
      - `fix_duplicate_hist_bug=True` : reuses `h_prev_safe` computed at end of step `t-1`
        (exact Exp 47 `neuos_guard_v2.py:575` order -> `anom_frac ~ 0.0`, restores ~92.4% intact!)
    """

    def __init__(self, in_ch: int, n_classes: int, hidden_dim: int, taps: Tuple[int, ...] = (1, 4, 16, 48)):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.taps = taps
        self.gru = nn.GRU(in_ch, hidden_dim, num_layers=1, batch_first=True)
        self.tap_weights = nn.Parameter(torch.ones(len(taps)) / float(len(taps)))
        self.norm = RMSNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim * 2, n_classes)
        self.guard = HomeoGuardV3(hidden_dim, mode="D0_Undefended")
        orthogonal_unit_init(self)

    def set_defense_mode(self, mode: str) -> None:
        self.guard.set_mode(mode)

    def forward(
        self,
        x: torch.Tensor,
        fix_duplicate_hist_bug: bool = False,
        collect_traces: bool = False,
        return_diag: bool = False,
    ):
        B, T, _ = x.shape
        use_loop = collect_traces or (self.guard.mode != "D0_Undefended")
        mean_trip = 0.0
        mean_anom = 0.0
        if not use_loop:
            out, _ = self.gru(x)
            ro_out = torch.where(torch.isfinite(out), out, torch.zeros_like(out))
            traces = None
        else:
            h = x.new_zeros((B, self.hidden_dim))
            h_prev_safe = h
            hist = x.new_zeros((B, 4, self.hidden_dim))
            w_ih, w_hh = self.gru.weight_ih_l0, self.gru.weight_hh_l0
            b_ih, b_hh = self.gru.bias_ih_l0, self.gru.bias_hh_l0
            gi_all = F.linear(x, w_ih, b_ih)

            ro_outs = []
            tr_list = [] if collect_traces else None
            trip_vals, anom_vals = [], []
            for t in range(T):
                if t == 0:
                    h_in = h
                elif fix_duplicate_hist_bug:
                    # FIXED (Exp 47 order): reuse h_prev_safe computed BEFORE hist shifted h in!
                    h_in = h_prev_safe
                else:
                    # BUGGY (Exp 54 line 673): hist[:, 0] == h -> (hd - p1) == 0.0 -> 100% stale alarm!
                    h_in, hl_in, tr_in = self.guard.step_health_2d(h, hist, t)
                    if t >= 3:
                        trip_vals.append(float(tr_in.mean().item()))
                        anom_vals.append(float((hl_in < 0.5).float().mean().item()))

                gh = F.linear(h_in, w_hh, b_hh)
                i_r, i_z, i_n = gi_all[:, t].chunk(3, dim=-1)
                h_r, h_z, h_n = gh.chunk(3, dim=-1)
                r = torch.sigmoid(i_r + h_r)
                z = torch.sigmoid(i_z + h_z)
                n = torch.tanh(i_n + r * h_n)
                h_raw = (1.0 - z) * n + z * h_in
                if tr_list is not None:
                    tr_list.append(h_raw.detach())

                h_safe, hl_s, tr_s = self.guard.step_health_2d(h_raw, hist, t)
                if fix_duplicate_hist_bug and t >= 3:
                    trip_vals.append(float(tr_s.mean().item()))
                    anom_vals.append(float((hl_s < 0.5).float().mean().item()))
                hist = torch.cat([h_raw.detach().unsqueeze(1), hist[:, :-1]], dim=1)
                h = h_raw
                h_prev_safe = h_safe
                ro_outs.append(h_safe)
            ro_out = torch.stack(ro_outs, dim=1)
            traces = torch.stack(tr_list, dim=1) if tr_list is not None else None
            mean_trip = float(np.mean(trip_vals)) if trip_vals else 0.0
            mean_anom = float(np.mean(anom_vals)) if anom_vals else 0.0

        w_t = F.softmax(self.tap_weights, dim=0)
        tap_sum = ro_out.new_zeros((B, self.hidden_dim))
        for k, tap in enumerate(self.taps):
            tap_sum = tap_sum + w_t[k] * ro_out[:, max(0, T - 1 - tap), :]
        logits = self.head(torch.cat([self.norm(ro_out.mean(dim=1)), self.norm(tap_sum)], dim=-1))
        if collect_traces:
            return logits, traces
        if return_diag:
            return logits, {"mean_trip_rate": round(mean_trip, 4), "mean_anom_frac": round(mean_anom, 4)}
        return logits
