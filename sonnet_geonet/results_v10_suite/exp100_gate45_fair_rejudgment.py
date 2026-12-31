"""
Experiment 100 (Gate 4 & Gate 5 Fair Re-Judgment of Exp 96C and Exp 98, n = 10 seeds):

Directly addresses external peer-review critiques (Sonnet & Opus) by enforcing:
  - Gate 5 (Storage & Structural Prior Symmetry) in Exp 100A:
      Grants `Weight-LoRA` symmetric per-task cartridge storage (`Weight-LoRA-Cartridge`)
      alongside `GeoLoRA-Cartridge` (and reference overwrite-only `Seq-WeightLoRA`),
      logging exact FP16 and FP32 bytes/task AND `placed_structural_prior_bytes`.
      Evaluates BOTH:
        (i)  Regime II (Modular 4-Specialist Sheet Composition, 3 tasks, 39p vs 50p), and
        (ii) Regime III (3 Independent Unseen Random Z_5^2 -> Z_5 Truth Tables, 81p vs 90p
             plus hybrid GeoLoRA+Head 186p vs Weight-LoRA 185p),
      under BOTH Oracle Task-ID cartridge lookup AND Task-ID-Free entropy-minimizing auto-selection
      (both un-cued identical-input and sparse-active cue variants), reporting every reversal honestly.

  - Gate 4 (Information & Perturbation Symmetry) in Exp 100B:
      Re-evaluates `Embodied-GeoNet` (0p bus) vs all 3 `Body-Informed` controls
      (`Body-Dense-XYZ`, `Body-ReLU-XYZ`, `Body-Dense-Strain`, all verified Clean=1.000) under
      STRICTLY SYMMETRIC perturbations to the SHARED physical body state (zero bus-only faults!):
        (i)  Shared physical coordinate noise: x_tilde = x + N(0, sigma_pos^2 I),
             sigma_pos in {0.0, 0.05, 0.10, 0.20, 0.35, 0.50}
        (ii) Symmetric physical + neural node dropout: k in {0, 1, 2, 4, 6} nodes destroyed
             simultaneously across all models (exact same alive mask).
"""
import argparse
import gc
import hashlib
import json
import math
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SUITE_DIR = Path(__file__).resolve().parent
SONNET_DIR = SUITE_DIR.parent
REPO_DIR = SONNET_DIR.parent
for p in (str(REPO_DIR), str(SUITE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.tnn_v18_whitebox.geonet_extended import make_data_83b, make_data_84, sqdist
from v10_common import (
    fsync_write_json,
    fsync_save_state,
    mean_sd,
    paired_wilcoxon,
    check_vram_under_limit,
    cleanup_cuda,
    assert_no_nonfinite,
    check_gate1_chance_and_solved,
    check_gate2_zero_intervention_identity,
    check_gate3_control_solvability,
    check_gate4_info_perturbation_symmetry,
    check_gate5_storage_and_prior_symmetry,
)
from exp94_softbody_embodied_geonet import make_exp94a_postures, SoftBodySwitchModel
from exp96_priorityA_settlement import load_readonly_specialist, precompute_25_socket5d_any
from exp97_roundtrip_decompile_edit_recompile import get_or_train_operator_tile, snap_tile_se3
from exp98_geometric_lora_vs_weight_lora import (
    LoRATileWrapper,
    SmallGeoNet24,
    LoRASmall24,
    _weight_sha256,
)

CKPT_DIR = SUITE_DIR / "ckpts_exp100"
P_MOD = 5
TASK_SEED = 2026


# ---------------------------------------------------------------------
# Gate-4 Symmetric Body-Informed Model (supports shared alive mask & perturbed x_body)
# ---------------------------------------------------------------------

class SymmetricBodyInformedSwitch(nn.Module):
    """
    Gate-4 compliant Body-Informed baseline:
      - Receives identical physical node coordinates x_body (N, 3) AND identical shared alive mask (N,).
      - When nodes disappear (alive[i] == 0), both their neural hidden states AND their physical
        readings in the proprioceptive vector (xyz or spring strain) are masked symmetrically.
    """
    def __init__(self, arch: str, ei: torch.Tensor, ej: torch.Tensor, rest: torch.Tensor):
        super().__init__()
        assert arch in ("body_informed_dense_xyz", "body_informed_relu_xyz", "body_informed_dense_strain")
        self.arch = arch
        self.N = 24
        self.D = 20
        self.T_MP = 6
        self.P = P_MOD
        self.register_buffer("_eye", torch.eye(self.N), persistent=False)
        self.register_buffer("ei", ei.clone())
        self.register_buffer("ej", ej.clone())
        self.register_buffer("rest", rest.clone())

        self.emb = nn.Parameter(torch.randn(4, self.P, self.D) * 0.5)
        self.msg = nn.Linear(self.D, self.D, bias=False)
        self.cell = nn.GRUCell(3 * self.D, self.D)
        self.head = nn.Parameter(torch.randn(self.D, self.P) * 0.3)
        self.bias = nn.Parameter(torch.zeros(self.P))

        prop_dim = len(ei) if arch == "body_informed_dense_strain" else (self.N * 3)
        self.proprio_dim = int(prop_dim)
        self.proprio_proj = nn.Linear(prop_dim, self.D)

        if arch.startswith("body_informed_dense"):
            self.logit_K = nn.Parameter(torch.randn(self.N, self.N) * 0.5 - 1.5)
            self.logit_Kin = nn.Parameter(torch.randn(self.N, 4) * 0.5 - 1.0)
            self.logit_Kout = nn.Parameter(torch.randn(1, self.N) * 0.5 - 1.0)
        else:
            self.U = nn.Parameter(torch.randn(self.N, 3) * 0.7)
            self.W_in = nn.Parameter(torch.randn(4, 3) * 0.7)
            self.W_out = nn.Parameter(torch.randn(1, 3) * 0.7)
            self.b_K = nn.Parameter(torch.tensor(-0.1))
            self.b_in = nn.Parameter(torch.tensor(0.25))
            self.b_out = nn.Parameter(torch.tensor(0.25))

    def _extract_proprio(self, x_body: torch.Tensor, alive: torch.Tensor) -> torch.Tensor:
        if self.arch == "body_informed_dense_strain":
            dist = (x_body[self.ej] - x_body[self.ei]).norm(dim=-1)
            edge_alive = alive[self.ei] * alive[self.ej]
            return (dist - self.rest) * edge_alive
        return (x_body * alive[:, None]).reshape(-1)

    def couplings(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.arch.startswith("body_informed_dense"):
            return (
                torch.sigmoid(self.logit_K) * (1.0 - self._eye),
                F.softplus(self.logit_Kin),
                F.softplus(self.logit_Kout),
            )
        return (
            F.relu(self.U @ self.U.T + self.b_K) * (1.0 - self._eye),
            F.relu(self.U @ self.W_in.T + self.b_in),
            F.relu(self.W_out @ self.U.T + self.b_out),
        )

    def forward(self, x_data: torch.Tensor, x_body: torch.Tensor, alive: Optional[torch.Tensor] = None) -> torch.Tensor:
        B = x_data.shape[0]
        dev = x_data.device
        a = torch.ones(self.N, device=dev) if alive is None else alive.to(dev).float()
        K, Kin, Kout = self.couplings()
        K_a = K * a[:, None] * a[None, :]
        port = torch.stack([self.emb[i][x_data[:, i]] for i in range(4)], dim=1)
        Kin_a = Kin * a[:, None]
        Kin_norm = Kin_a / (Kin.sum(0, keepdim=True) + 1.0)
        u = torch.einsum("ik,bkd->bid", Kin_norm, port) * 4.0

        p_vec = self._extract_proprio(x_body.to(dev), a)
        p_emb = torch.tanh(self.proprio_proj(p_vec))[None, None, :].expand(B, self.N, self.D)

        h = torch.zeros(B, self.N, self.D, device=dev)
        for _ in range(self.T_MP):
            m = torch.einsum("ij,bjd->bid", K_a, self.msg(h)) / 2.0
            h = self.cell(
                torch.cat([m, u, p_emb], dim=-1).reshape(B * self.N, 3 * self.D),
                h.reshape(B * self.N, self.D),
            ).reshape(B, self.N, self.D) * a[None, :, None]
        w = Kout * a[None, :]
        r = torch.einsum("ti,bid->btd", w / (w.sum(1, keepdim=True) + 1.0), h)[:, 0] * 3.0
        return r @ self.head + self.bias


# ---------------------------------------------------------------------
# Helper: Entropy-Minimizing Task-ID-Free Cartridge Selector
# ---------------------------------------------------------------------

@torch.no_grad()
def eval_entropy_routed(logits_list: List[torch.Tensor], y_true: torch.Tensor, batch_vote_size: int = 16) -> Tuple[float, float]:
    """
    Task-ID-Free selection among K saved cartridges using predictive entropy H(p):
      - per_sample_acc: pick argmin_k H(softmax(logits_k[i])) independently per sample
      - batch_acc     : chunk evaluation into blocks of `batch_vote_size` samples from the unknown
                        task and pick argmin_k mean_i H(softmax(logits_k[i])) per chunk.
    """
    # logits_list: list of K tensors (N, P)
    stacked = torch.stack(logits_list, dim=0)  # (K, N, P)
    probs = F.softmax(stacked, dim=-1).clamp_min(1e-9)
    ent = -(probs * probs.log()).sum(dim=-1)  # (K, N)
    best_k_sample = ent.argmin(dim=0)  # (N,)
    preds_all = stacked.argmax(dim=-1)  # (K, N)
    chosen_sample = preds_all[best_k_sample, torch.arange(len(y_true), device=y_true.device)]
    acc_sample = float((chosen_sample == y_true).float().mean().item())

    # Batch-chunk vote (unknown task over 16 unlabeled samples)
    N = len(y_true)
    correct_b = 0
    total_b = 0
    for start in range(0, N, batch_vote_size):
        end = min(N, start + batch_vote_size)
        best_k = int(ent[:, start:end].mean(dim=1).argmin().item())
        correct_b += int((preds_all[best_k, start:end] == y_true[start:end]).sum().item())
        total_b += (end - start)
    acc_batch = correct_b / max(total_b, 1)
    return acc_sample, acc_batch


# ---------------------------------------------------------------------
# Main: Exp 100A (Gate 5) + Exp 100B (Gate 4)
# ---------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast 2-seed smoke verification")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
    args = ap.parse_args()

    t_all = time.perf_counter()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device)
    if device.type == "cpu":
        torch.set_num_threads(6)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    seeds_10 = [0, 1] if args.smoke else list(range(10))
    seeds_body = [100, 101] if args.smoke else list(range(100, 110))
    steps_r2 = 220 if args.smoke else 700
    steps_r3 = 350 if args.smoke else 1100
    steps_body = 500 if args.smoke else 2200
    mc_draws = 6 if args.smoke else 20

    print(f"=== Exp 100 Gate 4 & Gate 5 Fair Re-Judgment (smoke={args.smoke}, device={device}) ===", flush=True)

    # =================================================================
    # PART 100A-1: Gate 5 Symmetric Cartridge Storage on Regime II (Sheet, 39p vs 50p)
    # =================================================================
    tile_add = get_or_train_operator_tile("add", steps=1500, device=device).to(device)
    for p in tile_add.parameters():
        p.requires_grad_(False)
    x_task, y_task = make_data_83b("bridge", TASK_SEED)
    geo_tables = {(r, s): precompute_25_socket5d_any(load_readonly_specialist("geonet", r, s)) for s in range(10) for r in ("A", "B")}
    sq_pins = torch.tensor([[-1.2, -1.35, 0.0], [1.2, -1.35, 0.0], [-1.2, 1.35, 0.0], [1.2, 1.35, 0.0]], dtype=torch.float32, device=device)
    placed_prior_r2_bytes = int(sq_pins.numel() * 4)  # 4 pins * 3 coords * 4B = 48B explicitly disclosed!

    res_100a_r2: List[Dict[str, Any]] = []
    w_tile_refs = [tile_add.socket_enc.weight, tile_add.msg_C.weight, tile_add.cell_C.weight_ih, tile_add.cell_C.weight_hh, tile_add.head_C, tile_add.bias_C]
    h_tile0 = _weight_sha256(w_tile_refs)
    p_local0 = tile_add.pos_C.detach().clone()
    q_local0 = tile_add.qout_C.detach().clone()

    for gidx in seeds_10:
        g_alt = (gidx + 1) % 10
        gen_p = torch.Generator().manual_seed(98300 + gidx)
        perm23 = torch.randperm(len(x_task), generator=gen_p)
        i0 = x_task[:, 0] * 5 + x_task[:, 1]
        i1 = x_task[:, 2] * 5 + x_task[:, 3]
        i2 = x_task[perm23, 0] * 5 + x_task[perm23, 1]
        i3 = x_task[perm23, 2] * 5 + x_task[perm23, 3]
        pin_probs_4 = torch.stack([
            geo_tables[("A", gidx)][i0],
            geo_tables[("B", gidx)][i1],
            geo_tables[("A", g_alt)][i2],
            geo_tables[("B", g_alt)][i3],
        ], dim=1).to(device)
        ys = [y_task[:, 0].to(device), y_task[:, 1].to(device), y_task[perm23, 0].to(device), y_task[perm23, 1].to(device)]
        task_pairs = [(0, 1), (2, 3), (0, 2)]
        task_tgts = [(ys[a] + ys[b]) % P_MOD for a, b in task_pairs]

        pos_init, qout_init = snap_tile_se3(tile_add.cpu(), sq_pins[0].cpu(), sq_pins[1].cpu())
        tile_add.to(device)
        pos_init, qout_init = pos_init.to(device), qout_init.to(device)

        # (1) GeoLoRA-Cartridge (39p = 78B FP16 / 156B FP32 per task, 0% base weight drift)
        def fit_geo_39p(y_tgt: torch.Tensor, seed_off: int) -> Tuple[torch.Tensor, torch.Tensor]:
            orig_sig = tile_add.sigma_ext
            tile_add.sigma_ext = 0.85
            g_scan = torch.Generator(device=device).manual_seed(100400 + seed_off)
            sub_s = torch.randint(len(x_task), (128,), generator=g_scan, device=device)
            best = (0.0, 0.0, 0.0, 1e9)
            with torch.no_grad():
                for gx in (-1.2, 0.0, 1.2):
                    for gy in (-1.35, 0.0, 1.35):
                        for gyaw in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
                            c_v, s_v = math.cos(gyaw), math.sin(gyaw)
                            R_v = torch.tensor([[c_v, -s_v, 0.0], [s_v, c_v, 0.0], [0.0, 0.0, 1.0]], device=device)
                            tv = torch.tensor([[gx, gy, 0.0]], device=device)
                            ce_s = float(F.cross_entropy(tile_add.forward_on_pins(sq_pins, pin_probs_4[sub_s], p_local0 @ R_v.T + tv, q_local0 @ R_v.T + tv), y_tgt[sub_s]).item())
                            if ce_s < best[3]:
                                best = (gx, gy, gyaw, ce_s)
            t_vec = nn.Parameter(torch.tensor([[best[0], best[1], 0.0]], device=device))
            yaw = nn.Parameter(torch.tensor(best[2], device=device))
            d_pos = nn.Parameter(torch.zeros_like(p_local0))
            d_qout = nn.Parameter(torch.zeros_like(q_local0))
            opt = torch.optim.Adam([{"params": [t_vec, yaw], "lr": 3e-2}, {"params": [d_pos, d_qout], "lr": 5e-3}])
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps_r2, eta_min=1e-3)
            gen = torch.Generator(device=device).manual_seed(100450 + seed_off)

            def _pose():
                c, s = torch.cos(yaw), torch.sin(yaw)
                R = torch.stack([
                    torch.stack([c, -s, torch.zeros_like(c)]),
                    torch.stack([s,  c, torch.zeros_like(c)]),
                    torch.stack([torch.zeros_like(c), torch.zeros_like(c), torch.ones_like(c)]),
                ], dim=0)
                return (p_local0 + d_pos) @ R.T + t_vec, (q_local0 + d_qout) @ R.T + t_vec

            for _ in range(steps_r2):
                ii = torch.randint(len(x_task), (128,), generator=gen, device=device)
                pv, qv = _pose()
                loss = F.cross_entropy(tile_add.forward_on_pins(sq_pins, pin_probs_4[ii], pv, qv), y_tgt[ii]) + 0.10 * ((d_pos ** 2).mean() + (d_qout ** 2).mean())
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([t_vec, yaw, d_pos, d_qout], 1.0)
                opt.step()
                sch.step()
                with torch.no_grad():
                    t_vec.clamp_(-2.5, 2.5)
            tile_add.sigma_ext = orig_sig
            with torch.no_grad():
                pv, qv = _pose()
            return pv.detach().clone(), qv.detach().clone()

        geo_carts = [(pos_init.clone(), qout_init.clone())]
        for t_i in (1, 2):
            geo_carts.append(fit_geo_39p(task_tgts[t_i], 100 * gidx + t_i))
        assert _weight_sha256(w_tile_refs) == h_tile0

        # (2) GATE-5 FAIR Weight-LoRA-Cartridge (saves independent 50p adapter per task!)
        wl_carts: List[Dict[str, torch.Tensor]] = []
        for t_i in range(3):
            torch.manual_seed(100500 + 10 * gidx + t_i)
            wl = LoRATileWrapper(tile_add, pos_init, qout_init).to(device)
            lparams = [p for p in wl.parameters() if p.requires_grad]
            wl_nparams = wl.n_trainable()
            opt_w = torch.optim.Adam(lparams, lr=2e-2)
            sch_w = torch.optim.lr_scheduler.CosineAnnealingLR(opt_w, steps_r2, eta_min=2e-3)
            gen_w = torch.Generator(device=device).manual_seed(100550 + 10 * gidx + t_i)
            for _ in range(steps_r2):
                ii = torch.randint(len(x_task), (128,), generator=gen_w, device=device)
                loss = F.cross_entropy(wl.forward_on_pins(sq_pins, pin_probs_4[ii]), task_tgts[t_i][ii])
                opt_w.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(lparams, 1.0)
                opt_w.step()
                sch_w.step()
            wl_carts.append({k: v.detach().clone() for k, v in wl.state_dict().items() if k.startswith("lora_")})
            del wl

        # (3) Reference overwrite-only Seq-WeightLoRA (for transparent comparison vs Exp 98)
        torch.manual_seed(100500 + 10 * gidx)
        wl_seq = LoRATileWrapper(tile_add, pos_init, qout_init).to(device)
        lparams_s = [p for p in wl_seq.parameters() if p.requires_grad]
        for t_i in range(3):
            opt_s = torch.optim.Adam(lparams_s, lr=2e-2)
            sch_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, steps_r2, eta_min=2e-3)
            gen_s = torch.Generator(device=device).manual_seed(100550 + 10 * gidx + t_i)
            for _ in range(steps_r2):
                ii = torch.randint(len(x_task), (128,), generator=gen_s, device=device)
                loss = F.cross_entropy(wl_seq.forward_on_pins(sq_pins, pin_probs_4[ii]), task_tgts[t_i][ii])
                opt_s.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(lparams_s, 1.0)
                opt_s.step()
                sch_s.step()

        # Evaluate Oracle Task-ID Replay AND Task-ID-Free (Un-cued vs Sparse-Active Cue)
        wl_eval = LoRATileWrapper(tile_add, pos_init, qout_init).to(device)
        with torch.no_grad():
            geo_oracle_accs, wl_cart_oracle_accs, wl_seq_accs = [], [], []
            geo_tidfree_uncued_b, wl_tidfree_uncued_b = [], []
            geo_tidfree_sparse_s, geo_tidfree_sparse_b = [], []
            wl_tidfree_sparse_s, wl_tidfree_sparse_b = [], []

            # Precompute full-input logits for all 3 cartridges
            geo_lgs_full = [tile_add.forward_on_pins(sq_pins, pin_probs_4, pv, qv) for pv, qv in geo_carts]
            wl_lgs_full = []
            for st_d in wl_carts:
                wl_eval.load_state_dict(st_d, strict=False)
                wl_lgs_full.append(wl_eval.forward_on_pins(sq_pins, pin_probs_4))

            for t_i in range(3):
                yt = task_tgts[t_i]
                geo_oracle_accs.append(float((geo_lgs_full[t_i].argmax(-1) == yt).float().mean().item()))
                wl_cart_oracle_accs.append(float((wl_lgs_full[t_i].argmax(-1) == yt).float().mean().item()))
                wl_seq_accs.append(float((wl_seq.forward_on_pins(sq_pins, pin_probs_4).argmax(-1) == yt).float().mean().item()))

                # (a) Un-cued Task-ID-Free (all 4 pins active -> information-theoretically ambiguous!)
                _, g_ub = eval_entropy_routed(geo_lgs_full, yt)
                _, w_ub = eval_entropy_routed(wl_lgs_full, yt)
                geo_tidfree_uncued_b.append(g_ub)
                wl_tidfree_uncued_b.append(w_ub)

                # (b) Sparse-Active Task-ID-Free (only the 2 queried specialists active; idle pins uniform 0.2)
                pin_sparse = torch.full_like(pin_probs_4, 0.2)
                a_idx, b_idx = task_pairs[t_i]
                pin_sparse[:, a_idx] = pin_probs_4[:, a_idx]
                pin_sparse[:, b_idx] = pin_probs_4[:, b_idx]
                g_lgs_sp = [tile_add.forward_on_pins(sq_pins, pin_sparse, pv, qv) for pv, qv in geo_carts]
                w_lgs_sp = []
                for st_d in wl_carts:
                    wl_eval.load_state_dict(st_d, strict=False)
                    w_lgs_sp.append(wl_eval.forward_on_pins(sq_pins, pin_sparse))
                gs_s, gs_b = eval_entropy_routed(g_lgs_sp, yt)
                ws_s, ws_b = eval_entropy_routed(w_lgs_sp, yt)
                geo_tidfree_sparse_s.append(gs_s)
                geo_tidfree_sparse_b.append(gs_b)
                wl_tidfree_sparse_s.append(ws_s)
                wl_tidfree_sparse_b.append(ws_b)

        res_100a_r2.append({
            "seed": gidx,
            "geolora_params": 39,
            "weight_lora_params": wl_nparams,
            "geolora_oracle_tid_mean": round(float(np.mean(geo_oracle_accs)), 5),
            "wl_cartridge_oracle_tid_mean": round(float(np.mean(wl_cart_oracle_accs)), 5),
            "wl_seq_overwrite_mean": round(float(np.mean(wl_seq_accs)), 5),
            "geolora_tidfree_uncued_batch": round(float(np.mean(geo_tidfree_uncued_b)), 5),
            "wl_cartridge_tidfree_uncued_batch": round(float(np.mean(wl_tidfree_uncued_b)), 5),
            "geolora_tidfree_sparse_sample": round(float(np.mean(geo_tidfree_sparse_s)), 5),
            "geolora_tidfree_sparse_batch": round(float(np.mean(geo_tidfree_sparse_b)), 5),
            "wl_cartridge_tidfree_sparse_sample": round(float(np.mean(wl_tidfree_sparse_s)), 5),
            "wl_cartridge_tidfree_sparse_batch": round(float(np.mean(wl_tidfree_sparse_b)), 5),
        })
        del wl_seq, wl_eval

    print(
        f"  [100A-RegimeII Sheet (39p vs 50p)] OracleTID: GeoCart={np.mean([r['geolora_oracle_tid_mean'] for r in res_100a_r2]):.3f} | "
        f"WLCart={np.mean([r['wl_cartridge_oracle_tid_mean'] for r in res_100a_r2]):.3f} | WLSeq={np.mean([r['wl_seq_overwrite_mean'] for r in res_100a_r2]):.3f} || "
        f"TID-Free Sparse(batch): Geo={np.mean([r['geolora_tidfree_sparse_batch'] for r in res_100a_r2]):.3f} vs WL={np.mean([r['wl_cartridge_tidfree_sparse_batch'] for r in res_100a_r2]):.3f}",
        flush=True,
    )

    # =================================================================
    # PART 100A-2: Gate 5 Symmetric Cartridge Storage on Regime III (3 Random Truth Tables!)
    # =================================================================
    pairs25 = torch.cartesian_prod(torch.arange(P_MOD), torch.arange(P_MOD)).to(device)
    y_base25 = (pairs25[:, 0] + pairs25[:, 1]) % P_MOD
    res_100a_r3: List[Dict[str, Any]] = []

    for gidx in seeds_10:
        torch.manual_seed(100600 + gidx)
        base24 = SmallGeoNet24().to(device)
        opt_b = torch.optim.Adam(base24.parameters(), lr=1e-2)
        for _ in range(800):
            loss = F.cross_entropy(base24(pairs25), y_base25)
            opt_b.zero_grad()
            loss.backward()
            opt_b.step()
        base24.eval()
        with torch.no_grad():
            assert float((base24(pairs25).argmax(-1) == y_base25).float().mean().item()) >= 0.999

        # Generate 3 independent unseen random nonlinear Z_5^2 -> Z_5 truth tables
        g_t = torch.Generator().manual_seed(100700 + gidx)
        rand_tables = [torch.randint(P_MOD, (25,), generator=g_t).to(device) for _ in range(3)]
        base_sd = {k: v.detach().clone() for k, v in base24.state_dict().items()}

        # (a) GeoLoRA-PosOnly-Cartridge (81p = 162B FP16 / 324B FP32 per task, 0% weight drift)
        gpos_accs = []
        for t_i, y_rt in enumerate(rand_tables):
            m = SmallGeoNet24().to(device)
            m.load_state_dict(base_sd)
            for p in m.parameters():
                p.requires_grad_(False)
            m.pos.requires_grad_(True); m.qin.requires_grad_(True); m.qout.requires_grad_(True)
            opt = torch.optim.Adam([m.pos, m.qin, m.qout], lr=2e-2)
            for _ in range(steps_r3):
                loss = F.cross_entropy(m(pairs25), y_rt)
                opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    m.pos.clamp_(-2.5, 2.5); m.qin.clamp_(-2.5, 2.5); m.qout.clamp_(-2.5, 2.5)
            with torch.no_grad():
                gpos_accs.append(float((m(pairs25).argmax(-1) == y_rt).float().mean().item()))
            del m

        # (b) Weight-LoRA-Cartridge Small (90p = 180B FP16 / 360B FP32 per task) -- GATE 5 FAIR!
        wls_accs = []
        for t_i, y_rt in enumerate(rand_tables):
            torch.manual_seed(100750 + 10 * gidx + t_i)
            m = LoRASmall24(base24, "81p").to(device)
            wls_nparams = m.n_trainable()
            lp = [p for p in m.parameters() if p.requires_grad]
            opt = torch.optim.Adam(lp, lr=2e-2)
            for _ in range(steps_r3):
                loss = F.cross_entropy(m(pairs25), y_rt)
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                wls_accs.append(float((m(pairs25).argmax(-1) == y_rt).float().mean().item()))
            del m

        # (c) Reference Overwrite-Only Seq-WeightLoRA Small (90p overwritten across 3 tasks)
        torch.manual_seed(100750 + 10 * gidx)
        m_seq = LoRASmall24(base24, "81p").to(device)
        lp_seq = [p for p in m_seq.parameters() if p.requires_grad]
        for t_i, y_rt in enumerate(rand_tables):
            opt = torch.optim.Adam(lp_seq, lr=2e-2)
            for _ in range(steps_r3):
                loss = F.cross_entropy(m_seq(pairs25), y_rt)
                opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            wls_seq_accs = [float((m_seq(pairs25).argmax(-1) == y_rt).float().mean().item()) for y_rt in rand_tables]
        del m_seq

        # (d) GeoLoRA+Head Cartridge (186p = 372B FP16 / 744B FP32) vs Weight-LoRA-Cartridge Large (185p = 370B FP16 / 740B FP32)
        ghyb_accs, wll_accs = [], []
        for t_i, y_rt in enumerate(rand_tables):
            mh = SmallGeoNet24().to(device)
            mh.load_state_dict(base_sd)
            for p in mh.parameters():
                p.requires_grad_(False)
            for p in (mh.pos, mh.qin, mh.qout, mh.head, mh.bias):
                p.requires_grad_(True)
            opt = torch.optim.Adam([mh.pos, mh.qin, mh.qout, mh.head, mh.bias], lr=2e-2)
            for _ in range(steps_r3):
                loss = F.cross_entropy(mh(pairs25), y_rt)
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                ghyb_accs.append(float((mh(pairs25).argmax(-1) == y_rt).float().mean().item()))
            del mh

            torch.manual_seed(100800 + 10 * gidx + t_i)
            ml = LoRASmall24(base24, "186p").to(device)
            wll_nparams = ml.n_trainable()
            lp = [p for p in ml.parameters() if p.requires_grad]
            opt = torch.optim.Adam(lp, lr=2e-2)
            for _ in range(steps_r3):
                loss = F.cross_entropy(ml(pairs25), y_rt)
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                wll_accs.append(float((ml(pairs25).argmax(-1) == y_rt).float().mean().item()))
            del ml

        res_100a_r3.append({
            "seed": gidx,
            "geolora_posonly_cartridge_mean": round(float(np.mean(gpos_accs)), 5),
            "wl_small_cartridge_mean": round(float(np.mean(wls_accs)), 5),
            "wl_small_seq_overwrite_mean": round(float(np.mean(wls_seq_accs)), 5),
            "geolora_hybrid_cartridge_mean": round(float(np.mean(ghyb_accs)), 5),
            "wl_large_cartridge_mean": round(float(np.mean(wll_accs)), 5),
        })
        del base24

    print(
        f"  [100A-RegimeIII RandomTables (Gate5 Reversal!)] GeoPosCart(81p)={np.mean([r['geolora_posonly_cartridge_mean'] for r in res_100a_r3]):.3f} | "
        f"WLCart(90p)={np.mean([r['wl_small_cartridge_mean'] for r in res_100a_r3]):.3f} | "
        f"WLSeqOverwrite={np.mean([r['wl_small_seq_overwrite_mean'] for r in res_100a_r3]):.3f} | "
        f"Geo+HeadCart(186p)={np.mean([r['geolora_hybrid_cartridge_mean'] for r in res_100a_r3]):.3f} vs WLLargeCart(185p)={np.mean([r['wl_large_cartridge_mean'] for r in res_100a_r3]):.3f}",
        flush=True,
    )

    gate5_r2 = check_gate5_storage_and_prior_symmetry({
        "GeoLoRA_Cartridge_39p": {
            "allows_per_task_cartridge": True, "task_id_mode": "oracle_and_tidfree_paired",
            "bytes_per_task_fp16": 39 * 2, "bytes_per_task_fp32": 39 * 4,
            "placed_structural_prior_bytes": placed_prior_r2_bytes,
        },
        "WeightLoRA_Cartridge_50p": {
            "allows_per_task_cartridge": True, "task_id_mode": "oracle_and_tidfree_paired",
            "bytes_per_task_fp16": 50 * 2, "bytes_per_task_fp32": 50 * 4,
            "placed_structural_prior_bytes": placed_prior_r2_bytes,
        },
        "Seq_WeightLoRA_Overwrite": {
            "reference_only": True, "allows_per_task_cartridge": False, "task_id_mode": "none",
            "bytes_per_task_fp16": 0, "bytes_per_task_fp32": 0,
            "placed_structural_prior_bytes": placed_prior_r2_bytes,
        },
    }, require_symmetric_cartridge_storage=True, require_placed_prior_disclosed=True, name="Exp100A_RegimeII")

    gate5_r3 = check_gate5_storage_and_prior_symmetry({
        "GeoLoRA_PosOnly_Cartridge_81p": {
            "allows_per_task_cartridge": True, "task_id_mode": "oracle_tid",
            "bytes_per_task_fp16": 81 * 2, "bytes_per_task_fp32": 81 * 4,
            "placed_structural_prior_bytes": 0,
        },
        "WeightLoRA_Small_Cartridge_90p": {
            "allows_per_task_cartridge": True, "task_id_mode": "oracle_tid",
            "bytes_per_task_fp16": wls_nparams * 2, "bytes_per_task_fp32": wls_nparams * 4,
            "placed_structural_prior_bytes": 0,
        },
        "GeoLoRA_Hybrid_Cartridge_186p": {
            "allows_per_task_cartridge": True, "task_id_mode": "oracle_tid",
            "bytes_per_task_fp16": 186 * 2, "bytes_per_task_fp32": 186 * 4,
            "placed_structural_prior_bytes": 0,
        },
        "WeightLoRA_Large_Cartridge_185p": {
            "allows_per_task_cartridge": True, "task_id_mode": "oracle_tid",
            "bytes_per_task_fp16": wll_nparams * 2, "bytes_per_task_fp32": wll_nparams * 4,
            "placed_structural_prior_bytes": 0,
        },
    }, require_symmetric_cartridge_storage=True, require_placed_prior_disclosed=True, name="Exp100A_RegimeIII")

    # =================================================================
    # PART 100B: Gate 4 Symmetric Perturbation on Shared Physical Body State
    # =================================================================
    body_a = make_exp94a_postures()
    x_p0_d, x_p1_d = body_a["x_p0"].to(device), body_a["x_p1"].to(device)
    ei_a, ej_a, rest_a = body_a["ei"], body_a["ej"], body_a["rest"]

    sigmas_pos = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50]
    k_drops = [0, 1, 2, 4, 6]
    models_100b = ("embodied_geonet", "body_informed_dense_xyz", "body_informed_relu_xyz", "body_informed_dense_strain")

    gate4_100b = check_gate4_info_perturbation_symmetry(
        {m: {"has_task_observation": True, "perturbed_target": "shared_physical_state", "same_alive_mask": True} for m in models_100b},
        require_equal_info=True, require_shared_perturbation=True, name="Exp100B_SharedPhysicalPerturbation",
    )

    per_seed_100b: Dict[str, List[Dict[str, Any]]] = {m: [] for m in models_100b}
    max_g2_diff = 0.0

    for mname in models_100b:
        for seed in seeds_body:
            x_all, c_all, y_orig, _ = make_data_84(seed)
            x0, y0 = x_all[c_all == 0].to(device), y_orig[c_all == 0].to(device)
            x1, y1 = x_all[c_all == 1].to(device), y_orig[c_all == 1].to(device)

            ck = CKPT_DIR / f"exp100b_{mname}_s{seed}_{steps_body}.pt"
            torch.manual_seed(seed + 100100)
            if mname == "embodied_geonet":
                net = SoftBodySwitchModel("embodied_geonet", body_a["in_idx"], body_a["out_idx"], sigma=0.72).to(device)
            else:
                net = SymmetricBodyInformedSwitch(mname, ei_a, ej_a, rest_a).to(device)

            if ck.exists():
                net.load_state_dict(torch.load(ck, map_location=device, weights_only=True))
            else:
                opt = torch.optim.Adam(net.parameters(), lr=1e-2)
                sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps_body, eta_min=1e-3)
                g = torch.Generator(device=device).manual_seed(seed + 100200)
                for _ in range(steps_body):
                    i0 = torch.randint(len(x0), (128,), generator=g, device=device)
                    i1 = torch.randint(len(x1), (128,), generator=g, device=device)
                    loss = F.cross_entropy(net(x0[i0], x_p0_d), y0[i0]) + F.cross_entropy(net(x1[i1], x_p1_d), y1[i1])
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step(); sch.step()
                fsync_save_state(ck, {k: v.cpu() for k, v in net.state_dict().items()})
            net.eval()

            with torch.no_grad():
                # Gate 2: Zero-perturbation identity (sigma=0, alive=all 1s)
                y_intact0 = net(x0, x_p0_d)
                y_null0 = net(x0, x_p0_d + torch.zeros_like(x_p0_d), alive=torch.ones(24, device=device))
                g2 = check_gate2_zero_intervention_identity(y_intact0, y_null0, name=f"100B_{mname}_s{seed}")
                max_g2_diff = max(max_g2_diff, g2["max_abs_diff"])

                # (i) Shared Physical Coordinate Noise Curve (EXACT SAME noise tensors per seed & draw!)
                noise_curve: Dict[str, float] = {}
                for sig in sigmas_pos:
                    sk = f"sig_{sig:.2f}"
                    if sig == 0.0:
                        a0 = float((net(x0, x_p0_d).argmax(-1) == y0).float().mean().item())
                        a1 = float((net(x1, x_p1_d).argmax(-1) == y1).float().mean().item())
                        noise_curve[sk] = round(0.5 * (a0 + a1), 5)
                    else:
                        g_n = torch.Generator().manual_seed(100900 + seed * 100 + int(round(sig * 1000)))
                        vals = []
                        for _ in range(mc_draws):
                            eps = (torch.randn(24, 3, generator=g_n) * sig).to(device)
                            a0 = float((net(x0, x_p0_d + eps).argmax(-1) == y0).float().mean().item())
                            a1 = float((net(x1, x_p1_d + eps).argmax(-1) == y1).float().mean().item())
                            vals.append(0.5 * (a0 + a1))
                        noise_curve[sk] = round(float(np.mean(vals)), 5)

                # (ii) Symmetric Physical + Neural Node Dropout Curve (EXACT SAME alive masks per seed & draw!)
                drop_curve: Dict[str, float] = {}
                for kd in k_drops:
                    kk = f"k_{kd}"
                    if kd == 0:
                        drop_curve[kk] = noise_curve["sig_0.00"]
                    else:
                        g_d = torch.Generator().manual_seed(101500 + seed * 100 + kd)
                        vals = []
                        for _ in range(mc_draws):
                            perm = torch.randperm(24, generator=g_d)
                            alive = torch.ones(24, device=device)
                            alive[perm[:kd]] = 0.0
                            a0 = float((net(x0, x_p0_d, alive=alive).argmax(-1) == y0).float().mean().item())
                            a1 = float((net(x1, x_p1_d, alive=alive).argmax(-1) == y1).float().mean().item())
                            vals.append(0.5 * (a0 + a1))
                        drop_curve[kk] = round(float(np.mean(vals)), 5)

            per_seed_100b[mname].append({
                "seed": seed,
                "clean_acc": noise_curve["sig_0.00"],
                "noise_curve": noise_curve,
                "drop_curve": drop_curve,
            })
            del net

        # Gate 3 check: clean accuracy solved
        check_gate3_control_solvability([r["clean_acc"] for r in per_seed_100b[mname]], name=f"100B_{mname}")
        print(
            f"  [100B {mname:26s}] sig0={np.mean([r['noise_curve']['sig_0.00'] for r in per_seed_100b[mname]]):.3f} | "
            f"sig0.20={np.mean([r['noise_curve']['sig_0.20'] for r in per_seed_100b[mname]]):.3f} | "
            f"sig0.50={np.mean([r['noise_curve']['sig_0.50'] for r in per_seed_100b[mname]]):.3f} || "
            f"drop k2={np.mean([r['drop_curve']['k_2'] for r in per_seed_100b[mname]]):.3f} | "
            f"k6={np.mean([r['drop_curve']['k_6'] for r in per_seed_100b[mname]]):.3f}",
            flush=True,
        )

    # Aggregate summaries & Wilcoxon tests
    summ_100b_noise: Dict[str, Dict[str, Any]] = {}
    summ_100b_drop: Dict[str, Dict[str, Any]] = {}
    for mname in models_100b:
        summ_100b_noise[mname] = {f"sig_{s:.2f}": mean_sd([r["noise_curve"][f"sig_{s:.2f}"] for r in per_seed_100b[mname]]) for s in sigmas_pos}
        summ_100b_drop[mname] = {f"k_{k}": mean_sd([r["drop_curve"][f"k_{k}"] for r in per_seed_100b[mname]]) for k in k_drops}

    wilc_100b: Dict[str, Any] = {}
    for ctrl in ("body_informed_dense_xyz", "body_informed_relu_xyz", "body_informed_dense_strain"):
        wilc_100b[f"geo_vs_{ctrl}"] = {
            "noise_sig_0.20": paired_wilcoxon([r["noise_curve"]["sig_0.20"] for r in per_seed_100b["embodied_geonet"]], [r["noise_curve"]["sig_0.20"] for r in per_seed_100b[ctrl]]),
            "noise_sig_0.35": paired_wilcoxon([r["noise_curve"]["sig_0.35"] for r in per_seed_100b["embodied_geonet"]], [r["noise_curve"]["sig_0.35"] for r in per_seed_100b[ctrl]]),
            "noise_sig_0.50": paired_wilcoxon([r["noise_curve"]["sig_0.50"] for r in per_seed_100b["embodied_geonet"]], [r["noise_curve"]["sig_0.50"] for r in per_seed_100b[ctrl]]),
            "drop_k_2": paired_wilcoxon([r["drop_curve"]["k_2"] for r in per_seed_100b["embodied_geonet"]], [r["drop_curve"]["k_2"] for r in per_seed_100b[ctrl]]),
            "drop_k_4": paired_wilcoxon([r["drop_curve"]["k_4"] for r in per_seed_100b["embodied_geonet"]], [r["drop_curve"]["k_4"] for r in per_seed_100b[ctrl]]),
            "drop_k_6": paired_wilcoxon([r["drop_curve"]["k_6"] for r in per_seed_100b["embodied_geonet"]], [r["drop_curve"]["k_6"] for r in per_seed_100b[ctrl]]),
        }

    peak_vram = check_vram_under_limit(8.0)
    cleanup_cuda()
    gc.collect()

    payload = {
        "metadata": {
            "experiment": "Exp 100: Gate 4 & Gate 5 Fair Re-Judgment of Exp 96C (Shared Physical Perturbation) and Exp 98 (Symmetric Cartridge Storage & Task-ID-Free Routing)",
            "smoke": bool(args.smoke),
            "device": str(device),
            "gate2_max_abs_diff": round(max_g2_diff, 8),
            "peak_vram_gb": round(peak_vram, 4),
            "elapsed_sec": round(time.perf_counter() - t_all, 2),
        },
        "gates": {
            "gate4_100b": gate4_100b,
            "gate5_100a_r2": gate5_r2,
            "gate5_100a_r3": gate5_r3,
        },
        "exp100a_regime2_sheet_cartridges": {
            "geolora_params": 39,
            "geolora_bytes_fp16": 78,
            "geolora_bytes_fp32": 156,
            "weight_lora_params": wl_nparams,
            "weight_lora_bytes_fp16": wl_nparams * 2,
            "weight_lora_bytes_fp32": wl_nparams * 4,
            "placed_structural_prior_bytes": placed_prior_r2_bytes,
            "geolora_oracle_tid_mean": mean_sd([r["geolora_oracle_tid_mean"] for r in res_100a_r2]),
            "wl_cartridge_oracle_tid_mean": mean_sd([r["wl_cartridge_oracle_tid_mean"] for r in res_100a_r2]),
            "wl_seq_overwrite_mean": mean_sd([r["wl_seq_overwrite_mean"] for r in res_100a_r2]),
            "geolora_tidfree_uncued_batch": mean_sd([r["geolora_tidfree_uncued_batch"] for r in res_100a_r2]),
            "wl_cartridge_tidfree_uncued_batch": mean_sd([r["wl_cartridge_tidfree_uncued_batch"] for r in res_100a_r2]),
            "geolora_tidfree_sparse_sample": mean_sd([r["geolora_tidfree_sparse_sample"] for r in res_100a_r2]),
            "geolora_tidfree_sparse_batch": mean_sd([r["geolora_tidfree_sparse_batch"] for r in res_100a_r2]),
            "wl_cartridge_tidfree_sparse_sample": mean_sd([r["wl_cartridge_tidfree_sparse_sample"] for r in res_100a_r2]),
            "wl_cartridge_tidfree_sparse_batch": mean_sd([r["wl_cartridge_tidfree_sparse_batch"] for r in res_100a_r2]),
            "wilcoxon_oracle_geo_vs_wl_cart": paired_wilcoxon([r["geolora_oracle_tid_mean"] for r in res_100a_r2], [r["wl_cartridge_oracle_tid_mean"] for r in res_100a_r2]),
            "wilcoxon_sparse_batch_geo_vs_wl_cart": paired_wilcoxon([r["geolora_tidfree_sparse_batch"] for r in res_100a_r2], [r["wl_cartridge_tidfree_sparse_batch"] for r in res_100a_r2]),
            "per_seed": res_100a_r2,
        },
        "exp100a_regime3_random_table_cartridges": {
            "geolora_posonly_params": 81,
            "wl_small_params": wls_nparams,
            "geolora_hybrid_params": 186,
            "wl_large_params": wll_nparams,
            "placed_structural_prior_bytes": 0,
            "geolora_posonly_cartridge_mean": mean_sd([r["geolora_posonly_cartridge_mean"] for r in res_100a_r3]),
            "wl_small_cartridge_mean": mean_sd([r["wl_small_cartridge_mean"] for r in res_100a_r3]),
            "wl_small_seq_overwrite_mean": mean_sd([r["wl_small_seq_overwrite_mean"] for r in res_100a_r3]),
            "geolora_hybrid_cartridge_mean": mean_sd([r["geolora_hybrid_cartridge_mean"] for r in res_100a_r3]),
            "wl_large_cartridge_mean": mean_sd([r["wl_large_cartridge_mean"] for r in res_100a_r3]),
            "wilcoxon_posonly_vs_wl_small_cart": paired_wilcoxon([r["geolora_posonly_cartridge_mean"] for r in res_100a_r3], [r["wl_small_cartridge_mean"] for r in res_100a_r3]),
            "wilcoxon_hybrid_vs_wl_large_cart": paired_wilcoxon([r["geolora_hybrid_cartridge_mean"] for r in res_100a_r3], [r["wl_large_cartridge_mean"] for r in res_100a_r3]),
            "per_seed": res_100a_r3,
        },
        "exp100b_symmetric_physical_perturbation": {
            "sigmas_pos": sigmas_pos,
            "k_drops": k_drops,
            "mc_draws_per_seed": mc_draws,
            "noise_summaries": summ_100b_noise,
            "drop_summaries": summ_100b_drop,
            "wilcoxon": wilc_100b,
            "per_seed": per_seed_100b,
        },
    }
    assert_no_nonfinite(payload, "exp100")
    out_path = SUITE_DIR / ("exp100_smoke.json" if args.smoke else "exp100_gate45_fair_rejudgment.json")
    fsync_write_json(out_path, payload)
    print(f"Saved: {out_path} ({payload['metadata']['elapsed_sec']}s, peak VRAM {peak_vram:.3f} GB)", flush=True)


if __name__ == "__main__":
    main()
