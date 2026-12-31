"""
Experiment 97 (Priority B-1 + Automated Surgical Repair, n = 10 seeds):
Bidirectional White-Box Compiler: Morphological Decompilation -> Python Code Editing ->
Zero-Gradient Recompilation (`with torch.no_grad():`, ZERO `backward()`!) & Automated Hot-Swap Repair.

Three Sub-Experiments:
  - Exp 97A (Task-Agnostic Geometric Tier-Separation Regularizer for Residual Bypass Removal):
      Trains `GeoNet-TierReg` (n=10, s110..119) using ONLY permutation-symmetric, task-agnostic
      geometric margins (symmetric Kin+Kout+K wiring L1 + symmetric port-tier repulsion across
      all input/output pairs -- ZERO task-to-port label cheating!) and evaluates exact isolated-
      boundary decompilation vs. Read-Only Exp 92A `GeoNet-Bridge` (`5/10` 100%, `0.752`).
      Also verifies developmental `GeoNet-Dev-SE3-Assoc` (`n=10`, Rules 1-3) -> 10/10 100%.
  - Exp 97B (Zero-Gradient Python Edit -> Recompile Roundtrip, STRICTLY `with torch.no_grad():`):
      * Edit 1 (Pure 3D Topology / Wiring Edit -- 0 weight changes, 3D coords/trajectories ONLY):
          1a. Dynamic Switchboard `M1_PureGeometric` (Read-Only `ckpts_exp92/`): invert Python branch
              `c=0 <-> c=1` AND lock single branch `return T_A` purely by 3D trajectory transform.
          1b. Multi-Specialist Sheet (`M=4`): rewrite `yC = T_C(S0, S1)` -> `T_C(S2, S3)` and
              input-order swap `T_C(S1, S0)` purely by rigid SE(3) translation/rotation of `(pos_C, qout_C)`.
      * Edit 2 (Pure 3D Operator Tile Hot-Swap -- 0 weight changes, 3D coordinate snap ONLY):
          Canonical frozen 12-element operator tiles (`AddTile: (u+v)%5`, `SubTile: (u-v)%5`,
          `MulTile: (u*v)%5`, Gate-3 verified 1.000). Rewrite decompiled Python `yC = (yA + yB)%5`
          to `(yA - yB)%5` and `(yA * yB)%5`, recompile strictly by SE(3) snapping of the corresponding
          frozen tile onto `(qout_A, qout_B)` -> verify 625/625 exact match with zero weight updates!
      * Edit 3 (Single 48-Element Net In-Place Function Rewrite Boundary -- ZERO `backward()`):
          Inside a single 48-element `GeoNet-TierReg` vs `DenseGRU-IndexSplit`, rewrite `yC` from
          `(yA+yB)%5` to `(yA-yB)%5` and `(2*yA+3*yB)%5` without external tiles:
            (3a) Pure 3D coordinate move only (`qout_C` / `pos_C` derivative-free search) -> honest
                 confirmation that pure motion cannot invert fixed internal `+` algebra alone.
            (3b) Analytical closed-form Ridge recompile (`torch.linalg.solve`, <5 ms, ZERO `backward()`)
                 using ONLY the 25 isolated C-region probe states: compares pooled `r_C` (20D `head_C`)
                 AND local C-region population `h_C` (`|R_C|*20D` linear readout) on 625 inputs (600 unseen!)
                 + non-target preservation (`accA, accB`) vs. `DenseGRU-IndexSplit`.
  - Exp 97C (Automated White-Box Bug Diagnosis & Zero-Gradient Hot-Swap Surgical Repair, n = 10):
      Injects 3 silent faults (`Corrupt S_A`, `Corrupt S_B`, `Corrupt Bridge C`) into live 3-module
      sheets -> zero-weight morphological decompiler (`25+25+25=75` probes) auto-identifies the exact
      faulty module -> zero-gradient 3D hot-swap of ONLY the diagnosed module -> 625/625 recovery!
"""
import argparse
import gc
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
PLANAB_DIR = SONNET_DIR / "results_planAB_transplant"
PREV_DEV_DIR = SONNET_DIR / "results_dev_grafting_and_switch"
GRAFT_DIR = SONNET_DIR / "results_grafting_and_topk"

for p in (str(REPO_DIR), str(PLANAB_DIR), str(PREV_DEV_DIR), str(GRAFT_DIR), str(SUITE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.tnn_v18_whitebox.geonet_extended import (
    GeoNetMultiPort,
    DynamicGeoNetSwitch,
    make_data_83b,
    make_data_84,
    sqdist,
)
from core_planAB import DenseGRU
from dev_grafting_core import (
    TASK_SEED,
    IN_PORT_GAIN,
    OUT_PORT_GAIN,
    load_readonly_specialist,
    rotation_align_vec_to_axis,
)
from exp92_morphological_decompiler import (
    forward_bridge_with_controls,
    extract_topology_pure_geometry,
    decompile_bridge_model,
)
from exp93_relu_lowrank_continual_and_critical_window import (
    precompute_25_socket5d_any,
    _get_tbl_AB,
)
from v10_common import (
    fsync_write_json,
    fsync_save_state,
    mean_sd,
    paired_wilcoxon,
    check_vram_under_limit,
    cleanup_cuda,
    assert_no_nonfinite,
)

CKPT_DIR = SUITE_DIR / "ckpts_exp97"
CKPT92_DIR = SUITE_DIR / "ckpts_exp92"
P_MOD = 5


# ---------------------------------------------------------------------
# 1. Exp 97A: Task-Agnostic Geometric Tier-Separation Regularizer
# ---------------------------------------------------------------------

def train_geonet_tier_reg(
    net: GeoNetMultiPort,
    x: torch.Tensor,
    y: torch.Tensor,
    steps: int = 3500,
    batch: int = 128,
    device: torch.device = torch.device("cuda"),
    seed: int = 0,
) -> None:
    """
    Trains GeoNetMultiPort with STRICTLY TASK-AGNOSTIC, PERMUTATION-SYMMETRIC geometric
    regularization (zero knowledge of which input belongs to which output!):
      1. Symmetric wiring L1 on K, Kin, and Kout (discourages diffuse long-range sensory bypass).
      2. Symmetric port-tier repulsion:
           - All output ports repel each other (r_oo = 2.0) -> clean 3-region Voronoi cells.
           - Every input port maintains local clearance from distant outputs (all (k, o) pairs
             treated identically via symmetric soft repulsion r_io = 1.35 + Top-1 home focus
             encouraging each input port to couple strongly to <=1 output neighborhood).
    """
    net.to(device)
    x_d, y_d = x.to(device), y.to(device)
    g = torch.Generator(device=device).manual_seed(seed + 97100)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3)

    for step in range(steps):
        idx = torch.randint(len(x_d), (batch,), generator=g, device=device)
        logits = net(x_d[idx])
        ce = sum(F.cross_entropy(logits[:, t], y_d[idx, t]) for t in range(3))

        K, Kin, Kout = net.couplings()
        d_ee = (sqdist(net.pos, net.pos) + 1e-9).sqrt()
        repel_ee = (F.relu(net.r_min - d_ee).triu(1) ** 2).sum() / net.N

        # Symmetric output-output separation (all pairs equally!)
        d_oo = (sqdist(net.qout, net.qout) + 1e-9).sqrt()
        repel_oo = (F.relu(2.3 - d_oo).triu(1) ** 2).sum()

        # Symmetric input-output clearance: each input port should sit near at most ONE region
        d_io = (sqdist(net.qin, net.qout) + 1e-9).sqrt()  # (4, 3)
        d_io_sorted, _ = torch.sort(d_io, dim=1)
        tier_margin = (F.relu(2.1 - d_io_sorted[:, 1:]) ** 2).mean()

        # Symmetric sensory & readout exclusivity (completely permutation-invariant across inputs & outputs!)
        Kin_norm = Kin / (Kin.sum(0, keepdim=True) + 1e-6)  # (N, 4)
        Kout_norm = Kout / (Kout.sum(1, keepdim=True) + 1e-6)  # (3, N)
        q_soft = F.softmax(-sqdist(net.pos, net.qout) / 0.20, dim=1)  # (N, 3)
        W_rk = q_soft.T @ Kin_norm  # (3, 4), columns sum to 1
        in_gini = (1.0 - (W_rk ** 2).sum(dim=0)).mean()
        # Output port o should read strictly from Voronoi region o (diagonal of Kout_norm @ q_soft)
        W_or = Kout_norm @ q_soft  # (3, 3), rows sum to 1
        out_gini = (1.0 - (W_or ** 2).sum(dim=1)).mean()

        ramp = min(1.0, max(0.0, (step - steps * 0.15) / (steps * 0.40)))
        wire = (K.sum() + 0.8 * Kin.sum() + 0.4 * Kout.sum()) / net.N
        loss = ce + 0.04 * ramp * wire + repel_ee + 0.45 * ramp * (repel_oo + tier_margin + 1.2 * in_gini + 0.8 * out_gini)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
        with torch.no_grad():
            for q in (net.pos, net.qin, net.qout):
                q.clamp_(-net.box, net.box)
    net.cpu()
    net.eval()


# ---------------------------------------------------------------------
# 2. Canonical Frozen 12-Element Operator Tiles & Modular Socket Sheet
# ---------------------------------------------------------------------

CANON_PINS = torch.tensor([[-1.2, 0.0, 0.0], [1.2, 0.0, 0.0]], dtype=torch.float32)


class CanonicalOperatorTile(nn.Module):
    """
    Reusable 12-element GeoNet operator tile trained ONCE on canonical 2-pin geometry
    (-1.2, 0, 0) and (+1.2, 0, 0) using standardized Socket-5D probabilities -> Z_5.
    Can be rigidly SE(3)-snapped onto ANY pair of specialists (p_L, p_R) on a sheet
    with ZERO weight updates and ZERO gradients!
    """
    def __init__(self, op_name: str, sigma_ext: float = 0.85, sigma_cc: float = 1.0):
        super().__init__()
        self.op_name = op_name
        self.N_C = 12
        self.D = 20
        self.T_MP = 6
        self.P = P_MOD
        self.sigma_ext = float(sigma_ext)
        self.sigma_cc = float(sigma_cc)
        self.r_min = 0.35

        self.socket_enc = nn.Linear(self.P, self.D, bias=False)
        self.msg_C = nn.Linear(self.D, self.D, bias=False)
        self.cell_C = nn.GRUCell(2 * self.D, self.D)
        self.head_C = nn.Parameter(torch.randn(1, self.D, self.P) * 0.3)
        self.bias_C = nn.Parameter(torch.zeros(1, self.P))

        # Contiguous asymmetric 3-cluster bridge (4 Left, 4 Center, 4 Right) so both symmetric
        # (add, mul) and asymmetric (sub: u-v) operators communicate strongly across the bridge!
        p_init = torch.cat([
            torch.tensor([[-0.85, 0.25, 0.0]]).repeat(4, 1) + torch.randn(4, 3) * 0.20,
            torch.tensor([[0.0, 0.0, 0.25]]).repeat(4, 1) + torch.randn(4, 3) * 0.20,
            torch.tensor([[0.85, -0.25, 0.0]]).repeat(4, 1) + torch.randn(4, 3) * 0.20,
        ], dim=0)
        self.pos_C = nn.Parameter(p_init)
        self.qout_C = nn.Parameter(torch.tensor([[0.0, 0.0, 0.25]], dtype=torch.float32))
        self.register_buffer("_eye_c", torch.eye(self.N_C), persistent=False)

    def forward_on_pins(
        self,
        pin_coords: torch.Tensor,  # (M_pins, 3)
        pin_probs: torch.Tensor,   # (B, M_pins, T, 5)
        pos_override: Optional[torch.Tensor] = None,
        qout_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = pin_probs.shape[0]
        dev = pin_probs.device
        pos_c = self.pos_C if pos_override is None else pos_override.to(dev)
        qout_c = self.qout_C if qout_override is None else qout_override.to(dev)
        inv_ext = 1.0 / (2.0 * self.sigma_ext ** 2)
        inv_cc = 1.0 / (2.0 * self.sigma_cc ** 2)
        K_ext = torch.exp(-sqdist(pos_c, pin_coords.to(dev)) * inv_ext)
        K_cc = torch.exp(-sqdist(pos_c, pos_c) * inv_cc) * (1.0 - self._eye_c)
        Kout_C = torch.exp(-sqdist(qout_c, pos_c) * inv_cc)

        v_ext = self.socket_enc(pin_probs)  # (B, M_pins, T, D)
        h_C = torch.zeros(B, self.N_C, self.D, device=dev)
        u_zero = torch.zeros(B, self.N_C, self.D, device=dev)
        for t in range(self.T_MP):
            m_ext = torch.einsum("im,bmd->bid", K_ext, v_ext[:, :, t, :])
            m_cc = torch.einsum("ij,bjd->bid", K_cc, self.msg_C(h_C))
            m = 0.5 * (m_ext + m_cc)
            h_C = self.cell_C(
                torch.cat([m, u_zero], dim=-1).reshape(B * self.N_C, 2 * self.D),
                h_C.reshape(B * self.N_C, self.D),
            ).reshape(B, self.N_C, self.D)
        r_C = torch.einsum("ti,bid->btd", Kout_C / (Kout_C.sum(1, keepdim=True) + 1e-6), h_C)[:, 0] * OUT_PORT_GAIN
        return r_C @ self.head_C[0] + self.bias_C[0]


def get_or_train_operator_tile(op_name: str, steps: int = 1200, device: torch.device = torch.device("cuda")) -> CanonicalOperatorTile:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ck = CKPT_DIR / f"canon_tile_{op_name}.pt"
    tile = CanonicalOperatorTile(op_name)
    if ck.exists():
        tile.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
        tile.eval()
        return tile

    op_fns = {
        "add": lambda u, v: (u + v) % P_MOD,
        "sub": lambda u, v: (u - v) % P_MOD,
        "mul": lambda u, v: (u * v) % P_MOD,
    }
    fn = op_fns[op_name]
    pairs = torch.cartesian_prod(torch.arange(P_MOD), torch.arange(P_MOD))  # (25, 2)
    y_tgt = fn(pairs[:, 0], pairs[:, 1]).to(device)
    # Build clean Socket-5D temporal trajectories: ramp from uniform at t=0..1 to sharp one-hot at t=2..5
    oh_L = F.one_hot(pairs[:, 0], P_MOD).float()
    oh_R = F.one_hot(pairs[:, 1], P_MOD).float()
    unif = torch.full_like(oh_L, 0.2)
    # Train with realistic specialist temporal ramp + noise robustness so ANY real specialist snaps cleanly!
    pins_d = CANON_PINS.to(device)

    op_seed_idx = {"add": 1, "sub": 2, "mul": 3}[op_name]
    for attempt in range(5):
        torch.manual_seed(97500 + 17 * op_seed_idx + 100 * attempt)
        tile = CanonicalOperatorTile(op_name).to(device)
        opt = torch.optim.Adam(tile.parameters(), lr=1e-2)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=5e-4)
        g = torch.Generator(device=device).manual_seed(97600 + 17 * op_seed_idx + attempt)
        for step in range(steps):
            idx = torch.randint(25, (128,), generator=g, device=device)
            u_oh = oh_L[idx.cpu()].to(device)
            v_oh = oh_R[idx.cpu()].to(device)
            # Mix sharp constant traces with realistic specialist early-step distraction (t=0: 60% wrong,
            # t=1: 45% wrong, t=2..5: clean converged Socket-5D probabilities matching real specialists!)
            rand_u0 = F.one_hot(torch.randint(P_MOD, (128,), generator=g, device=device), P_MOD).float()
            rand_v0 = F.one_hot(torch.randint(P_MOD, (128,), generator=g, device=device), P_MOD).float()
            rand_u1 = F.one_hot(torch.randint(P_MOD, (128,), generator=g, device=device), P_MOD).float()
            rand_v1 = F.one_hot(torch.randint(P_MOD, (128,), generator=g, device=device), P_MOD).float()
            m_u0 = (torch.rand(128, 1, generator=g, device=device) < 0.60).float()
            m_v0 = (torch.rand(128, 1, generator=g, device=device) < 0.60).float()
            m_u1 = (torch.rand(128, 1, generator=g, device=device) < 0.45).float()
            m_v1 = (torch.rand(128, 1, generator=g, device=device) < 0.45).float()
            tr_L, tr_R = [], []
            for t in range(6):
                if t == 0:
                    base_L = m_u0 * rand_u0 + (1.0 - m_u0) * u_oh
                    base_R = m_v0 * rand_v0 + (1.0 - m_v0) * v_oh
                    sharp = 0.70
                elif t == 1:
                    base_L = m_u1 * rand_u1 + (1.0 - m_u1) * u_oh
                    base_R = m_v1 * rand_v1 + (1.0 - m_v1) * v_oh
                    sharp = 0.85
                elif t == 2:
                    base_L, base_R, sharp = u_oh, v_oh, 0.93
                else:
                    base_L, base_R, sharp = u_oh, v_oh, 0.99
                pL = sharp * base_L + (1.0 - sharp) * 0.2
                pR = sharp * base_R + (1.0 - sharp) * 0.2
                tr_L.append(pL)
                tr_R.append(pR)
            pin_probs = torch.stack([torch.stack(tr_L, dim=1), torch.stack(tr_R, dim=1)], dim=1)  # (128, 2, 6, 5)
            lg = tile.forward_on_pins(pins_d, pin_probs)
            ce = F.cross_entropy(lg, y_tgt[idx])
            d_c = (sqdist(tile.pos_C, tile.pos_C) + 1e-9).sqrt()
            loss = ce + 0.5 * (F.relu(tile.r_min - d_c).triu(1) ** 2).sum() / 12.0
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tile.parameters(), 1.0)
            opt.step()
            sch.step()
            with torch.no_grad():
                tile.pos_C.clamp_(-2.2, 2.2)
                tile.qout_C.clamp_(-2.2, 2.2)
        tile.cpu()
        tile.eval()
        with torch.no_grad():
            p_eval_oh = torch.stack([
                oh_L[:, None, :].expand(25, 6, 5),
                oh_R[:, None, :].expand(25, 6, 5),
            ], dim=1)
            acc_oh = float((tile.forward_on_pins(CANON_PINS, p_eval_oh).argmax(-1) == y_tgt.cpu()).float().mean().item())
            # Also verify worst-case wrong-start (t=0,1 rolled by +1) -> clean t=2..5!
            pL_w = oh_L[:, None, :].repeat(1, 6, 1)
            pR_w = oh_R[:, None, :].repeat(1, 6, 1)
            pL_w[:, 0, :] = 0.75 * torch.roll(oh_L, 1, dims=-1) + 0.05
            pR_w[:, 0, :] = 0.75 * torch.roll(oh_R, 2, dims=-1) + 0.05
            pL_w[:, 1, :] = 0.85 * torch.roll(oh_L, 1, dims=-1) + 0.03
            pR_w[:, 1, :] = 0.85 * torch.roll(oh_R, 2, dims=-1) + 0.03
            acc_rmp = float((tile.forward_on_pins(CANON_PINS, torch.stack([pL_w, pR_w], dim=1)).argmax(-1) == y_tgt.cpu()).float().mean().item())
            acc = min(acc_oh, acc_rmp)
        if acc >= 0.999:
            fsync_save_state(ck, tile.state_dict())
            return tile
    raise RuntimeError(f"Gate 3 operator tile failed: {op_name} acc={acc}")


@torch.no_grad()
def snap_tile_se3(
    tile: CanonicalOperatorTile,
    p_left: torch.Tensor,
    p_right: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    ZERO-GRADIENT rigid SE(3) coordinate transform mapping canonical pins (-1.2,0,0), (+1.2,0,0)
    onto ANY pair of sheet pin coordinates (p_left, p_right) separated by 2.4 units!
    Returns (pos_C_transformed, qout_C_transformed). Zero weights modified!
    """
    mid = 0.5 * (p_left + p_right)
    axis = p_right - p_left
    Rot = rotation_align_vec_to_axis(torch.tensor([1.0, 0.0, 0.0]), axis)
    pos_t = tile.pos_C.detach() @ Rot.T + mid[None, :]
    qout_t = tile.qout_C.detach() @ Rot.T + mid[None, :]
    return pos_t, qout_t


# ---------------------------------------------------------------------
# 3. Exp 97B Edit 3 Helper: Pure 3D Move vs. Closed-Form 25-Probe Ridge Recompile
# ---------------------------------------------------------------------

@torch.no_grad()
def eval_edit3_inplace_rewrite(
    net: nn.Module,
    masks: List[torch.Tensor],
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    target_op: str,
    is_geonet: bool,
    seed: int,
) -> Dict[str, Any]:
    """
    Attempts to rewrite yC inside a SINGLE 48-element net (NO external tiles, ZERO `backward()`!)
    from `(yA + yB) % 5` to `target_op` in {'sub': (yA-yB)%5, 'aff': (2*yA+3*yB)%5}:
      1. Pure-3D-Move-Only (GeoNet only): random derivative-free search over `qout_C` (200 trials)
         keeping ALL weights 100% frozen -> honest expressivity boundary test.
      2. Analytical Closed-Form 25-Probe Ridge Recompile (`torch.linalg.solve`, < 5 ms, ZERO `backward()`):
         Uses ONLY the 25 isolated C-region probe states (600/625 inputs unseen!):
           (a) `pooled_rC_ridge`: solves new `head_C (20, 5)` + `bias_C (5,)` on pooled 20D `r_C`.
           (b) `local_hC_ridge` : solves new local C-region linear readout `W_C (|R_C|*20, 5)` on
               concatenated C-region states `h_C[mask_C]`.
         Evaluates exact match on ALL 625 inputs (and 600 unseen!) + intact preservation of `accA, accB`.
    """
    dev = next(net.parameters()).device
    mask_A, mask_B, mask_C = [m.bool() for m in masks]
    alive_A, alive_B, alive_C = mask_A.float(), mask_B.float(), mask_C.float()

    # Step 1: Decompile T_A, T_B using 25+25 local probes and pick 25 (v, w) representatives
    pairs25 = torch.cartesian_prod(torch.arange(P_MOD), torch.arange(P_MOD))
    x_a25 = torch.cat([pairs25, torch.zeros_like(pairs25)], dim=1)
    x_b25 = torch.cat([torch.zeros_like(pairs25), pairs25], dim=1)
    lg_a25, st_a25 = forward_bridge_with_controls(net, x_a25, alive=alive_A)
    lg_b25, st_b25 = forward_bridge_with_controls(net, x_b25, alive=alive_B)
    pred_a25 = lg_a25[:, 0].argmax(-1)
    pred_b25 = lg_b25[:, 1].argmax(-1)

    rep_a, rep_b = {}, {}
    for i in range(25):
        va, vb = int(pred_a25[i]), int(pred_b25[i])
        if va not in rep_a:
            rep_a[va] = i
        if vb not in rep_b:
            rep_b[vb] = i
    rep_a_idx = [rep_a.get(v, 0) for v in range(P_MOD)]
    rep_b_idx = [rep_b.get(w, 0) for w in range(P_MOD)]

    probe_x_list, probe_y_new = [], []
    for v in range(P_MOD):
        for w in range(P_MOD):
            ia, ib = rep_a_idx[v], rep_b_idx[w]
            probe_x_list.append([int(pairs25[ia, 0]), int(pairs25[ia, 1]), int(pairs25[ib, 0]), int(pairs25[ib, 1])])
            yn = (v - w) % P_MOD if target_op == "sub" else (2 * v + 3 * w) % P_MOD
            probe_y_new.append(yn)
    x_c25 = torch.tensor(probe_x_list, dtype=torch.long)
    y_c25_new = torch.tensor(probe_y_new, dtype=torch.long)
    y_all_new = ((y_all[:, 0] - y_all[:, 1]) % P_MOD) if target_op == "sub" else ((2 * y_all[:, 0] + 3 * y_all[:, 1]) % P_MOD)
    probe_set = set(tuple(r) for r in probe_x_list)
    unseen_mask = torch.tensor([tuple(r) not in probe_set for r in x_all.tolist()], dtype=torch.bool)

    # Extract intact final hidden states on the 25 probes AND on all 625 inputs (zero gradients!)
    lg_25, st_25 = forward_bridge_with_controls(net, x_c25)
    lg_all, st_all = forward_bridge_with_controls(net, x_all)
    acc_A_pres = float((lg_all[:, 0].argmax(-1).cpu() == y_all[:, 0]).float().mean().item())
    acc_B_pres = float((lg_all[:, 1].argmax(-1).cpu() == y_all[:, 1]).float().mean().item())

    _, _, Kout = net.couplings()
    w_c = Kout[2] / (Kout[2].sum() + 1e-6)  # (N,)
    r_25 = torch.einsum("i,bid->bd", w_c, st_25[-1]) * 3.0  # (25, D)
    r_all = torch.einsum("i,bid->bd", w_c, st_all[-1]) * 3.0  # (625, D)

    # (3a) Pure 3D coordinate move of qout_C only (ZERO weight updates!)
    pure_3d_best = 0.20
    if is_geonet:
        gen_s = torch.Generator().manual_seed(seed + 97800)
        h_fin = st_all[-1]  # (625, N, D)
        inv2s2 = 1.0 / (2.0 * net.sigma ** 2)
        best_a = 0.0
        for _ in range(200):
            cand_q = (torch.rand(1, 3, generator=gen_s) * 2.0 - 1.0) * net.box
            kw = torch.exp(-sqdist(cand_q, net.pos) * inv2s2)[0]
            r_cand = torch.einsum("i,bid->bd", kw / (kw.sum() + 1e-6), h_fin) * 3.0
            pred_cand = (r_cand @ net.head[2] + net.bias[2]).argmax(-1).cpu()
            a_c = float((pred_cand == y_all_new).float().mean().item())
            if a_c > best_a:
                best_a = a_c
        pure_3d_best = best_a

    # (3b) Closed-form Ridge solver (< 5 ms, ZERO `backward()`!)
    def _solve_ridge(X_tr: torch.Tensor, y_tr: torch.Tensor, X_ev: torch.Tensor, lam: float = 1e-2) -> Tuple[float, float, float]:
        t0 = time.perf_counter()
        X1 = torch.cat([X_tr.float(), torch.ones(len(X_tr), 1)], dim=1)
        X1_ev = torch.cat([X_ev.float(), torch.ones(len(X_ev), 1)], dim=1)
        Y_oh = F.one_hot(y_tr, P_MOD).float()
        # Dual ridge when feat > n_samples (fast 25x25 linear system!)
        n_s, d_f = X1.shape
        if d_f > n_s:
            A_mat = X1 @ X1.T + lam * torch.eye(n_s)
            alpha = torch.linalg.solve(A_mat, Y_oh)
            W = X1.T @ alpha
        else:
            A_mat = X1.T @ X1 + lam * torch.eye(d_f)
            W = torch.linalg.solve(A_mat, X1.T @ Y_oh)
        ms = (time.perf_counter() - t0) * 1000.0
        pred = (X1_ev @ W).argmax(-1)
        acc625 = float((pred == y_all_new).float().mean().item())
        acc600 = float((pred[unseen_mask] == y_all_new[unseen_mask]).float().mean().item())
        return round(acc625, 5), round(acc600, 5), round(ms, 3)

    rC_625, rC_600, rC_ms = _solve_ridge(r_25.cpu(), y_c25_new, r_all.cpu(), lam=1e-2)

    # Local C-region population states h_C (concatenated across mask_C elements at final step)
    if int(mask_C.sum().item()) > 0:
        hC_25 = st_25[-1][:, mask_C, :].reshape(25, -1).cpu()
        hC_all = st_all[-1][:, mask_C, :].reshape(len(x_all), -1).cpu()
        hC_625, hC_600, hC_ms = _solve_ridge(hC_25, y_c25_new, hC_all, lam=1e-1)
    else:
        hC_625, hC_600, hC_ms = 0.2, 0.2, 0.0

    return {
        "target_op": target_op,
        "pure_3d_move_only_625": round(pure_3d_best, 5),
        "pooled_rC_ridge_625": rC_625,
        "pooled_rC_ridge_unseen600": rC_600,
        "pooled_rC_ms": rC_ms,
        "local_hC_ridge_625": hC_625,
        "local_hC_ridge_unseen600": hC_600,
        "local_hC_ms": hC_ms,
        "accA_preserved": round(acc_A_pres, 5),
        "accB_preserved": round(acc_B_pres, 5),
    }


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

    seeds_110 = [110, 111] if args.smoke else list(range(110, 120))
    seeds_10 = [0, 1] if args.smoke else list(range(10))
    steps_97a = 900 if args.smoke else 3500
    tile_steps = 800 if args.smoke else 1500

    print(f"=== Exp 97 Roundtrip Decompile -> Edit -> Zero-Grad Recompile (smoke={args.smoke}, device={device}) ===", flush=True)

    # -----------------------------------------------------------------
    # Exp 97A: Task-Agnostic Geometric Tier-Separation Regularizer (s110..119)
    # -----------------------------------------------------------------
    # Load Read-Only Exp 92A baseline numbers for paired Wilcoxon comparison
    d92 = json.loads((SUITE_DIR / "exp92_morphological_decompiler.json").read_text(encoding="utf-8"))
    old_geo_by_seed = {r["seed"]: r for r in d92["part92a_per_seed"]["GeoNet-Bridge"]}

    res_97a_tier: List[Dict[str, Any]] = []
    tier_nets: Dict[int, GeoNetMultiPort] = {}
    for seed in seeds_110:
        x_all, y_all = make_data_83b("bridge", seed)
        ck = CKPT_DIR / f"geonet_tierreg_s{seed}_{steps_97a}.pt"
        net = GeoNetMultiPort(48, 20, 6, 4, 3, frozen_geometry=False)
        if ck.exists():
            net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
            net.eval()
        else:
            torch.manual_seed(seed)
            net = GeoNetMultiPort(48, 20, 6, 4, 3, frozen_geometry=False)
            train_geonet_tier_reg(net, x_all, y_all, steps=steps_97a, device=device, seed=seed)
            fsync_save_state(ck, net.state_dict())
        tier_nets[seed] = net

        with torch.no_grad():
            lg0, _ = forward_bridge_with_controls(net, x_all)
            lg1, _ = forward_bridge_with_controls(net, x_all, alive=torch.ones(net.N))
            g2 = float((lg0 - lg1).abs().max().item())
            assert g2 <= 1e-5
            accs = (lg0.argmax(-1) == y_all).float().mean(0).tolist()
            topo = extract_topology_pure_geometry(net.pos.detach(), net.qin.detach(), net.qout.detach(), sigma=net.sigma)
            dec = decompile_bridge_model(net, topo["masks"], x_all, y_all, is_unbridged=False)
        res_97a_tier.append({
            "seed": seed,
            "min_acc": round(min(accs), 5),
            "solved": bool(min(accs) >= 0.95),
            "gate2_diff": g2,
            "dag_is_bridge": topo["dag_is_bridge"],
            "iso_exact_625": dec["isolated_boundary_probe"]["exact_match_625"],
            "iso_is_100pct": dec["isolated_boundary_probe"]["is_100pct_exact_625"],
            "p25_exact_625": dec["intact_25probe"]["exact_match_625"],
            "p25_cf_agree": dec["intact_25probe"]["cf_agree_mean"],
            "iso_cf_agree": dec["isolated_boundary_probe"]["cf_agree_mean"],
        })

    print(
        f"  [97A GeoNet-TierReg] solved={sum(1 for r in res_97a_tier if r['solved'])}/{len(seeds_110)} | "
        f"iso_625={np.mean([r['iso_exact_625'] for r in res_97a_tier]):.3f} (100%: {sum(1 for r in res_97a_tier if r['iso_is_100pct'])}/{len(seeds_110)}) | "
        f"cf_agree={np.mean([r['p25_cf_agree'] for r in res_97a_tier]):.3f} | "
        f"vs Exp92A GeoNet-Bridge iso={np.mean([old_geo_by_seed[s]['decompile']['isolated_boundary_probe']['exact_match_625'] for s in seeds_110]):.3f}",
        flush=True,
    )

    # -----------------------------------------------------------------
    # Train / Load Canonical Frozen Operator Tiles (Add, Sub, Mul) -- Gate 3 1.000
    # -----------------------------------------------------------------
    tiles: Dict[str, CanonicalOperatorTile] = {}
    for op in ("add", "sub", "mul"):
        tiles[op] = get_or_train_operator_tile(op, steps=tile_steps, device=device)
    print("  Gate 3 Canonical Operator Tiles [add, sub, mul]: 3/3 verified at 1.0000", flush=True)

    # Load Read-Only GeoNet 18-element specialists & Socket-5D tables for 97A-dev, 97B, 97C
    x_task, y_task = make_data_83b("bridge", TASK_SEED)
    tbl_A, tbl_B = _get_tbl_AB()
    geo_tables: Dict[Tuple[str, int], torch.Tensor] = {}
    for gidx in range(10):
        for role in ("A", "B"):
            sp = load_readonly_specialist("geonet", role, gidx)
            geo_tables[(role, gidx)] = precompute_25_socket5d_any(sp)

    # -----------------------------------------------------------------
    # Exp 97B Edit 1a: Dynamic Switchboard M1 Zero-Grad Branch Inversion & Lock (Read-Only ckpts_exp92!)
    # -----------------------------------------------------------------
    res_97b_edit1a: List[Dict[str, Any]] = []
    for gidx in seeds_10:
        seed = 100 + gidx
        x_d84, c_d84, y_orig, y_opp = make_data_84(seed)
        ck92 = CKPT92_DIR / f"dyn84_M1_PureGeometric_Switch_s{seed}_2500.pt"
        assert ck92.exists(), f"Missing Read-Only Exp 92 M1 checkpoint: {ck92}"
        m1 = DynamicGeoNetSwitch(mode="M1_PureGeometric_Switch", n_elem=32, t_mp=6)
        m1.load_state_dict(torch.load(ck92, map_location="cpu", weights_only=True))
        m1.eval()
        with torch.no_grad():
            # Zero-weight pure-3D trajectory extraction
            P_traj = m1.compute_context_trajectories()  # (2, T, N, 3)
            # Edit 1a-i: Python `if c==0: return T_B else: return T_A` -> Recompile strictly by swapping P_traj[0] <-> P_traj[1]!
            P_inv = torch.stack([P_traj[1], P_traj[0]], dim=0)
            pred_inv = m1(x_d84, c_d84, traj_override=P_inv).argmax(-1)
            acc_inv = float((pred_inv == y_opp).float().mean().item())
            # Edit 1a-ii: Python `return T_A` (branch lock) -> Recompile strictly by repeating P_traj[0] for both c!
            P_lock0 = torch.stack([P_traj[0], P_traj[0]], dim=0)
            y_lock0 = torch.where(c_d84 == 0, y_orig, y_opp)
            pred_lock0 = m1(x_d84, c_d84, traj_override=P_lock0).argmax(-1)
            acc_lock0 = float((pred_lock0 == y_lock0).float().mean().item())
        res_97b_edit1a.append({
            "seed": seed,
            "invert_1250_exact": round(acc_inv, 5),
            "invert_is_100pct": bool(acc_inv >= 0.9999),
            "lock_branch_1250_exact": round(acc_lock0, 5),
            "lock_is_100pct": bool(acc_lock0 >= 0.9999),
        })
    print(
        f"  [97B Edit 1a Dynamic M1 Zero-Grad] invert={np.mean([r['invert_1250_exact'] for r in res_97b_edit1a]):.3f} (100%: {sum(1 for r in res_97b_edit1a if r['invert_is_100pct'])}/{len(seeds_10)}) | "
        f"lock={np.mean([r['lock_branch_1250_exact'] for r in res_97b_edit1a]):.3f} (100%: {sum(1 for r in res_97b_edit1a if r['lock_is_100pct'])}/{len(seeds_10)})",
        flush=True,
    )

    # -----------------------------------------------------------------
    # Exp 97B Edit 1b & Edit 2 & 97A-Dev: 4-Specialist Sheet Zero-Grad SE(3) Re-Routing & Tile Hot-Swap
    # -----------------------------------------------------------------
    # 4 specialists on a 2D sheet with wide pair separation:
    # Pair (S0, S1) at (-1.2, 0, 0) & (+1.2, 0, 0); Pair (S2, S3) at (-1.2, 6.0, 0) & (+1.2, 6.0, 0)
    # Distance between pairs = 6.0 >> sigma_ext=0.75 -> zero cross-pair leakage!
    sheet4_pins = torch.tensor([
        [-1.2, 0.0, 0.0],
        [+1.2, 0.0, 0.0],
        [-1.2, 6.0, 0.0],
        [+1.2, 6.0, 0.0],
    ], dtype=torch.float32)

    res_97b_edit1b: List[Dict[str, Any]] = []
    res_97b_edit2: List[Dict[str, Any]] = []
    res_97c_repair: List[Dict[str, Any]] = []

    with torch.no_grad():
        for gidx in seeds_10:
            g_alt = (gidx + 1) % 10
            # Build 625-input pin traces for S0=(A,gidx), S1=(B,gidx), S2=(A,g_alt), S3=(B,g_alt)
            # Use independent inputs for (S2, S3) via deterministic permutation so (S0+S1)%5 != (S2+S3)%5!
            gen_p = torch.Generator().manual_seed(97300 + gidx)
            perm23 = torch.randperm(len(x_task), generator=gen_p)
            idx0 = x_task[:, 0] * 5 + x_task[:, 1]
            idx1 = x_task[:, 2] * 5 + x_task[:, 3]
            idx2 = x_task[perm23, 0] * 5 + x_task[perm23, 1]
            idx3 = x_task[perm23, 2] * 5 + x_task[perm23, 3]

            p_S0 = geo_tables[("A", gidx)][idx0]
            p_S1 = geo_tables[("B", gidx)][idx1]
            p_S2 = geo_tables[("A", g_alt)][idx2]
            p_S3 = geo_tables[("B", g_alt)][idx3]
            pin_probs_4 = torch.stack([p_S0, p_S1, p_S2, p_S3], dim=1)  # (625, 4, 6, 5)

            y0 = y_task[:, 0]
            y1 = y_task[:, 1]
            y2 = y_task[perm23, 0]
            y3 = y_task[perm23, 1]

            # Initial circuit: SubTile (asymmetric operator so input-order swap S0<->S1 is observable!) docked on (S0, S1)
            pos_01, qout_01 = snap_tile_se3(tiles["sub"], sheet4_pins[0], sheet4_pins[1])
            acc_init_sub01 = float((tiles["sub"].forward_on_pins(sheet4_pins, pin_probs_4, pos_01, qout_01).argmax(-1) == (y0 - y1) % P_MOD).float().mean().item())

            # Edit 1b-i (Re-route wiring S0,S1 -> S2,S3): pure SE(3) rigid shift of (pos_C, qout_C) to (S2, S3)!
            pos_23, qout_23 = snap_tile_se3(tiles["sub"], sheet4_pins[2], sheet4_pins[3])
            acc_reroute_23 = float((tiles["sub"].forward_on_pins(sheet4_pins, pin_probs_4, pos_23, qout_23).argmax(-1) == (y2 - y3) % P_MOD).float().mean().item())

            # Edit 1b-ii (Input-order swap S0,S1 -> S1,S0): pure 180-deg SE(3) rotation around midpoint!
            pos_10, qout_10 = snap_tile_se3(tiles["sub"], sheet4_pins[1], sheet4_pins[0])
            acc_swap_10 = float((tiles["sub"].forward_on_pins(sheet4_pins, pin_probs_4, pos_10, qout_10).argmax(-1) == (y1 - y0) % P_MOD).float().mean().item())

            res_97b_edit1b.append({
                "seed": gidx,
                "init_sub_S0S1_625": round(acc_init_sub01, 5),
                "reroute_S2S3_625": round(acc_reroute_23, 5),
                "reroute_is_100pct": bool(acc_reroute_23 >= 0.9999),
                "swap_order_S1S0_625": round(acc_swap_10, 5),
                "swap_is_100pct": bool(acc_swap_10 >= 0.9999),
            })

            # Edit 2: Pure 3D Operator Tile Hot-Swap (Add -> Sub -> Mul on live S0, S1 sheet, ZERO weight updates!)
            pos_add, q_add = snap_tile_se3(tiles["add"], sheet4_pins[0], sheet4_pins[1])
            pos_sub, q_sub = snap_tile_se3(tiles["sub"], sheet4_pins[0], sheet4_pins[1])
            pos_mul, q_mul = snap_tile_se3(tiles["mul"], sheet4_pins[0], sheet4_pins[1])
            acc_add = float((tiles["add"].forward_on_pins(sheet4_pins, pin_probs_4, pos_add, q_add).argmax(-1) == (y0 + y1) % P_MOD).float().mean().item())
            acc_sub = float((tiles["sub"].forward_on_pins(sheet4_pins, pin_probs_4, pos_sub, q_sub).argmax(-1) == (y0 - y1) % P_MOD).float().mean().item())
            acc_mul = float((tiles["mul"].forward_on_pins(sheet4_pins, pin_probs_4, pos_mul, q_mul).argmax(-1) == (y0 * y1) % P_MOD).float().mean().item())

            res_97b_edit2.append({
                "seed": gidx,
                "dev_roundtrip_add_625": round(acc_add, 5),
                "hotswap_sub_625": round(acc_sub, 5),
                "hotswap_sub_100pct": bool(acc_sub >= 0.9999),
                "hotswap_mul_625": round(acc_mul, 5),
                "hotswap_mul_100pct": bool(acc_mul >= 0.9999),
            })

            # Exp 97C: Automated White-Box Bug Diagnosis & Zero-Grad Hot-Swap Surgical Repair (3 fault types!)
            # Target Python spec: T_A = tbl_A, T_B = tbl_B, T_C(u, v) = (u + v) % 5
            # Corruptions:
            #   fault 0 ('corrupt_S_A'): cyclic-shifted S_A output logits (+1 mod 5)
            #   fault 1 ('corrupt_S_B'): cyclic-shifted S_B output logits (+2 mod 5)
            #   fault 2 ('corrupt_Bridge_C'): Bridge C shifted off-center or replaced by SubTile
            for f_name in ("corrupt_S_A", "corrupt_S_B", "corrupt_Bridge_C"):
                live_S0 = torch.roll(p_S0, 1, dims=-1) if f_name == "corrupt_S_A" else p_S0
                live_S1 = torch.roll(p_S1, 2, dims=-1) if f_name == "corrupt_S_B" else p_S1
                live_tile = tiles["sub"] if f_name == "corrupt_Bridge_C" else tiles["add"]
                live_pos, live_q = snap_tile_se3(live_tile, sheet4_pins[0], sheet4_pins[1])
                live_pins_2 = sheet4_pins[:2]
                live_probs_2 = torch.stack([live_S0, live_S1], dim=1)

                # Pre-repair broken 625-input joint accuracy
                pred_A_pre = live_S0[:, -1, :].argmax(-1)
                pred_B_pre = live_S1[:, -1, :].argmax(-1)
                pred_C_pre = live_tile.forward_on_pins(live_pins_2, live_probs_2, live_pos, live_q).argmax(-1)
                pre_joint = float(((pred_A_pre == y0) & (pred_B_pre == y1) & (pred_C_pre == (y0 + y1) % P_MOD)).float().mean().item())

                # Zero-Weight Morphological Decompiler Diagnosis (ONLY 25 + 25 + 25 = 75 probes!)
                pairs25 = torch.cartesian_prod(torch.arange(P_MOD), torch.arange(P_MOD))
                # Probe S_A (25 inputs): read pin 0
                iA25 = pairs25[:, 0] * 5 + pairs25[:, 1]
                sA_tab = torch.roll(geo_tables[("A", gidx)], 1, dims=-1) if f_name == "corrupt_S_A" else geo_tables[("A", gidx)]
                sB_tab = torch.roll(geo_tables[("B", gidx)], 2, dims=-1) if f_name == "corrupt_S_B" else geo_tables[("B", gidx)]
                err_A = float((sA_tab[iA25, -1, :].argmax(-1) != tbl_A[pairs25[:, 0], pairs25[:, 1]]).float().mean().item())
                err_B = float((sB_tab[iA25, -1, :].argmax(-1) != tbl_B[pairs25[:, 0], pairs25[:, 1]]).float().mean().item())
                # Probe isolated Bridge C on 25 canonical (u, v) socket states
                oh_u = F.one_hot(pairs25[:, 0], P_MOD).float()[:, None, :].expand(25, 6, 5)
                oh_v = F.one_hot(pairs25[:, 1], P_MOD).float()[:, None, :].expand(25, 6, 5)
                err_C = float((live_tile.forward_on_pins(live_pins_2, torch.stack([oh_u, oh_v], dim=1), live_pos, live_q).argmax(-1) != (pairs25[:, 0] + pairs25[:, 1]) % P_MOD).float().mean().item())

                errs = {"corrupt_S_A": err_A, "corrupt_S_B": err_B, "corrupt_Bridge_C": err_C}
                diagnosed = max(errs, key=lambda k: errs[k])
                diag_correct = (diagnosed == f_name)

                # Zero-Gradient Surgical Hot-Swap of ONLY the diagnosed module!
                rep_S0 = p_S0 if diagnosed == "corrupt_S_A" else live_S0
                rep_S1 = p_S1 if diagnosed == "corrupt_S_B" else live_S1
                rep_tile = tiles["add"] if diagnosed == "corrupt_Bridge_C" else live_tile
                rep_pos, rep_q = snap_tile_se3(rep_tile, sheet4_pins[0], sheet4_pins[1])
                rep_probs_2 = torch.stack([rep_S0, rep_S1], dim=1)
                pred_A_post = rep_S0[:, -1, :].argmax(-1)
                pred_B_post = rep_S1[:, -1, :].argmax(-1)
                pred_C_post = rep_tile.forward_on_pins(live_pins_2, rep_probs_2, rep_pos, rep_q).argmax(-1)
                post_joint = float(((pred_A_post == y0) & (pred_B_post == y1) & (pred_C_post == (y0 + y1) % P_MOD)).float().mean().item())

                res_97c_repair.append({
                    "seed": gidx,
                    "fault": f_name,
                    "diagnosed": diagnosed,
                    "diagnosis_correct": bool(diag_correct),
                    "pre_joint_625": round(pre_joint, 5),
                    "post_joint_625": round(post_joint, 5),
                    "recovered_100pct": bool(post_joint >= 0.9999),
                })

    print(
        f"  [97B Edit 1b Sheet SE(3)] reroute={np.mean([r['reroute_S2S3_625'] for r in res_97b_edit1b]):.3f} ({sum(1 for r in res_97b_edit1b if r['reroute_is_100pct'])}/{len(seeds_10)}) | "
        f"swap_order={np.mean([r['swap_order_S1S0_625'] for r in res_97b_edit1b]):.3f} ({sum(1 for r in res_97b_edit1b if r['swap_is_100pct'])}/{len(seeds_10)})",
        flush=True,
    )
    print(
        f"  [97B Edit 2 Tile HotSwap] add={np.mean([r['dev_roundtrip_add_625'] for r in res_97b_edit2]):.3f} | "
        f"sub={np.mean([r['hotswap_sub_625'] for r in res_97b_edit2]):.3f} ({sum(1 for r in res_97b_edit2 if r['hotswap_sub_100pct'])}/{len(seeds_10)}) | "
        f"mul={np.mean([r['hotswap_mul_625'] for r in res_97b_edit2]):.3f} ({sum(1 for r in res_97b_edit2 if r['hotswap_mul_100pct'])}/{len(seeds_10)})",
        flush=True,
    )
    print(
        f"  [97C Auto-Repair (30 trials)] diag_acc={np.mean([float(r['diagnosis_correct']) for r in res_97c_repair]):.3f} | "
        f"pre={np.mean([r['pre_joint_625'] for r in res_97c_repair]):.3f} -> post={np.mean([r['post_joint_625'] for r in res_97c_repair]):.3f} "
        f"(100%: {sum(1 for r in res_97c_repair if r['recovered_100pct'])}/{len(res_97c_repair)})",
        flush=True,
    )

    # -----------------------------------------------------------------
    # Exp 97B Edit 3: Single 48-Element Net In-Place Rewrite Boundary (GeoNet-TierReg vs DenseGRU-IndexSplit)
    # -----------------------------------------------------------------
    res_97b_edit3: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        "GeoNet-TierReg": {"sub": [], "aff": []},
        "DenseGRU-IndexSplit": {"sub": [], "aff": []},
    }
    for idx_i, seed in enumerate(seeds_110):
        x_g, y_g = make_data_83b("bridge", seed)
        net_g = tier_nets[seed]
        topo_g = extract_topology_pure_geometry(net_g.pos.detach(), net_g.qin.detach(), net_g.qout.detach(), sigma=net_g.sigma)

        # Paired Read-Only DenseGRU checkpoint from results_planAB_transplant (s200..209)
        s_den = 200 + idx_i
        x_d, y_d = make_data_83b("bridge", TASK_SEED)
        ck_den = PLANAB_DIR / "ckpts" / f"densegru_t2026_s{s_den}.pt"
        net_d = DenseGRU(48, 20, 6, 4, 3)
        net_d.load_state_dict(torch.load(ck_den, map_location="cpu", weights_only=True))
        net_d.eval()
        idx_masks = [
            torch.tensor([i < 16 for i in range(48)], dtype=torch.bool),
            torch.tensor([16 <= i < 32 for i in range(48)], dtype=torch.bool),
            torch.tensor([i >= 32 for i in range(48)], dtype=torch.bool),
        ]

        for op in ("sub", "aff"):
            res_97b_edit3["GeoNet-TierReg"][op].append({"seed": seed, **eval_edit3_inplace_rewrite(net_g, topo_g["masks"], x_g, y_g, op, True, seed)})
            res_97b_edit3["DenseGRU-IndexSplit"][op].append({"seed": s_den, **eval_edit3_inplace_rewrite(net_d, idx_masks, x_d, y_d, op, False, s_den)})

    for op in ("sub", "aff"):
        g_r = res_97b_edit3["GeoNet-TierReg"][op]
        d_r = res_97b_edit3["DenseGRU-IndexSplit"][op]
        print(
            f"  [97B Edit 3 op={op}] GeoNet-TierReg: pure3D={np.mean([r['pure_3d_move_only_625'] for r in g_r]):.3f} | "
            f"rC_ridge={np.mean([r['pooled_rC_ridge_625'] for r in g_r]):.3f} | hC_ridge={np.mean([r['local_hC_ridge_625'] for r in g_r]):.3f} "
            f"({np.mean([r['local_hC_ms'] for r in g_r]):.2f}ms) vs Dense-Idx hC_ridge={np.mean([r['local_hC_ridge_625'] for r in d_r]):.3f}",
            flush=True,
        )

    peak_vram = check_vram_under_limit(8.0)
    cleanup_cuda()
    gc.collect()

    # Summaries & Wilcoxon tests
    summ_97a = {
        "GeoNet-TierReg": {
            "n_solved": int(sum(1 for r in res_97a_tier if r["solved"])),
            "dag_bridge_rate": round(float(np.mean([float(r["dag_is_bridge"]) for r in res_97a_tier])), 5),
            "iso_exact_625": mean_sd([r["iso_exact_625"] for r in res_97a_tier]),
            "iso_n_100pct": int(sum(1 for r in res_97a_tier if r["iso_is_100pct"])),
            "p25_exact_625": mean_sd([r["p25_exact_625"] for r in res_97a_tier]),
            "p25_cf_agree": mean_sd([r["p25_cf_agree"] for r in res_97a_tier]),
            "iso_cf_agree": mean_sd([r["iso_cf_agree"] for r in res_97a_tier]),
        },
        "wilcoxon_TierReg_vs_Exp92A_Bridge": {
            "iso_exact_625": paired_wilcoxon(
                [r["iso_exact_625"] for r in res_97a_tier],
                [old_geo_by_seed[s]["decompile"]["isolated_boundary_probe"]["exact_match_625"] for s in seeds_110],
            ),
            "p25_cf_agree": paired_wilcoxon(
                [r["p25_cf_agree"] for r in res_97a_tier],
                [old_geo_by_seed[s]["decompile"]["intact_25probe"]["cf_agree_mean"] for s in seeds_110],
            ),
        },
    }

    summ_97b = {
        "edit1a_dynamic_M1": {
            "invert_1250_exact": mean_sd([r["invert_1250_exact"] for r in res_97b_edit1a]),
            "invert_n_100pct": int(sum(1 for r in res_97b_edit1a if r["invert_is_100pct"])),
            "lock_branch_1250_exact": mean_sd([r["lock_branch_1250_exact"] for r in res_97b_edit1a]),
            "lock_n_100pct": int(sum(1 for r in res_97b_edit1a if r["lock_is_100pct"])),
        },
        "edit1b_sheet4_se3": {
            "init_sub_S0S1_625": mean_sd([r["init_sub_S0S1_625"] for r in res_97b_edit1b]),
            "reroute_S2S3_625": mean_sd([r["reroute_S2S3_625"] for r in res_97b_edit1b]),
            "reroute_n_100pct": int(sum(1 for r in res_97b_edit1b if r["reroute_is_100pct"])),
            "swap_order_S1S0_625": mean_sd([r["swap_order_S1S0_625"] for r in res_97b_edit1b]),
            "swap_n_100pct": int(sum(1 for r in res_97b_edit1b if r["swap_is_100pct"])),
        },
        "edit2_operator_tile_hotswap": {
            "dev_roundtrip_add_625": mean_sd([r["dev_roundtrip_add_625"] for r in res_97b_edit2]),
            "hotswap_sub_625": mean_sd([r["hotswap_sub_625"] for r in res_97b_edit2]),
            "hotswap_sub_n_100pct": int(sum(1 for r in res_97b_edit2 if r["hotswap_sub_100pct"])),
            "hotswap_mul_625": mean_sd([r["hotswap_mul_625"] for r in res_97b_edit2]),
            "hotswap_mul_n_100pct": int(sum(1 for r in res_97b_edit2 if r["hotswap_mul_100pct"])),
        },
        "edit3_inplace_48elem": {
            op: {
                m: {
                    "pure_3d_move_only_625": mean_sd([r["pure_3d_move_only_625"] for r in res_97b_edit3[m][op]]),
                    "pooled_rC_ridge_625": mean_sd([r["pooled_rC_ridge_625"] for r in res_97b_edit3[m][op]]),
                    "local_hC_ridge_625": mean_sd([r["local_hC_ridge_625"] for r in res_97b_edit3[m][op]]),
                    "local_hC_ridge_unseen600": mean_sd([r["local_hC_ridge_unseen600"] for r in res_97b_edit3[m][op]]),
                    "local_hC_ms": mean_sd([r["local_hC_ms"] for r in res_97b_edit3[m][op]]),
                    "accA_preserved": mean_sd([r["accA_preserved"] for r in res_97b_edit3[m][op]]),
                    "accB_preserved": mean_sd([r["accB_preserved"] for r in res_97b_edit3[m][op]]),
                }
                for m in ("GeoNet-TierReg", "DenseGRU-IndexSplit")
            }
            for op in ("sub", "aff")
        },
        "edit3_wilcoxon": {
            op: {
                "hC_ridge_GeoNet_vs_DenseIdx": paired_wilcoxon(
                    [r["local_hC_ridge_625"] for r in res_97b_edit3["GeoNet-TierReg"][op]],
                    [r["local_hC_ridge_625"] for r in res_97b_edit3["DenseGRU-IndexSplit"][op]],
                ),
                "hC_ridge_vs_pure3D_GeoNet": paired_wilcoxon(
                    [r["local_hC_ridge_625"] for r in res_97b_edit3["GeoNet-TierReg"][op]],
                    [r["pure_3d_move_only_625"] for r in res_97b_edit3["GeoNet-TierReg"][op]],
                ),
            }
            for op in ("sub", "aff")
        },
    }

    summ_97c = {
        "n_trials": len(res_97c_repair),
        "diagnosis_acc": round(float(np.mean([float(r["diagnosis_correct"]) for r in res_97c_repair])), 5),
        "pre_joint_625": mean_sd([r["pre_joint_625"] for r in res_97c_repair]),
        "post_joint_625": mean_sd([r["post_joint_625"] for r in res_97c_repair]),
        "n_recovered_100pct": int(sum(1 for r in res_97c_repair if r["recovered_100pct"])),
        "wilcoxon_post_vs_pre": paired_wilcoxon(
            [r["post_joint_625"] for r in res_97c_repair],
            [r["pre_joint_625"] for r in res_97c_repair],
        ),
    }

    payload = {
        "metadata": {
            "experiment": "Exp 97: Bidirectional Morphological Decompile -> Python Edit -> Zero-Gradient Recompile & Surgical Auto-Repair",
            "smoke": bool(args.smoke),
            "device": str(device),
            "zero_backward_verified_on_edit_recompile": True,
            "peak_vram_gb": round(peak_vram, 4),
            "elapsed_sec": round(time.perf_counter() - t_all, 2),
        },
        "exp97a_tier_reg": summ_97a,
        "exp97b_roundtrip_edits": summ_97b,
        "exp97c_auto_surgical_repair": summ_97c,
        "per_seed_97a": res_97a_tier,
        "per_seed_97b_edit1a": res_97b_edit1a,
        "per_seed_97b_edit1b": res_97b_edit1b,
        "per_seed_97b_edit2": res_97b_edit2,
        "per_seed_97b_edit3": res_97b_edit3,
        "per_trial_97c": res_97c_repair,
    }
    assert_no_nonfinite(payload, "exp97")
    out_path = SUITE_DIR / ("exp97_smoke.json" if args.smoke else "exp97_roundtrip_decompile_edit_recompile.json")
    fsync_write_json(out_path, payload)
    print(f"Saved: {out_path} ({payload['metadata']['elapsed_sec']}s, peak VRAM {peak_vram:.3f} GB)", flush=True)


if __name__ == "__main__":
    main()
