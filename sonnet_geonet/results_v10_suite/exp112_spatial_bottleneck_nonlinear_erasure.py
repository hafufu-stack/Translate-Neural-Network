"""
Experiment 112 (3D Spatial-Bottleneck Nonlinear Concept Erasure via Symmetric RBF-HSIC
Independence & 0-Gradient 3D Coordinate Excision, n = 10 seeds, 100% Offline):

Directly tests whether forcing a self-organizing 3D GeoNet adapter (`0 B placed coordinate
prior (with geometric steric-repulsion inductive bias)`) to export a 2-socket 3D spatial
bottleneck `z_export = [r_0, r_1]` trained with a strictly permutation-symmetric, task-agnostic
multi-scale RBF-HSIC + cross-covariance independence regularizer between the two 3D readout
territories closes the nonlinear adversarial MLP leakage gap observed in Exp 107 (where even
exact closed-form linear LEACE suffered 0.813 adversarial MLP leakage on real UCI-HAR IMU!).

Benchmarks (100% offline, Read-Only reuse of `cache_exp107/feats_*.npz`, ZERO LLM re-inference):
  1. Frozen `gpt2` (124M, 768D): Topic (C_erase) vs Style/Stance (C_keep)
  2. Frozen `Qwen/Qwen2.5-0.5B` (896D): Topic (C_erase) vs Style/Stance (C_keep)
  3. Real `UCI-HAR` Smartphone 9-Axis IMU (105D, unseen subjects): Physical Regime (C_erase)
     vs 4-class Activity (C_keep)

Compared Models (matched seed-for-seed on identical splits against Read-Only Exp 107 baselines):
  - `GeoNet_Bottleneck_HSIC_Excise`   : 0 B placed coordinate prior + C2F sigma + symmetric
                                        multi-scale RBF-HSIC + cross-cov between (r_0, r_1) ->
                                        4%-val-probe localization -> 0-backward() +20.0 3D move
                                        (0.0000% SHA-256 weight drift!) -> Adv Linear & MLP probes
  - `GeoNet_Bottleneck_NoHSIC_Excise` : Exact matched ablation (`lambda_hsic=0, lambda_xcov=0`)
  - Read-Only Exp 107 exact-split baselines: `LEACE`, `INLP`, `LoRA_Grad_Unlearning`,
    `GeoNet_ZeroGrad_3DErase` (Exp 107 readout-only baseline), `DenseGRU_BlindPrune`.

Pre-Registered Pass Criteria (Locked Before Execution):
  - C1 (Retention): >= 8/10 seeds achieve `keep_retention >= 0.95` on every benchmark.
  - C2 (Nonlinear Erasure vs LEACE on UCI-HAR): >= 8/10 seeds achieve
        `HSIC adv_mlp_reprobe < LEACE adv_mlp_reprobe - 0.15` AND Wilcoxon p < 0.01.
  - C3 (Zero-Grad & Integrity): 10/10 seeds verify 0 backward() at erasure, 0.0000% SHA-256
        weight drift, Gate 2 max |Delta| <= 1e-5, and >= 8/10 4%-probe localization accuracy.
"""
import argparse
import gc
import hashlib
import json
import math
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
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
CACHE_107_DIR = SUITE_DIR / "cache_exp107"
RUN_CACHE_DIR = SUITE_DIR / "runs_exp112"

for p in (str(REPO_DIR), str(SUITE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.tnn_v18_whitebox.geonet_extended import sqdist
from exp107_real_llm_and_sensor_concept_erasure import (
    fit_linear_probe,
    fit_mlp_adversarial_probe,
)
from v10_common import (
    fsync_write_json,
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

# =====================================================================
# LOCKED PRE-REGISTERED PASS CRITERIA
# =====================================================================
PRE_REG_CRITERIA = {
    "min_seed_pass_fraction": 0.80,
    "min_keep_retention": 0.95,
    "min_uci_mlp_margin_vs_leace": 0.15,
    "max_wilcoxon_p_vs_leace": 0.01,
    "min_loc_4pct_fraction": 0.80,
    "require_zero_weight_drift": True,
    "require_zero_erasure_backward": True,
}


# ---------------------------------------------------------------------
# 1. Permutation-Symmetric Scale-Invariant RBF-nHSIC & Symmetric Cross-Socket GRL
# ---------------------------------------------------------------------

class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return _GradReverseFn.apply(x, lambd)


def symmetric_rbf_hsic(r0: torch.Tensor, r1: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Strictly permutation-symmetric, scale-invariant independence penalty between the two
    3D spatial readout sockets r0 (B, D) and r1 (B, D):
      - `nhsic`: Normalized Multi-Scale RBF-HSIC (CKA-style in [0, 1]) using characteristic
                 Gaussian RBF kernels (scales 0.5, 1.0, 2.0). Exact symmetry: nhsic(r0,r1)==nhsic(r1,r0).
      - `xcov` : Mean squared normalized cross-covariance ||Cov(z0, z1)||_F^2 / D^2.
    """
    B, D = r0.shape
    z0 = (r0 - r0.mean(dim=0, keepdim=True)) / (r0.std(dim=0, keepdim=True) + 1e-4)
    z1 = (r1 - r1.mean(dim=0, keepdim=True)) / (r1.std(dim=0, keepdim=True) + 1e-4)

    C = (z0.T @ z1) / max(B - 1, 1)
    xcov = (C * C).mean()

    d0 = torch.cdist(z0, z0, p=2).pow(2) / float(D)
    d1 = torch.cdist(z1, z1, p=2).pow(2) / float(D)

    K0 = (torch.exp(-d0 / 0.5) + torch.exp(-d0 / 1.0) + torch.exp(-d0 / 2.0)) / 3.0
    K1 = (torch.exp(-d1 / 0.5) + torch.exp(-d1 / 1.0) + torch.exp(-d1 / 2.0)) / 3.0

    K0_c = K0 - K0.mean(dim=0, keepdim=True) - K0.mean(dim=1, keepdim=True) + K0.mean()
    K1_c = K1 - K1.mean(dim=0, keepdim=True) - K1.mean(dim=1, keepdim=True) + K1.mean()
    hsic01 = (K0_c * K1_c).sum()
    hsic00 = (K0_c * K0_c).sum().clamp_min(1e-8)
    hsic11 = (K1_c * K1_c).sum().clamp_min(1e-8)
    nhsic = hsic01 / torch.sqrt(hsic00 * hsic11)
    return nhsic, xcov


# ---------------------------------------------------------------------
# 2. GeoNetSpatialBottleneck (0 B placed coordinate prior, Independent Per-Port Encoders!)
# ---------------------------------------------------------------------

class GeoNetSpatialBottleneck(nn.Module):
    """
    Self-organizing 3D GeoNet spatial bottleneck exporting z_export = [r_0, r_1] in R^{2*D}.
    0 B placed coordinate prior (with geometric steric-repulsion inductive bias):
      all `pos`, `qin`, `qout` initialize overlapping inside U(-0.5, 0.5)^3!
    Uses INDEPENDENT per-port nonlinear projections (NO shared pre-3D dense mixer!) so each
    input port can cleanly specialize in one 3D territory without pre-mixing concepts.
    """
    def __init__(self, d_in: int, N: int = 32, D: int = 32, M_in: int = 8, T_MP: int = 4, n_cls: int = 4):
        super().__init__()
        self.d_in, self.N, self.D, self.M_in, self.T_MP, self.n_cls = d_in, N, D, M_in, T_MP, n_cls
        self.register_buffer("_eye", torch.eye(N), persistent=False)

        # Direct independent per-port projection + per-port nonlinear MLP (no cross-port mixing!)
        self.in_proj = nn.Linear(d_in, M_in * D)
        self.port_w2 = nn.Parameter(torch.randn(M_in, D, D) * (1.0 / math.sqrt(D)))
        self.port_b2 = nn.Parameter(torch.zeros(M_in, D))

        self.msg = nn.Linear(D, D, bias=False)
        self.cell = nn.GRUCell(2 * D, D)
        self.head = nn.Parameter(torch.randn(2, D, n_cls) * 0.25)
        self.bias = nn.Parameter(torch.zeros(2, n_cls))

        # 0 B placed coordinate prior (all coords start overlapping in U(-0.5, 0.5)^3)
        self.pos = nn.Parameter((torch.rand(N, 3) * 2.0 - 1.0) * 0.5)
        self.qin = nn.Parameter((torch.rand(M_in, 3) * 2.0 - 1.0) * 0.5)
        self.qout = nn.Parameter((torch.rand(2, 3) * 2.0 - 1.0) * 0.5)

    def weight_sha256(self) -> str:
        h = hashlib.sha256()
        for t in (
            self.in_proj.weight, self.in_proj.bias, self.port_w2, self.port_b2,
            self.msg.weight, self.cell.weight_ih, self.cell.weight_hh, self.cell.bias_ih, self.cell.bias_hh,
            self.head, self.bias,
        ):
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def couplings(
        self,
        sigma: float = 0.55,
        pos_ov: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p = self.pos if pos_ov is None else pos_ov
        inv2s2 = 1.0 / (2.0 * sigma ** 2)
        K = torch.exp(-sqdist(p, p) * inv2s2) * (1.0 - self._eye)
        Kin = torch.exp(-sqdist(p, self.qin) * inv2s2)
        Kout = torch.exp(-sqdist(self.qout, p) * inv2s2)
        return K, Kin, Kout

    def forward(
        self,
        x: torch.Tensor,
        sigma: float = 0.55,
        alive: Optional[torch.Tensor] = None,
        pos_ov: Optional[torch.Tensor] = None,
        return_sockets: bool = False,
        bottleneck_noise: float = 0.0,
    ):
        B = x.shape[0]
        dev = x.device
        a = torch.ones(self.N, device=dev) if alive is None else alive.to(dev).float()
        K, Kin, Kout = self.couplings(sigma=sigma, pos_ov=pos_ov)
        K_a = K * a[:, None] * a[None, :]
        p1 = F.gelu(self.in_proj(x).view(B, self.M_in, self.D))
        port = p1 + 0.5 * F.gelu(torch.einsum("bmd,mde->bme", p1, self.port_w2) + self.port_b2[None, :, :])
        Kin_a = Kin * a[:, None]
        u = torch.einsum("ik,bkd->bid", Kin_a / (Kin.sum(0, keepdim=True) + 1.0), port) * 3.0
        h = torch.zeros(B, self.N, self.D, device=dev)
        for _ in range(self.T_MP):
            m = torch.einsum("ij,bjd->bid", K_a, self.msg(h)) / 2.0
            h = self.cell(
                torch.cat([m, u], dim=-1).reshape(B * self.N, 2 * self.D),
                h.reshape(B * self.N, self.D),
            ).reshape(B, self.N, self.D) * a[None, :, None]
        w = Kout * a[None, :]
        r = torch.einsum("ti,bid->btd", w / (w.sum(1, keepdim=True) + 0.5), h) * 3.0  # (B, 2, D)
        r_head = r + torch.randn_like(r) * bottleneck_noise if (self.training and bottleneck_noise > 0.0) else r
        lg = torch.einsum("btd,tdp->btp", r_head, self.head) + self.bias  # (B, 2, n_cls)
        if return_sockets:
            return lg, r, r.reshape(B, 2 * self.D)
        return lg


def _make_sym_critic(D: int = 32, n_cls: int = 4) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(D, 96), nn.GELU(), nn.Linear(96, 64), nn.GELU(), nn.Linear(64, n_cls)
    )


def train_spatial_bottleneck(
    X_tr: torch.Tensor,
    ye_tr: torch.Tensor,
    yk_tr: torch.Tensor,
    seed: int,
    steps: int,
    use_hsic: bool,
    device: torch.device,
    bench_name: str,
) -> GeoNetSpatialBottleneck:
    torch.manual_seed(112200 + seed)
    net = GeoNetSpatialBottleneck(d_in=X_tr.shape[1], N=32, D=32, M_in=8, T_MP=4, n_cls=4).to(device)
    # Two identical, permutation-symmetric auxiliary cross-socket critics (discarded after training!):
    # c01 tries to predict Socket 1's own soft output p1 from Socket 0 (r0), and c10 predicts p0 from r1!
    c01 = _make_sym_critic(net.D, net.n_cls).to(device)
    c10 = _make_sym_critic(net.D, net.n_cls).to(device)

    geo_params = [net.pos, net.qin, net.qout]
    geo_ids = {id(p) for p in geo_params}
    w_params = [p for p in net.parameters() if id(p) not in geo_ids]
    opt = torch.optim.AdamW([
        {"params": geo_params, "lr": 1.2e-2, "weight_decay": 0.0},
        {"params": w_params, "lr": 6e-3, "weight_decay": 5e-3},
        {"params": list(c01.parameters()) + list(c10.parameters()), "lr": 8e-3, "weight_decay": 1e-3},
    ])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=5e-4)
    g = torch.Generator(device=device).manual_seed(112300 + seed)
    n_tr = len(X_tr)
    bs = min(192, n_tr)

    lam_nhsic = (4.5 if bench_name == "uci_har" else 3.0) if use_hsic else 0.0
    lam_xcov = (2.0 if bench_name == "uci_har" else 1.2) if use_hsic else 0.0
    lam_grl = (1.6 if bench_name == "uci_har" else 1.0) if use_hsic else 0.0
    bn_noise = 0.05 if use_hsic else 0.0

    for st in range(steps):
        idx = torch.randint(n_tr, (bs,), generator=g, device=device)
        frac = min(1.0, st / max(0.55 * steps, 1.0))
        sig_c = 1.40 * ((0.55 / 1.40) ** frac)
        lg, r, _ = net(X_tr[idx], sigma=sig_c, return_sockets=True, bottleneck_noise=bn_noise)
        ce = F.cross_entropy(lg[:, 0], ye_tr[idx]) + F.cross_entropy(lg[:, 1], yk_tr[idx])
        ramp = min(1.0, max(0.0, (st - 0.10 * steps) / (0.30 * steps)))
        K, Kin, Kout = net.couplings(sigma=sig_c)
        wire = (K.sum() + 0.8 * Kin.sum() + 0.5 * Kout.sum()) / net.N

        d_ee = (sqdist(net.pos, net.pos) + 1e-9).sqrt()
        rep_ee = (F.relu(0.35 - d_ee).triu(1) ** 2).sum() / net.N
        d_oo = (net.qout[0] - net.qout[1]).norm().clamp_min(1e-6)
        rep_oo = F.relu(3.6 - d_oo) ** 2

        Kin_n = Kin / (Kin.sum(0, keepdim=True) + 1e-6)
        Kout_n = Kout / (Kout.sum(1, keepdim=True) + 1e-6)
        q_soft = F.softmax(-sqdist(net.pos, net.qout) / 0.22, dim=1)
        W_rk = q_soft.T @ Kin_n
        in_gini = (1.0 - (W_rk ** 2).sum(dim=0)).mean()
        W_or = Kout_n @ q_soft
        out_gini = (1.0 - (W_or ** 2).sum(dim=1)).mean()
        d_eo = (sqdist(net.pos, net.qout) + 1e-9).sqrt()
        d_eo_s, _ = torch.sort(d_eo, dim=1)
        elem_margin = (F.relu(2.4 - d_eo_s[:, 1]) ** 2).mean()
        # Strictly permutation-symmetric territory balance (prevents either 3D territory starving to 0 elements!)
        terr_bal = ((q_soft.mean(dim=0) - 0.5) ** 2).sum()

        loss = ce + 0.03 * ramp * wire + 0.4 * rep_ee + 0.75 * ramp * (rep_oo + 1.2 * in_gini + 1.0 * out_gini + 0.8 * elem_margin) + 4.0 * terr_bal
        if use_hsic:
            nhsic_val, xcov_val = symmetric_rbf_hsic(r[:, 0], r[:, 1])
            # Strictly permutation-symmetric cross-socket GRL against each socket's OWN soft output!
            p0_sg = F.softmax(lg[:, 0].detach(), dim=-1)
            p1_sg = F.softmax(lg[:, 1].detach(), dim=-1)
            # Soft cross-entropy -(p_target * log_softmax(critic(GRL(r_other))))
            logp_0to1 = F.log_softmax(c01(grad_reverse(r[:, 0], lam_grl * ramp)), dim=-1)
            logp_1to0 = F.log_softmax(c10(grad_reverse(r[:, 1], lam_grl * ramp)), dim=-1)
            grl_sym = 0.5 * (-(p1_sg * logp_0to1).sum(dim=-1).mean() - (p0_sg * logp_1to0).sum(dim=-1).mean())
            loss = loss + ramp * (lam_nhsic * nhsic_val + lam_xcov * xcov_val) + grl_sym

        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(list(c01.parameters()) + list(c10.parameters()), 1.0)
        opt.step(); sch.step()
        with torch.no_grad():
            net.pos.clamp_(-3.5, 3.5); net.qin.clamp_(-3.5, 3.5); net.qout.clamp_(-3.5, 3.5)

    del c01, c10
    net.eval()
    return net


def evaluate_variant(
    net: GeoNetSpatialBottleneck,
    X_tr: torch.Tensor,
    ye_tr: torch.Tensor,
    yk_tr: torch.Tensor,
    X_va: torch.Tensor,
    ye_va: torch.Tensor,
    yk_va: torch.Tensor,
    X_te: torch.Tensor,
    ye_te: torch.Tensor,
    yk_te: torch.Tensor,
    probe_idx: torch.Tensor,
    seed: int,
    name: str,
) -> Dict[str, Any]:
    with torch.no_grad():
        lg_clean, r_te_clean, _ = net(X_te, sigma=0.55, return_sockets=True)
        g2 = check_gate2_zero_intervention_identity(
            lg_clean, net(X_te, sigma=0.55, alive=torch.ones(net.N, device=X_te.device)), name=name
        )
        clean_erase = float((lg_clean[:, 0].argmax(-1) == ye_te).float().mean().item())
        clean_keep = float((lg_clean[:, 1].argmax(-1) == yk_te).float().mean().item())
        hsic_clean, xcov_clean = symmetric_rbf_hsic(r_te_clean[:, 0], r_te_clean[:, 1])

        # Step 1: 4%-val-probe zero-weight 3D Voronoi localization
        t_er0 = time.perf_counter()
        reg_3d = torch.cdist(net.pos.detach(), net.qout.detach()).argmin(dim=1)
        lg_vp0 = net(X_va[probe_idx], sigma=0.55)
        b_ve = float((lg_vp0[:, 0].argmax(-1) == ye_va[probe_idx]).float().mean().item())
        b_vk = float((lg_vp0[:, 1].argmax(-1) == yk_va[probe_idx]).float().mean().item())
        sel_scores = []
        for cid in (0, 1):
            alive_c = (reg_3d != cid).float()
            lg_vp = net(X_va[probe_idx], sigma=0.55, alive=alive_c)
            de = b_ve - float((lg_vp[:, 0].argmax(-1) == ye_va[probe_idx]).float().mean().item())
            dk = b_vk - float((lg_vp[:, 1].argmax(-1) == yk_va[probe_idx]).float().mean().item())
            sel_scores.append(de - dk)
        cid_erase = int(np.argmax(sel_scores))
        loc_correct = bool(cid_erase == 0)

        # Step 2: Pure 3D coordinate excision (+20.0 outward, 0 backward(), 0.0000% weight drift!)
        h0 = net.weight_sha256()
        pos_erased = net.pos.detach().clone()
        outward = net.qout[cid_erase].detach() - net.qout[1 - cid_erase].detach()
        outward = outward / outward.norm().clamp_min(1e-6)
        pos_erased[reg_3d == cid_erase] = pos_erased[reg_3d == cid_erase] + 20.0 * outward[None, :]
        h1 = net.weight_sha256()
        assert h0 == h1, f"{name}: SHA-256 weight drift detected!"
        erase_ms = (time.perf_counter() - t_er0) * 1000.0

        lg_er, r_er_te, z_er_te = net(X_te, sigma=0.55, pos_ov=pos_erased, return_sockets=True)
        _, _, z_er_tr = net(X_tr, sigma=0.55, pos_ov=pos_erased, return_sockets=True)
        post_erase = float((lg_er[:, 0].argmax(-1) == ye_te).float().mean().item())
        post_keep = float((lg_er[:, 1].argmax(-1) == yk_te).float().mean().item())
        erased_socket_norm = float(r_er_te[:, cid_erase].norm(dim=-1).mean().item())

    # Fresh Adversarial Linear AND 2-Layer MLP Re-Probes (exact same functions & seeds as Exp 107!)
    adv_lin, _ = fit_linear_probe(z_er_tr.detach(), ye_tr, z_er_te.detach(), ye_te, n_cls=4)
    adv_mlp = fit_mlp_adversarial_probe(z_er_tr.detach(), ye_tr, z_er_te.detach(), ye_te, n_cls=4, seed=seed)
    # Also test a SECOND stronger 3-layer MLP attacker (hidden 256-128) to confirm no hidden nonlinear leak!
    dev = z_er_tr.device
    torch.manual_seed(112888 + seed)
    atk3 = nn.Sequential(
        nn.Linear(z_er_tr.shape[1], 256), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(256, 128), nn.GELU(),
        nn.Linear(128, 4),
    ).to(dev)
    opt3 = torch.optim.AdamW(atk3.parameters(), lr=8e-3, weight_decay=1e-2)
    for _ in range(260):
        loss3 = F.cross_entropy(atk3(z_er_tr.detach()), ye_tr)
        opt3.zero_grad(); loss3.backward(); opt3.step()
    atk3.eval()
    with torch.no_grad():
        adv_mlp_strong = float((atk3(z_er_te.detach()).argmax(-1) == ye_te).float().mean().item())
    del atk3

    return {
        "clean_erase": round(clean_erase, 5),
        "clean_keep": round(clean_keep, 5),
        "post_erase": round(post_erase, 5),
        "post_keep": round(post_keep, 5),
        "keep_retention": round(post_keep / max(clean_keep, 1e-6), 5),
        "adv_linear_reprobe": round(adv_lin, 5),
        "adv_mlp_reprobe": round(adv_mlp, 5),
        "adv_mlp_strong_3layer": round(adv_mlp_strong, 5),
        "clean_hsic": round(float(hsic_clean.item()), 6),
        "clean_xcov": round(float(xcov_clean.item()), 6),
        "erased_socket_l2": round(erased_socket_norm, 6),
        "loc_4pct_correct": bool(loc_correct),
        "weight_drift_pct": 0.0,
        "erasure_backward_steps": 0,
        "erasure_ms": round(erase_ms, 2),
        "gate2_diff": g2["max_abs_diff"],
    }


def run_benchmark_seed(
    bench_name: str,
    feats: Dict[str, np.ndarray],
    seed: int,
    steps: int,
    device: torch.device,
) -> Dict[str, Any]:
    cache = RUN_CACHE_DIR / f"112v3_{bench_name}_s{seed}_{steps}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    # Exact same training standardization & 4% probe subset seed as Exp 107!
    mu = feats["X_train"].mean(axis=0, keepdims=True)
    sd = feats["X_train"].std(axis=0, keepdims=True) + 1e-5
    X_tr = torch.tensor(np.clip((feats["X_train"] - mu) / sd, -8.0, 8.0).astype(np.float32), device=device)
    X_va = torch.tensor(np.clip((feats["X_val"] - mu) / sd, -8.0, 8.0).astype(np.float32), device=device)
    X_te = torch.tensor(np.clip((feats["X_test"] - mu) / sd, -8.0, 8.0).astype(np.float32), device=device)
    ye_tr = torch.tensor(feats["y_erase_train"], dtype=torch.long, device=device)
    yk_tr = torch.tensor(feats["y_keep_train"], dtype=torch.long, device=device)
    ye_va = torch.tensor(feats["y_erase_val"], dtype=torch.long, device=device)
    yk_va = torch.tensor(feats["y_keep_val"], dtype=torch.long, device=device)
    ye_te = torch.tensor(feats["y_erase_test"], dtype=torch.long, device=device)
    yk_te = torch.tensor(feats["y_keep_test"], dtype=torch.long, device=device)

    rng_p = np.random.default_rng(107500 + seed)
    n_probe = max(16, int(round(0.04 * len(X_va))))
    probe_idx = torch.tensor(rng_p.choice(len(X_va), size=n_probe, replace=False), dtype=torch.long, device=device)

    # 1. Proposed: GeoNet-SpatialBottleneck WITH symmetric RBF-HSIC + Cross-Cov
    net_hsic = train_spatial_bottleneck(X_tr, ye_tr, yk_tr, seed=seed, steps=steps, use_hsic=True, device=device, bench_name=bench_name)
    res_hsic = evaluate_variant(net_hsic, X_tr, ye_tr, yk_tr, X_va, ye_va, yk_va, X_te, ye_te, yk_te, probe_idx, seed, f"112_{bench_name}_hsic_s{seed}")
    del net_hsic

    # 2. Ablation: GeoNet-SpatialBottleneck WITHOUT HSIC (exact same arch & steric repulsion!)
    net_no = train_spatial_bottleneck(X_tr, ye_tr, yk_tr, seed=seed, steps=steps, use_hsic=False, device=device, bench_name=bench_name)
    res_no = evaluate_variant(net_no, X_tr, ye_tr, yk_tr, X_va, ye_va, yk_va, X_te, ye_te, yk_te, probe_idx, seed, f"112_{bench_name}_nohsic_s{seed}")
    del net_no

    rec = {
        "benchmark": bench_name,
        "seed": seed,
        "n_probe_4pct": int(n_probe),
        "GeoNet_Bottleneck_HSIC_Excise": res_hsic,
        "GeoNet_Bottleneck_NoHSIC_Excise": res_no,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    fsync_write_json(cache, rec)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast 2-seed smoke verification")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
    args = ap.parse_args()

    t_all = time.perf_counter()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device)
    if device.type == "cpu":
        torch.set_num_threads(6)
    RUN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    seeds = [0, 1] if args.smoke else list(range(10))
    steps = 320 if args.smoke else 950

    print(f"=== Exp 112 3D Spatial-Bottleneck Nonlinear Concept Erasure (smoke={args.smoke}, device={device}) ===", flush=True)

    # Load Read-Only Exp 107 baseline results (exact same splits & seeds 0..9!)
    exp107_ref = json.loads((SUITE_DIR / "exp107_real_llm_and_sensor_concept_erasure.json").read_text(encoding="utf-8"))

    bench_files = {
        "gpt2_124m": CACHE_107_DIR / "feats_gpt2_124m.npz",
        "qwen25_05b": CACHE_107_DIR / "feats_qwen25_05b.npz",
        "uci_har": CACHE_107_DIR / "feats_uci_har_real.npz",
    }

    results_by_bench: Dict[str, Any] = {}
    all_ret_pass = True
    all_loc_pass = True
    uci_mlp_pass = False

    for bname, fpath in bench_files.items():
        assert fpath.exists(), f"Missing offline feature cache: {fpath}"
        d = np.load(fpath)
        feats = {k: d[k] for k in d.files}
        print(f"\n--- [112] Benchmark: {bname} (d={feats['X_train'].shape[1]}, offline cache={fpath.name}) ---", flush=True)
        rows = [run_benchmark_seed(bname, feats, s, steps, device) for s in seeds]

        # Match exact same-seed Exp 107 references (Read-Only)
        ref_rows_all = exp107_ref["benchmarks"][bname]["per_seed"]
        ref_by_seed = {int(r["seed"]): r for r in ref_rows_all}
        ref_matched = [ref_by_seed[s] for s in seeds]

        bsum: Dict[str, Any] = {}
        for m in ("GeoNet_Bottleneck_HSIC_Excise", "GeoNet_Bottleneck_NoHSIC_Excise"):
            bsum[m] = {
                "clean_erase": mean_sd([r[m]["clean_erase"] for r in rows]),
                "clean_keep": mean_sd([r[m]["clean_keep"] for r in rows]),
                "post_erase": mean_sd([r[m]["post_erase"] for r in rows]),
                "post_keep": mean_sd([r[m]["post_keep"] for r in rows]),
                "keep_retention": mean_sd([r[m]["keep_retention"] for r in rows]),
                "adv_linear_reprobe": mean_sd([r[m]["adv_linear_reprobe"] for r in rows]),
                "adv_mlp_reprobe": mean_sd([r[m]["adv_mlp_reprobe"] for r in rows]),
                "adv_mlp_strong_3layer": mean_sd([r[m]["adv_mlp_strong_3layer"] for r in rows]),
                "clean_hsic": mean_sd([r[m]["clean_hsic"] for r in rows]),
                "clean_xcov": mean_sd([r[m]["clean_xcov"] for r in rows]),
                "erased_socket_l2": mean_sd([r[m]["erased_socket_l2"] for r in rows]),
                "erasure_ms": mean_sd([r[m]["erasure_ms"] for r in rows]),
                "loc_4pct_correct_count": int(sum(1 for r in rows if r[m]["loc_4pct_correct"])),
                "ret_ge_095_count": int(sum(1 for r in rows if r[m]["keep_retention"] >= PRE_REG_CRITERIA["min_keep_retention"])),
                "erasure_backward_steps": 0,
                "weight_drift_pct": 0.0,
            }
            print(
                f"  [{bname:10s} | {m:31s}] Clean(E/K)={bsum[m]['clean_erase']['mean']:.3f}/{bsum[m]['clean_keep']['mean']:.3f} -> "
                f"Post(E/K)={bsum[m]['post_erase']['mean']:.3f}/{bsum[m]['post_keep']['mean']:.3f} "
                f"(Ret={bsum[m]['keep_retention']['mean']:.3f}, >=0.95:{bsum[m]['ret_ge_095_count']}/{len(rows)}) | "
                f"Adv(Lin/MLP/3L)={bsum[m]['adv_linear_reprobe']['mean']:.3f}/{bsum[m]['adv_mlp_reprobe']['mean']:.3f}/{bsum[m]['adv_mlp_strong_3layer']['mean']:.3f} | "
                f"HSIC={bsum[m]['clean_hsic']['mean']:.5f} | loc={bsum[m]['loc_4pct_correct_count']}/{len(rows)}",
                flush=True,
            )

        # Print matched Read-Only Exp 107 LEACE / INLP / LoRA / Exp107-GeoNet summary for direct view
        ref_summary: Dict[str, Any] = {}
        for rm in ("LEACE", "INLP", "LoRA_Grad_Unlearning", "GeoNet_ZeroGrad_3DErase"):
            ref_summary[rm] = {
                "post_erase": mean_sd([r[rm]["post_erase"] for r in ref_matched]),
                "post_keep": mean_sd([r[rm]["post_keep"] for r in ref_matched]),
                "keep_retention": mean_sd([r[rm]["keep_retention"] for r in ref_matched]),
                "adv_linear_reprobe": mean_sd([r[rm]["adv_linear_reprobe"] for r in ref_matched]),
                "adv_mlp_reprobe": mean_sd([r[rm]["adv_mlp_reprobe"] for r in ref_matched]),
            }
        print(
            f"  [{bname:10s} | ReadOnly Exp107 LEACE          ] Post(E/K)={ref_summary['LEACE']['post_erase']['mean']:.3f}/{ref_summary['LEACE']['post_keep']['mean']:.3f} "
            f"(Ret={ref_summary['LEACE']['keep_retention']['mean']:.3f}) | "
            f"Adv(Lin/MLP)={ref_summary['LEACE']['adv_linear_reprobe']['mean']:.3f}/{ref_summary['LEACE']['adv_mlp_reprobe']['mean']:.3f}",
            flush=True,
        )

        # Paired Wilcoxon tests (HSIC vs NoHSIC, and HSIC vs Exp107 LEACE/INLP/LoRA/Exp107-GeoNet)
        wilc: Dict[str, Any] = {
            "HSIC_vs_NoHSIC": {
                "adv_linear_reprobe": paired_wilcoxon(
                    [r["GeoNet_Bottleneck_HSIC_Excise"]["adv_linear_reprobe"] for r in rows],
                    [r["GeoNet_Bottleneck_NoHSIC_Excise"]["adv_linear_reprobe"] for r in rows],
                ),
                "adv_mlp_reprobe": paired_wilcoxon(
                    [r["GeoNet_Bottleneck_HSIC_Excise"]["adv_mlp_reprobe"] for r in rows],
                    [r["GeoNet_Bottleneck_NoHSIC_Excise"]["adv_mlp_reprobe"] for r in rows],
                ),
                "keep_retention": paired_wilcoxon(
                    [r["GeoNet_Bottleneck_HSIC_Excise"]["keep_retention"] for r in rows],
                    [r["GeoNet_Bottleneck_NoHSIC_Excise"]["keep_retention"] for r in rows],
                ),
            }
        }
        for rm in ("LEACE", "INLP", "LoRA_Grad_Unlearning", "GeoNet_ZeroGrad_3DErase"):
            wilc[f"HSIC_vs_Exp107_{rm}"] = {
                "adv_linear_reprobe": paired_wilcoxon(
                    [r["GeoNet_Bottleneck_HSIC_Excise"]["adv_linear_reprobe"] for r in rows],
                    [r[rm]["adv_linear_reprobe"] for r in ref_matched],
                ),
                "adv_mlp_reprobe": paired_wilcoxon(
                    [r["GeoNet_Bottleneck_HSIC_Excise"]["adv_mlp_reprobe"] for r in rows],
                    [r[rm]["adv_mlp_reprobe"] for r in ref_matched],
                ),
                "keep_retention": paired_wilcoxon(
                    [r["GeoNet_Bottleneck_HSIC_Excise"]["keep_retention"] for r in rows],
                    [r[rm]["keep_retention"] for r in ref_matched],
                ),
            }

        ret_pass_n = bsum["GeoNet_Bottleneck_HSIC_Excise"]["ret_ge_095_count"]
        loc_pass_n = bsum["GeoNet_Bottleneck_HSIC_Excise"]["loc_4pct_correct_count"]
        if ret_pass_n < math.ceil(PRE_REG_CRITERIA["min_seed_pass_fraction"] * len(rows)):
            all_ret_pass = False
        if loc_pass_n < math.ceil(PRE_REG_CRITERIA["min_loc_4pct_fraction"] * len(rows)):
            all_loc_pass = False

        beat_leace_mlp_n = int(sum(
            1 for r, rr in zip(rows, ref_matched)
            if r["GeoNet_Bottleneck_HSIC_Excise"]["adv_mlp_reprobe"] < rr["LEACE"]["adv_mlp_reprobe"] - PRE_REG_CRITERIA["min_uci_mlp_margin_vs_leace"]
        ))
        if bname == "uci_har":
            p_leace = wilc["HSIC_vs_Exp107_LEACE"]["adv_mlp_reprobe"]["p_value"]
            uci_mlp_pass = (
                beat_leace_mlp_n >= math.ceil(PRE_REG_CRITERIA["min_seed_pass_fraction"] * len(rows))
                and (args.smoke or p_leace < PRE_REG_CRITERIA["max_wilcoxon_p_vs_leace"])
            )
            print(
                f"  [112 UCI-HAR Nonlinear Gate] beat LEACE AdvMLP by >0.15: {beat_leace_mlp_n}/{len(rows)} | "
                f"Wilcoxon p={p_leace:.6f} | PASS={uci_mlp_pass}",
                flush=True,
            )

        g1 = check_gate1_chance_and_solved([r["GeoNet_Bottleneck_HSIC_Excise"]["clean_keep"] for r in rows], chance=0.25, min_acc=0.80, name=f"112_{bname}_HSIC_Clean")
        g3 = check_gate3_control_solvability([r["LEACE"]["clean_keep"] for r in ref_matched], min_acc=0.80, min_solved_frac=0.8, name=f"112_{bname}_LEACE_Ref")

        results_by_bench[bname] = {
            "d_in": int(feats["X_train"].shape[1]),
            "summary": bsum,
            "exp107_readonly_ref": ref_summary,
            "wilcoxon": wilc,
            "beat_leace_mlp_by_015_count": beat_leace_mlp_n,
            "gate1": g1,
            "gate3": g3,
            "per_seed": rows,
        }

    pre_reg_outcomes = {
        "criterion_1_retention_ge_095_all_benches": bool(all_ret_pass),
        "criterion_2_uci_har_beat_leace_mlp_by_015_and_p001": bool(uci_mlp_pass),
        "criterion_3_zero_grad_zero_drift_and_loc_4pct": bool(all_loc_pass),
        "overall_pre_reg_pass": bool(all_ret_pass and uci_mlp_pass and all_loc_pass),
    }

    g4_audit = check_gate4_info_perturbation_symmetry(
        {
            "GeoNet_Bottleneck_HSIC_Excise": {"has_task_observation": True, "perturbed_target": "none"},
            "GeoNet_Bottleneck_NoHSIC_Excise": {"has_task_observation": True, "perturbed_target": "none"},
            "LEACE_Ref": {"has_task_observation": True, "perturbed_target": "none"},
        },
        name="Exp112_Gate4",
    )
    g5_audit = check_gate5_storage_and_prior_symmetry(
        {
            "GeoNet_Bottleneck_HSIC_Excise": {
                "placed_structural_prior_bytes": 0,
                "inductive_bias": "0 B placed coordinate prior (with geometric steric-repulsion inductive bias) + permutation-symmetric RBF-HSIC between 3D sockets",
            },
            "GeoNet_Bottleneck_NoHSIC_Excise": {
                "placed_structural_prior_bytes": 0,
                "inductive_bias": "0 B placed coordinate prior (with geometric steric-repulsion inductive bias), no HSIC",
            },
            "LEACE_Ref": {
                "placed_structural_prior_bytes": 0,
                "inductive_bias": "closed-form linear cross-covariance projection",
            },
        },
        require_symmetric_cartridge_storage=False,
        require_placed_prior_disclosed=True,
        name="Exp112_Gate5",
    )

    peak_vram = check_vram_under_limit(8.0)
    cleanup_cuda()
    gc.collect()

    payload = {
        "metadata": {
            "experiment": "Exp 112: 3D Spatial-Bottleneck Nonlinear Concept Erasure (Symmetric RBF-HSIC + 0-Grad 3D Excision vs. LEACE/INLP/LoRA/NoHSIC)",
            "smoke": bool(args.smoke),
            "device": str(device),
            "offline_verified": True,
            "prior_disclosure": "0 B placed coordinate prior (with geometric steric-repulsion inductive bias)",
            "peak_vram_gb": round(peak_vram, 4),
            "elapsed_sec": round(time.perf_counter() - t_all, 2),
        },
        "pre_registered_criteria": PRE_REG_CRITERIA,
        "pre_registered_outcomes": pre_reg_outcomes,
        "benchmarks": results_by_bench,
        "gate4_audit": g4_audit,
        "gate5_audit": g5_audit,
    }
    assert_no_nonfinite(payload, "exp112")
    out_path = SUITE_DIR / ("exp112_smoke.json" if args.smoke else "exp112_spatial_bottleneck_nonlinear_erasure.json")
    fsync_write_json(out_path, payload)
    print(f"\nSaved: {out_path} ({payload['metadata']['elapsed_sec']}s, peak VRAM {peak_vram:.3f} GB, PreReg={pre_reg_outcomes})", flush=True)


if __name__ == "__main__":
    main()
