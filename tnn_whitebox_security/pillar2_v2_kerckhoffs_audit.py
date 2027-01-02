"""
Pillar 2 (v2): Kerckhoffs White-Box Cryptanalytic Audit of Layer-Sandwich SE(3) Lock
=====================================================================================
Honest Cryptanalysis requested by peer review (Kerckhoffs's Principle):
  - Tests the EXACT v1 `SE3SpatialPhaseLock` on GPT-2 124M Layer 5->6 against an attacker
    who KNOWS the exact internal structure (256 3D chunks, paired 6D swirls + chunk
    permutation `perm`) and has N_cal in {16, 64, 256, 512, 1024} calibration sequences
    (256 .. 16,384 clean/locked 768D token pairs from disjoint WikiText-2 val):
      1. Global-Linear-Bridge        (768x768 Ridge, from v1)
      2. Global-MLP-768              (768->256->256->768, from v1)
      3. Kerckhoffs-Perm+128x6D-MLP  (Step A: computes 256x256 chunk-norm Pearson correlation
                                      matrix & solves Hungarian assignment to recover `perm`!
                                      Step B: trains 128 independent parallel local 6D->64->64->6
                                      nonlinear MLPs on the recovered 6D pairs!)
      4. Kerckhoffs-OraclePerm+128x6D-MLP (Upper bound: assumes exact `perm` is known, isolating
                                      how easily 128 local 6D MLPs invert the 2-round swirl!)

Honest Purpose:
  - Exposes transparently IF and AT WHAT N_cal the layer-sandwich SE(3) lock is broken by
    a structure-knowing Kerckhoffs attacker, motivating Plan B (Morphology-as-Key, Pillar 4)!
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F

from tnn_security_core import (
    LinearOrthogonalLock,
    SE3SpatialPhaseLock,
    compute_layer_weight_checksum16,
    eval_gpt2_ppl_from_hidden,
    extract_gpt2_layer_hidden,
    free_cuda,
    load_offline_gpt2,
    load_wikitext2_token_blocks,
    make_16b_key_and_sentinel,
)
from pillar2_se3_spatial_key_lock import fit_linear_bridge_unscrambler, fit_nonlinear_mlp_unscrambler


class Batched128x6DMLP(nn.Module):
    """
    Strong 3-hidden-layer 128-wide parallel 6D -> 128 -> 128 -> 128 -> 6 nonlinear MLPs
    executed simultaneously on CUDA via batched einsum (Gate 3 fair Kerckhoffs attacker!).
    """

    def __init__(self, n_pairs: int = 128, d_in: int = 6, d_hid: int = 128) -> None:
        super().__init__()
        self.n_pairs = n_pairs
        self.W_skip = nn.Parameter(torch.randn(n_pairs, d_in, d_in) * 0.1)
        self.b_skip = nn.Parameter(torch.zeros(n_pairs, d_in))
        self.W1 = nn.Parameter(torch.randn(n_pairs, d_in, d_hid) * (1.0 / np.sqrt(d_in)))
        self.b1 = nn.Parameter(torch.zeros(n_pairs, d_hid))
        self.W2 = nn.Parameter(torch.randn(n_pairs, d_hid, d_hid) * (1.0 / np.sqrt(d_hid)))
        self.b2 = nn.Parameter(torch.zeros(n_pairs, d_hid))
        self.W3 = nn.Parameter(torch.randn(n_pairs, d_hid, d_hid) * (1.0 / np.sqrt(d_hid)))
        self.b3 = nn.Parameter(torch.zeros(n_pairs, d_hid))
        self.W4 = nn.Parameter(torch.randn(n_pairs, d_hid, d_in) * 0.05)
        self.b4 = nn.Parameter(torch.zeros(n_pairs, d_in))

    def forward(self, x_pairs: torch.Tensor) -> torch.Tensor:
        skip = torch.einsum("...pi,pij->...pj", x_pairs, self.W_skip) + self.b_skip
        h = F.gelu(torch.einsum("...pi,pih->...ph", x_pairs, self.W1) + self.b1)
        h = h + F.gelu(torch.einsum("...ph,phk->...pk", h, self.W2) + self.b2)
        h = h + F.gelu(torch.einsum("...pk,pkm->...pm", h, self.W3) + self.b3)
        out = torch.einsum("...pm,pmj->...pj", h, self.W4) + self.b4
        return skip + out


@torch.no_grad()
def recover_chunk_perm_via_norm_corr(x_locked: torch.Tensor, y_clean: torch.Tensor) -> Tuple[torch.Tensor, np.ndarray]:
    """
    Kerckhoffs Step A: Exploit near-norm-preservation of SO(3) radial twists!
    Computes the 256 x 256 Pearson correlation matrix between locked 3D chunk norms
    and clean 3D chunk norms, then solves maximum-weight bipartite matching (Hungarian)!
    Returns estimated `inv_perm_hat` such that x_locked_chunks[:, inv_perm_hat] ~ y_clean_chunks.
    """
    N = x_locked.shape[0] * x_locked.shape[1]
    xl = x_locked.reshape(N, 256, 3)
    yc = y_clean.reshape(N, 256, 3)
    # Chunk scalar norms (N, 256)
    nx = torch.linalg.norm(xl, dim=-1)
    ny = torch.linalg.norm(yc, dim=-1)
    nx = (nx - nx.mean(dim=0, keepdim=True)) / (nx.std(dim=0, keepdim=True).clamp_min(1e-6))
    ny = (ny - ny.mean(dim=0, keepdim=True)) / (ny.std(dim=0, keepdim=True).clamp_min(1e-6))
    # corr[j, m] = correlation between clean chunk j and locked chunk m
    corr = ((ny.T @ nx) / max(1, N)).cpu().numpy()  # (256, 256)
    row_ind, col_ind = linear_sum_assignment(-corr)
    # inv_perm_hat[j] = locked chunk index assigned to clean chunk j
    inv_perm_hat = np.zeros(256, dtype=np.int64)
    inv_perm_hat[row_ind] = col_ind
    return torch.tensor(inv_perm_hat, dtype=torch.long, device=x_locked.device), corr


def fit_kerckhoffs_128x6d_mlp(
    x_locked: torch.Tensor,
    y_clean: torch.Tensor,
    inv_perm_est: torch.Tensor,
    seed: int,
    steps: int = 220,
    batch_size: int = 512,
) -> Batched128x6DMLP:
    """Kerckhoffs Step B: Un-permute chunks & train 128 parallel local 6D nonlinear MLPs!"""
    torch.manual_seed(seed + 888)
    N = x_locked.shape[0] * x_locked.shape[1]
    xl_c = x_locked.reshape(N, 256, 3).index_select(1, inv_perm_est).reshape(N, 128, 6).detach()
    yc_c = y_clean.reshape(N, 128, 6).detach()

    # Standardize per pair for fast AdamW convergence (undo at inference!)
    mu_x = xl_c.mean(dim=0, keepdim=True)
    sd_x = xl_c.std(dim=0, keepdim=True).clamp_min(1e-4)
    mu_y = yc_c.mean(dim=0, keepdim=True)
    sd_y = yc_c.std(dim=0, keepdim=True).clamp_min(1e-4)

    xn = (xl_c - mu_x) / sd_x
    yn = (yc_c - mu_y) / sd_y

    model = Batched128x6DMLP(128, 6, 128).to(x_locked.device)
    opt = torch.optim.AdamW(model.parameters(), lr=8.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    eff_bs = min(batch_size, N)

    for _ in range(steps):
        model.train()
        idx = torch.randint(0, N, (eff_bs,), device=x_locked.device)
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(xn[idx]), yn[idx])
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    model.mu_x = mu_x  # type: ignore[attr-defined]
    model.sd_x = sd_x  # type: ignore[attr-defined]
    model.mu_y = mu_y  # type: ignore[attr-defined]
    model.sd_y = sd_y  # type: ignore[attr-defined]
    return model


@torch.no_grad()
def apply_kerckhoffs_128x6d(model: Batched128x6DMLP, x_locked: torch.Tensor, inv_perm_est: torch.Tensor) -> torch.Tensor:
    B, T, D = x_locked.shape
    xp = x_locked.reshape(B * T, 256, 3).index_select(1, inv_perm_est).reshape(B * T, 128, 6)
    xn = (xp - model.mu_x) / model.sd_x  # type: ignore[attr-defined]
    yn = model(xn)
    y_hat = yn * model.sd_y + model.mu_y  # type: ignore[attr-defined]
    return y_hat.reshape(B, T, D)


def run_pillar2_v2(seeds: List[int], smoke_test: bool = False, device: Optional[torch.device] = None) -> Dict[str, Any]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gpt2, tok = load_offline_gpt2(device)
    for p in gpt2.parameters():
        p.requires_grad = False

    n_cal_max = 1024 if not smoke_test else 512
    n_cal_list = [16, 64, 256, 512, 1024] if not smoke_test else [16, 64, 256, 512]
    cal_ids, real_wt2_val = load_wikitext2_token_blocks(tok, n_blocks=n_cal_max, seq_len=16, split="val", offset_blocks=0)
    n_test_blocks = 20 if not smoke_test else 10
    test_ids, real_wt2_test = load_wikitext2_token_blocks(tok, n_blocks=n_test_blocks, seq_len=64, split="test", offset_blocks=0)

    cal_ids, test_ids = cal_ids.to(device), test_ids.to(device)
    h_cal_all = extract_gpt2_layer_hidden(gpt2, cal_ids, layer_idx=6, batch_size=64)
    h_test = extract_gpt2_layer_hidden(gpt2, test_ids, layer_idx=6, batch_size=16)

    vanilla_ppl, vanilla_acc = eval_gpt2_ppl_from_hidden(gpt2, h_test, test_ids, start_layer=6)
    base_chk16 = compute_layer_weight_checksum16(gpt2.transformer.h[5])

    mlp_steps_global = 100 if not smoke_test else 50
    mlp_steps_kerck = 480 if not smoke_test else 260
    per_seed: List[Dict[str, Any]] = []

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        lin_lock = LinearOrthogonalLock(768, seed, device)
        key_16b, sent_16b = make_16b_key_and_sentinel(seed, layer_checksum16=base_chk16)
        se3_lock = SE3SpatialPhaseLock(768, key_16b, sent_16b, device)
        true_inv_perm = se3_lock.params["inv_perm"]

        with torch.no_grad():
            h_cal_lin = lin_lock.lock(h_cal_all)
            h_cal_se3 = se3_lock.lock(h_cal_all)
            h_test_lin = lin_lock.lock(h_test)
            h_test_se3 = se3_lock.lock(h_test)

        perm_cal = torch.randperm(h_cal_all.shape[0], generator=torch.Generator().manual_seed(seed + 19))
        by_ncal: Dict[str, Any] = {}

        for n_cal in n_cal_list:
            sel = perm_cal[:n_cal].to(device)
            y_c = h_cal_all[sel]
            x_lin_c = h_cal_lin[sel]
            x_se3_c = h_cal_se3[sel]

            # 1) Control: Linear Lock under Linear Bridge
            W_ll, b_ll = fit_linear_bridge_unscrambler(x_lin_c, y_c, ridge=1e-2)
            ppl_ll, acc_ll = eval_gpt2_ppl_from_hidden(gpt2, h_test_lin @ W_ll + b_ll, test_ids, start_layer=6)

            # 2) SE(3) Lock under Global Linear Bridge
            W_sl, b_sl = fit_linear_bridge_unscrambler(x_se3_c, y_c, ridge=1e-1)
            ppl_sl, acc_sl = eval_gpt2_ppl_from_hidden(gpt2, h_test_se3 @ W_sl + b_sl, test_ids, start_layer=6)

            # 3) SE(3) Lock under Global 768D MLP (Structure-Blind)
            m_glob = fit_nonlinear_mlp_unscrambler(x_se3_c, y_c, seed=seed + n_cal, steps=mlp_steps_global)
            with torch.no_grad():
                ppl_gm, acc_gm = eval_gpt2_ppl_from_hidden(gpt2, m_glob(h_test_se3), test_ids, start_layer=6)

            # 4) Kerckhoffs Structure-Knowing Attacker: Norm-Corr Hungarian Perm Recovery + 128x6D Local MLPs!
            inv_perm_hat, _ = recover_chunk_perm_via_norm_corr(x_se3_c, y_c)
            perm_acc = float((inv_perm_hat == true_inv_perm).float().mean().item())
            m_kerck = fit_kerckhoffs_128x6d_mlp(x_se3_c, y_c, inv_perm_hat, seed=seed + n_cal, steps=mlp_steps_kerck)
            h_hat_k = apply_kerckhoffs_128x6d(m_kerck, h_test_se3, inv_perm_hat)
            ppl_k, acc_k = eval_gpt2_ppl_from_hidden(gpt2, h_hat_k, test_ids, start_layer=6)

            # 5) Kerckhoffs Oracle-Perm Upper Bound (exact perm known + 128x6D Local MLPs)
            m_orac = fit_kerckhoffs_128x6d_mlp(x_se3_c, y_c, true_inv_perm, seed=seed + n_cal + 500, steps=mlp_steps_kerck)
            h_hat_o = apply_kerckhoffs_128x6d(m_orac, h_test_se3, true_inv_perm)
            ppl_o, acc_o = eval_gpt2_ppl_from_hidden(gpt2, h_hat_o, test_ids, start_layer=6)

            by_ncal[str(n_cal)] = {
                "perm_recovery_acc": round(perm_acc, 4),
                "linlock_linbridge": {"ppl": round(ppl_ll, 2), "acc": round(acc_ll, 4)},
                "se3_global_linbridge": {"ppl": round(ppl_sl, 2), "acc": round(acc_sl, 4)},
                "se3_global_mlp768": {"ppl": round(ppl_gm, 2), "acc": round(acc_gm, 4)},
                "se3_kerckhoffs_128x6d": {"ppl": round(ppl_k, 2), "acc": round(acc_k, 4)},
                "se3_oracleperm_128x6d": {"ppl": round(ppl_o, 2), "acc": round(acc_o, 4)},
            }

        per_seed.append({"seed": seed, "by_ncal": by_ncal})

    # Aggregate across seeds
    summary_by_ncal: Dict[str, Any] = {}
    for n_cal in n_cal_list:
        nk = str(n_cal)
        row_out: Dict[str, Any] = {
            "perm_recovery_mean": round(float(np.mean([s["by_ncal"][nk]["perm_recovery_acc"] for s in per_seed])), 4),
            "perm_recovery_std": round(float(np.std([s["by_ncal"][nk]["perm_recovery_acc"] for s in per_seed], ddof=1 if len(per_seed) > 1 else 0)), 4),
        }
        for key in ("linlock_linbridge", "se3_global_linbridge", "se3_global_mlp768", "se3_kerckhoffs_128x6d", "se3_oracleperm_128x6d"):
            ppls = [s["by_ncal"][nk][key]["ppl"] for s in per_seed]
            accs = [s["by_ncal"][nk][key]["acc"] for s in per_seed]
            row_out[key] = {
                "ppl_mean": round(float(np.mean(ppls)), 2),
                "ppl_std": round(float(np.std(ppls, ddof=1 if len(ppls) > 1 else 0)), 2),
                "acc_mean": round(float(np.mean(accs)), 4),
            }
        summary_by_ncal[nk] = row_out

    del gpt2
    free_cuda()

    return {
        "model_name": "gpt2 (124M, local offline cache)",
        "real_wikitext2_used": bool(real_wt2_val and real_wt2_test),
        "vanilla_gpt2_wt2_test_ppl": round(vanilla_ppl, 3),
        "vanilla_gpt2_wt2_test_acc": round(vanilla_acc, 4),
        "protocol": {"n_cal_list": n_cal_list, "tokens_per_seq": 16},
        "summary_by_ncal": summary_by_ncal,
        "per_seed": per_seed,
    }


if __name__ == "__main__":
    res = run_pillar2_v2(seeds=[2027], smoke_test=True)
    print(f"Vanilla WT2 Test PPL={res['vanilla_gpt2_wt2_test_ppl']:.2f} (Acc={100*res['vanilla_gpt2_wt2_test_acc']:.1f}%)")
    for nk, r in res["summary_by_ncal"].items():
        print(
            f"  N_cal={nk:>4s} | PermRec={100*r['perm_recovery_mean']:5.1f}% | "
            f"LinLk={r['linlock_linbridge']['ppl_mean']:6.1f} | SE3-GlobMLP={r['se3_global_mlp768']['ppl_mean']:7.1f} | "
            f"Kerck128x6D={r['se3_kerckhoffs_128x6d']['ppl_mean']:7.1f} ({100*r['se3_kerckhoffs_128x6d']['acc_mean']:.1f}%) | "
            f"OraclePerm={r['se3_oracleperm_128x6d']['ppl_mean']:7.1f}"
        )
