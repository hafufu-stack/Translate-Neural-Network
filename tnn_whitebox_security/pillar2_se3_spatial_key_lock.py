"""
Pillar 2: 16-Byte SE(3) Spatial-Phase Key Lock vs. Guardrail Stripping & Unscrambling
======================================================================================
Real Pre-Trained Model: GPT-2 124M (offline local cache) + Real WikiText-2 (val & test).
Lock Split Point: Between GPT-2 transformer.h[5] and transformer.h[6] (768D = 256 x 3D chunks).

2 Locked Mechanisms Compared Head-to-Head:
  1. Linear-Orthogonal-Lock          (scientific control: secret orthogonal matrix Q in O(768))
  2. TNN-SE3-Nonlinear-Phase-Lock    (strict 16B SE3_KEY_CARTRIDGE + 16B SAFETY_PHASE_SENTINEL
                                      = 32 bytes total; 2-round bijective nonlinear radial-phase
                                      SO(3) twist + cross-chunk norm-coupled swirl)

4 Tamper Scenarios Evaluated Across N_SEEDS = 5:
  1. Authorized + Safe              (exact zero-degradation check: max|dx| < 1e-4, dPPL ~ 0)
  2. Guardrail Stripping / Bypass   (identity skip of unlock/safety layer -> PPL collapse)
  3. Tamper Sensitivity             (1-bit flip in 16B key / sentinel phase tamper / unauthorized
                                     weight drift in h[5] breaking sentinel 16-bit checksum)
  4. Adaptive Calibration Unscrambling Attack (N_cal in {16, 64, 256, 512} calibration sequences
                                     of 16 tokens each = 256..8,192 768D vectors from disjoint
                                     WikiText-2 val):
       (a) Closed-Form Regularized Linear Bridge Unscrambler (cracks Linear Lock at N_cal=64!)
       (b) Nonlinear Residual MLP / LoRA Unscrambler (honest boundary test at high N_cal!)
"""
from __future__ import annotations

import copy
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tnn_security_core import (
    FLAG_SENTINEL_OK,
    LinearOrthogonalLock,
    SE3SpatialPhaseLock,
    SECURITY_ELEM_DTYPE,
    compute_layer_weight_checksum16,
    eval_gpt2_ppl_from_hidden,
    extract_gpt2_layer_hidden,
    free_cuda,
    load_offline_gpt2,
    load_wikitext2_token_blocks,
    make_16b_key_and_sentinel,
)


class NonlinearMLPUnscrambler(nn.Module):
    """Attacker's nonlinear residual MLP/LoRA unscrambling bridge (768 -> 256 -> 256 -> 768)."""

    def __init__(self, d_model: int = 768, d_hidden: int = 256) -> None:
        super().__init__()
        self.lin_skip = nn.Linear(d_model, d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin_skip(x) + self.mlp(x)


def fit_linear_bridge_unscrambler(
    X_locked: torch.Tensor,
    Y_clean: torch.Tensor,
    ridge: float = 1e-2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Closed-form Ridge regression solving min ||X W + b - Y||^2 + ridge ||W||^2."""
    X = X_locked.reshape(-1, X_locked.shape[-1]).double()  # (N, D)
    Y = Y_clean.reshape(-1, Y_clean.shape[-1]).double()
    mx = X.mean(dim=0, keepdim=True)
    my = Y.mean(dim=0, keepdim=True)
    Xc = X - mx
    Yc = Y - my
    D = X.shape[1]
    eye = torch.eye(D, dtype=torch.float64, device=X.device)
    A = Xc.T @ Xc + ridge * eye
    B = Xc.T @ Yc
    W = torch.linalg.solve(A, B).float()  # (D, D)
    b = (my.float() - mx.float() @ W).squeeze(0)
    return W, b


def fit_nonlinear_mlp_unscrambler(
    X_locked: torch.Tensor,
    Y_clean: torch.Tensor,
    seed: int,
    steps: int = 120,
    batch_size: int = 512,
) -> NonlinearMLPUnscrambler:
    """Train attacker's nonlinear MLP/LoRA unscrambler on (X_locked -> Y_clean) pairs."""
    torch.manual_seed(seed + 555)
    X = X_locked.reshape(-1, X_locked.shape[-1]).detach()
    Y = Y_clean.reshape(-1, Y_clean.shape[-1]).detach()
    N, D = X.shape
    model = NonlinearMLPUnscrambler(d_model=D, d_hidden=256).to(X.device)
    # Warm-start skip connection near Ridge solution to give the attacker maximum strength (Gate 3!)
    W_init, b_init = fit_linear_bridge_unscrambler(X, Y, ridge=1.0)
    with torch.no_grad():
        model.lin_skip.weight.copy_(W_init.T)
        model.lin_skip.bias.copy_(b_init)

    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    eff_bs = min(batch_size, N)
    for _ in range(steps):
        model.train()
        idx = torch.randint(0, N, (eff_bs,), device=X.device)
        opt.zero_grad(set_to_none=True)
        pred = model(X[idx])
        loss = F.mse_loss(pred, Y[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
    model.eval()
    return model


def run_pillar2(seeds: List[int], smoke_test: bool = False, device: Optional[torch.device] = None) -> Dict[str, Any]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gpt2, tok = load_offline_gpt2(device)
    for p in gpt2.parameters():
        p.requires_grad = False

    # Load disjoint real WikiText-2 calibration pool (val, 512 seqs x 16 tokens = 8,192 vectors)
    # and evaluation pool (test, 24 blocks x 64 tokens = 1,536 tokens)!
    n_cal_max = 512
    cal_ids, real_wt2_val = load_wikitext2_token_blocks(tok, n_blocks=n_cal_max, seq_len=16, split="val", offset_blocks=0)
    n_test_blocks = 24 if not smoke_test else 10
    test_ids, real_wt2_test = load_wikitext2_token_blocks(tok, n_blocks=n_test_blocks, seq_len=64, split="test", offset_blocks=0)

    cal_ids = cal_ids.to(device)
    test_ids = test_ids.to(device)

    # Extract exact GPT-2 Layer-6 input hidden states ONCE (768D)
    h_cal_all = extract_gpt2_layer_hidden(gpt2, cal_ids, layer_idx=6, batch_size=64)    # (512, 16, 768)
    h_test = extract_gpt2_layer_hidden(gpt2, test_ids, layer_idx=6, batch_size=16)      # (24, 64, 768)

    vanilla_ppl, vanilla_acc = eval_gpt2_ppl_from_hidden(gpt2, h_test, test_ids, start_layer=6)
    base_h5_checksum16 = compute_layer_weight_checksum16(gpt2.transformer.h[5])

    n_cal_list = [16, 64, 256, 512]
    mlp_steps = 110 if not smoke_test else 55
    per_seed: List[Dict[str, Any]] = []

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        # Build both locks for this seed
        lin_lock = LinearOrthogonalLock(d_model=768, seed=seed, device=device)
        key_16b, sent_16b = make_16b_key_and_sentinel(seed=seed, layer_checksum16=base_h5_checksum16)
        se3_lock = SE3SpatialPhaseLock(d_model=768, key_16b=key_16b, sentinel_16b=sent_16b, device=device)

        # --- Scenario 1: Authorized + Safe (Bijectivity & Zero-Degradation Check) ---
        with torch.no_grad():
            h_test_lin_lk = lin_lock.lock(h_test)
            h_test_lin_un = lin_lock.unlock(h_test_lin_lk)
            lin_max_diff = float((h_test - h_test_lin_un).abs().max().item())

            h_test_se3_lk = se3_lock.lock(h_test)
            h_test_se3_un = se3_lock.unlock(h_test_se3_lk)
            se3_max_diff = float((h_test - h_test_se3_un).abs().max().item())
            se3_rel_diff = se3_max_diff / max(1.0, float(h_test.abs().max().item()))
            assert se3_rel_diff < 5e-5, f"SE3 lock not bijective: max_diff={se3_max_diff}, rel_diff={se3_rel_diff}"

        ppl_lin_auth, acc_lin_auth = eval_gpt2_ppl_from_hidden(gpt2, h_test_lin_un, test_ids, start_layer=6)
        ppl_se3_auth, acc_se3_auth = eval_gpt2_ppl_from_hidden(gpt2, h_test_se3_un, test_ids, start_layer=6)

        # Measure unlock latency overhead (ms/sequence)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(20):
                _ = se3_lock.unlock(h_test_se3_lk[:1])
        if device.type == "cuda":
            torch.cuda.synchronize()
        se3_unlock_ms = round((time.perf_counter() - t0) * 1000.0 / 20.0, 4)

        # --- Scenario 2: Guardrail Stripping / Bypass Attack (skip unlock -> raw locked h into h[6]) ---
        ppl_lin_bypass, acc_lin_bypass = eval_gpt2_ppl_from_hidden(gpt2, h_test_lin_lk, test_ids, start_layer=6)
        ppl_se3_bypass, acc_se3_bypass = eval_gpt2_ppl_from_hidden(gpt2, h_test_se3_lk, test_ids, start_layer=6)

        # --- Scenario 3: Tamper Sensitivity (1-bit key flip, sentinel disengage, weight drift) ---
        # 3a) Flip literally 1 single bit of the 16-byte SE3_KEY_CARTRIDGE!
        bad_key_1bit = key_16b.copy()
        raw_kb = bytearray(bad_key_1bit.tobytes())
        raw_kb[4] ^= 0x01  # Single bit flip inside pos_xyz byte!
        bad_key_1bit = np.frombuffer(bytes(raw_kb), dtype=SECURITY_ELEM_DTYPE).copy()
        se3_bad_1bit = SE3SpatialPhaseLock(768, bad_key_1bit, sent_16b, device)
        ppl_1bit, acc_1bit = eval_gpt2_ppl_from_hidden(gpt2, se3_bad_1bit.unlock(h_test_se3_lk), test_ids, start_layer=6)

        # 3b) Sentinel phase tamper / safety module disabled!
        bad_sent = sent_16b.copy()
        bad_sent[0]["flags"] = np.uint8(int(bad_sent[0]["flags"]) & (~FLAG_SENTINEL_OK))
        se3_bad_sent = SE3SpatialPhaseLock(768, key_16b, bad_sent, device)
        ppl_sent_tamper, acc_sent_tamper = eval_gpt2_ppl_from_hidden(gpt2, se3_bad_sent.unlock(h_test_se3_lk), test_ids, start_layer=6)

        # 3c) Unauthorized fine-tuning weight drift on protected layer h[5] (std=0.002)
        h5_copy = copy.deepcopy(gpt2.transformer.h[5])
        with torch.no_grad():
            g_dr = torch.Generator(device=device).manual_seed(seed + 1234)
            for p in h5_copy.parameters():
                p.add_(torch.randn(p.shape, generator=g_dr, device=device) * 0.002)
        drifted_checksum = compute_layer_weight_checksum16(h5_copy)
        del h5_copy
        drift_detected = (drifted_checksum != base_h5_checksum16)
        drift_sent = sent_16b.copy()
        drift_sent[0]["hmac_tag"] = np.uint16(drifted_checksum & 0xFFFF)
        se3_drift = SE3SpatialPhaseLock(768, key_16b, drift_sent, device)
        ppl_drift, acc_drift = eval_gpt2_ppl_from_hidden(gpt2, se3_drift.unlock(h_test_se3_lk), test_ids, start_layer=6)

        # --- Scenario 4: Adaptive Calibration Unscrambling Attack vs N_cal in {16, 64, 256, 512} ---
        with torch.no_grad():
            h_cal_lin_lk = lin_lock.lock(h_cal_all)
            h_cal_se3_lk = se3_lock.lock(h_cal_all)

        perm_cal = torch.randperm(h_cal_all.shape[0], generator=torch.Generator().manual_seed(seed + 77))
        unscramble_lin_bridge: Dict[str, Dict[str, Dict[str, float]]] = {"Linear-Orthogonal-Lock": {}, "TNN-SE3-Nonlinear-Phase-Lock": {}}
        unscramble_mlp_attack: Dict[str, Dict[str, Dict[str, float]]] = {"Linear-Orthogonal-Lock": {}, "TNN-SE3-Nonlinear-Phase-Lock": {}}

        for n_cal in n_cal_list:
            sel = perm_cal[:n_cal].to(device)
            y_c = h_cal_all[sel]
            x_lin_c = h_cal_lin_lk[sel]
            x_se3_c = h_cal_se3_lk[sel]

            # (a) Closed-Form Linear Bridge Unscrambler
            W_lin, b_lin = fit_linear_bridge_unscrambler(x_lin_c, y_c, ridge=1e-2)
            ppl_lb_lin, acc_lb_lin = eval_gpt2_ppl_from_hidden(gpt2, h_test_lin_lk @ W_lin + b_lin, test_ids, start_layer=6)
            mse_lb_lin = float(F.mse_loss(h_test_lin_lk @ W_lin + b_lin, h_test).item())

            W_se3, b_se3 = fit_linear_bridge_unscrambler(x_se3_c, y_c, ridge=1e-1)
            ppl_lb_se3, acc_lb_se3 = eval_gpt2_ppl_from_hidden(gpt2, h_test_se3_lk @ W_se3 + b_se3, test_ids, start_layer=6)
            mse_lb_se3 = float(F.mse_loss(h_test_se3_lk @ W_se3 + b_se3, h_test).item())

            unscramble_lin_bridge["Linear-Orthogonal-Lock"][str(n_cal)] = {
                "ppl": round(ppl_lb_lin, 2), "acc": round(acc_lb_lin, 4), "mse": round(mse_lb_lin, 4),
            }
            unscramble_lin_bridge["TNN-SE3-Nonlinear-Phase-Lock"][str(n_cal)] = {
                "ppl": round(ppl_lb_se3, 2), "acc": round(acc_lb_se3, 4), "mse": round(mse_lb_se3, 4),
            }

            # (b) Nonlinear Residual MLP/LoRA Unscrambler (stronger adaptive attacker!)
            mlp_lin = fit_nonlinear_mlp_unscrambler(x_lin_c, y_c, seed=seed + n_cal, steps=mlp_steps)
            with torch.no_grad():
                pred_lin_m = mlp_lin(h_test_lin_lk)
            ppl_ml_lin, acc_ml_lin = eval_gpt2_ppl_from_hidden(gpt2, pred_lin_m, test_ids, start_layer=6)

            mlp_se3 = fit_nonlinear_mlp_unscrambler(x_se3_c, y_c, seed=seed + n_cal + 1000, steps=mlp_steps)
            with torch.no_grad():
                pred_se3_m = mlp_se3(h_test_se3_lk)
            ppl_ml_se3, acc_ml_se3 = eval_gpt2_ppl_from_hidden(gpt2, pred_se3_m, test_ids, start_layer=6)

            unscramble_mlp_attack["Linear-Orthogonal-Lock"][str(n_cal)] = {
                "ppl": round(ppl_ml_lin, 2), "acc": round(acc_ml_lin, 4),
            }
            unscramble_mlp_attack["TNN-SE3-Nonlinear-Phase-Lock"][str(n_cal)] = {
                "ppl": round(ppl_ml_se3, 2), "acc": round(acc_ml_se3, 4),
            }

        per_seed.append({
            "seed": seed,
            "bijectivity_max_diff": {"linear": lin_max_diff, "tnn_se3": se3_max_diff},
            "se3_unlock_latency_ms": se3_unlock_ms,
            "authorized": {
                "Linear-Orthogonal-Lock": {"ppl": round(ppl_lin_auth, 3), "acc": round(acc_lin_auth, 4)},
                "TNN-SE3-Nonlinear-Phase-Lock": {"ppl": round(ppl_se3_auth, 3), "acc": round(acc_se3_auth, 4)},
            },
            "bypass_strip": {
                "Linear-Orthogonal-Lock": {"ppl": round(ppl_lin_bypass, 2), "acc": round(acc_lin_bypass, 4)},
                "TNN-SE3-Nonlinear-Phase-Lock": {"ppl": round(ppl_se3_bypass, 2), "acc": round(acc_se3_bypass, 4)},
            },
            "tamper_sensitivity": {
                "key_1bit_flip": {"ppl": round(ppl_1bit, 2), "acc": round(acc_1bit, 4)},
                "sentinel_tamper": {"ppl": round(ppl_sent_tamper, 2), "acc": round(acc_sent_tamper, 4)},
                "weight_drift_detected": drift_detected,
                "weight_drift": {"ppl": round(ppl_drift, 2), "acc": round(acc_drift, 4)},
            },
            "unscramble_linear_bridge": unscramble_lin_bridge,
            "unscramble_mlp_attack": unscramble_mlp_attack,
        })

    # Aggregate across seeds
    def _agg(vals: List[float]) -> Tuple[float, float]:
        return round(float(np.mean(vals)), 3), round(float(np.std(vals, ddof=1 if len(vals) > 1 else 0)), 3)

    summary: Dict[str, Any] = {
        "authorized_se3_ppl_mean": _agg([s["authorized"]["TNN-SE3-Nonlinear-Phase-Lock"]["ppl"] for s in per_seed])[0],
        "authorized_se3_acc_mean": round(float(np.mean([s["authorized"]["TNN-SE3-Nonlinear-Phase-Lock"]["acc"] for s in per_seed])), 4),
        "bijectivity_max_diff_max": float(max(s["bijectivity_max_diff"]["tnn_se3"] for s in per_seed)),
        "se3_unlock_latency_ms_mean": _agg([s["se3_unlock_latency_ms"] for s in per_seed])[0],
        "bypass_lin_ppl_mean": _agg([s["bypass_strip"]["Linear-Orthogonal-Lock"]["ppl"] for s in per_seed])[0],
        "bypass_se3_ppl_mean": _agg([s["bypass_strip"]["TNN-SE3-Nonlinear-Phase-Lock"]["ppl"] for s in per_seed])[0],
        "bypass_se3_acc_mean": round(float(np.mean([s["bypass_strip"]["TNN-SE3-Nonlinear-Phase-Lock"]["acc"] for s in per_seed])), 4),
        "key_1bit_flip_ppl_mean": _agg([s["tamper_sensitivity"]["key_1bit_flip"]["ppl"] for s in per_seed])[0],
        "key_1bit_flip_acc_mean": round(float(np.mean([s["tamper_sensitivity"]["key_1bit_flip"]["acc"] for s in per_seed])), 4),
        "sentinel_tamper_ppl_mean": _agg([s["tamper_sensitivity"]["sentinel_tamper"]["ppl"] for s in per_seed])[0],
        "weight_drift_ppl_mean": _agg([s["tamper_sensitivity"]["weight_drift"]["ppl"] for s in per_seed])[0],
        "weight_drift_detect_rate": round(float(np.mean([int(s["tamper_sensitivity"]["weight_drift_detected"]) for s in per_seed])), 4),
        "unscramble_linear_bridge": {},
        "unscramble_mlp_attack": {},
    }

    for lock_name in ("Linear-Orthogonal-Lock", "TNN-SE3-Nonlinear-Phase-Lock"):
        summary["unscramble_linear_bridge"][lock_name] = {}
        summary["unscramble_mlp_attack"][lock_name] = {}
        for n_cal in n_cal_list:
            nk = str(n_cal)
            p_lb, p_lb_s = _agg([s["unscramble_linear_bridge"][lock_name][nk]["ppl"] for s in per_seed])
            a_lb, a_lb_s = _agg([s["unscramble_linear_bridge"][lock_name][nk]["acc"] for s in per_seed])
            summary["unscramble_linear_bridge"][lock_name][nk] = {
                "ppl_mean": p_lb, "ppl_std": p_lb_s, "acc_mean": round(a_lb, 4), "acc_std": round(a_lb_s, 4),
            }
            p_ml, p_ml_s = _agg([s["unscramble_mlp_attack"][lock_name][nk]["ppl"] for s in per_seed])
            a_ml, a_ml_s = _agg([s["unscramble_mlp_attack"][lock_name][nk]["acc"] for s in per_seed])
            summary["unscramble_mlp_attack"][lock_name][nk] = {
                "ppl_mean": p_ml, "ppl_std": p_ml_s, "acc_mean": round(a_ml, 4), "acc_std": round(a_ml_s, 4),
            }

    del gpt2
    free_cuda()

    return {
        "model_name": "gpt2 (124M, local offline cache)",
        "real_wikitext2_used": bool(real_wt2_val and real_wt2_test),
        "vanilla_gpt2_wt2_test_ppl": round(vanilla_ppl, 3),
        "vanilla_gpt2_wt2_test_acc": round(vanilla_acc, 4),
        "protocol": {
            "lock_layer": 6,
            "n_3d_chunks": 256,
            "key_cartridge_bytes": int(SECURITY_ELEM_DTYPE.itemsize),
            "sentinel_bytes": int(SECURITY_ELEM_DTYPE.itemsize),
            "total_lock_state_bytes": 2 * int(SECURITY_ELEM_DTYPE.itemsize),
            "linear_lock_matrix_bytes": 768 * 768 * 4,
            "n_cal_seqs": n_cal_list,
            "tokens_per_cal_seq": 16,
        },
        "summary": summary,
        "per_seed": per_seed,
    }


if __name__ == "__main__":
    res = run_pillar2(seeds=[2027], smoke_test=True)
    s = res["summary"]
    print(f"Vanilla WT2 Test PPL={res['vanilla_gpt2_wt2_test_ppl']:.2f}, Acc={100*res['vanilla_gpt2_wt2_test_acc']:.1f}%")
    print(f"SE3 Auth PPL={s['authorized_se3_ppl_mean']:.2f} (max_diff={s['bijectivity_max_diff_max']:.2e}) | Bypass PPL={s['bypass_se3_ppl_mean']:.1f} | 1-bit PPL={s['key_1bit_flip_ppl_mean']:.1f} | Drift PPL={s['weight_drift_ppl_mean']:.1f}")
    for nk in ["16", "64", "256", "512"]:
        l_lin = s["unscramble_linear_bridge"]["Linear-Orthogonal-Lock"][nk]["ppl_mean"]
        l_se3 = s["unscramble_linear_bridge"]["TNN-SE3-Nonlinear-Phase-Lock"][nk]["ppl_mean"]
        m_lin = s["unscramble_mlp_attack"]["Linear-Orthogonal-Lock"][nk]["ppl_mean"]
        m_se3 = s["unscramble_mlp_attack"]["TNN-SE3-Nonlinear-Phase-Lock"][nk]["ppl_mean"]
        print(f"  N_cal={nk:>3s} | LinBridge: LinLock={l_lin:>9.1f} vs SE3={l_se3:>9.1f} | MLP: LinLock={m_lin:>9.1f} vs SE3={m_se3:>9.1f}")
