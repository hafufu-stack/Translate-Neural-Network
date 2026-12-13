"""Shared training / evaluation harness for Exp 21-23."""
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .stats_v4 import describe_10seed, paired_test_10seed, add_holm


# ---------------------------------------------------------------- symbol streams (Exp 21A / 23A)
def stream_loss(model, xb, yb, start: int = 2):
    out = model(xb, return_sequence=True)
    d_out = out.shape[-1]
    return F.cross_entropy(out[:, start:].reshape(-1, d_out), yb[:, start:].reshape(-1))


@torch.no_grad()
def per_step_acc(model, loader, **kw) -> np.ndarray:
    model.eval()
    ok, tot, T = None, 0, None
    preds = []
    for xb, yb in loader:
        out = model(xb, return_sequence=True, **kw)
        c = (out.argmax(-1) == yb).float()
        ok = c.sum(0) if ok is None else ok + c.sum(0)
        tot += yb.size(0)
        preds.append(c)
    return (ok / tot * 100.0).cpu().numpy(), torch.cat(preds, 0)


def symbol_val_score(model, ld) -> float:
    acc, _ = per_step_acc(model, ld["val"])
    return float(acc[2:].mean())


def symbol_metrics(model, ld, which: str = "test", lags_key: str = "test_lags", shift: int = 9, **kw) -> Dict[str, float]:
    acc, correct = per_step_acc(model, ld[which], **kw)
    lag_idx = ld[lags_key].to(correct.device)
    res = {
        "overall": float(acc[2:].mean()),
        "pre": float(acc[4:shift].mean()),
        "shock": float(acc[shift:shift + 2].mean()),
        "post": float(acc[shift + 2:].mean()),
        "per_step": acc.tolist(),
    }
    T = correct.shape[1]
    for li, lag in enumerate(ld["lags"]):
        m = (lag_idx[:, shift + 2:] == li)
        res[f"lag{lag}"] = float(correct[:, shift + 2:][m].mean().item() * 100.0) if m.any() else float("nan")
    return res


# ---------------------------------------------------------------- digits (Exp 21B / 22B / 23B)
def digits_loss(model, xb, yb):
    return F.cross_entropy(model(xb), yb)


@torch.no_grad()
def final_acc(model, loader, **kw) -> float:
    model.eval()
    ok = tot = 0
    for xb, yb in loader:
        ok += int((model(xb, **kw).argmax(-1) == yb).sum().item())
        tot += yb.size(0)
    return ok / max(1, tot) * 100.0


# ---------------------------------------------------------------- kv associative (Exp 22A)
def kv_loss(model, xb, yb):
    return F.binary_cross_entropy_with_logits(model(xb), yb)


@torch.no_grad()
def kv_val_score(model, ld) -> float:
    model.eval()
    err = tot = 0
    for xb, yb in ld["val"]:
        pred = (model(xb) > 0).float()
        err += int((pred != yb).sum().item())
        tot += yb.numel()
    return -err / tot * 100.0


@torch.no_grad()
def kv_metrics(model, ld, n_params: int, macs: float) -> Dict[str, float]:
    from .benchmarks_v4 import fano_mi, h2
    model.eval()
    V = ld["codebook"].to(next(model.parameters()).device)
    M = ld["M"]
    bit_err = tot_bits = 0
    correct = tot = 0
    off = 0
    idx_all = ld["test_idx"].to(V.device)
    for xb, yb in ld["test"]:
        lg = model(xb)
        pred = (lg > 0).float()
        bit_err += int((pred != yb).sum().item())
        tot_bits += yb.numel()
        # nearest codeword retrieval (soft Hamming via logits)
        sc = torch.sigmoid(lg)
        dist = (sc.unsqueeze(1) - V.unsqueeze(0)).abs().sum(-1)          # (B, M)
        guess = dist.argmin(-1)
        tgt = idx_all[off: off + xb.size(0)]
        correct += int((guess == tgt).sum().item())
        tot += xb.size(0)
        off += xb.size(0)
    p_bit = bit_err / tot_bits
    p_acc = correct / tot
    stored = 8.0 * M * max(0.0, 1.0 - h2(p_bit))
    return {
        "bit_error": p_bit,
        "retrieval_acc": p_acc * 100.0,
        "fano_mi_bits": fano_mi(M, p_acc),
        "stored_bits": stored,
        "bits_per_param": stored / n_params,
        "bits_per_1k_macs": stored / (macs / 1000.0),
    }


# ---------------------------------------------------------------- statistics helper
def stats_block(per_seed: Dict[str, Dict[str, list]], pairs, metrics, tost: float = 1.0):
    """per_seed[cond][metric] -> list over seeds. Returns describe + holm-corrected paired tests per metric."""
    desc = {c: {m: describe_10seed(per_seed[c][m]) for m in metrics} for c in per_seed}
    tests = {}
    for m in metrics:
        fam = {}
        for a, b in pairs:
            fam[f"{a}__vs__{b}"] = paired_test_10seed(per_seed[a][m], per_seed[b][m], tost)
        tests[m] = add_holm(fam, "p_t")
    return desc, tests
