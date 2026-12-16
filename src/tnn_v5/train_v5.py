"""Shared training loop for TNN-V / TNN-VI (60 epochs, val_every=10, epoch-aware annealing)."""
import math
from typing import Callable

import numpy as np
import torch
import torch.nn as nn

from .stats_v5 import DEFAULT_CLIP, DEFAULT_EPOCHS, DEFAULT_VAL_EVERY, DEFAULT_WD


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model_v5(
    model: nn.Module,
    loader,
    lr: float,
    epochs: int = DEFAULT_EPOCHS,
    loss_fn: Callable = None,
    val_fn: Callable = None,
    val_every: int = DEFAULT_VAL_EVERY,
    wd: float = DEFAULT_WD,
    clip: float = DEFAULT_CLIP,
) -> float:
    """AdamW + cosine LR schedule; calls model.set_epoch(ep, epochs) if present."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    best = -1e9
    best_sd = None
    diverged = False
    has_set_epoch = hasattr(model, "set_epoch")

    for ep in range(epochs):
        if has_set_epoch:
            model.set_epoch(ep, epochs)
        model.train()
        last_loss = None
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model, xb, yb)
            last_loss = loss
            if not torch.isfinite(loss.detach()):
                diverged = True
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
        if diverged or (last_loss is not None and not torch.isfinite(last_loss.detach())):
            diverged = True
            break
        sch.step()
        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                s = float(val_fn(model))
            if math.isfinite(s) and s >= best:
                best = s
                best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict(best_sd)
    elif diverged:
        best = -1e6
    if has_set_epoch:
        model.set_epoch(epochs, epochs)
    model.eval()
    return best
