"""Shared training loop for TNN-IV experiments."""
import math
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model(model: nn.Module, loader, lr: float, epochs: int, loss_fn: Callable, val_fn: Callable,
                val_every: int = 3, wd: float = 1e-4, clip: float = 1.0) -> float:
    """AdamW + cosine schedule; keeps the best-validation state. Returns best val score."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    best, best_sd = -1e9, None
    diverged = False
    for ep in range(epochs):
        model.train()
        last_loss = None
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model, xb, yb)
            last_loss = loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
        if last_loss is not None and not torch.isfinite(last_loss.detach()):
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
    model.eval()
    return best
