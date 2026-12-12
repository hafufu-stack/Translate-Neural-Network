"""Shared training / evaluation utilities for TNN v2 experiments (Exp 13-16)."""
from typing import Callable, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_generic(model: nn.Module, loader, device, epochs: int, lr: float,
                  loss_fn: Callable, val_fn: Optional[Callable] = None, val_every: int = 6,
                  wd: float = 1e-4, eta_min: float = 1.5e-4, clip: float = 2.0) -> float:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=eta_min)
    best, best_sd = -1.0, None
    for ep in range(epochs):
        model.train()
        tau = max(0.45, 0.95 - 0.50 * (ep / max(1, epochs - 1)))
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model, xb, yb, tau)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
        sch.step()
        if val_fn is not None and ((ep + 1) % val_every == 0 or ep == epochs - 1):
            model.eval()
            acc = val_fn(model)
            if acc >= best:
                best = acc
                best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_sd is not None:
        model.load_state_dict(best_sd)
    return best


def cls_loss_tnn(aux_coef: float = 0.10):
    def fn(model, xb, yb, tau):
        out, aux = model(xb, tau_morph=tau, return_aux_loss=True)
        return F.cross_entropy(out, yb) + aux_coef * aux
    return fn


def cls_loss_plain(model, xb, yb, tau):
    return F.cross_entropy(model(xb), yb)


@torch.no_grad()
def accuracy(model: nn.Module, loader, tnn: bool = True, **kw) -> float:
    model.eval()
    ok, tot = 0, 0
    for xb, yb in loader:
        out = model(xb, tau_morph=0.5, **kw) if tnn else model(xb, **kw)
        ok += int((out.argmax(-1) == yb).sum().item())
        tot += yb.size(0)
    return ok / max(1, tot)
