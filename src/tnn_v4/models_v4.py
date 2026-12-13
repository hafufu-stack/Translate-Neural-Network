"""TNN-IV model wrapper (6 geometry/delay conditions C1..C6) and CUDA Graph wrapper."""
from typing import Dict, Optional

import torch
import torch.nn as nn

from .myelinated_cell import MyelinCore, apply_lesion, make_alive_mask

CONDITIONS: Dict[str, Dict] = {
    "C1_ContentAttn_NoDelay": dict(pos_mode="none", coupling="myelinated", delay=False),
    "C2_StaticPos_CoupledDelay": dict(pos_mode="static", coupling="coupled", delay=True),
    "C3_DynamicPos_CoupledDelay": dict(pos_mode="dynamic", coupling="coupled", delay=True),
    "C4_RandomPos_MyelinatedDelay": dict(pos_mode="random", coupling="myelinated", delay=True),
    "C5_StaticPos_MyelinatedDelay": dict(pos_mode="static", coupling="myelinated", delay=True),
    "C6_DynamicPos_MyelinatedDelay": dict(pos_mode="dynamic", coupling="myelinated", delay=True),
}


class MyelinatedTNNModel(nn.Module):
    def __init__(self, d_in: int, d_out: int, n_elements: int = 16, d_h: int = 20,
                 l_buf: int = 12, ro_hidden: int = 16, static_steps: int = 6, **cond):
        super().__init__()
        self.core = MyelinCore(d_in, d_out, n_elements, d_h, l_buf, ro_hidden=ro_hidden, **cond)
        self.d_in, self.d_out, self.N = d_in, d_out, n_elements
        self.static_steps = static_steps

    def forward(self, x: torch.Tensor, return_sequence: bool = False, lesion_frac: float = 0.0,
                lesion_step: int = 4, lesion_seed: int = 999, reconfig_on: bool = True,
                freeze_geom: bool = False, mask_dead_senders: Optional[bool] = None,
                motion_after_lesion: Optional[bool] = None):
        core = self.core
        is_seq = x.dim() == 3
        B = x.shape[0]
        T = x.shape[1] if is_seq else self.static_steps
        st = core.init_state(B)
        alive = None
        outs = []
        ext_all = core.encode(x)                       # (B, T, N, dh) or (B, N, dh)
        use_mask = reconfig_on if mask_dead_senders is None else mask_dead_senders
        use_motion = reconfig_on if motion_after_lesion is None else motion_after_lesion
        for t in range(T):
            if lesion_frac > 0.0 and alive is None and t >= lesion_step:
                alive = make_alive_mask(B, self.N, lesion_frac, lesion_seed, x.device, x.dtype)
                st = apply_lesion(st, alive)
            ext = ext_all[:, t] if is_seq else ext_all * (1.0 if t == 0 else 0.6)
            if alive is not None:
                ext = ext * alive.unsqueeze(-1)
            frz = freeze_geom or (alive is not None and not use_motion)
            st = core.step(st, ext, alive=alive, reconfig_on=use_mask, freeze_geom=frz)
            if return_sequence or t == T - 1:
                outs.append(core.readout(st["h"], alive))
        return torch.stack(outs, dim=1) if return_sequence else outs[-1]


class CUDAGraphV4Wrapper:
    """Captures a fixed-shape eval forward of any v4 model."""

    def __init__(self, model: nn.Module, example_x: torch.Tensor, **kw):
        self.model = model.eval()
        self.static_x = example_x.clone()
        self.kw = kw
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.no_grad():
            with torch.cuda.stream(s):
                for _ in range(3):
                    self.model(self.static_x, **kw)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.no_grad():
            with torch.cuda.graph(self.graph):
                self.static_out = self.model(self.static_x, **kw)

    def __call__(self, x: torch.Tensor, **_):
        self.static_x.copy_(x)
        self.graph.replay()
        return self.static_out
