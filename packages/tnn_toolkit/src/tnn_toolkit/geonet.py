"""Distance-Only White-Box Morphological Circuits (TNN Monograph v8, Part XIX: Exp 82-85).

Implements strictly distance-coupled 3D neural circuits with ZERO content-based attention
(no ``q^T k`` routing) and ONE shared ``nn.GRUCell`` across all elements:
  - ``GeoNet``: Static-coordinate learnable 3D circuit supporting ``boundary="box"``,
    ``boundary="sphere"`` (radial ball norm constraint avoiding cube-wall degeneracy), and
    ``boundary="periodic"`` (3-torus minimum-image distance removing walls entirely).
  - ``DynamicGeoNet``: Inference-time 3D morphing circuit supporting ``mode="pure_geometric"``
    (context enters ONLY the shared 3D velocity field), ``mode="dual_mobile"``, and
    ``mode="static_control"`` (strictly immobile coordinates at inference).
  - Causal interpretability & visualization suite:
      * ``evaluate_dissociation`` (DDI with explicit solved/unsolved reporting + Moran's I
        strictly segregated as a reference-only diagnostic due to ~40% negative-control FP)
      * ``voronoi_pathway_ablation`` (pure-3D nearest-output-port Voronoi pathway lesioning)
      * ``patch_trajectory`` (counterfactual 3D coordinate trajectory replacement)
      * ``interchange_intervention`` (MIB-compliant distributed spatial cluster state swap)
      * ``export_3d_html`` (100% offline zero-CDN HTML5 Canvas rotatable & animated viewer)
"""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import json
import math
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._base import SerializableReport, sanitize_for_json

BoundaryMode = Literal["box", "sphere", "periodic"]
DynamicMode = Literal["pure_geometric", "dual_mobile", "static_control"]


def project_coordinates(
    coords: torch.Tensor,
    box: float = 1.5,
    boundary: BoundaryMode = "box",
) -> torch.Tensor:
    """Project 3D coordinates onto the selected spatial boundary domain.

    Args:
        coords: Coordinate tensor of shape ``(..., 3)``.
        box: Half-width (for ``"box"``/``"periodic"``) or ball radius (for ``"sphere"``).
        boundary: One of ``"box"``, ``"sphere"``, or ``"periodic"``.

    Returns:
        Projected coordinate tensor of the same shape.
    """
    b = float(box)
    if boundary == "box":
        return coords.clamp(-b, b)
    if boundary == "sphere":
        norms = torch.linalg.vector_norm(coords, dim=-1, keepdim=True).clamp(min=1e-8)
        scale = torch.clamp(b / norms, max=1.0)
        return coords * scale
    if boundary == "periodic":
        period = 2.0 * b
        return torch.remainder(coords + b, period) - b
    raise ValueError(f"Unknown boundary mode: {boundary!r}. Expected 'box', 'sphere', or 'periodic'.")


def pairwise_sqdist(
    a: torch.Tensor,
    b: torch.Tensor,
    boundary: BoundaryMode = "box",
    box: float = 1.5,
) -> torch.Tensor:
    """Compute pairwise squared 3D distances supporting box, sphere, and periodic torus metrics.

    Args:
        a: Tensor of shape ``(N, 3)`` or ``(B, N, 3)``.
        b: Tensor of shape ``(M, 3)`` or ``(B, M, 3)``.
        boundary: Spatial boundary geometry (``"periodic"`` uses minimum-image torus distance).
        box: Half-size of the 3D domain (torus side length is ``2 * box``).

    Returns:
        Squared distance tensor of shape ``(N, M)`` or ``(B, N, M)``.
    """
    if a.ndim == 2 and b.ndim == 2:
        diff = a[:, None, :] - b[None, :, :]
    elif a.ndim == 3 and b.ndim == 3:
        diff = a[:, :, None, :] - b[:, None, :, :]
    else:
        raise ValueError(f"Unsupported coordinate shapes for pairwise_sqdist: {tuple(a.shape)}, {tuple(b.shape)}")

    if boundary == "periodic":
        period = 2.0 * float(box)
        diff = diff - period * torch.round(diff / period)
    return (diff * diff).sum(dim=-1)


def _kmeans_3d(
    coords: torch.Tensor,
    k: int,
    boundary: BoundaryMode = "box",
    box: float = 1.5,
    n_init: int = 20,
    max_iter: int = 50,
    seed: int = 0,
) -> torch.Tensor:
    """Deterministic pure-position k-means clustering respecting the boundary metric."""
    x = coords.detach().cpu().float()
    n = x.shape[0]
    if k <= 1:
        return torch.zeros(n, dtype=torch.long)
    if k > n:
        raise ValueError(f"Cannot cluster n={n} elements into k={k} clusters.")

    best_inertia: float | None = None
    best_labels: torch.Tensor | None = None
    period = 2.0 * float(box)

    for trial in range(n_init):
        g = torch.Generator().manual_seed(int(seed) * 97 + trial)
        perm = torch.randperm(n, generator=g)
        centers = x[perm[:k]].clone()
        labels = torch.zeros(n, dtype=torch.long)
        for _ in range(max_iter):
            d2 = pairwise_sqdist(x, centers, boundary=boundary, box=box)
            new_labels = d2.argmin(dim=1)
            if torch.equal(new_labels, labels):
                break
            labels = new_labels
            for cid in range(k):
                mask = labels == cid
                if mask.any():
                    pts = x[mask]
                    if boundary == "periodic":
                        ang = pts * (2.0 * math.pi / period)
                        mean_ang = torch.atan2(torch.sin(ang).mean(dim=0), torch.cos(ang).mean(dim=0))
                        centers[cid] = mean_ang * (period / (2.0 * math.pi))
                    else:
                        centers[cid] = pts.mean(dim=0)
                else:
                    min_d2 = d2.min(dim=1).values
                    centers[cid] = x[int(min_d2.argmax().item())]
        final_d2 = pairwise_sqdist(x, centers, boundary=boundary, box=box)
        inertia = float(final_d2[torch.arange(n), labels].sum().item())
        if best_inertia is None or inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.clone()
    assert best_labels is not None
    return best_labels


def _morans_i_reference(
    effects: np.ndarray,
    coords: torch.Tensor,
    sigma: float,
    boundary: BoundaryMode,
    box: float,
    n_perm: int = 200,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute spatial autocorrelation Moran's I strictly as a non-primary reference diagnostic."""
    n = effects.shape[0]
    if effects.ndim == 2 and effects.shape[1] >= 2:
        pref = effects[:, 0] - effects[:, 1]
    else:
        pref = effects.reshape(-1)
    z = pref - pref.mean()
    denom = float(np.dot(z, z))
    if denom < 1e-12:
        return {
            "value": None,
            "p_perm": None,
            "warning": "Reference only (zero variance in preference; Moran's I yields ~40% false positives on shared controls in Exp 82).",
        }
    with torch.no_grad():
        d2 = pairwise_sqdist(coords.detach().cpu().float(), coords.detach().cpu().float(), boundary=boundary, box=box)
        w = torch.exp(-d2 / (2.0 * sigma * sigma)) * (1.0 - torch.eye(n))
        w_np = w.numpy().astype(np.float64)
    w_sum = float(w_np.sum())
    if w_sum < 1e-12:
        return {
            "value": None,
            "p_perm": None,
            "warning": "Reference only (zero spatial weight sum; do not use Moran's I as primary modularity evidence).",
        }
    obs = float((n / w_sum) * (z @ w_np @ z) / denom)
    rng = np.random.default_rng(int(seed) + 12345)
    ge_cnt = 0
    for _ in range(max(1, n_perm)):
        zp = rng.permutation(z)
        val = float((n / w_sum) * (zp @ w_np @ zp) / denom)
        if val >= obs - 1e-12:
            ge_cnt += 1
    p_val = (ge_cnt + 1.0) / float(max(1, n_perm) + 1.0)
    return {
        "value": round(obs, 6),
        "p_perm": round(p_val, 6),
        "warning": "Reference only: Moran's I exhibits ~40% false positives on shared-input negative controls (Exp 82). Rely on DDI and Voronoi pathway ablation.",
    }


class GeoNet(nn.Module):
    """Strictly distance-coupled 3D white-box neural circuit with a single shared ``GRUCell``.

    Contains ZERO content-based attention (``q^T k``) and ZERO per-element weights. Elements
    communicate solely through isotropic Gaussian proximity ``K(a, b) = exp(-d^2(a, b) / (2 sigma^2))``.

    Args:
        n_elements: Number of spatial elements ``N``.
        d_hidden: Shared ``GRUCell`` hidden width ``D``.
        t_steps: Number of synchronous message-passing steps ``T_MP``.
        n_inputs: Number of discrete input ports.
        n_outputs: Number of discrete output ports (tasks).
        vocab_size: Cardinality of discrete token inputs/outputs ``P``.
        sigma: Gaussian coupling length scale.
        r_min: Short-range steric repulsion radius.
        box: Boundary half-width (``"box"``/``"periodic"``) or ball radius (``"sphere"``).
        boundary: Spatial boundary geometry (``"box"``, ``"sphere"``, or ``"periodic"``).
        frozen_geometry: If ``True``, freezes 3D coordinates (negative/static geometry control).
    """

    coupling_mode: str = "distance_gaussian_only"

    def __init__(
        self,
        n_elements: int = 32,
        d_hidden: int = 16,
        t_steps: int = 5,
        n_inputs: int = 4,
        n_outputs: int = 2,
        vocab_size: int = 5,
        sigma: float = 0.6,
        r_min: float = 0.35,
        box: float = 1.5,
        boundary: BoundaryMode = "box",
        frozen_geometry: bool = False,
    ) -> None:
        super().__init__()
        if boundary not in ("box", "sphere", "periodic"):
            raise ValueError(f"Unsupported boundary: {boundary!r}")
        self.n_elements = int(n_elements)
        self.d_hidden = int(d_hidden)
        self.t_steps = int(t_steps)
        self.n_inputs = int(n_inputs)
        self.n_outputs = int(n_outputs)
        self.vocab_size = int(vocab_size)
        self.sigma = float(sigma)
        self.r_min = float(r_min)
        self.box = float(box)
        self.boundary: BoundaryMode = boundary
        self.frozen_geometry = bool(frozen_geometry)

        init_scale = 0.75 * self.box
        pos_init = project_coordinates((torch.rand(self.n_elements, 3) * 2.0 - 1.0) * init_scale, self.box, self.boundary)
        qin_init = project_coordinates((torch.rand(self.n_inputs, 3) * 2.0 - 1.0) * init_scale, self.box, self.boundary)
        qout_init = project_coordinates((torch.rand(self.n_outputs, 3) * 2.0 - 1.0) * init_scale, self.box, self.boundary)

        self.pos = nn.Parameter(pos_init, requires_grad=not self.frozen_geometry)
        self.qin = nn.Parameter(qin_init, requires_grad=not self.frozen_geometry)
        self.qout = nn.Parameter(qout_init, requires_grad=not self.frozen_geometry)

        self.emb = nn.Parameter(torch.randn(self.n_inputs, self.vocab_size, self.d_hidden) * 0.5)
        self.msg = nn.Linear(self.d_hidden, self.d_hidden, bias=False)
        self.cell = nn.GRUCell(2 * self.d_hidden, self.d_hidden)
        self.head = nn.Parameter(torch.randn(self.n_outputs, self.d_hidden, self.vocab_size) * 0.3)
        self.bias = nn.Parameter(torch.zeros(self.n_outputs, self.vocab_size))
        self.register_buffer("_eye", torch.eye(self.n_elements), persistent=False)

    @torch.no_grad()
    def project_boundary_(self) -> None:
        """Project ``pos``, ``qin``, and ``qout`` in-place onto the configured spatial boundary."""
        self.pos.data.copy_(project_coordinates(self.pos.data, self.box, self.boundary))
        self.qin.data.copy_(project_coordinates(self.qin.data, self.box, self.boundary))
        self.qout.data.copy_(project_coordinates(self.qout.data, self.box, self.boundary))

    def couplings(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute distance-only Gaussian coupling matrices ``(K_ee, K_in, K_out)``."""
        inv_2s2 = 1.0 / (2.0 * self.sigma * self.sigma)
        eye = self._eye.to(device=self.pos.device, dtype=self.pos.dtype)
        k_ee = torch.exp(-pairwise_sqdist(self.pos, self.pos, self.boundary, self.box) * inv_2s2) * (1.0 - eye)
        k_in = torch.exp(-pairwise_sqdist(self.pos, self.qin, self.boundary, self.box) * inv_2s2)
        k_out = torch.exp(-pairwise_sqdist(self.qout, self.pos, self.boundary, self.box) * inv_2s2)
        return k_ee, k_in, k_out

    def geometry_penalty(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(wiring_cost, repulsion_cost)`` respecting the configured boundary geometry."""
        k_ee, _, _ = self.couplings()
        wire = k_ee.sum() / float(self.n_elements)
        d = (pairwise_sqdist(self.pos, self.pos, self.boundary, self.box) + 1e-9).sqrt()
        repel = (F.relu(self.r_min - d).triu(diagonal=1) ** 2).sum() / float(self.n_elements)
        return wire, repel

    def forward(
        self,
        x: torch.Tensor,
        alive: torch.Tensor | None = None,
        return_states: bool = False,
        state_override: tuple[torch.Tensor, list[int], int | Literal["all"]] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Run synchronous distance-coupled message passing over input indices ``x``.

        Args:
            x: Integer token matrix of shape ``(B, n_inputs)``.
            alive: Optional element survival mask of shape ``(n_elements,)`` in ``{0, 1}``.
            return_states: If ``True``, returns ``(logits, states_per_step)``.
            state_override: Internal hook for ``interchange_intervention`` specifying
                ``(source_states [T, B, N, D], element_indices, step_or_all)``.

        Returns:
            Logits of shape ``(B, n_outputs, vocab_size)`` (or tuple with per-step hidden states).
        """
        bsz = x.shape[0]
        device = x.device
        a = torch.ones(self.n_elements, device=device, dtype=torch.float32) if alive is None else alive.to(device).float()
        k_ee, k_in, k_out = self.couplings()
        k_ee = k_ee * a[:, None] * a[None, :]

        port = torch.stack([self.emb[i][x[:, i]] for i in range(self.n_inputs)], dim=1)  # (B, n_in, D)
        u = torch.einsum("ik,bkd->bid", k_in / (k_in.sum(dim=0, keepdim=True) + 1e-6), port) * float(self.n_inputs)
        h = x.new_zeros((bsz, self.n_elements, self.d_hidden), dtype=torch.float32)
        states: list[torch.Tensor] = []

        for t in range(self.t_steps):
            m = torch.einsum("ij,bjd->bid", k_ee, self.msg(h)) / 2.0
            h = self.cell(
                torch.cat([m, u], dim=-1).reshape(bsz * self.n_elements, 2 * self.d_hidden),
                h.reshape(bsz * self.n_elements, self.d_hidden),
            ).reshape(bsz, self.n_elements, self.d_hidden) * a[None, :, None]
            if state_override is not None:
                src_states, elem_idx, step_spec = state_override
                apply_here = (step_spec == "all") or (
                    isinstance(step_spec, int) and ((step_spec if step_spec >= 0 else self.t_steps + step_spec) == t)
                )
                if apply_here and elem_idx:
                    h = h.clone()
                    h[:, elem_idx, :] = src_states[t][:, elem_idx, :].to(device=device, dtype=h.dtype)
            if return_states:
                states.append(h.detach().clone())

        w = k_out * a[None, :]
        r = torch.einsum("ti,bid->btd", w / (w.sum(dim=1, keepdim=True) + 1e-6), h) * 3.0
        logits = torch.einsum("btd,tdp->btp", r, self.head) + self.bias
        if return_states:
            return logits, states
        return logits

    def fit_task(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        steps: int = 1200,
        lr: float = 1e-2,
        lam: float = 0.03,
        batch_size: int = 128,
        seed: int = 0,
    ) -> dict[str, float]:
        """Convenience trainer with cosine LR decay, 20%-60% wiring ramp, and boundary projection.

        Args:
            x: Training input tokens ``(M, n_inputs)``.
            y: Training target labels ``(M, n_outputs)``.
            steps: Gradient update steps.
            lr: Initial Adam learning rate.
            lam: Wiring penalty coefficient ``lambda``.
            batch_size: Mini-batch size.
            seed: Deterministic mini-batch RNG seed.

        Returns:
            Dictionary containing final ``loss`` and ``min_acc``.
        """
        device = self.pos.device
        x_dev = x.to(device)
        y_dev = y.to(device)
        opt = torch.optim.Adam([p for p in self.parameters() if p.requires_grad], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, steps), eta_min=lr * 0.1)
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        n_samples = x_dev.shape[0]
        last_loss = 0.0

        self.train()
        ce_gate_open = False
        for step in range(steps):
            if batch_size >= n_samples:
                xb, yb = x_dev, y_dev
            else:
                idx = torch.randint(0, n_samples, (batch_size,), generator=g).to(device)
                xb, yb = x_dev[idx], y_dev[idx]
            logits = self(xb)
            ce = sum(F.cross_entropy(logits[:, t], yb[:, t]) for t in range(self.n_outputs))
            if float(ce.detach().item()) < 0.8 * float(self.n_outputs):
                ce_gate_open = True
            wire, repel = self.geometry_penalty()
            ramp = min(1.0, max(0.0, (step - steps * 0.25) / max(1.0, steps * 0.40))) if ce_gate_open else 0.0
            loss = ce + lam * ramp * wire + repel
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            opt.step()
            sched.step()
            if not self.frozen_geometry:
                self.project_boundary_()
            last_loss = float(loss.item())

        self.eval()
        with torch.no_grad():
            full_logits = self(x_dev)
            accs = [(full_logits[:, t].argmax(-1) == y_dev[:, t]).float().mean().item() for t in range(self.n_outputs)]
        return {"loss": round(last_loss, 6), "min_acc": round(float(min(accs)), 6)}


class DynamicGeoNet(nn.Module):
    """Inference-time 3D morphing distance-only circuit (Part XIX, Exp 84).

    Extends static Brain-Inspired Modular Training (BIMT) into dynamic inference-time 3D
    coordinate trajectories ``P(t)``:
      - ``mode="pure_geometric"``: Context ``c`` drives ONLY the shared 3D velocity field
        ``v_net([p(t), onehot(c), t_norm])`` and NEVER enters ``GRUCell`` inputs.
      - ``mode="dual_mobile"``: Context ``c`` drives both ``v_net`` and a context input port.
      - ``mode="static_control"``: Coordinates stay immobile at inference (``Delta p == 0``)
        while context enters via the context input port (parameter-matched control).

    Args:
        mode: One of ``"pure_geometric"``, ``"dual_mobile"``, or ``"static_control"``.
        n_elements: Number of spatial elements ``N``.
        d_hidden: Shared ``GRUCell`` hidden width.
        t_steps: Number of message-passing & morphing steps ``T_MP``.
        n_inputs: Number of discrete data input ports.
        n_contexts: Number of discrete context regimes (default ``2``).
        vocab_size: Discrete token cardinality ``P``.
        sigma: Gaussian coupling width.
        r_min: Repulsion radius.
        box: Boundary half-width or ball radius.
        boundary: Spatial boundary mode (``"box"``, ``"sphere"``, or ``"periodic"``).
        step_scale: Maximum per-step displacement multiplier.
        v_hidden: Hidden width of the shared velocity MLP ``v_net``.
    """

    coupling_mode: str = "distance_gaussian_only"

    def __init__(
        self,
        mode: DynamicMode = "pure_geometric",
        n_elements: int = 24,
        d_hidden: int = 16,
        t_steps: int = 5,
        n_inputs: int = 4,
        n_contexts: int = 2,
        vocab_size: int = 5,
        sigma: float = 0.6,
        r_min: float = 0.35,
        box: float = 1.5,
        boundary: BoundaryMode = "box",
        step_scale: float = 0.65,
        v_hidden: int = 32,
    ) -> None:
        super().__init__()
        if mode not in ("pure_geometric", "dual_mobile", "static_control"):
            raise ValueError(f"Unknown DynamicGeoNet mode: {mode!r}")
        if boundary not in ("box", "sphere", "periodic"):
            raise ValueError(f"Unknown boundary mode: {boundary!r}")

        self.mode: DynamicMode = mode
        self.n_elements = int(n_elements)
        self.d_hidden = int(d_hidden)
        self.t_steps = int(t_steps)
        self.n_inputs = int(n_inputs)
        self.n_contexts = int(n_contexts)
        self.vocab_size = int(vocab_size)
        self.sigma = float(sigma)
        self.r_min = float(r_min)
        self.box = float(box)
        self.boundary: BoundaryMode = boundary
        self.step_scale = float(step_scale)

        self.use_motion = mode in ("pure_geometric", "dual_mobile")
        self.use_ctx_port = mode in ("dual_mobile", "static_control")

        init_scale = 0.72 * self.box
        self.pos0 = nn.Parameter(
            project_coordinates((torch.rand(self.n_elements, 3) * 2.0 - 1.0) * init_scale, self.box, self.boundary)
        )
        self.qin_data = nn.Parameter(
            project_coordinates((torch.rand(self.n_inputs, 3) * 2.0 - 1.0) * init_scale, self.box, self.boundary)
        )
        if self.use_ctx_port:
            self.qin_ctx: nn.Parameter | None = nn.Parameter(
                project_coordinates((torch.rand(1, 3) * 2.0 - 1.0) * init_scale, self.box, self.boundary)
            )
            self.emb_ctx: nn.Parameter | None = nn.Parameter(torch.randn(self.n_contexts, self.d_hidden) * 0.5)
        else:
            self.qin_ctx = None
            self.emb_ctx = None

        self.qout = nn.Parameter(
            project_coordinates((torch.rand(1, 3) * 2.0 - 1.0) * init_scale, self.box, self.boundary)
        )
        self.emb_data = nn.Parameter(torch.randn(self.n_inputs, self.vocab_size, self.d_hidden) * 0.5)
        self.msg = nn.Linear(self.d_hidden, self.d_hidden, bias=False)
        self.cell = nn.GRUCell(2 * self.d_hidden, self.d_hidden)
        self.head = nn.Parameter(torch.randn(self.d_hidden, self.vocab_size) * 0.3)
        self.bias = nn.Parameter(torch.zeros(self.vocab_size))

        if self.use_motion:
            self.v_net: nn.Sequential | None = nn.Sequential(
                nn.Linear(3 + self.n_contexts + 1, int(v_hidden)),
                nn.Tanh(),
                nn.Linear(int(v_hidden), 3),
            )
            nn.init.uniform_(self.v_net[2].weight, -0.15, 0.15)
            nn.init.zeros_(self.v_net[2].bias)
        else:
            self.v_net = None

        self.register_buffer("_eye", torch.eye(self.n_elements), persistent=False)

    @torch.no_grad()
    def project_boundary_(self) -> None:
        """Project initial positions and ports in-place onto the configured spatial boundary."""
        self.pos0.data.copy_(project_coordinates(self.pos0.data, self.box, self.boundary))
        self.qin_data.data.copy_(project_coordinates(self.qin_data.data, self.box, self.boundary))
        self.qout.data.copy_(project_coordinates(self.qout.data, self.box, self.boundary))
        if self.qin_ctx is not None:
            self.qin_ctx.data.copy_(project_coordinates(self.qin_ctx.data, self.box, self.boundary))

    def compute_trajectories(self) -> torch.Tensor:
        """Compute deterministic 3D coordinate trajectories for all contexts ``0..n_contexts-1``.

        Returns:
            Tensor of shape ``(n_contexts, t_steps, n_elements, 3)``.
        """
        device = self.pos0.device
        if not self.use_motion or self.v_net is None:
            p_proj = project_coordinates(self.pos0, self.box, self.boundary)
            return p_proj.unsqueeze(0).unsqueeze(0).expand(self.n_contexts, self.t_steps, self.n_elements, 3)

        p = project_coordinates(self.pos0, self.box, self.boundary).unsqueeze(0).expand(self.n_contexts, self.n_elements, 3).clone()
        c_oh = torch.eye(self.n_contexts, device=device).unsqueeze(1).expand(self.n_contexts, self.n_elements, self.n_contexts)
        frames: list[torch.Tensor] = []
        for t in range(self.t_steps):
            t_feat = torch.full((self.n_contexts, self.n_elements, 1), float(t) / float(max(1, self.t_steps - 1)), device=device)
            dp = self.step_scale * torch.tanh(self.v_net(torch.cat([p, c_oh, t_feat], dim=-1)))
            p = project_coordinates(p + dp, self.box, self.boundary)
            frames.append(p)
        return torch.stack(frames, dim=1)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        alive: torch.Tensor | None = None,
        trajectory_override: torch.Tensor | None = None,
        return_aux: bool = False,
        return_states: bool = False,
        state_override: tuple[torch.Tensor, list[int], int | Literal["all"]] | None = None,
    ) -> Any:
        """Execute dynamic distance-only message passing.

        Args:
            x: Discrete data inputs of shape ``(B, n_inputs)``.
            context: Context indices of shape ``(B,)`` in ``0..n_contexts-1`` (defaults to zeros).
            alive: Optional element mask of shape ``(n_elements,)`` in ``{0, 1}``.
            trajectory_override: Optional override of shape ``(n_contexts, T, N, 3)`` or ``(B, T, N, 3)``.
            return_aux: If ``True``, returns ``(logits, wiring_cost, repulsion_cost)``.
            return_states: If ``True``, returns ``(logits, states_per_step)``.
            state_override: Internal hook for ``interchange_intervention``.

        Returns:
            Logits of shape ``(B, vocab_size)`` (or tuple if ``return_aux``/``return_states``).
        """
        bsz = x.shape[0]
        device = x.device
        c = torch.zeros(bsz, dtype=torch.long, device=device) if context is None else context.to(device).long()
        a = torch.ones(self.n_elements, device=device, dtype=torch.float32) if alive is None else alive.to(device).float()
        eye = self._eye.to(device=device, dtype=torch.float32)

        if trajectory_override is None:
            traj = self.compute_trajectories()
            use_ctx_index = True
        elif trajectory_override.ndim == 4 and trajectory_override.shape[0] == self.n_contexts and bsz != self.n_contexts:
            traj = trajectory_override.to(device)
            use_ctx_index = True
        elif trajectory_override.ndim == 4 and trajectory_override.shape[0] == bsz:
            traj = trajectory_override.to(device)
            use_ctx_index = False
        elif trajectory_override.ndim == 4 and trajectory_override.shape[0] == self.n_contexts:
            traj = trajectory_override.to(device)
            use_ctx_index = True
        else:
            raise ValueError(f"Invalid trajectory_override shape {tuple(trajectory_override.shape)} for B={bsz}")

        inv_2s2 = 1.0 / (2.0 * self.sigma * self.sigma)
        port_data = torch.stack([self.emb_data[i][x[:, i]] for i in range(self.n_inputs)], dim=1)
        if self.use_ctx_port and self.emb_ctx is not None and self.qin_ctx is not None:
            ports = torch.cat([port_data, self.emb_ctx[c].unsqueeze(1)], dim=1)
            qin_all = torch.cat([self.qin_data, self.qin_ctx], dim=0)
            in_scale = float(self.n_inputs + 1)
        else:
            ports = port_data
            qin_all = self.qin_data
            in_scale = float(self.n_inputs)

        h = x.new_zeros((bsz, self.n_elements, self.d_hidden), dtype=torch.float32)
        states: list[torch.Tensor] = []

        if use_ctx_index:
            nc = self.n_contexts
            flat_p = traj.reshape(nc * self.t_steps, self.n_elements, 3)
            d2_all = pairwise_sqdist(flat_p, flat_p, self.boundary, self.box)
            k_all = torch.exp(-d2_all * inv_2s2).view(nc, self.t_steps, self.n_elements, self.n_elements) * (1.0 - eye)[None, None]
            wire_cost = k_all.sum(dim=(-1, -2)).mean() / float(self.n_elements)
            d_all = (d2_all + 1e-9).sqrt().view(nc, self.t_steps, self.n_elements, self.n_elements)
            repel_cost = (F.relu(self.r_min - d_all).triu(diagonal=1) ** 2).sum(dim=(-1, -2)).mean() / float(self.n_elements)
            k_masked = k_all * a[None, None, :, None] * a[None, None, None, :]
            qin_c = qin_all.unsqueeze(0).expand(nc, -1, 3)
            qout_c = self.qout.unsqueeze(0).expand(nc, -1, 3)

            for t in range(self.t_steps):
                p_t = traj[:, t]
                k_in = torch.exp(-pairwise_sqdist(p_t, qin_c, self.boundary, self.box) * inv_2s2)
                k_in_norm = k_in / (k_in.sum(dim=1, keepdim=True) + 1.0)
                u = torch.einsum("bik,bkd->bid", k_in_norm[c], ports) * in_scale
                m = torch.einsum("bij,bjd->bid", k_masked[:, t][c], self.msg(h)) / 2.0
                h = self.cell(
                    torch.cat([m, u], dim=-1).reshape(bsz * self.n_elements, 2 * self.d_hidden),
                    h.reshape(bsz * self.n_elements, self.d_hidden),
                ).reshape(bsz, self.n_elements, self.d_hidden) * a[None, :, None]
                if state_override is not None:
                    src_states, elem_idx, step_spec = state_override
                    apply_here = (step_spec == "all") or (
                        isinstance(step_spec, int) and ((step_spec if step_spec >= 0 else self.t_steps + step_spec) == t)
                    )
                    if apply_here and elem_idx:
                        h = h.clone()
                        h[:, elem_idx, :] = src_states[t][:, elem_idx, :].to(device=device, dtype=h.dtype)
                if return_states:
                    states.append(h.detach().clone())

            k_out = torch.exp(-pairwise_sqdist(qout_c, traj[:, -1], self.boundary, self.box) * inv_2s2).squeeze(1) * a[None, :]
            w_b = k_out[c]
        else:
            wire_cost = torch.zeros((), device=device)
            repel_cost = torch.zeros((), device=device)
            qin_b = qin_all.unsqueeze(0).expand(bsz, -1, 3)
            qout_b = self.qout.unsqueeze(0).expand(bsz, -1, 3)
            for t in range(self.t_steps):
                p_t = traj[:, t]
                d2 = pairwise_sqdist(p_t, p_t, self.boundary, self.box)
                k_t = torch.exp(-d2 * inv_2s2) * (1.0 - eye)[None]
                wire_cost = wire_cost + k_t.sum(dim=(-1, -2)).mean() / float(self.n_elements)
                repel_cost = repel_cost + (F.relu(self.r_min - (d2 + 1e-9).sqrt()).triu(diagonal=1) ** 2).sum(dim=(-1, -2)).mean() / float(self.n_elements)
                k_t = k_t * a[None, :, None] * a[None, None, :]
                k_in = torch.exp(-pairwise_sqdist(p_t, qin_b, self.boundary, self.box) * inv_2s2)
                k_in_norm = k_in / (k_in.sum(dim=1, keepdim=True) + 1.0)
                u = torch.einsum("bik,bkd->bid", k_in_norm, ports) * in_scale
                m = torch.einsum("bij,bjd->bid", k_t, self.msg(h)) / 2.0
                h = self.cell(
                    torch.cat([m, u], dim=-1).reshape(bsz * self.n_elements, 2 * self.d_hidden),
                    h.reshape(bsz * self.n_elements, self.d_hidden),
                ).reshape(bsz, self.n_elements, self.d_hidden) * a[None, :, None]
                if state_override is not None:
                    src_states, elem_idx, step_spec = state_override
                    apply_here = (step_spec == "all") or (
                        isinstance(step_spec, int) and ((step_spec if step_spec >= 0 else self.t_steps + step_spec) == t)
                    )
                    if apply_here and elem_idx:
                        h = h.clone()
                        h[:, elem_idx, :] = src_states[t][:, elem_idx, :].to(device=device, dtype=h.dtype)
                if return_states:
                    states.append(h.detach().clone())
            wire_cost = wire_cost / float(self.t_steps)
            repel_cost = repel_cost / float(self.t_steps)
            w_b = torch.exp(-pairwise_sqdist(qout_b, traj[:, -1], self.boundary, self.box) * inv_2s2).squeeze(1) * a[None, :]

        r = torch.einsum("bi,bid->bd", w_b / (w_b.sum(dim=1, keepdim=True) + 1.0), h) * 3.0
        logits = r @ self.head + self.bias
        if return_aux:
            return logits, wire_cost, repel_cost
        if return_states:
            return logits, states
        return logits


@dataclass
class DissociationReport(SerializableReport):
    """Structured report from ``evaluate_dissociation`` (Gate-1 compliant solved/unsolved split)."""

    solved: bool
    min_acc: float
    per_task_acc: list[float]
    min_acc_threshold: float
    k: int
    ddi_raw: float
    ddi_solved: float | None
    effective_ddi_zero_unsolved: float
    effective_ddi_measured: float
    ddi_null_mean: float
    p_perm: float
    best_permutation: list[int]
    cluster_labels: list[int]
    cluster_sizes: list[int]
    lesion_drop_matrix: list[list[float]]
    morans_i_reference: dict[str, Any]


@dataclass
class VoronoiAblationReport(SerializableReport):
    """Structured report from ``voronoi_pathway_ablation`` (pure-3D nearest output port cells)."""

    intact_acc: list[float]
    region_counts: list[int]
    drop_matrix: list[list[float]]
    pathway_selectivity: list[float]
    bridge_selectivity: float | None
    dbds: float | None


@dataclass
class TrajectoryPatchReport(SerializableReport):
    """Structured report from ``patch_trajectory`` (counterfactual 3D trajectory replacement)."""

    base_acc_orig: float | None
    patched_acc_orig: float | None
    patched_acc_target: float | None
    prediction_change_rate: float
    logit_shift_l2: float


@dataclass
class InterchangeReport(SerializableReport):
    """Structured report from ``interchange_intervention`` (MIB spatial cluster state swap)."""

    element_indices: list[int]
    step: int | str
    logit_shift_l2: float
    prediction_change_rate: float
    match_source_rate: float


@torch.no_grad()
def _eval_geonet_acc(model: GeoNet, x: torch.Tensor, y: torch.Tensor, alive: torch.Tensor | None = None) -> torch.Tensor:
    logits = model(x, alive=alive)
    return (logits.argmax(dim=-1) == y).float().mean(dim=0)


def _compute_ddi_k(
    model: GeoNet,
    x: torch.Tensor,
    y: torch.Tensor,
    labels: torch.Tensor,
    base_acc: torch.Tensor,
    k: int,
) -> tuple[float, list[int], list[list[float]]]:
    n_out = y.shape[1]
    if k != n_out:
        raise ValueError(f"k={k} must equal number of output tasks n_outputs={n_out} for DDI.")
    drops: list[torch.Tensor] = []
    for cid in range(k):
        alive = (labels.to(x.device) != cid).float()
        drops.append(base_acc - _eval_geonet_acc(model, x, y, alive=alive))

    best_val = -1e9
    best_perm: tuple[int, ...] = tuple(range(k))
    for perm in itertools.permutations(range(k)):
        score = 0.0
        for cid in range(k):
            t_on = perm[cid]
            t_off = [m for m in range(k) if m != t_on]
            off_mean = sum(float(drops[cid][m].item()) for m in t_off) / float(max(1, len(t_off)))
            score += float(drops[cid][t_on].item()) - off_mean
        val = score / float(k)
        if val > best_val:
            best_val = val
            best_perm = perm
    return float(best_val), list(best_perm), [[round(float(v), 6) for v in d.tolist()] for d in drops]


@torch.no_grad()
def evaluate_dissociation(
    model: GeoNet,
    x: torch.Tensor,
    y: torch.Tensor,
    k: int = 2,
    n_perm: int = 200,
    min_acc: float = 0.95,
    seed: int = 0,
) -> DissociationReport:
    """Evaluate pure-3D k-means double/triple dissociation (DDI) with strict Gate-1 reporting.

    Reports BOTH ``ddi_solved`` (``None`` when ``min_acc`` is not met) and all-seed effective
    metrics (``effective_ddi_zero_unsolved`` and ``effective_ddi_measured``), while isolating
    Moran's I in ``morans_i_reference`` with an explicit false-positive warning.

    Args:
        model: Trained ``GeoNet`` instance.
        x: Evaluation input tokens of shape ``(M, n_inputs)``.
        y: Evaluation ground-truth labels of shape ``(M, n_outputs)``.
        k: Number of spatial clusters (must equal ``n_outputs``).
        n_perm: Number of size-matched random-partition permutations for the null baseline.
        min_acc: Minimum per-task accuracy threshold defining a solved seed.
        seed: Deterministic seed for k-means and permutation tests.

    Returns:
        ``DissociationReport`` with solved status, DDI, null distribution, and lesion matrix.
    """
    model.eval()
    device = model.pos.device
    x_dev, y_dev = x.to(device), y.to(device)
    base_acc = _eval_geonet_acc(model, x_dev, y_dev)
    per_task = [round(float(v), 6) for v in base_acc.tolist()]
    min_a = float(base_acc.min().item())
    solved = bool(min_a >= float(min_acc))

    labels = _kmeans_3d(model.pos, k=k, boundary=model.boundary, box=model.box, seed=seed)
    ddi_raw, best_perm, drop_mat = _compute_ddi_k(model, x_dev, y_dev, labels, base_acc, k=k)
    cluster_sizes = [int((labels == cid).sum().item()) for cid in range(k)]

    g = torch.Generator().manual_seed(int(seed) + 505)
    null_vals: list[float] = []
    ge_cnt = 0
    for _ in range(max(1, n_perm)):
        perm_labels = labels[torch.randperm(model.n_elements, generator=g)]
        nd, _, _ = _compute_ddi_k(model, x_dev, y_dev, perm_labels, base_acc, k=k)
        null_vals.append(nd)
        if nd >= ddi_raw - 1e-12:
            ge_cnt += 1
    ddi_null_mean = float(np.mean(null_vals))
    p_perm = (ge_cnt + 1.0) / float(max(1, n_perm) + 1.0)

    # Single-element CE ablation effects for reference-only Moran's I
    base_logits = model(x_dev)
    base_ce = torch.stack([F.cross_entropy(base_logits[:, t], y_dev[:, t]) for t in range(y_dev.shape[1])])
    effects = np.zeros((model.n_elements, y_dev.shape[1]), dtype=np.float64)
    for idx in range(model.n_elements):
        alive = torch.ones(model.n_elements, device=device)
        alive[idx] = 0.0
        lg = model(x_dev, alive=alive)
        for t in range(y_dev.shape[1]):
            effects[idx, t] = max(0.0, float(F.cross_entropy(lg[:, t], y_dev[:, t]).item() - base_ce[t].item()))
    moran_ref = _morans_i_reference(effects, model.pos, model.sigma, model.boundary, model.box, n_perm=min(200, n_perm), seed=seed)

    return DissociationReport(
        solved=solved,
        min_acc=round(min_a, 6),
        per_task_acc=per_task,
        min_acc_threshold=float(min_acc),
        k=int(k),
        ddi_raw=round(ddi_raw, 6),
        ddi_solved=round(ddi_raw, 6) if solved else None,
        effective_ddi_zero_unsolved=round(ddi_raw if solved else 0.0, 6),
        effective_ddi_measured=round(ddi_raw, 6),
        ddi_null_mean=round(ddi_null_mean, 6),
        p_perm=round(p_perm, 6),
        best_permutation=best_perm,
        cluster_labels=[int(v) for v in labels.tolist()],
        cluster_sizes=cluster_sizes,
        lesion_drop_matrix=drop_mat,
        morans_i_reference=moran_ref,
    )


def aggregate_dissociation_reports(reports: Sequence[DissociationReport]) -> dict[str, Any]:
    """Aggregate multi-seed ``DissociationReport`` instances reporting both solved and all-seed DDI."""
    n_total = len(reports)
    solved_vals = [r.ddi_solved for r in reports if r.solved and r.ddi_solved is not None]
    eff_zero = [r.effective_ddi_zero_unsolved for r in reports]
    eff_meas = [r.effective_ddi_measured for r in reports]
    return {
        "n_total": n_total,
        "n_solved": len(solved_vals),
        "n_unsolved": n_total - len(solved_vals),
        "mean_ddi_solved": round(float(np.mean(solved_vals)), 6) if solved_vals else None,
        "sd_ddi_solved": round(float(np.std(solved_vals, ddof=1)), 6) if len(solved_vals) > 1 else 0.0,
        "mean_effective_ddi_zero_unsolved": round(float(np.mean(eff_zero)), 6) if eff_zero else None,
        "mean_effective_ddi_measured": round(float(np.mean(eff_meas)), 6) if eff_meas else None,
    }


@torch.no_grad()
def voronoi_pathway_ablation(model: GeoNet, x: torch.Tensor, y: torch.Tensor) -> VoronoiAblationReport:
    """Lesion pure-3D nearest-output-port Voronoi regions and measure directed pathway selectivity.

    Args:
        model: Trained ``GeoNet`` with ``n_outputs >= 2``.
        x: Evaluation input tokens ``(M, n_inputs)``.
        y: Evaluation ground-truth labels ``(M, n_outputs)``.

    Returns:
        ``VoronoiAblationReport`` containing region counts, drop matrix, selectivity, and DBDS.
    """
    model.eval()
    device = model.pos.device
    x_dev, y_dev = x.to(device), y.to(device)
    base_acc = _eval_geonet_acc(model, x_dev, y_dev)
    d2_out = pairwise_sqdist(model.pos, model.qout, boundary=model.boundary, box=model.box)  # (N, n_out)
    regions = d2_out.argmin(dim=1)  # (N,)

    n_out = model.n_outputs
    counts: list[int] = []
    drop_mat: list[list[float]] = []
    selectivity: list[float] = []
    for r_id in range(n_out):
        mask = regions == r_id
        counts.append(int(mask.sum().item()))
        alive = (~mask).float()
        drop = (base_acc - _eval_geonet_acc(model, x_dev, y_dev, alive=alive)).tolist()
        drop_round = [round(float(v), 6) for v in drop]
        drop_mat.append(drop_round)
        off_vals = [drop[j] for j in range(n_out) if j != r_id]
        sel = drop[r_id] - (sum(off_vals) / float(max(1, len(off_vals))))
        selectivity.append(round(float(sel), 6))

    bridge_sel: float | None = None
    dbds: float | None = None
    if n_out == 3:
        da, db, dc = drop_mat[0], drop_mat[1], drop_mat[2]
        a_path = 0.5 * (da[0] + da[2]) - da[1]
        b_path = 0.5 * (db[1] + db[2]) - db[0]
        c_sel = dc[2] - 0.5 * (dc[0] + dc[1])
        bridge_sel = round(float(c_sel), 6)
        dbds = round(float((a_path + b_path + c_sel) / 3.0), 6)

    return VoronoiAblationReport(
        intact_acc=[round(float(v), 6) for v in base_acc.tolist()],
        region_counts=counts,
        drop_matrix=drop_mat,
        pathway_selectivity=selectivity,
        bridge_selectivity=bridge_sel,
        dbds=dbds,
    )


@torch.no_grad()
def patch_trajectory(
    model: DynamicGeoNet,
    x: torch.Tensor,
    source_trajectory: torch.Tensor | Literal["swap", "freeze_t0"],
    context: torch.Tensor | None = None,
    target_y_orig: torch.Tensor | None = None,
    target_y_patched: torch.Tensor | None = None,
) -> TrajectoryPatchReport:
    """Replace a ``DynamicGeoNet``'s 3D coordinate trajectory with ``source_trajectory`` (Exp 84).

    Args:
        model: ``DynamicGeoNet`` instance.
        x: Input tokens of shape ``(B, n_inputs)``.
        source_trajectory: Override trajectory tensor of shape ``(n_contexts, T, N, 3)`` or
            ``(B, T, N, 3)``, or convenience preset ``"swap"`` (swaps context 0 <-> 1 trajectories)
            or ``"freeze_t0"`` (freezes coordinates at ``pos0``).
        context: Optional context tensor ``(B,)`` (defaults to zeros).
        target_y_orig: Optional original ground-truth labels ``(B,)``.
        target_y_patched: Optional counterfactual target labels ``(B,)`` expected after patching.

    Returns:
        ``TrajectoryPatchReport`` summarizing flip rate, logit shift, and accuracies.
    """
    model.eval()
    device = model.pos0.device
    x_dev = x.to(device)
    c_dev = torch.zeros(x_dev.shape[0], dtype=torch.long, device=device) if context is None else context.to(device).long()

    if isinstance(source_trajectory, str):
        base_traj = model.compute_trajectories()
        if source_trajectory == "swap":
            if model.n_contexts < 2:
                raise ValueError("Cannot use source_trajectory='swap' when n_contexts < 2.")
            perm = torch.roll(torch.arange(model.n_contexts, device=device), shifts=1)
            override = base_traj[perm]
        elif source_trajectory == "freeze_t0":
            p0 = project_coordinates(model.pos0, model.box, model.boundary)
            override = p0.unsqueeze(0).unsqueeze(0).expand(model.n_contexts, model.t_steps, model.n_elements, 3).clone()
        else:
            raise ValueError(f"Unknown trajectory preset: {source_trajectory!r}")
    else:
        override = source_trajectory.to(device)

    base_logits = model(x_dev, context=c_dev)
    patched_logits = model(x_dev, context=c_dev, trajectory_override=override)
    base_pred = base_logits.argmax(dim=-1)
    patched_pred = patched_logits.argmax(dim=-1)

    change_rate = float((base_pred != patched_pred).float().mean().item())
    logit_shift = float(torch.linalg.vector_norm(patched_logits - base_logits, dim=-1).mean().item())
    acc_orig = float((base_pred == target_y_orig.to(device)).float().mean().item()) if target_y_orig is not None else None
    p_acc_orig = float((patched_pred == target_y_orig.to(device)).float().mean().item()) if target_y_orig is not None else None
    p_acc_tgt = float((patched_pred == target_y_patched.to(device)).float().mean().item()) if target_y_patched is not None else None

    return TrajectoryPatchReport(
        base_acc_orig=round(acc_orig, 6) if acc_orig is not None else None,
        patched_acc_orig=round(p_acc_orig, 6) if p_acc_orig is not None else None,
        patched_acc_target=round(p_acc_tgt, 6) if p_acc_tgt is not None else None,
        prediction_change_rate=round(change_rate, 6),
        logit_shift_l2=round(logit_shift, 6),
    )


@torch.no_grad()
def interchange_intervention(
    model: GeoNet | DynamicGeoNet,
    x_base: torch.Tensor,
    x_source: torch.Tensor,
    element_indices: Sequence[int],
    step: int | Literal["all"] = "all",
    context_base: torch.Tensor | None = None,
    context_source: torch.Tensor | None = None,
) -> InterchangeReport:
    """Run an MIB-compliant distributed spatial-cluster state interchange intervention.

    Executes ``model`` on ``x_source``, extracts the hidden states of ``element_indices``,
    and splices them into ``model``'s forward pass on ``x_base`` at message-passing step
    ``step`` (or across all steps when ``step="all"``).

    Args:
        model: ``GeoNet`` or ``DynamicGeoNet`` instance.
        x_base: Base input tokens ``(B, n_inputs)``.
        x_source: Source input tokens ``(B, n_inputs)`` providing spliced element states.
        element_indices: Spatial element indices ``i in 0..N-1`` to swap from source into base.
        step: Message-passing step index (supports negative indexing) or ``"all"``.
        context_base: Optional context tensor ``(B,)`` for ``DynamicGeoNet``.
        context_source: Optional source context tensor ``(B,)`` for ``DynamicGeoNet``.

    Returns:
        ``InterchangeReport`` with logit shift and prediction flip statistics.
    """
    model.eval()
    device = model.pos.device if isinstance(model, GeoNet) else model.pos0.device
    xb, xs = x_base.to(device), x_source.to(device)
    elem_list = [int(i) for i in element_indices]

    if isinstance(model, GeoNet):
        base_logits = model(xb)
        src_logits, src_states = model(xs, return_states=True)
        src_stack = torch.stack(src_states, dim=0)
        int_logits = model(xb, state_override=(src_stack, elem_list, step))
    else:
        base_logits = model(xb, context=context_base)
        src_logits, src_states = model(xs, context=context_source, return_states=True)
        src_stack = torch.stack(src_states, dim=0)
        int_logits = model(xb, context=context_base, state_override=(src_stack, elem_list, step))

    bp = base_logits.argmax(dim=-1)
    sp = src_logits.argmax(dim=-1)
    ip = int_logits.argmax(dim=-1)
    change_rate = float((ip != bp).float().mean().item())
    match_src = float((ip == sp).float().mean().item())
    shift = float(torch.linalg.vector_norm(int_logits - base_logits, dim=-1).mean().item())

    return InterchangeReport(
        element_indices=elem_list,
        step=step,
        logit_shift_l2=round(shift, 6),
        prediction_change_rate=round(change_rate, 6),
        match_source_rate=round(match_src, 6),
    )


def export_3d_html(
    model_or_trajectories: GeoNet | DynamicGeoNet | torch.Tensor | np.ndarray,
    out_path: str | Path,
    title: str = "GeoNet 3D White-Box Circuit",
    subtitle: str = "Offline Zero-CDN Interactive 3D Canvas Viewer",
    cluster_labels: Sequence[int] | None = None,
) -> Path:
    """Export a 100% offline, zero-CDN HTML5 Canvas 3D rotatable and animated circuit viewer.

    Contains ZERO external URLs (no ``http://`` or ``https://`` links). Supports ``GeoNet``,
    ``DynamicGeoNet``, or raw coordinate arrays of shape ``(N, 3)``, ``(T, N, 3)``, or ``(C, T, N, 3)``.

    Args:
        model_or_trajectories: Trained circuit model or 3D coordinate trajectory tensor/array.
        out_path: Destination ``.html`` path.
        title: HTML page title and header.
        subtitle: Subtitle displayed under the header.
        cluster_labels: Optional cluster IDs of length ``N`` for coloring spatial elements.

    Returns:
        Resolved ``Path`` of the written HTML file.
    """
    palette = ["#38bdf8", "#f97316", "#22c55e", "#e879f9", "#facc15", "#fb7185"]
    scenes: list[dict[str, Any]] = []
    box_half = 1.5

    def _build_frame(
        pos_np: np.ndarray,
        label: str,
        qin_np: np.ndarray | None = None,
        qout_np: np.ndarray | None = None,
        sigma: float = 0.6,
    ) -> dict[str, Any]:
        pts: list[dict[str, Any]] = []
        n_el = pos_np.shape[0]
        for i in range(n_el):
            cid = int(cluster_labels[i]) % len(palette) if (cluster_labels is not None and i < len(cluster_labels)) else 0
            pts.append(
                {
                    "x": round(float(pos_np[i, 0]), 4),
                    "y": round(float(pos_np[i, 1]), 4),
                    "z": round(float(pos_np[i, 2]), 4),
                    "color": palette[cid],
                    "size": 5.5,
                    "shape": "circle",
                    "label": "",
                    "tooltip": f"elem {i} (cluster {cid})\n({pos_np[i,0]:.2f}, {pos_np[i,1]:.2f}, {pos_np[i,2]:.2f})",
                }
            )
        if qin_np is not None:
            for k in range(qin_np.shape[0]):
                pts.append(
                    {
                        "x": round(float(qin_np[k, 0]), 4),
                        "y": round(float(qin_np[k, 1]), 4),
                        "z": round(float(qin_np[k, 2]), 4),
                        "color": "#94a3b8",
                        "size": 6.5,
                        "shape": "square",
                        "label": f"IN{k}",
                        "tooltip": f"Input port {k}",
                    }
                )
        if qout_np is not None:
            for k in range(qout_np.shape[0]):
                pts.append(
                    {
                        "x": round(float(qout_np[k, 0]), 4),
                        "y": round(float(qout_np[k, 1]), 4),
                        "z": round(float(qout_np[k, 2]), 4),
                        "color": palette[k % len(palette)],
                        "size": 7.5,
                        "shape": "star",
                        "label": f"OUT{k}",
                        "tooltip": f"Output port {k}",
                    }
                )
        edges: list[list[Any]] = []
        inv_2s2 = 1.0 / (2.0 * sigma * sigma)
        for i in range(n_el):
            for j in range(i + 1, n_el):
                d2 = float(np.sum((pos_np[i] - pos_np[j]) ** 2))
                w = math.exp(-d2 * inv_2s2)
                if w > 0.35:
                    edges.append([i, j, round(w * 0.75, 3), round(0.8 + 1.8 * w, 2), "#64748b"])
        return {"label": label, "points": pts, "edges": edges}

    with torch.no_grad():
        if isinstance(model_or_trajectories, GeoNet):
            box_half = model_or_trajectories.box
            p_np = model_or_trajectories.pos.detach().cpu().numpy()
            qin_np = model_or_trajectories.qin.detach().cpu().numpy()
            qout_np = model_or_trajectories.qout.detach().cpu().numpy()
            scenes.append(
                {
                    "name": f"GeoNet ({model_or_trajectories.boundary})",
                    "caption": f"N={model_or_trajectories.n_elements}, boundary={model_or_trajectories.boundary}, sigma={model_or_trajectories.sigma}",
                    "frames": [_build_frame(p_np, "static", qin_np, qout_np, model_or_trajectories.sigma)],
                }
            )
        elif isinstance(model_or_trajectories, DynamicGeoNet):
            box_half = model_or_trajectories.box
            traj_np = model_or_trajectories.compute_trajectories().detach().cpu().numpy()
            qin_np = model_or_trajectories.qin_data.detach().cpu().numpy()
            qout_np = model_or_trajectories.qout.detach().cpu().numpy()
            for c_idx in range(traj_np.shape[0]):
                frames = [
                    _build_frame(traj_np[c_idx, t], f"ctx={c_idx} t={t}", qin_np, qout_np, model_or_trajectories.sigma)
                    for t in range(traj_np.shape[1])
                ]
                scenes.append(
                    {
                        "name": f"Context {c_idx} ({model_or_trajectories.mode})",
                        "caption": f"DynamicGeoNet mode={model_or_trajectories.mode}, boundary={model_or_trajectories.boundary}",
                        "frames": frames,
                    }
                )
        else:
            arr = (
                model_or_trajectories.detach().cpu().numpy()
                if isinstance(model_or_trajectories, torch.Tensor)
                else np.asarray(model_or_trajectories, dtype=np.float32)
            )
            if arr.ndim == 2 and arr.shape[1] == 3:
                arr = arr[None, None, :, :]
            elif arr.ndim == 3 and arr.shape[2] == 3:
                arr = arr[None, :, :, :]
            elif arr.ndim != 4 or arr.shape[3] != 3:
                raise ValueError(f"Expected trajectory shape (N,3), (T,N,3), or (C,T,N,3), got {arr.shape}")
            box_half = max(1.0, float(np.max(np.abs(arr))) * 1.05)
            for c_idx in range(arr.shape[0]):
                frames = [_build_frame(arr[c_idx, t], f"scene={c_idx} t={t}") for t in range(arr.shape[1])]
                scenes.append({"name": f"Trajectory {c_idx}", "caption": f"T={arr.shape[1]}, N={arr.shape[2]}", "frames": frames})

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload_json = json.dumps(sanitize_for_json(scenes), separators=(",", ":"))
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: sans-serif; background: #0f172a; color: #e2e8f0; display: flex; flex-direction: column; height: 100vh; }}
  header {{ padding: 10px 16px; background: #1e293b; border-bottom: 1px solid #334155; }}
  header h1 {{ margin: 0 0 4px 0; font-size: 16px; color: #f8fafc; }}
  header p {{ margin: 0; font-size: 12px; color: #94a3b8; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; padding: 8px 16px; background: #1e293b; border-bottom: 1px solid #334155; }}
  .tab-btn {{ background: #334155; color: #e2e8f0; border: 1px solid #475569; border-radius: 6px; padding: 5px 10px; font-size: 12px; cursor: pointer; }}
  .tab-btn.active {{ background: #2563eb; border-color: #60a5fa; color: #ffffff; font-weight: 600; }}
  .anim-wrap {{ display: none; align-items: center; gap: 8px; margin-left: auto; font-size: 12px; }}
  .anim-wrap.show {{ display: flex; }}
  .stage {{ position: relative; flex: 1; overflow: hidden; }}
  canvas {{ width: 100%; height: 100%; display: block; cursor: grab; }}
  .caption-bar {{ position: absolute; left: 12px; bottom: 12px; background: rgba(15, 23, 42, 0.85); border: 1px solid #334155; border-radius: 6px; padding: 6px 10px; font-size: 12px; pointer-events: none; }}
  .tooltip {{ position: absolute; display: none; pointer-events: none; background: rgba(15, 23, 42, 0.94); border: 1px solid #60a5fa; border-radius: 5px; padding: 5px 8px; font-size: 11px; color: #f8fafc; white-space: pre-line; }}
</style>
</head>
<body>
<header>
  <h1>{title}</h1>
  <p>{subtitle} | Drag to rotate, scroll to zoom, double-click to reset.</p>
</header>
<div class="controls">
  <div id="tabs" style="display:flex;flex-wrap:wrap;gap:6px;"></div>
  <div id="animWrap" class="anim-wrap">
    <button id="playBtn" class="tab-btn">Play</button>
    <input id="frameSlider" type="range" min="0" max="0" value="0">
    <span id="frameLabel">t=0</span>
  </div>
</div>
<div class="stage">
  <canvas id="cv"></canvas>
  <div id="caption" class="caption-bar"></div>
  <div id="tip" class="tooltip"></div>
</div>
<script>
const SCENES = {payload_json};
const BOX = {float(box_half):.3f};
const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');
const tabsEl = document.getElementById('tabs');
const animWrap = document.getElementById('animWrap');
const playBtn = document.getElementById('playBtn');
const frameSlider = document.getElementById('frameSlider');
const frameLabel = document.getElementById('frameLabel');
const captionEl = document.getElementById('caption');
const tipEl = document.getElementById('tip');
let sceneIdx = 0, frameIdx = 0, playing = false, playTimer = null;
let yaw = 0.65, pitch = 0.42, zoom = 1.0, dragging = false, lastX = 0, lastY = 0;
let projectedPts = [];
const BOX_VERTS = [[-BOX,-BOX,-BOX],[BOX,-BOX,-BOX],[BOX,BOX,-BOX],[-BOX,BOX,-BOX],[-BOX,-BOX,BOX],[BOX,-BOX,BOX],[BOX,BOX,BOX],[-BOX,BOX,BOX]];
const BOX_EDGES = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
function resize() {{
  const dpr = window.devicePixelRatio || 1;
  const r = cv.parentElement.getBoundingClientRect();
  cv.width = Math.max(300, Math.floor(r.width * dpr));
  cv.height = Math.max(240, Math.floor(r.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  render();
}}
function project(x, y, z, w, h) {{
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x1 = cy * x - sy * z, z1 = sy * x + cy * z;
  const y2 = cp * y - sp * z1, z2 = sp * y + cp * z1;
  const dist = 6.2, scale = Math.min(w, h) * 0.25 * zoom * (dist / (dist - z2));
  return {{ sx: w * 0.5 + x1 * scale, sy: h * 0.5 - y2 * scale, depth: z2 }};
}}
function drawStar(cx, cy, r, fill) {{
  ctx.beginPath();
  for (let i = 0; i < 10; i++) {{
    const ang = -Math.PI / 2 + i * Math.PI / 5, rad = (i % 2 === 0) ? r : r * 0.45;
    const px = cx + Math.cos(ang) * rad, py = cy + Math.sin(ang) * rad;
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }}
  ctx.closePath(); ctx.fillStyle = fill; ctx.fill(); ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.1; ctx.stroke();
}}
function render() {{
  const r = cv.parentElement.getBoundingClientRect(), w = r.width, h = r.height;
  ctx.clearRect(0, 0, w, h);
  const sc = SCENES[sceneIdx]; if (!sc || !sc.frames.length) return;
  const fr = sc.frames[Math.min(frameIdx, sc.frames.length - 1)];
  const bv = BOX_VERTS.map(v => project(v[0], v[1], v[2], w, h));
  ctx.strokeStyle = 'rgba(148,163,184,0.22)'; ctx.lineWidth = 1;
  for (const [i, j] of BOX_EDGES) {{ ctx.beginPath(); ctx.moveTo(bv[i].sx, bv[i].sy); ctx.lineTo(bv[j].sx, bv[j].sy); ctx.stroke(); }}
  const pts = fr.points.map((p, idx) => {{ const pr = project(p.x, p.y, p.z, w, h); return {{ ...p, idx, sx: pr.sx, sy: pr.sy, depth: pr.depth }}; }});
  for (const e of (fr.edges || [])) {{
    const a = pts[e[0]], b = pts[e[1]]; if (!a || !b) continue;
    ctx.save(); ctx.globalAlpha = Math.max(0.08, Math.min(0.9, e[2])); ctx.strokeStyle = e[4] || '#94a3b8';
    ctx.lineWidth = Math.max(0.6, e[3] || 1.0); ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke(); ctx.restore();
  }}
  projectedPts = [...pts].sort((a, b) => a.depth - b.depth);
  for (const p of projectedPts) {{
    const rad = Math.max(3, (p.size || 6) * (0.82 + 0.08 * p.depth));
    if (p.shape === 'square') {{ ctx.fillStyle = p.color; ctx.fillRect(p.sx - rad, p.sy - rad, rad * 2, rad * 2); }}
    else if (p.shape === 'star') {{ drawStar(p.sx, p.sy, rad * 1.35, p.color); }}
    else {{ ctx.beginPath(); ctx.arc(p.sx, p.sy, rad, 0, Math.PI * 2); ctx.fillStyle = p.color; ctx.fill(); }}
    if (p.label) {{ ctx.font = 'bold 11px sans-serif'; ctx.fillStyle = '#f8fafc'; ctx.fillText(p.label, p.sx + rad + 3, p.sy + 4); }}
  }}
  captionEl.textContent = sc.caption + (sc.frames.length > 1 ? (' | ' + fr.label) : '');
}}
function stopPlay() {{ playing = false; playBtn.textContent = 'Play'; if (playTimer) {{ clearInterval(playTimer); playTimer = null; }} }}
function selectScene(idx) {{
  sceneIdx = idx; frameIdx = 0; stopPlay();
  document.querySelectorAll('#tabs .tab-btn').forEach((b, i) => b.classList.toggle('active', i === idx));
  const sc = SCENES[sceneIdx];
  if (sc && sc.frames.length > 1) {{ animWrap.classList.add('show'); frameSlider.max = String(sc.frames.length - 1); frameSlider.value = '0'; frameLabel.textContent = sc.frames[0].label; }}
  else {{ animWrap.classList.remove('show'); }}
  render();
}}
playBtn.addEventListener('click', () => {{
  const sc = SCENES[sceneIdx]; if (!sc || sc.frames.length <= 1) return;
  if (playing) {{ stopPlay(); return; }}
  playing = true; playBtn.textContent = 'Pause';
  playTimer = setInterval(() => {{ frameIdx = (frameIdx + 1) % sc.frames.length; frameSlider.value = String(frameIdx); frameLabel.textContent = sc.frames[frameIdx].label; render(); }}, 600);
}});
frameSlider.addEventListener('input', () => {{ stopPlay(); frameIdx = parseInt(frameSlider.value, 10) || 0; frameLabel.textContent = SCENES[sceneIdx].frames[frameIdx].label; render(); }});
SCENES.forEach((sc, i) => {{ const b = document.createElement('button'); b.className = 'tab-btn' + (i === 0 ? ' active' : ''); b.textContent = sc.name; b.addEventListener('click', () => selectScene(i)); tabsEl.appendChild(b); }});
cv.addEventListener('mousedown', e => {{ dragging = true; lastX = e.clientX; lastY = e.clientY; }});
window.addEventListener('mouseup', () => {{ dragging = false; }});
window.addEventListener('mousemove', e => {{
  if (dragging) {{ yaw += (e.clientX - lastX) * 0.01; pitch = Math.max(-1.45, Math.min(1.45, pitch + (e.clientY - lastY) * 0.01)); lastX = e.clientX; lastY = e.clientY; render(); return; }}
  const rect = cv.getBoundingClientRect(), mx = e.clientX - rect.left, my = e.clientY - rect.top;
  let hit = null, bestD = 14;
  for (let i = projectedPts.length - 1; i >= 0; i--) {{ const d = Math.hypot(projectedPts[i].sx - mx, projectedPts[i].sy - my); if (d < bestD) {{ bestD = d; hit = projectedPts[i]; }} }}
  if (hit && hit.tooltip) {{ tipEl.style.display = 'block'; tipEl.style.left = Math.min(rect.width - 200, mx + 12) + 'px'; tipEl.style.top = Math.max(8, my - 24) + 'px'; tipEl.textContent = hit.tooltip; }}
  else {{ tipEl.style.display = 'none'; }}
}});
cv.addEventListener('wheel', e => {{ e.preventDefault(); zoom = Math.max(0.45, Math.min(2.6, zoom * (e.deltaY > 0 ? 0.92 : 1.09))); render(); }}, {{ passive: false }});
cv.addEventListener('dblclick', () => {{ yaw = 0.65; pitch = 0.42; zoom = 1.0; render(); }});
window.addEventListener('resize', resize);
selectScene(0); resize();
</script>
</body>
</html>
"""
    out.write_text(html, encoding="utf-8")
    return out


from ._geonet_v9 import (  # noqa: E402
    BlueprintFreeCMAESHealer,
    CMAESHealingReport,
    CoarseToFineSchedule,
    DEFAULT_COORD_PARAM_NAMES,
    Int4CoordCartridge,
    SE3Int8Cartridge,
    SpatialBottleneckEraser,
    SpatialErasureReport,
    compute_neural_weight_sha256,
    rodrigues_so3,
    symmetric_rbf_nhsic,
)

__all__ = [
    "BoundaryMode",
    "DynamicMode",
    "project_coordinates",
    "pairwise_sqdist",
    "GeoNet",
    "DynamicGeoNet",
    "DissociationReport",
    "VoronoiAblationReport",
    "TrajectoryPatchReport",
    "InterchangeReport",
    "evaluate_dissociation",
    "voronoi_pathway_ablation",
    "patch_trajectory",
    "interchange_intervention",
    "export_3d_html",
    "DEFAULT_COORD_PARAM_NAMES",
    "compute_neural_weight_sha256",
    "rodrigues_so3",
    "CoarseToFineSchedule",
    "SE3Int8Cartridge",
    "Int4CoordCartridge",
    "CMAESHealingReport",
    "BlueprintFreeCMAESHealer",
    "symmetric_rbf_nhsic",
    "SpatialErasureReport",
    "SpatialBottleneckEraser",
]
