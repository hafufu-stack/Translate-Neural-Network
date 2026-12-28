"""Frozen-Model Deficit Diagnostics, Exact-Delta Rescue & Continuous-Depth Search (Parts XVII-XVIII).

Provides model-agnostic PyTorch hook primitives working on both plain ``nn.ModuleList`` stacks
and HuggingFace Transformer block lists (handling both ``Tensor`` and ``tuple(Tensor, ...)``
layer outputs):
  1. ``diagnose_layer_deficits`` (Exp 73): Classifies a frozen model's failure on a target task
     into Types 0-4 via per-layer linear probes, detecting **Type-2 Output Suppression** where
     intermediate layers already encode the answer accurately before late layers suppress it.
  2. ``ExactDeltaHook`` (Exp 74 / Exp 78): Performs orthonormal subspace erasure and replacement
     ``h_new = h + beta * U (z - U^T h)`` gated by a clean-calibrated Do-No-Harm ``HGv4DomainGate``
     so orthogonal fluency components ``(I - U U^T) h`` remain undisturbed. Supports both
     donor-free Type-2 intra-model self-rescue (intermediate -> late bypass) and external latent relay.
  3. ``ContinuousDepthProbe`` (Exp 79): Places differentiable continuous depth coordinates
     ``z in [0, L-1]`` (single depth or causal 2-endpoint wormhole ``z_read <= z_write``) along an
     ANN's real layer axis, learning optimal intervention depths via Gaussian-softmax interpolation.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._base import SerializableReport


def _extract_hidden_tensor(layer_output: Any) -> torch.Tensor:
    if isinstance(layer_output, torch.Tensor):
        return layer_output
    if isinstance(layer_output, (tuple, list)) and len(layer_output) > 0 and isinstance(layer_output[0], torch.Tensor):
        return layer_output[0]
    raise TypeError(f"Unsupported layer output type for hook extraction: {type(layer_output).__name__}")


def _replace_hidden_tensor(layer_output: Any, new_hidden: torch.Tensor) -> Any:
    if isinstance(layer_output, torch.Tensor):
        return new_hidden
    if isinstance(layer_output, tuple):
        return (new_hidden,) + layer_output[1:]
    if isinstance(layer_output, list):
        return [new_hidden] + layer_output[1:]
    raise TypeError(f"Unsupported layer output type for hook replacement: {type(layer_output).__name__}")


def _slice_anchor(h: torch.Tensor, anchor_index: int) -> torch.Tensor:
    if h.ndim == 2:
        return h
    if h.ndim == 3:
        return h[:, anchor_index, :]
    raise ValueError(f"Expected 2D (B, D) or 3D (B, S, D) hidden state, got shape {tuple(h.shape)}")


def _write_anchor(h: torch.Tensor, updated_anchor: torch.Tensor, anchor_index: int) -> torch.Tensor:
    if h.ndim == 2:
        return updated_anchor.to(dtype=h.dtype)
    if h.ndim == 3:
        out = h.clone()
        out[:, anchor_index, :] = updated_anchor.to(dtype=h.dtype)
        return out
    raise ValueError(f"Expected 2D (B, D) or 3D (B, S, D) hidden state, got shape {tuple(h.shape)}")


def build_orthonormal_basis(
    h_train: torch.Tensor,
    y_train: torch.Tensor | None = None,
    rank: int = 16,
) -> tuple[torch.Tensor, float]:
    """Construct an orthonormal register subspace basis ``U`` of shape ``(D, r)`` (``U^T U = I``).

    Args:
        h_train: Training hidden states of shape ``(N, D)``.
        y_train: Optional integer labels ``(N,)`` to prioritize class-centroid directions.
        rank: Target subspace rank ``r``.

    Returns:
        Tuple ``(U, max_ortho_err)`` where ``max_ortho_err = max(|U^T U - I|)``.
    """
    hf = h_train.detach().float()
    n, d = hf.shape
    r = max(1, min(int(rank), d, max(1, n)))
    hc = hf - hf.mean(dim=0, keepdim=True)
    vecs: list[torch.Tensor] = []
    if y_train is not None:
        yt = y_train.detach().to(device=hf.device)
        for cls_id in torch.unique(yt).tolist():
            mask = yt == int(cls_id)
            if mask.any():
                vecs.append(F.normalize(hc[mask].mean(dim=0, keepdim=True), dim=-1))
    _, _, vt = torch.linalg.svd(hc, full_matrices=False)
    vecs.append(vt[:r])
    cand = torch.cat(vecs, dim=0).T  # (D, K)
    q, _ = torch.linalg.qr(cand, mode="reduced")
    u = q[:, :r].contiguous()
    ortho_err = float((torch.matmul(u.T, u) - torch.eye(u.shape[1], device=u.device)).abs().max().item())
    return u, ortho_err


def _fit_ridge_classifier(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    num_classes: int,
    l2_reg: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form multi-class Ridge linear probe (CPU/GPU deterministic, zero iterative overhead)."""
    xf = x_tr.detach().float()
    n, d = xf.shape
    mu = xf.mean(dim=0, keepdim=True)
    xc = xf - mu
    y_oh = F.one_hot(y_tr.detach().long().to(xf.device), num_classes=num_classes).float()
    y_mu = y_oh.mean(dim=0, keepdim=True)
    yc = y_oh - y_mu
    if n <= d:
        gram = torch.matmul(xc, xc.T) + float(l2_reg) * torch.eye(n, device=xf.device)
        alpha = torch.linalg.solve(gram, yc)
        w = torch.matmul(xc.T, alpha)  # (D, C)
    else:
        cov = torch.matmul(xc.T, xc) + float(l2_reg) * torch.eye(d, device=xf.device)
        w = torch.linalg.solve(cov, torch.matmul(xc.T, yc))
    b = (y_mu - torch.matmul(mu, w)).squeeze(0)
    return w, b


@dataclass
class LayerDeficitReport(SerializableReport):
    """Structured diagnostic report returned by ``diagnose_layer_deficits``."""

    deficit_type: str
    final_acc: float
    peak_layer: int
    peak_probe_acc: float
    final_probe_acc: float
    suppression_gap: float
    per_layer_probe_acc: list[float]
    recommended_action: str


@torch.no_grad()
def diagnose_layer_deficits(
    layers: Sequence[nn.Module],
    model_forward_fn: Callable[[Any], torch.Tensor],
    x_train: Any,
    y_train: torch.Tensor,
    x_eval: Any,
    y_eval: torch.Tensor,
    num_classes: int | None = None,
    anchor_index: int = -1,
    l2_reg: float = 1.0,
    solved_threshold: float = 0.85,
    suppression_margin: float = 0.15,
) -> LayerDeficitReport:
    """Diagnose a frozen layered model's deficit type across all layers (Exp 73).

    Captures hidden activations from ``layers[0..L-1]``, fits Ridge linear probes strictly on
    ``(x_train, y_train)``, evaluates each layer on ``(x_eval, y_eval)``, and categorizes the
    model into:
      - ``Type-0_Solved``: Final output already achieves ``>= solved_threshold``.
      - ``Type-2_OutputSuppressed``: An intermediate layer ``l < L-1`` encodes the answer
        significantly better than the final output (``peak_probe_acc - final_acc >= suppression_margin``),
        enabling donor-free intra-model self-rescue via ``ExactDeltaHook``.
      - ``Type-4_FormatUnaligned``: Final-layer hidden state encodes the answer cleanly
        (``final_probe_acc - final_acc >= suppression_margin``), needing only a lightweight readout/head alignment.
      - ``Type-3_MidLayerDecay``: Moderate peak representation that decays partially before output.
      - ``Type-1_Absent``: No layer linearly encodes the target above chance/threshold (requires external donor or fine-tuning).

    Args:
        layers: Sequence of ``nn.Module`` layers/blocks to probe.
        model_forward_fn: Callable ``x -> logits`` (where logits have shape ``(B, C)`` or ``(B, S, C)``).
        x_train: Training inputs passed to ``model_forward_fn``.
        y_train: Integer training labels ``(N_train,)``.
        x_eval: Evaluation inputs passed to ``model_forward_fn``.
        y_eval: Integer evaluation labels ``(N_eval,)``.
        num_classes: Optional class count (inferred from labels/logits when omitted).
        anchor_index: Sequence position for 3D activations ``(B, S, D)`` (default ``-1``).
        l2_reg: Ridge regularization strength for layer probes.
        solved_threshold: Final accuracy above which the model is classified as ``Type-0_Solved``.
        suppression_margin: Probe-minus-output gap classifying Type-2 / Type-4 deficits.

    Returns:
        ``LayerDeficitReport`` with per-layer probe accuracies and recommended intervention.
    """
    n_layers = len(layers)
    if n_layers == 0:
        raise ValueError("layers must contain at least one nn.Module.")

    def _capture(x_in: Any) -> tuple[torch.Tensor, list[torch.Tensor]]:
        captured: list[torch.Tensor | None] = [None] * n_layers
        handles = []
        for idx, mod in enumerate(layers):
            def _make_hook(layer_i: int):
                def _hook(_m: nn.Module, _inp: Any, out: Any) -> None:
                    h = _extract_hidden_tensor(out)
                    captured[layer_i] = _slice_anchor(h, anchor_index).detach().float()
                return _hook
            handles.append(mod.register_forward_hook(_make_hook(idx)))
        try:
            logits = model_forward_fn(x_in)
        finally:
            for handle in handles:
                handle.remove()
        assert all(t is not None for t in captured), "One or more layers did not execute during model_forward_fn."
        return logits, [t for t in captured if t is not None]

    logits_tr, h_tr_list = _capture(x_train)
    logits_ev, h_ev_list = _capture(x_eval)

    ev_logits = logits_ev[:, anchor_index, :] if logits_ev.ndim == 3 else logits_ev
    c_count = int(num_classes) if num_classes is not None else int(ev_logits.shape[-1])
    y_ev_dev = y_eval.to(ev_logits.device).long()
    final_acc = float((ev_logits.argmax(dim=-1) == y_ev_dev).float().mean().item())

    probe_accs: list[float] = []
    for l_idx in range(n_layers):
        w, b = _fit_ridge_classifier(h_tr_list[l_idx], y_train, num_classes=c_count, l2_reg=l2_reg)
        preds = (torch.matmul(h_ev_list[l_idx], w) + b).argmax(dim=-1)
        acc = float((preds == y_eval.to(preds.device).long()).float().mean().item())
        probe_accs.append(round(acc, 6))

    peak_layer = int(max(range(n_layers), key=lambda i: probe_accs[i]))
    peak_acc = probe_accs[peak_layer]
    final_probe = probe_accs[-1]
    supp_gap = peak_acc - final_acc

    if final_acc >= solved_threshold:
        dtype = "Type-0_Solved"
        action = "No intervention required."
    elif (final_probe - final_acc) >= suppression_margin and (peak_acc - final_probe) < 0.05:
        dtype = "Type-4_FormatUnaligned"
        action = "Apply lightweight final-layer readout/head alignment or ExactDeltaHook at the final layer."
    elif peak_layer < n_layers - 1 and supp_gap >= suppression_margin:
        dtype = "Type-2_OutputSuppressed"
        action = (
            f"Use donor-free ExactDeltaHook self-rescue (read layer {peak_layer} -> write layer {n_layers - 1}) "
            "or ContinuousDepthProbe(mode='dual_wormhole')."
        )
    elif peak_acc >= (1.0 / float(max(2, c_count))) + 0.15 and supp_gap > 0.05:
        dtype = "Type-3_MidLayerDecay"
        action = f"Use ContinuousDepthProbe around layer {peak_layer} or mild subspace reinforcement."
    else:
        dtype = "Type-1_Absent"
        action = "Knowledge absent from internal layers; requires external donor relay (ExactDeltaHook) or weight adaptation."

    return LayerDeficitReport(
        deficit_type=dtype,
        final_acc=round(final_acc, 6),
        peak_layer=peak_layer,
        peak_probe_acc=round(peak_acc, 6),
        final_probe_acc=round(final_probe, 6),
        suppression_gap=round(supp_gap, 6),
        per_layer_probe_acc=probe_accs,
        recommended_action=action,
    )


class HGv4DomainGate(nn.Module):
    """Clean-calibrated Do-No-Harm domain gate preventing out-of-domain fluency collapse.

    Projects normalized activations onto the linear discriminant between target-domain prompts
    and clean general-domain activations, setting ``tau_cos`` safely above the clean general
    distribution so out-of-domain inputs receive ``beta -> 0``.
    """

    def __init__(self, d_model: int, sharpness: float = 40.0) -> None:
        super().__init__()
        self.register_buffer("task_dir", torch.zeros(int(d_model)))
        self.register_buffer("tau_cos", torch.tensor(0.35, dtype=torch.float32))
        self.register_buffer("sharpness", torch.tensor(float(sharpness), dtype=torch.float32))
        self.register_buffer("calibrated", torch.tensor(0.0, dtype=torch.float32))

    @torch.no_grad()
    def calibrate(self, h_task: torch.Tensor, h_clean_general: torch.Tensor) -> dict[str, float]:
        """Calibrate the domain deadband strictly from training task vs. clean general states."""
        ht = F.normalize(h_task.detach().float(), dim=-1)
        hg = F.normalize(h_clean_general.detach().float(), dim=-1)
        direction = ht.mean(dim=0) - hg.mean(dim=0)
        direction = direction / direction.norm().clamp(min=1e-6)
        self.task_dir.copy_(direction.to(self.task_dir.device))

        s_task = torch.matmul(ht, direction)
        s_gen = torch.matmul(hg, direction)
        q99_g = float(torch.quantile(s_gen, 0.99).item())
        q10_t = float(torch.quantile(s_task, 0.10).item())
        tau = max(q99_g + 0.08, 0.55 * q99_g + 0.45 * q10_t)
        self.tau_cos.fill_(tau)
        self.calibrated.fill_(1.0)
        return {"tau_cos": round(tau, 6), "clean_q99": round(q99_g, 6), "task_q10": round(q10_t, 6)}

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Compute per-sample gate coefficient ``beta in [0, 1]`` of shape ``(B, 1)``."""
        if float(self.calibrated.item()) < 0.5:
            return torch.ones((h.shape[0], 1), device=h.device, dtype=torch.float32)
        hn = F.normalize(h.float(), dim=-1)
        score = torch.matmul(hn, self.task_dir.to(device=h.device))
        return torch.sigmoid((score - self.tau_cos.to(device=h.device)) * self.sharpness.to(device=h.device)).unsqueeze(-1)


class ExactDeltaHook(nn.Module):
    """Orthonormal Exact-Delta subspace replacement hook with optional HGv4 Do-No-Harm gating.

    Applies:
        ``h_new = h_target + beta * (z_coords @ U^T - (h_target @ U) @ U^T)``
    leaving the orthogonal complement ``(I - U U^T) h_target`` mathematically untouched.

    Supports both:
      - **Donor-free Type-2 self-rescue** (``source_layer < target_layer``): reads intermediate
        activations at ``layers[source_layer]``, maps them via ``translator`` into ``U``-coordinates,
        and replaces the suppressed register subspace at ``layers[target_layer]``.
      - **External donor relay** (``source_layer=None``): consumes an external donor state passed
        via ``set_external_donor_state(h_donor)``.

    Args:
        d_source: Hidden dimension of the source layer or external donor.
        d_target: Hidden dimension of the target intervention layer.
        rank: Orthonormal register subspace rank ``r``.
        target_layer: Index in ``layers`` where Exact-Delta replacement is applied.
        source_layer: Optional intermediate layer index (``< target_layer``) for donor-free Type-2
            intra-model self-rescue.
        anchor_index: Token index for 3D activations ``(B, S, D)`` (default ``-1``).
        use_domain_gate: If ``True``, modulates replacement by ``HGv4DomainGate``.
    """

    def __init__(
        self,
        d_source: int,
        d_target: int,
        rank: int = 16,
        target_layer: int = -1,
        source_layer: int | None = None,
        anchor_index: int = -1,
        use_domain_gate: bool = True,
    ) -> None:
        super().__init__()
        self.d_source = int(d_source)
        self.d_target = int(d_target)
        self.rank = int(min(rank, d_target))
        self.target_layer = int(target_layer)
        self.source_layer = None if source_layer is None else int(source_layer)
        self.anchor_index = int(anchor_index)
        self.use_domain_gate = bool(use_domain_gate)

        # Initialize orthonormal basis to standard top-r basis until fitted
        u_init = torch.eye(self.d_target, self.rank, dtype=torch.float32)
        self.register_buffer("basis_u", u_init)
        self.translator = nn.Linear(self.d_source, self.rank)
        self.domain_gate = HGv4DomainGate(self.d_target)
        self.enabled: bool = True

        self._handles: list[Any] = []
        self._cached_source: torch.Tensor | None = None
        self._external_donor: torch.Tensor | None = None

    @torch.no_grad()
    def set_basis(self, basis_u: torch.Tensor) -> float:
        """Install and verify an orthonormal basis ``U`` of shape ``(d_target, rank)``."""
        if basis_u.ndim != 2 or basis_u.shape[0] != self.d_target:
            raise ValueError(f"Expected basis_u shape ({self.d_target}, r), got {tuple(basis_u.shape)}")
        q, _ = torch.linalg.qr(basis_u.detach().float(), mode="reduced")
        r = q.shape[1]
        self.rank = int(r)
        if self.translator.out_features != r:
            self.translator = nn.Linear(self.d_source, r).to(q.device)
        self.basis_u = q.to(self.basis_u.device).contiguous()
        return float((torch.matmul(q.T, q) - torch.eye(r, device=q.device)).abs().max().item())

    def set_external_donor_state(self, h_donor: torch.Tensor | None) -> None:
        """Supply an external donor activation ``(B, d_source)`` for the next forward pass."""
        self._external_donor = h_donor

    def calibrate_gate(self, h_task: torch.Tensor, h_clean_general: torch.Tensor) -> dict[str, float]:
        """Calibrate the Do-No-Harm ``HGv4DomainGate`` on target vs. clean general activations."""
        return self.domain_gate.calibrate(h_task, h_clean_general)

    def apply_exact_delta(
        self,
        h_target: torch.Tensor,
        h_source: torch.Tensor,
        beta_override: float | None = None,
    ) -> torch.Tensor:
        """Apply Exact-Delta orthogonal subspace erasure and replacement on 2D tensors ``(B, D)``."""
        ht = h_target.float()
        hs = h_source.float().to(ht.device)
        u = self.basis_u.to(ht.device)  # (D, r)
        z_target = torch.matmul(ht, u)  # (B, r)
        z_new = self.translator(hs)     # (B, r)
        if beta_override is not None:
            beta: torch.Tensor | float = float(beta_override)
        elif self.use_domain_gate:
            beta = self.domain_gate(ht)
        else:
            beta = 1.0
        delta = torch.matmul(z_new - z_target, u.T)  # strictly inside span(U)!
        return (ht + beta * delta).to(dtype=h_target.dtype)

    def attach(self, layers: Sequence[nn.Module]) -> ExactDeltaHook:
        """Register forward hooks on ``layers`` for live inference or gradient training."""
        self.remove()
        n_layers = len(layers)
        t_idx = self.target_layer if self.target_layer >= 0 else n_layers + self.target_layer
        s_idx = None if self.source_layer is None else (self.source_layer if self.source_layer >= 0 else n_layers + self.source_layer)
        if not (0 <= t_idx < n_layers):
            raise IndexError(f"target_layer={self.target_layer} out of range for {n_layers} layers.")
        if s_idx is not None and not (0 <= s_idx < t_idx):
            raise ValueError(f"Self-rescue requires 0 <= source_layer ({s_idx}) < target_layer ({t_idx}).")

        if s_idx is not None:
            def _read_hook(_m: nn.Module, _inp: Any, out: Any) -> None:
                h = _extract_hidden_tensor(out)
                self._cached_source = _slice_anchor(h, self.anchor_index)
            self._handles.append(layers[s_idx].register_forward_hook(_read_hook))

        def _write_hook(_m: nn.Module, _inp: Any, out: Any) -> Any:
            if not self.enabled:
                return out
            h_src = self._cached_source if s_idx is not None else self._external_donor
            if h_src is None:
                return out
            h = _extract_hidden_tensor(out)
            h_anc = _slice_anchor(h, self.anchor_index)
            h_rep = self.apply_exact_delta(h_anc, h_src)
            return _replace_hidden_tensor(out, _write_anchor(h, h_rep, self.anchor_index))

        self._handles.append(layers[t_idx].register_forward_hook(_write_hook))
        return self

    def remove(self) -> None:
        """Detach all registered forward hooks and clear cached activations."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._cached_source = None

    @contextmanager
    def attached(self, layers: Sequence[nn.Module]) -> Iterator[ExactDeltaHook]:
        """Context manager that attaches hooks on entry and guarantees cleanup on exit."""
        self.attach(layers)
        try:
            yield self
        finally:
            self.remove()


@dataclass
class DepthMigrationReport(SerializableReport):
    """Structured report of learned continuous-depth coordinates and snapped discrete layers."""

    mode: Literal["single_depth", "dual_wormhole"]
    n_layers: int
    z_read: list[float]
    z_write: list[float]
    snapped_pairs: list[tuple[int, int]]


class ContinuousDepthProbe(nn.Module):
    """Differentiable continuous-depth layer migration & causal wormhole probe (Part XVIII, Exp 79).

    Maps learnable spatial coordinates ``z in [0, L-1]`` directly onto an ANN's real sequential
    layer axis via Gaussian-softmax kernels ``w_l(z) = softmax(-(l - z)^2 / (2 sigma_z^2))``,
    enforcing strict causality ``0 <= z_read <= z_write <= L - 1``.

    Args:
        d_model: Residual-stream hidden width of the target model.
        n_layers: Number of layers ``L`` in ``layers``.
        mode: ``"single_depth"`` (``z_read == z_write == z``) or ``"dual_wormhole"``
            (separate causal read/write endpoints ``z_read <= z_write``).
        n_tiles: Number of migrating depth tiles.
        rank: Bottleneck rank of each compact residual tile.
        sigma_z: Initial Gaussian depth kernel width (anneal toward ``~0.45`` before snapping).
        anchor_index: Token index for 3D activations ``(B, S, D)``.
    """

    def __init__(
        self,
        d_model: int,
        n_layers: int,
        mode: Literal["single_depth", "dual_wormhole"] = "dual_wormhole",
        n_tiles: int = 1,
        rank: int = 16,
        sigma_z: float | None = None,
        anchor_index: int = -1,
    ) -> None:
        super().__init__()
        if mode not in ("single_depth", "dual_wormhole"):
            raise ValueError(f"Unknown ContinuousDepthProbe mode: {mode!r}")
        if n_layers < 2:
            raise ValueError("ContinuousDepthProbe requires n_layers >= 2.")

        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.mode: Literal["single_depth", "dual_wormhole"] = mode
        self.n_tiles = int(n_tiles)
        self.rank = int(rank)
        self.sigma_z = float(max(0.5, n_layers / 4.0) if sigma_z is None else sigma_z)
        self.anchor_index = int(anchor_index)

        self.down = nn.ModuleList([nn.Linear(self.d_model, self.rank, bias=False) for _ in range(self.n_tiles)])
        self.up = nn.ModuleList([nn.Linear(self.rank, self.d_model, bias=False) for _ in range(self.n_tiles)])
        self.scales = nn.Parameter(torch.ones(self.n_tiles) * 0.5)
        for i in range(self.n_tiles):
            nn.init.normal_(self.down[i].weight, std=0.05)
            nn.init.normal_(self.up[i].weight, std=0.05)

        self.alpha_read = nn.Parameter(torch.linspace(-0.2, 0.2, self.n_tiles))
        self.alpha_jump = nn.Parameter(torch.full((self.n_tiles,), -0.4), requires_grad=(mode == "dual_wormhole"))
        self.register_buffer("layer_grid", torch.arange(self.n_layers, dtype=torch.float32))

        self.snapped: bool = False
        self.snapped_pairs: list[tuple[int, int]] = [(0, 0) for _ in range(self.n_tiles)]
        self._handles: list[Any] = []
        self._h_buf: list[torch.Tensor | None] = []

    def get_depths(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return continuous depth coordinates ``(z_read, z_write)`` in ``[0, L - 1]``."""
        max_idx = float(self.n_layers - 1)
        z_r = max_idx * torch.sigmoid(self.alpha_read)
        if self.mode == "single_depth":
            return z_r, z_r
        z_w = z_r + (max_idx - z_r) * torch.sigmoid(self.alpha_jump)
        return z_r, z_w

    def set_temperature(self, sigma_z: float) -> None:
        """Update Gaussian depth interpolation width ``sigma_z`` during annealing."""
        self.sigma_z = max(0.15, float(sigma_z))

    @torch.no_grad()
    def snap_to_discrete_layers(self) -> DepthMigrationReport:
        """Snap continuous ``(z_read, z_write)`` coordinates onto integer layer indices."""
        z_r, z_w = self.get_depths()
        pairs: list[tuple[int, int]] = []
        for i in range(self.n_tiles):
            lr = int(torch.round(z_r[i]).clamp(0, self.n_layers - 1).item())
            lw = int(torch.round(z_w[i]).clamp(lr, self.n_layers - 1).item())
            pairs.append((lr, lw))
        self.snapped_pairs = pairs
        self.snapped = True
        return DepthMigrationReport(
            mode=self.mode,
            n_layers=self.n_layers,
            z_read=[round(float(v), 4) for v in z_r.tolist()],
            z_write=[round(float(v), 4) for v in z_w.tolist()],
            snapped_pairs=pairs,
        )

    def _tile_delta(self, tile_idx: int, h_read: torch.Tensor) -> torch.Tensor:
        return self.scales[tile_idx] * self.up[tile_idx](F.silu(self.down[tile_idx](h_read.float())))

    def _layer_injection(self, layer_idx: int, h_buf: list[torch.Tensor]) -> torch.Tensor:
        cur_h = h_buf[layer_idx]
        dev = cur_h.device
        if self.snapped:
            delta = torch.zeros_like(cur_h)
            for i, (lr, lw) in enumerate(self.snapped_pairs):
                if layer_idx == lw:
                    delta = delta + self._tile_delta(i, h_buf[lr])
            return delta

        z_r, z_w = self.get_depths()
        g_all = self.layer_grid.to(dev)
        g_causal = g_all[: layer_idx + 1]
        h_stack = torch.stack(h_buf[: layer_idx + 1], dim=0)
        denom = max(0.08, 2.0 * self.sigma_z * self.sigma_z)

        delta_total = torch.zeros_like(cur_h)
        for i in range(self.n_tiles):
            w_write = F.softmax(-((g_all - z_w[i]) ** 2) / denom, dim=0)[layer_idx]
            w_read = F.softmax(-((g_causal - z_r[i]) ** 2) / denom, dim=0)
            h_read = torch.einsum("l,lbd->bd", w_read, h_stack)
            delta_total = delta_total + w_write * self._tile_delta(i, h_read)
        return delta_total

    def attach(self, layers: Sequence[nn.Module]) -> ContinuousDepthProbe:
        """Attach differentiable causal depth hooks across ``layers[0..L-1]``."""
        self.remove()
        if len(layers) != self.n_layers:
            raise ValueError(f"Expected {self.n_layers} layers, got {len(layers)}.")
        self._h_buf = [None] * self.n_layers

        for idx, mod in enumerate(layers):
            def _make_hook(layer_i: int):
                def _hook(_m: nn.Module, _inp: Any, out: Any) -> Any:
                    h = _extract_hidden_tensor(out)
                    h_anc = _slice_anchor(h, self.anchor_index).float()
                    self._h_buf[layer_i] = h_anc
                    causal_hist = [self._h_buf[k] for k in range(layer_i + 1)]
                    assert all(t is not None for t in causal_hist), "Layers must execute sequentially 0..L-1."
                    delta = self._layer_injection(layer_i, [t for t in causal_hist if t is not None])
                    h_updated = h_anc + delta
                    return _replace_hidden_tensor(out, _write_anchor(h, h_updated, self.anchor_index))
                return _hook
            self._handles.append(mod.register_forward_hook(_make_hook(idx)))
        return self

    def remove(self) -> None:
        """Remove all depth hooks and clear cached activations."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._h_buf.clear()

    @contextmanager
    def attached(self, layers: Sequence[nn.Module]) -> Iterator[ContinuousDepthProbe]:
        """Context manager attaching depth migration hooks and ensuring clean detachment."""
        self.attach(layers)
        try:
            yield self
        finally:
            self.remove()
