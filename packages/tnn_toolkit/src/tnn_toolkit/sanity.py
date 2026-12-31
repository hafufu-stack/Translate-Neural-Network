"""Automatic 5-Gate Empirical Sanity Checks & Pre-Registration Evaluators (TNN Monograph v10).

Implements the five mandatory empirical sanity gates enforced in TNN Monograph Version 10
(Parts XIX-XXII, Experiments 82-112):
  1. Gate 1 (``check_input_blind_margin``): Verifies that predictions beat input-blind
     trivial baselines (uniform chance, majority class, training mean, or periodic
     bucketed historical mean such as Day-of-Week x Time-of-Day) and explicitly
     separates unsolved seeds below ``min_acc`` before any geometric/structural claims.
  2. Gate 2 (``check_zero_intervention_identity``): Verifies that null interventions
     (e.g., ``alive = torch.ones(N)``, zero trajectory shift, or Do-No-Harm intact guard)
     reproduce the unmodified intact forward pass within ``atol``.
  3. Gate 3 (``check_control_solvability``): Verifies that negative or static controls
     solve the task without artificial handicaps before attributing gains to morphology.
  4. Gate 4 (``check_perturbation_symmetry``): Verifies that all compared architectures
     receive symmetric task-necessary observations and that faults/perturbations act on a
     shared physical state rather than an asymmetric auxiliary bus (Exp 100B, 102A, 106, 111).
  5. Gate 5 (``PlacedPriorLedger``, ``check_storage_prior_symmetry``): Verifies symmetric
     per-task cartridge storage & Task-ID rules, exact quantized/FP16/FP32 byte accounting,
     and explicit disclosure of human-placed 3D coordinate priors vs. geometric steric-repulsion
     inductive bias (forbidding bare ``"0 B prior"``; Exp 100A, 101, 105B, 110, 112).
  6. Pre-Registration (``evaluate_preregistered_criterion``): Evaluates locked ``>= k/n``
     seed threshold criteria without post-hoc threshold adjustment (Exp 109-112).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal, Sequence

import numpy as np
import torch

from ._base import SerializableReport


@dataclass
class InputBlindReport(SerializableReport):
    """Structured report returned by ``check_input_blind_margin`` (Gate 1)."""

    passed: bool
    task_type: Literal["classification", "regression"]
    metric_name: str
    higher_is_better: bool
    model_score_all_seeds: float
    model_score_solved_only: float | None
    best_trivial_baseline_name: str
    best_trivial_score: float
    margin_over_trivial: float
    baselines: dict[str, float]
    min_acc_threshold: float | None
    n_seeds: int
    n_solved: int
    n_unsolved: int
    solved_indices: list[int]
    unsolved_indices: list[int]
    per_seed_scores: list[float]
    per_seed_solved: list[bool]


@dataclass
class ZeroInterventionReport(SerializableReport):
    """Structured report returned by ``check_zero_intervention_identity`` (Gate 2)."""

    passed: bool
    max_abs_diff: float
    mean_abs_diff: float
    atol: float
    output_shape: list[int]


@dataclass
class ControlSolvabilityReport(SerializableReport):
    """Structured report returned by ``check_control_solvability`` (Gate 3)."""

    passed: bool
    min_acc: float
    n_total: int
    n_solved: int
    n_unsolved: int
    solved_fraction: float
    mean_all_acc: float
    mean_solved_acc: float | None
    per_seed_acc: list[float]
    per_seed_solved: list[bool]


def _to_numpy(x: torch.Tensor | np.ndarray | Sequence[Any] | float) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def check_input_blind_margin(
    preds: torch.Tensor | np.ndarray | Sequence[Any],
    targets: torch.Tensor | np.ndarray | Sequence[Any],
    train_targets: torch.Tensor | np.ndarray | Sequence[Any] | None = None,
    min_acc: float = 0.95,
    task_type: Literal["classification", "regression"] = "classification",
    num_classes: int | None = None,
    group_ids: torch.Tensor | np.ndarray | Sequence[int] | None = None,
    train_group_ids: torch.Tensor | np.ndarray | Sequence[int] | None = None,
    min_margin: float = 1e-4,
) -> InputBlindReport:
    """Evaluate Gate 1 against input-blind baselines and separate unsolved seeds.

    For classification:
      - ``preds`` may be integer predictions of shape ``(N,)``, ``(N, T)``, ``(S, N)``,
        ``(S, N, T)`` or logits of shape ``(N, C)``, ``(N, T, C)``, ``(S, N, C)``, ``(S, N, T, C)``
        where ``S`` is optional seed count, ``N`` is sample count, ``T`` is task count, and
        ``C`` is class count.
      - Computes uniform chance ``1 / C`` and majority-class accuracy (from ``train_targets``
        when provided, preventing test-set leakage, otherwise empirical ``targets``).
      - A seed is marked ``solved`` iff its minimum accuracy across tasks is ``>= min_acc``.

    For regression (MAE, lower is better):
      - ``preds`` has shape ``(N, ...)`` or ``(S, N, ...)`` matching ``targets`` (with optional
        leading seed axis ``S``).
      - Computes constant mean and constant median MAE from ``train_targets`` (or ``targets``),
        plus bucketed periodic historical mean MAE (e.g., ``DoW x ToD`` buckets as in Exp 86B)
        whenever ``group_ids`` (and ``train_group_ids`` if ``train_targets`` is given) are supplied.
      - ``margin_over_trivial = best_trivial_mae - model_mae`` (positive means model improves MAE).

    Args:
        preds: Model predictions or class logits (single run or multi-seed batch).
        targets: Ground-truth labels or continuous regression targets.
        train_targets: Optional training-set targets used to fit input-blind baselines strictly
            without test leakage.
        min_acc: Minimum per-task accuracy required for a classification seed to count as solved.
        task_type: Either ``"classification"`` or ``"regression"``.
        num_classes: Optional explicit number of classes for classification.
        group_ids: Optional integer bucket IDs of shape ``(N,)`` for periodic historical-mean
            baselines (e.g. Day-of-Week x Time-of-Day bucket index in traffic forecasting).
        train_group_ids: Optional integer bucket IDs for ``train_targets``.
        min_margin: Minimum positive margin above the strongest input-blind baseline required
            for ``passed=True``.

    Returns:
        ``InputBlindReport`` containing baseline scores, margin, and solved/unsolved seed split.
    """
    p_arr = _to_numpy(preds)
    y_arr = _to_numpy(targets)
    y_ref = _to_numpy(train_targets) if train_targets is not None else y_arr

    if task_type == "classification":
        y_int = y_arr.astype(np.int64)
        y_ref_int = y_ref.astype(np.int64)
        if y_int.ndim == 1:
            y_int = y_int[:, None]
        if y_ref_int.ndim == 1:
            y_ref_int = y_ref_int[:, None]
        n_samples, n_tasks = y_int.shape

        # Convert logits -> predicted class indices if trailing axis is class logits
        is_float_logits = np.issubdtype(p_arr.dtype, np.floating)
        if is_float_logits and p_arr.ndim >= 2 and p_arr.shape[-1] > 1:
            inferred_c = int(p_arr.shape[-1])
            pred_cls = np.argmax(p_arr, axis=-1).astype(np.int64)
        else:
            inferred_c = int(max(np.max(y_int), np.max(y_ref_int)) + 1)
            pred_cls = p_arr.astype(np.int64)

        c_count = int(num_classes) if num_classes is not None else max(2, inferred_c)

        # Normalize pred_cls to (S, N, T)
        if pred_cls.ndim == 1:
            pred_cls = pred_cls[None, :, None]
        elif pred_cls.ndim == 2:
            if pred_cls.shape == (n_samples, n_tasks):
                pred_cls = pred_cls[None, :, :]
            elif n_tasks == 1 and pred_cls.shape[1] == n_samples:
                pred_cls = pred_cls[:, :, None]
            else:
                raise ValueError(f"Incompatible classification shapes: preds={p_arr.shape}, targets={y_arr.shape}")
        elif pred_cls.ndim == 3:
            if pred_cls.shape[1:] != (n_samples, n_tasks):
                raise ValueError(f"Expected preds (S, {n_samples}, {n_tasks}), got {pred_cls.shape}")
        else:
            raise ValueError(f"Unsupported classification prediction ndim={pred_cls.ndim}")

        n_seeds = int(pred_cls.shape[0])
        # Per-seed score = minimum accuracy across tasks (strict multi-task solvability criterion)
        per_task_acc = (pred_cls == y_int[None, :, :]).mean(axis=1)  # (S, T)
        per_seed_min_acc = per_task_acc.min(axis=1)  # (S,)

        uniform_chance = 1.0 / float(c_count)
        maj_per_task: list[float] = []
        for t in range(n_tasks):
            vals, cnts = np.unique(y_ref_int[:, t], return_counts=True)
            maj_cls = int(vals[int(np.argmax(cnts))])
            maj_per_task.append(float((y_int[:, t] == maj_cls).mean()))
        majority_min_acc = float(min(maj_per_task))

        baselines: dict[str, float] = {
            "uniform_chance": round(uniform_chance, 6),
            "majority_class": round(majority_min_acc, 6),
        }
        if group_ids is not None:
            g_eval = _to_numpy(group_ids).reshape(-1)
            g_tr = _to_numpy(train_group_ids).reshape(-1) if train_group_ids is not None else g_eval
            if g_eval.shape[0] != n_samples or g_tr.shape[0] != y_ref_int.shape[0]:
                raise ValueError("group_ids length must match sample count.")
            grp_accs: list[float] = []
            for t in range(n_tasks):
                vals, cnts = np.unique(y_ref_int[:, t], return_counts=True)
                global_maj = int(vals[int(np.argmax(cnts))])
                bucket_map: dict[int, int] = {}
                for gid in np.unique(g_tr):
                    sub = y_ref_int[g_tr == gid, t]
                    gv, gc = np.unique(sub, return_counts=True)
                    bucket_map[int(gid)] = int(gv[int(np.argmax(gc))])
                g_pred = np.array([bucket_map.get(int(gid), global_maj) for gid in g_eval], dtype=np.int64)
                grp_accs.append(float((g_pred == y_int[:, t]).mean()))
            baselines["grouped_majority"] = round(float(min(grp_accs)), 6)

        best_name = max(baselines, key=lambda k: baselines[k])
        best_val = float(baselines[best_name])

        solved_flags = [bool(score >= float(min_acc)) for score in per_seed_min_acc.tolist()]
        solved_idx = [i for i, ok in enumerate(solved_flags) if ok]
        unsolved_idx = [i for i, ok in enumerate(solved_flags) if not ok]
        all_mean = float(per_seed_min_acc.mean())
        solved_mean = float(per_seed_min_acc[solved_idx].mean()) if solved_idx else None
        margin = all_mean - best_val
        passed = bool((n_solved := len(solved_idx)) > 0 and (margin > float(min_margin)))

        return InputBlindReport(
            passed=passed,
            task_type="classification",
            metric_name="min_task_accuracy",
            higher_is_better=True,
            model_score_all_seeds=round(all_mean, 6),
            model_score_solved_only=round(solved_mean, 6) if solved_mean is not None else None,
            best_trivial_baseline_name=best_name,
            best_trivial_score=round(best_val, 6),
            margin_over_trivial=round(margin, 6),
            baselines=baselines,
            min_acc_threshold=float(min_acc),
            n_seeds=n_seeds,
            n_solved=n_solved,
            n_unsolved=len(unsolved_idx),
            solved_indices=solved_idx,
            unsolved_indices=unsolved_idx,
            per_seed_scores=[round(float(v), 6) for v in per_seed_min_acc.tolist()],
            per_seed_solved=solved_flags,
        )

    if task_type == "regression":
        y_f = y_arr.astype(np.float64)
        y_ref_f = y_ref.astype(np.float64)
        p_f = p_arr.astype(np.float64)

        if p_f.shape == y_f.shape:
            p_f = p_f[None, ...]
        elif p_f.ndim == y_f.ndim + 1 and p_f.shape[1:] == y_f.shape:
            pass
        else:
            raise ValueError(f"Incompatible regression shapes: preds={p_arr.shape}, targets={y_arr.shape}")

        n_seeds = int(p_f.shape[0])
        reduce_axes = tuple(range(1, p_f.ndim))
        per_seed_mae = np.abs(p_f - y_f[None, ...]).mean(axis=reduce_axes)  # (S,)

        mean_pred = y_ref_f.mean(axis=0, keepdims=True)
        median_pred = np.median(y_ref_f, axis=0, keepdims=True)
        baselines = {
            "train_global_mean": round(float(np.abs(y_f - mean_pred).mean()), 6),
            "train_global_median": round(float(np.abs(y_f - median_pred).mean()), 6),
        }

        if group_ids is not None:
            g_eval = _to_numpy(group_ids).reshape(-1)
            g_tr = _to_numpy(train_group_ids).reshape(-1) if train_group_ids is not None else g_eval
            if g_eval.shape[0] != y_f.shape[0] or g_tr.shape[0] != y_ref_f.shape[0]:
                raise ValueError("group_ids length must match leading sample axis N.")
            bucket_means: dict[int, np.ndarray] = {}
            fallback = y_ref_f.mean(axis=0)
            for gid in np.unique(g_tr):
                bucket_means[int(gid)] = y_ref_f[g_tr == gid].mean(axis=0)
            hist_pred = np.stack([bucket_means.get(int(gid), fallback) for gid in g_eval], axis=0)
            baselines["periodic_group_historical_mean"] = round(float(np.abs(y_f - hist_pred).mean()), 6)

        best_name = min(baselines, key=lambda k: baselines[k])
        best_val = float(baselines[best_name])

        solved_flags = [bool(mae < best_val - float(min_margin)) for mae in per_seed_mae.tolist()]
        solved_idx = [i for i, ok in enumerate(solved_flags) if ok]
        unsolved_idx = [i for i, ok in enumerate(solved_flags) if not ok]
        all_mean = float(per_seed_mae.mean())
        solved_mean = float(per_seed_mae[solved_idx].mean()) if solved_idx else None
        # Positive margin means lower MAE than best trivial predictor
        margin = best_val - all_mean
        passed = bool(len(solved_idx) > 0 and margin > float(min_margin))

        return InputBlindReport(
            passed=passed,
            task_type="regression",
            metric_name="mae",
            higher_is_better=False,
            model_score_all_seeds=round(all_mean, 6),
            model_score_solved_only=round(solved_mean, 6) if solved_mean is not None else None,
            best_trivial_baseline_name=best_name,
            best_trivial_score=round(best_val, 6),
            margin_over_trivial=round(margin, 6),
            baselines=baselines,
            min_acc_threshold=None,
            n_seeds=n_seeds,
            n_solved=len(solved_idx),
            n_unsolved=len(unsolved_idx),
            solved_indices=solved_idx,
            unsolved_indices=unsolved_idx,
            per_seed_scores=[round(float(v), 6) for v in per_seed_mae.tolist()],
            per_seed_solved=solved_flags,
        )

    raise ValueError(f"Unknown task_type: {task_type!r}. Expected 'classification' or 'regression'.")


@torch.no_grad()
def check_zero_intervention_identity(
    fn_intact: Callable[[], torch.Tensor],
    fn_intervened_null: Callable[[], torch.Tensor],
    atol: float = 1e-5,
    raise_on_fail: bool = False,
) -> ZeroInterventionReport:
    """Verify Gate 2: a null intervention reproduces the intact forward output within ``atol``.

    Args:
        fn_intact: Zero-argument callable returning the unmodified model output tensor.
        fn_intervened_null: Zero-argument callable returning the intervention path output
            with lesion/perturbation disabled (e.g., ``alive=torch.ones(N)``).
        atol: Maximum permitted absolute discrepancy.
        raise_on_fail: If ``True``, raise ``AssertionError`` when ``max_abs_diff > atol``.

    Returns:
        ``ZeroInterventionReport`` summarizing exact discrepancy and pass/fail status.
    """
    y_intact = fn_intact().detach().float()
    y_null = fn_intervened_null().detach().float()
    if y_intact.shape != y_null.shape:
        if raise_on_fail:
            raise AssertionError(f"Gate 2 shape mismatch: {tuple(y_intact.shape)} != {tuple(y_null.shape)}")
        return ZeroInterventionReport(
            passed=False,
            max_abs_diff=float("inf"),
            mean_abs_diff=float("inf"),
            atol=float(atol),
            output_shape=list(y_intact.shape),
        )
    diff = (y_intact - y_null).abs()
    max_diff = float(diff.max().item()) if diff.numel() > 0 else 0.0
    mean_diff = float(diff.mean().item()) if diff.numel() > 0 else 0.0
    passed = bool(torch.isfinite(diff).all().item() and max_diff <= float(atol))
    if raise_on_fail and not passed:
        raise AssertionError(f"Gate 2 zero-intervention identity failed: max_abs_diff={max_diff:.3e} > atol={atol:.3e}")
    return ZeroInterventionReport(
        passed=passed,
        max_abs_diff=max_diff,
        mean_abs_diff=mean_diff,
        atol=float(atol),
        output_shape=list(y_intact.shape),
    )


def check_control_solvability(
    control_acc: float | Sequence[float] | torch.Tensor | np.ndarray,
    min_acc: float = 0.95,
    min_solved_fraction: float = 0.5,
) -> ControlSolvabilityReport:
    """Verify Gate 3: negative or static controls solve the task without artificial handicaps.

    Args:
        control_acc: Scalar accuracy or per-seed sequence of control accuracies in ``[0, 1]``.
        min_acc: Per-seed accuracy threshold required to count as solved.
        min_solved_fraction: Minimum fraction of seeds that must reach ``min_acc`` for ``passed=True``.

    Returns:
        ``ControlSolvabilityReport`` detailing solved counts and averages.
    """
    if isinstance(control_acc, (int, float)):
        arr = np.array([float(control_acc)], dtype=np.float64)
    else:
        arr = _to_numpy(control_acc).astype(np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("control_acc must contain at least one score.")

    solved_mask = arr >= float(min_acc)
    n_total = int(arr.size)
    n_solved = int(solved_mask.sum())
    n_unsolved = n_total - n_solved
    solved_frac = n_solved / float(n_total)
    mean_all = float(arr.mean())
    mean_solved = float(arr[solved_mask].mean()) if n_solved > 0 else None
    passed = bool(n_solved > 0 and solved_frac >= float(min_solved_fraction))

    return ControlSolvabilityReport(
        passed=passed,
        min_acc=float(min_acc),
        n_total=n_total,
        n_solved=n_solved,
        n_unsolved=n_unsolved,
        solved_fraction=round(solved_frac, 6),
        mean_all_acc=round(mean_all, 6),
        mean_solved_acc=round(mean_solved, 6) if mean_solved is not None else None,
        per_seed_acc=[round(float(v), 6) for v in arr.tolist()],
        per_seed_solved=[bool(v) for v in solved_mask.tolist()],
    )


DEFAULT_ZERO_PRIOR_DISCLOSURE: str = (
    "0 B placed coordinate prior (with geometric steric-repulsion inductive bias)"
)


@dataclass
class PerturbationSymmetryReport(SerializableReport):
    """Structured report returned by ``check_perturbation_symmetry`` (Gate 4)."""

    passed: bool
    require_equal_info: bool
    require_shared_perturbation: bool
    models_spec: dict[str, dict[str, Any]]
    violations: list[str]


def check_perturbation_symmetry(
    models_spec: dict[str, dict[str, Any]],
    require_equal_info: bool = True,
    require_shared_perturbation: bool = True,
    raise_on_fail: bool = False,
) -> PerturbationSymmetryReport:
    """Verify Gate 4: information and perturbation symmetry across compared models.

    Prevents asymmetric evaluation traps such as denying task-necessary body posture
    observations to a coordinate-free control or injecting faults only into an auxiliary
    bus present in one model (Monograph v10, Part XXI-XXII: Exp 100B, 102A, 106, 111).

    Each entry ``models_spec[model_name]`` should specify:
      - ``has_task_observation`` (bool): whether the model receives the task-required state.
      - ``perturbed_target`` (str): ``"shared_physical_state"`` or ``"none"`` (auxiliary-only
        targets such as ``"auxiliary_bus"`` fail Gate 4 when ``require_shared_perturbation=True``).

    Args:
        models_spec: Mapping from model name to observation/perturbation metadata dictionary.
        require_equal_info: If ``True``, require every compared model to have ``has_task_observation=True``.
        require_shared_perturbation: If ``True``, require all models to share an identical perturbation
            target in ``{"shared_physical_state", "none"}``.
        raise_on_fail: If ``True``, raise ``AssertionError`` when any Gate 4 violation is detected.

    Returns:
        ``PerturbationSymmetryReport`` with pass status and explicit violation list.
    """
    if not models_spec:
        raise ValueError("models_spec must contain at least one model entry.")

    normalized: dict[str, dict[str, Any]] = {str(k): dict(v) for k, v in models_spec.items()}
    violations: list[str] = []

    if require_equal_info:
        obs_flags = {k: bool(v.get("has_task_observation", False)) for k, v in normalized.items()}
        if not all(obs_flags.values()):
            violations.append(f"Asymmetric task observation access: {obs_flags}")

    if require_shared_perturbation:
        pert_targets = {k: str(v.get("perturbed_target", "unspecified")) for k, v in normalized.items()}
        non_shared = {
            k: t for k, t in pert_targets.items() if t not in ("shared_physical_state", "none")
        }
        if non_shared:
            violations.append(f"Non-shared / auxiliary-only perturbation target: {non_shared}")
        if len(set(pert_targets.values())) > 1:
            violations.append(f"Mismatched perturbation targets across models: {pert_targets}")

    passed = len(violations) == 0
    if raise_on_fail and not passed:
        raise AssertionError(f"Gate 4 perturbation symmetry failed: {violations}")

    return PerturbationSymmetryReport(
        passed=passed,
        require_equal_info=bool(require_equal_info),
        require_shared_perturbation=bool(require_shared_perturbation),
        models_spec=normalized,
        violations=violations,
    )


@dataclass
class PlacedPriorLedger(SerializableReport):
    """Explicit byte-accounting ledger for per-task cartridges and human-placed coordinate priors (Gate 5).

    Enforces Monograph v10 terminological discipline: zero human-placed coordinates must be
    disclosed with their geometric inductive bias (e.g.
    ``"0 B placed coordinate prior (with geometric steric-repulsion inductive bias)"``),
    never as a bare ``"0 B prior"``.
    """

    method_name: str
    allows_per_task_cartridge: bool = True
    task_id_mode: str = "task_id_known"
    bytes_per_task_quantized: int | None = None
    bytes_per_task_fp16: int = 0
    bytes_per_task_fp32: int = 0
    placed_prior_bytes: int = 0
    inductive_bias: str = DEFAULT_ZERO_PRIOR_DISCLOSURE
    reference_only: bool = False

    def __post_init__(self) -> None:
        if self.inductive_bias.strip().lower() == "0 b prior":
            raise ValueError(
                "Bare '0 B prior' is prohibited by Gate 5; use "
                f"{DEFAULT_ZERO_PRIOR_DISCLOSURE!r} or specify the exact inductive bias."
            )

    @classmethod
    def from_counts(
        cls,
        method_name: str,
        n_cartridge_floats: int,
        quantized_bytes: int | None = None,
        n_placed_coords_3d: int = 0,
        inductive_bias: str | None = None,
        allows_per_task_cartridge: bool = True,
        task_id_mode: str = "task_id_known",
        reference_only: bool = False,
    ) -> PlacedPriorLedger:
        """Construct a Gate-5 ledger entry from parameter and placed-3D-coordinate counts.

        Args:
            method_name: Identifier for the compared adaptation/continual method.
            n_cartridge_floats: Number of per-task scalar parameters before quantization.
            quantized_bytes: Optional exact serialized byte count (including scale/min headers).
            n_placed_coords_3d: Count of human-placed 3D coordinates (each ``3 * 4 = 12`` FP32 bytes).
            inductive_bias: Explicit inductive bias / placed-prior disclosure string.
            allows_per_task_cartridge: Whether separate per-task state is retained rather than overwritten.
            task_id_mode: Task-ID regime (e.g., ``"task_id_known"`` or ``"task_id_free"``).
            reference_only: If ``True``, marks an upper/lower reference bound exempt from primary parity.

        Returns:
            ``PlacedPriorLedger`` instance ready for ``check_storage_prior_symmetry``.
        """
        n_f = int(n_cartridge_floats)
        placed_b = 12 * int(n_placed_coords_3d)
        if inductive_bias is None:
            bias_str = (
                DEFAULT_ZERO_PRIOR_DISCLOSURE
                if placed_b == 0
                else f"{placed_b} B human-placed 3D coordinate prior ({int(n_placed_coords_3d)} x 3 FP32)"
            )
        else:
            bias_str = str(inductive_bias)
        return cls(
            method_name=str(method_name),
            allows_per_task_cartridge=bool(allows_per_task_cartridge),
            task_id_mode=str(task_id_mode),
            bytes_per_task_quantized=int(quantized_bytes) if quantized_bytes is not None else None,
            bytes_per_task_fp16=2 * n_f,
            bytes_per_task_fp32=4 * n_f,
            placed_prior_bytes=placed_b,
            inductive_bias=bias_str,
            reference_only=bool(reference_only),
        )


@dataclass
class StoragePriorSymmetryReport(SerializableReport):
    """Structured report returned by ``check_storage_prior_symmetry`` (Gate 5)."""

    passed: bool
    require_symmetric_cartridge_storage: bool
    require_placed_prior_disclosed: bool
    methods_spec: dict[str, dict[str, Any]]
    violations: list[str]


def check_storage_prior_symmetry(
    methods_spec: dict[str, PlacedPriorLedger | dict[str, Any]],
    require_symmetric_cartridge_storage: bool = True,
    require_placed_prior_disclosed: bool = True,
    raise_on_fail: bool = False,
) -> StoragePriorSymmetryReport:
    """Verify Gate 5: storage, Task-ID, and structural-prior accounting symmetry.

    Ensures fair continual/modular comparisons (Monograph v10, Exp 100A, 101, 105B, 110, 112):
      1. Primary methods share symmetric ``allows_per_task_cartridge`` and ``task_id_mode`` rules
         (preventing overwrite-only baselines against per-task cartridges) and log exact
         ``bytes_per_task_fp16`` and ``bytes_per_task_fp32``.
      2. Every method discloses ``placed_prior_bytes`` (or ``placed_structural_prior_bytes``)
         and never uses an undisclosed bare ``"0 B prior"`` label.

    Args:
        methods_spec: Mapping from method name to a ``PlacedPriorLedger`` or metadata dict.
        require_symmetric_cartridge_storage: Enforce symmetric per-task storage & Task-ID rules.
        require_placed_prior_disclosed: Enforce explicit human-placed coordinate byte disclosure.
        raise_on_fail: If ``True``, raise ``AssertionError`` when any Gate 5 violation is found.

    Returns:
        ``StoragePriorSymmetryReport`` with normalized ledger specs and violations.
    """
    if not methods_spec:
        raise ValueError("methods_spec must contain at least one method entry.")

    normalized: dict[str, dict[str, Any]] = {}
    for k, v in methods_spec.items():
        if isinstance(v, PlacedPriorLedger):
            d = v.to_dict()
        else:
            d = dict(v)
        normalized[str(k)] = d

    violations: list[str] = []
    if require_symmetric_cartridge_storage:
        primary = {k: v for k, v in normalized.items() if not bool(v.get("reference_only", False))}
        store_flags = {k: bool(v.get("allows_per_task_cartridge", False)) for k, v in primary.items()}
        tid_modes = {k: str(v.get("task_id_mode", "unspecified")) for k, v in primary.items()}
        if len(set(store_flags.values())) > 1:
            violations.append(f"Asymmetric per-task cartridge storage among primary methods: {store_flags}")
        if len(set(tid_modes.values())) > 1:
            violations.append(f"Asymmetric Task-ID availability among primary methods: {tid_modes}")
        for k, v in primary.items():
            if "bytes_per_task_fp16" not in v or "bytes_per_task_fp32" not in v:
                violations.append(f"Missing FP16/FP32 bytes_per_task accounting for {k}")

    if require_placed_prior_disclosed:
        for k, v in normalized.items():
            has_prior_key = ("placed_prior_bytes" in v) or ("placed_structural_prior_bytes" in v)
            if not has_prior_key:
                violations.append(f"Missing placed_prior_bytes disclosure for {k}")
            bias_txt = str(v.get("inductive_bias", "")).strip().lower()
            if bias_txt == "0 b prior":
                violations.append(
                    f"Method {k} uses bare '0 B prior'; disclose full inductive bias "
                    f"({DEFAULT_ZERO_PRIOR_DISCLOSURE!r})."
                )

    passed = len(violations) == 0
    if raise_on_fail and not passed:
        raise AssertionError(f"Gate 5 storage/prior symmetry failed: {violations}")

    return StoragePriorSymmetryReport(
        passed=passed,
        require_symmetric_cartridge_storage=bool(require_symmetric_cartridge_storage),
        require_placed_prior_disclosed=bool(require_placed_prior_disclosed),
        methods_spec=normalized,
        violations=violations,
    )


@dataclass
class PreRegisteredCriterionReport(SerializableReport):
    """Structured report returned by ``evaluate_preregistered_criterion`` (Exp 109-112)."""

    passed: bool
    criterion_name: str
    threshold: float
    higher_is_better: bool
    min_pass_count: int
    n_seeds: int
    n_passed: int
    pass_fraction: float
    mean_score: float
    sd_score: float
    per_seed_scores: list[float]
    per_seed_passed: list[bool]


def evaluate_preregistered_criterion(
    seed_scores: Sequence[float] | torch.Tensor | np.ndarray,
    threshold: float,
    min_pass_count: int = 8,
    higher_is_better: bool = True,
    criterion_name: str = "",
    raise_on_fail: bool = False,
) -> PreRegisteredCriterionReport:
    """Evaluate a locked pre-registered multi-seed pass criterion (e.g. ``>= 8/10`` seeds ``>= 0.95``).

    Args:
        seed_scores: Per-seed metric values.
        threshold: Locked target threshold determined before running the experiment.
        min_pass_count: Minimum number of seeds required to satisfy ``threshold`` (e.g., ``8`` of ``10``).
        higher_is_better: If ``True``, a seed passes iff ``score >= threshold``; otherwise ``score <= threshold``.
        criterion_name: Human-readable label for the pre-registered criterion.
        raise_on_fail: If ``True``, raise ``AssertionError`` when ``n_passed < min_pass_count``.

    Returns:
        ``PreRegisteredCriterionReport`` with exact ``k/n`` pass counts and summary statistics.
    """
    arr = _to_numpy(seed_scores).astype(np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("seed_scores must contain at least one seed score.")
    if min_pass_count < 1 or min_pass_count > int(arr.size):
        raise ValueError(f"min_pass_count={min_pass_count} must be in [1, {int(arr.size)}].")

    thr = float(threshold)
    seed_ok = (arr >= thr) if higher_is_better else (arr <= thr)
    n_seeds = int(arr.size)
    n_passed = int(seed_ok.sum())
    pass_frac = n_passed / float(n_seeds)
    mean_v = float(arr.mean())
    sd_v = float(arr.std(ddof=1)) if n_seeds >= 2 else 0.0
    passed = bool(n_passed >= int(min_pass_count))

    if raise_on_fail and not passed:
        raise AssertionError(
            f"Pre-registered criterion {criterion_name!r} failed: {n_passed}/{n_seeds} < {min_pass_count}"
        )

    return PreRegisteredCriterionReport(
        passed=passed,
        criterion_name=str(criterion_name),
        threshold=round(thr, 6),
        higher_is_better=bool(higher_is_better),
        min_pass_count=int(min_pass_count),
        n_seeds=n_seeds,
        n_passed=n_passed,
        pass_fraction=round(pass_frac, 6),
        mean_score=round(mean_v, 6),
        sd_score=round(sd_v, 6),
        per_seed_scores=[round(float(v), 6) for v in arr.tolist()],
        per_seed_passed=[bool(v) for v in seed_ok.tolist()],
    )


__all__ = [
    "DEFAULT_ZERO_PRIOR_DISCLOSURE",
    "InputBlindReport",
    "ZeroInterventionReport",
    "ControlSolvabilityReport",
    "PerturbationSymmetryReport",
    "PlacedPriorLedger",
    "StoragePriorSymmetryReport",
    "PreRegisteredCriterionReport",
    "check_input_blind_margin",
    "check_zero_intervention_identity",
    "check_control_solvability",
    "check_perturbation_symmetry",
    "check_storage_prior_symmetry",
    "evaluate_preregistered_criterion",
]
