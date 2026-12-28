"""Tests for tnn_toolkit.sanity (3 Automatic Empirical Sanity Gates)."""
from __future__ import annotations

import json
import torch

from tnn_toolkit.sanity import (
    check_control_solvability,
    check_input_blind_margin,
    check_zero_intervention_identity,
)


def test_gate1_classification_solved_and_unsolved_split() -> None:
    targets = torch.tensor([[0, 1], [1, 2], [2, 0], [0, 0], [1, 1], [2, 2]] * 10)  # (60, 2)
    perfect = targets.clone()
    weak = torch.zeros_like(targets)  # majority/constant predictor ~33%
    preds_2seeds = torch.stack([perfect, weak], dim=0)  # (2, 60, 2)

    rep = check_input_blind_margin(preds_2seeds, targets, min_acc=0.95, task_type="classification", num_classes=3)
    assert rep.passed is True
    assert rep.n_seeds == 2
    assert rep.n_solved == 1
    assert rep.n_unsolved == 1
    assert rep.solved_indices == [0]
    assert rep.unsolved_indices == [1]
    assert rep.model_score_solved_only == 1.0
    assert rep.margin_over_trivial > 0.30
    parsed = json.loads(rep.to_json())
    assert parsed["n_solved"] == 1


def test_gate1_regression_periodic_historical_mean_guard() -> None:
    # Exp 86B scenario: periodic signal where DoW x ToD bucket historical mean is strong
    torch.manual_seed(0)
    buckets_tr = torch.arange(8).repeat(20)
    bucket_vals = torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0, 45.0, 35.0, 25.0])
    y_train = bucket_vals[buckets_tr] + 0.5 * torch.randn(len(buckets_tr))

    buckets_ev = torch.arange(8).repeat(5)
    y_eval = bucket_vals[buckets_ev] + 0.5 * torch.randn(len(buckets_ev))

    # A model worse than periodic historical mean (e.g. raw blackout MAE ~5.0) MUST fail Gate 1
    bad_pred = y_eval + 5.0
    rep_bad = check_input_blind_margin(
        bad_pred,
        y_eval,
        train_targets=y_train,
        task_type="regression",
        group_ids=buckets_ev,
        train_group_ids=buckets_tr,
    )
    assert rep_bad.passed is False
    assert rep_bad.best_trivial_baseline_name == "periodic_group_historical_mean"
    assert rep_bad.margin_over_trivial < 0.0

    # A strong intact model beating periodic historical mean MUST pass Gate 1
    good_pred = y_eval + 0.05
    rep_good = check_input_blind_margin(
        good_pred,
        y_eval,
        train_targets=y_train,
        task_type="regression",
        group_ids=buckets_ev,
        train_group_ids=buckets_tr,
    )
    assert rep_good.passed is True
    assert rep_good.margin_over_trivial > 0.2


def test_gate2_zero_intervention_identity() -> None:
    x = torch.randn(8, 4)
    rep_ok = check_zero_intervention_identity(lambda: x * 2.0, lambda: x + x, atol=1e-5, raise_on_fail=True)
    assert rep_ok.passed is True
    assert rep_ok.max_abs_diff <= 1e-6

    rep_bad = check_zero_intervention_identity(lambda: x, lambda: x + 0.1, atol=1e-5, raise_on_fail=False)
    assert rep_bad.passed is False
    assert rep_bad.max_abs_diff > 0.05


def test_gate3_control_solvability() -> None:
    rep_ok = check_control_solvability([0.98, 0.99, 0.97, 0.96], min_acc=0.95)
    assert rep_ok.passed is True
    assert rep_ok.n_solved == 4 and rep_ok.n_unsolved == 0

    rep_bad = check_control_solvability([0.45, 0.52, 0.60, 0.97], min_acc=0.95, min_solved_fraction=0.5)
    assert rep_bad.passed is False
    assert rep_bad.n_solved == 1 and rep_bad.n_unsolved == 3
