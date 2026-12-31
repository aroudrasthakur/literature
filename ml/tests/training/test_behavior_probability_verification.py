"""Regression coverage for FP32 behavior-policy recomputation checks."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from literature_ai.contracts.errors import ContractError
from literature_ai.training.runner import _verify_behavior_probabilities


def record(stored=-3.9667460918426514, **overrides):
    fields = {
        "old_log_prob": stored,
        "behavior_log_prob": stored,
        "selected_index": 0,
        "candidates": [{"type": "REQUEST_CARD"}],
        "action_mask": [True],
    }
    return SimpleNamespace(**(fields | overrides))


def verify(records, recomputed):
    policy = SimpleNamespace(set_eval_mode=lambda: None)
    values = torch.tensor(recomputed, dtype=torch.float32)
    batch = SimpleNamespace(evaluate=lambda rows: (values[rows], None, None))
    _verify_behavior_probabilities(policy, records, torch.device("cpu"), batch)


def test_kaggle_fp32_recomputation_difference_is_accepted():
    # Worst observed T4 sample: error approximately 5.0783e-5.
    verify([record()], [-3.9666953086853027])


def test_recomputation_outside_tolerance_is_rejected():
    with pytest.raises(ContractError, match="max_absolute_error=.*affected_records=1"):
        verify([record()], [-3.96655])


def test_ratio_guard_is_independent_of_log_probability_tolerance():
    # In float32, exp(1e-4) rounds just above 1 + 1e-4, while the
    # log difference itself remains within the recomputation tolerance.
    with pytest.raises(ContractError, match="initial PPO probability ratios diverged"):
        verify([record(stored=-0.0001)], [0.0])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_recomputed_probability_is_rejected(bad):
    with pytest.raises(ContractError, match="nonfinite"):
        verify([record()], [bad])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_stored_probability_is_rejected(bad):
    with pytest.raises(ContractError, match="nonfinite"):
        verify([record(stored=bad)], [-3.9667460918426514])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_original_probability_is_rejected(bad):
    with pytest.raises(ContractError, match="nonfinite"):
        verify([record(behavior_log_prob=bad)], [-3.9667460918426514])


def test_overwritten_behavior_probability_remains_strictly_rejected():
    with pytest.raises(ContractError, match="stored behavior log probability was overwritten"):
        verify([record(behavior_log_prob=-3.96670)], [-3.9667460918426514])


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"behavior_log_prob": None}, "missing the original behavior log probability"),
        ({"selected_index": 1}, "stored candidate ordering is invalid"),
        ({"action_mask": [False]}, "stored action mask marked the selected action illegal"),
    ],
)
def test_existing_record_guards_are_preserved(overrides, message):
    with pytest.raises(ContractError, match=message):
        verify([record(**overrides)], [-3.9667460918426514])
