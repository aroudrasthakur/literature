from __future__ import annotations

import json

import pytest
from literature_ai.contracts.errors import ContractError
from literature_ai.data.dataset import load_imitation_jsonl, load_supervised_jsonl
from literature_ai.data.training_view import parse_training_view, value_target
from literature_ai.training.imitation import score_training_view_demonstration
from tests.training.view_helpers import make_training_view


def test_approved_heuristic_is_imitation_eligible() -> None:
    view = parse_training_view(make_training_view())
    assert view.metadata["eligibility"]["imitation"] is True


def test_random_fallback_forced_wait_and_unknown_version_are_rejected() -> None:
    random_view = make_training_view()
    random_view["metadata"]["policyId"] = "random-legal/1"
    random_view["metadata"]["decisionSource"] = "random"
    random_view["metadata"]["eligibility"]["imitation"] = False
    parse_training_view(random_view)

    forced = make_training_view()
    forced["input"]["legalActions"]["requests"] = [{"cardId": "C:2", "target": 1}]
    forced["metadata"]["eligibility"]["imitation"] = True
    with pytest.raises(ContractError, match="eligibility"):
        parse_training_view(forced)
    forced["metadata"]["eligibility"]["imitation"] = False
    parse_training_view(forced)

    waiting = make_training_view()
    waiting["metadata"]["disposition"] = "WAIT"
    waiting["targets"]["action"] = None
    waiting["metadata"]["eligibility"]["imitation"] = False
    parse_training_view(waiting)

    unknown = make_training_view()
    unknown["metadata"]["policyId"] = "heuristic-balanced/9/abcd1234"
    unknown["metadata"]["eligibility"]["imitation"] = True
    with pytest.raises(ContractError, match="eligibility"):
        parse_training_view(unknown)


def test_privileged_holdout_and_missing_source_are_rejected() -> None:
    privileged = make_training_view()
    privileged["metadata"]["informationRegime"] = "privileged"
    with pytest.raises(ContractError, match="authorized"):
        parse_training_view(privileged)

    missing = make_training_view()
    del missing["metadata"]["decisionSource"]
    with pytest.raises(ContractError, match="missing"):
        parse_training_view(missing)

    holdout = make_training_view()
    holdout["split"] = "tactical_holdout"
    with pytest.raises(ContractError, match="tactical_holdout"):
        parse_training_view(holdout)


def test_value_and_ownership_targets() -> None:
    finished = parse_training_view(make_training_view())
    assert finished.metadata["eligibility"]["value"] is True
    assert value_target(finished.outcome) == 1.0
    censored = parse_training_view(make_training_view(truncated=True))
    assert censored.metadata["eligibility"]["value"] is False
    assert value_target(censored.outcome) is None
    bad_mask = make_training_view()
    bad_mask["targets"]["unknownMask"][0] = True
    bad_mask["targets"]["owners"][0] = None
    with pytest.raises(ContractError, match="unknownMask"):
        parse_training_view(bad_mask)


def test_ineligible_records_cannot_reach_imitation_loss(tmp_path) -> None:
    forced = make_training_view("forced")
    forced["input"]["legalActions"]["requests"] = [{"cardId": "C:2", "target": 1}]
    forced["metadata"]["eligibility"]["imitation"] = False
    path = tmp_path / "views.jsonl"
    path.write_text(json.dumps(forced) + "\n", encoding="utf-8")
    load_supervised_jsonl(path)
    with pytest.raises(ContractError, match="empty"):
        load_imitation_jsonl(path)
    view = parse_training_view(forced)
    with pytest.raises(ContractError, match="ineligible"):
        score_training_view_demonstration(None, view, None)  # type: ignore[arg-type]


def test_conflicting_eligibility_and_empty_objective_batches(tmp_path) -> None:
    conflict = make_training_view()
    conflict["metadata"]["eligibility"]["value"] = False
    with pytest.raises(ContractError, match="eligibility"):
        parse_training_view(conflict)

    random_only = make_training_view("random-only")
    random_only["metadata"]["policyId"] = "random-legal/1"
    random_only["metadata"]["decisionSource"] = "random"
    random_only["metadata"]["eligibility"]["imitation"] = False
    path = tmp_path / "random.jsonl"
    path.write_text(json.dumps(random_only) + "\n", encoding="utf-8")
    assert len(load_supervised_jsonl(path)) == 1
    with pytest.raises(ContractError, match="empty"):
        load_imitation_jsonl(path)

    truncated = make_training_view("trunc", truncated=True)
    trunc_path = tmp_path / "trunc.jsonl"
    trunc_path.write_text(json.dumps(truncated) + "\n", encoding="utf-8")
    loaded = load_supervised_jsonl(trunc_path)
    assert loaded[0].metadata["eligibility"]["value"] is False
