from __future__ import annotations

import json
from pathlib import Path

import pytest
from literature_ai.contracts.errors import ContractError
from literature_ai.data.training_view import (
    approved_imitation_policy,
    expected_eligibility,
    parse_training_view,
)
from tests.training.view_helpers import make_training_view

FIXTURE = json.loads(
    (Path(__file__).resolve().parents[3] / "contracts" / "imitation-eligibility.json").read_text(
        encoding="utf-8"
    )
)


def test_shared_eligibility_fixture_matches_python() -> None:
    assert set(FIXTURE["approvedPolicyIds"]) == {
        "heuristic-balanced/1/4c55be1d",
        "heuristic-cautious/1/3538c124",
        "heuristic-bold/1/339f62ef",
    }
    for policy_id in FIXTURE["approvedPolicyIds"]:
        assert approved_imitation_policy(policy_id)
    for item in FIXTURE["cases"]:
        view = make_training_view()
        view["metadata"]["policyId"] = item["policyId"]
        view["metadata"]["decisionSource"] = item["decisionSource"]
        view["metadata"]["disposition"] = item["disposition"]
        view["provenance"] = item["provenance"]
        view["truncated"] = item["truncated"]
        view["termination"] = "truncated" if item["truncated"] else "finished"
        view["targets"]["outcome"] = "censored" if item["truncated"] else "win"
        if item["legalActions"] <= 1:
            view["input"]["legalActions"]["requests"] = [{"cardId": "C:2", "target": 1}]
        if not item["action"]:
            view["targets"]["action"] = None
        expected = expected_eligibility(
            view["metadata"],
            view["targets"],
            view["input"],
            view["provenance"],
            view["truncated"],
        )
        assert expected["imitation"] is item["imitation"], item["name"]
        view["metadata"]["eligibility"] = expected
        parse_training_view(view)


def test_outdated_forced_eligibility_is_rejected() -> None:
    forced = make_training_view()
    forced["input"]["legalActions"]["requests"] = [{"cardId": "C:2", "target": 1}]
    forced["metadata"]["eligibility"]["imitation"] = True
    with pytest.raises(ContractError, match="re-export"):
        parse_training_view(forced)


def test_unsupported_view_version_is_rejected() -> None:
    payload = make_training_view()
    payload["schemaVersion"] = "literature-training-view/4"
    with pytest.raises(ContractError, match="unsupported"):
        parse_training_view(payload)
