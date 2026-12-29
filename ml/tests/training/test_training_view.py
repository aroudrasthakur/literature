from __future__ import annotations

import json

import pytest
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.events import EVENT_TYPES, ObservedEvent
from literature_ai.data.dataset import (
    InMemorySupervisedDataset,
    load_imitation_jsonl,
    load_supervised_jsonl,
    split_supervised_by_game,
    validate_game_split,
)
from literature_ai.data.training_view import parse_training_view, value_target
from tests.training.view_helpers import make_training_view


def test_training_view_accepts_private_events_and_censored_outcomes() -> None:
    view = parse_training_view(make_training_view("g-trunc", truncated=True))
    assert view.outcome == "censored"
    assert value_target(view.outcome) is None
    assert {event.event_type for event in view.history} >= {
        "initial_hand",
        "own_ballot",
        "own_declaration",
    }
    assert "own_ballot" in EVENT_TYPES
    assert "own_declaration" in EVENT_TYPES


def test_schema_version_1_jsonl_is_rejected(tmp_path) -> None:
    path = tmp_path / "v1.jsonl"
    path.write_text(json.dumps({"schemaVersion": 1, "gameId": "g"}) + "\n", encoding="utf-8")
    with pytest.raises(ContractError, match="schema version 1"):
        load_supervised_jsonl(path)


def test_training_view_2_is_rejected() -> None:
    payload = make_training_view()
    payload["schemaVersion"] = "literature-training-view/2"
    with pytest.raises(ContractError, match="training-view/2"):
        parse_training_view(payload)


def test_random_actions_are_not_imitation_examples(tmp_path) -> None:
    payload = make_training_view()
    payload["metadata"]["policyId"] = "random-legal/1"
    payload["metadata"]["decisionSource"] = "random"
    payload["metadata"]["eligibility"]["imitation"] = True
    with pytest.raises(ContractError, match="eligibility"):
        parse_training_view(payload)
    payload["metadata"]["eligibility"]["imitation"] = False
    path = tmp_path / "views.jsonl"
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    assert load_supervised_jsonl(path)[0].metadata["decisionSource"] == "random"
    with pytest.raises(ContractError, match="empty"):
        load_imitation_jsonl(path)


def test_training_view_jsonl_loads_actor_inputs(tmp_path) -> None:
    path = tmp_path / "views.jsonl"
    rows = [
        make_training_view("g-train", "deal-a"),
        make_training_view("g-val", "deal-b", split="validation"),
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    dataset = load_supervised_jsonl(path)
    assert dataset[0].input["remainingMs"] == 12_000
    assert "observation" not in dataset[0].input
    demonstrations = load_imitation_jsonl(path)
    assert demonstrations[0].targets["action"]["type"] == "REQUEST_CARD"


def test_holdout_privileged_and_absolute_seats_are_rejected() -> None:
    holdout = make_training_view()
    holdout["split"] = "tactical_holdout"
    with pytest.raises(ContractError, match="tactical_holdout"):
        parse_training_view(holdout)
    leaked = make_training_view()
    leaked["input"]["hands"] = {"B1": ["S:3"]}
    with pytest.raises(ContractError, match="privileged"):
        parse_training_view(leaked)
    absolute = make_training_view()
    absolute["input"]["table"]["phase"]["activeSeat"] = "A1"
    with pytest.raises(ContractError, match="absolute seat"):
        parse_training_view(absolute)


def test_deal_group_split_is_required_and_isolated() -> None:
    left = InMemorySupervisedDataset([parse_training_view(make_training_view("g1", "shared-deal"))])
    right = InMemorySupervisedDataset(
        [parse_training_view(make_training_view("g2", "shared-deal", split="validation"))]
    )
    with pytest.raises(ContractError, match="deal-group"):
        validate_game_split(left, right)
    dataset = InMemorySupervisedDataset(
        [
            parse_training_view(make_training_view("g1", "deal-1")),
            parse_training_view(make_training_view("g2", "deal-1")),
            parse_training_view(make_training_view("g3", "deal-2", split="validation")),
        ]
    )
    train, validation = split_supervised_by_game(dataset, 0.34, seed=4)
    assert train.deal_group_ids().isdisjoint(validation.deal_group_ids())
    assert train.deal_group_ids() == {"deal-1"}
    assert validation.deal_group_ids() == {"deal-2"}


def test_truncated_outcome_cannot_be_recorded_as_a_loss() -> None:
    payload = make_training_view(truncated=True)
    payload["targets"]["outcome"] = "loss"
    with pytest.raises(ContractError, match="censored"):
        parse_training_view(payload)


def test_live_private_event_types_are_accepted() -> None:
    ObservedEvent(
        event_id="e1",
        observed_revision=1,
        observation_index=0,
        event_type="own_ballot",
        actor_id="A1",
    ).validate()
    ObservedEvent(
        event_id="e2",
        observed_revision=2,
        observation_index=1,
        event_type="own_declaration",
        set_id=1,
    ).validate()
