from __future__ import annotations

import copy

import numpy as np
import torch

from literature_ai.data.training_view import merged_actor_history, parse_training_view
from literature_ai.models.embeddings import (
    batch_event_tensors,
    encode_actor_input_vector,
)
from literature_ai.models.transformer import OwnershipTransformer
from tests.training.view_helpers import make_training_view


def _encode(payload: dict) -> tuple[np.ndarray, dict[str, torch.Tensor]]:
    view = parse_training_view(payload)
    vector = encode_actor_input_vector(view.input, view.difficulty / 100.0)
    history = merged_actor_history(view.input)
    return vector, batch_event_tensors([history], [len(history)])


def test_metadata_and_targets_do_not_change_actor_features() -> None:
    payload = make_training_view()
    vector, events = _encode(payload)
    changed = copy.deepcopy(payload)
    changed["targets"]["owners"] = [0] * 9 + [2] * 45
    changed["metadata"]["policyId"] = "random-legal/1"
    changed["metadata"]["decisionSource"] = "random"
    changed["metadata"]["eligibility"]["imitation"] = False
    changed["dealGroupId"] = "other-deal"
    other, other_events = _encode(changed)
    assert np.array_equal(vector, other)
    assert torch.equal(events["extras"], other_events["extras"])
    assert torch.equal(events["event_types"], other_events["event_types"])


def test_authorized_history_fields_are_encoded() -> None:
    payload = make_training_view()
    payload["input"]["pacing"] = {"known": False}
    payload["input"]["history"][0]["msAgo"] = 4_000
    payload["input"]["history"][0]["missingLater"] = 2
    payload["input"]["history"][0].pop("requestsAgo")
    payload["input"]["history"][0]["cardCountChanges"] = [1, -1, 0, 0, 0, 0]
    view = parse_training_view(payload)
    vector = encode_actor_input_vector(view.input, 1.0)
    assert vector[-2] == 0.0
    assert vector[-1] == 0.0
    history = merged_actor_history(view.input)
    extras = batch_event_tensors([history], [len(history)])["extras"][0]
    public = next(index for index, event in enumerate(history) if not event.private)
    assert extras[public, 0] > 0
    assert extras[public, 1] > 0
    assert extras[public, 3] == 0
    assert extras[public, 4] > 0


def test_planted_privileged_keys_never_reach_tensors() -> None:
    payload = make_training_view()
    payload["input"]["seed"] = "forbidden"
    try:
        parse_training_view(payload)
        raise AssertionError("privileged seed was accepted")
    except Exception as error:
        assert "privileged" in str(error)


def test_twenty_four_encoded_cases_are_finite() -> None:
    model = OwnershipTransformer()
    model.eval()
    cases = []
    for index in range(24):
        payload = make_training_view(f"g-{index}", f"deal-{index}")
        payload["input"]["difficulty"] = [0, 25, 50, 75, 99, 100][index % 6]
        payload["input"]["remainingMs"] = 1_000 + index * 250
        if index % 2 == 0:
            payload["input"]["pacing"] = {"known": False}
        cases.append(payload)
    with torch.no_grad():
        for payload in cases:
            view = parse_training_view(payload)
            vector = encode_actor_input_vector(view.input, view.difficulty / 100.0)
            history = merged_actor_history(view.input)
            encoded = model(
                torch.tensor(vector, dtype=torch.float32).unsqueeze(0),
                batch_event_tensors([history], [len(history)]),
            )
            assert torch.isfinite(encoded["ownership_logits"]).all()
            assert encoded["ownership_logits"].shape[-1] == 6
