from __future__ import annotations

import numpy as np
import torch
from literature_ai.contracts.critic import CriticInput
from literature_ai.contracts.observation import parse_observation
from literature_ai.evaluation.measure import parameter_report
from literature_ai.inference.agent import LiteratureAgent
from literature_ai.models.embeddings import batch_event_tensors, encode_observation_vector
from literature_ai.models.transformer import OwnershipTransformer
from tests.helpers import make_observation


def test_transformer_forward_backward_empty_and_padded_history() -> None:
    model = OwnershipTransformer()
    observation = parse_observation(make_observation())
    vector = torch.tensor(
        encode_observation_vector(observation, 1.0), dtype=torch.float32
    ).unsqueeze(0)
    empty = batch_event_tensors([[]], [0])
    output = model(vector, empty)
    assert output["card_representations"].shape == (1, 54, 128)
    assert output["ownership_logits"].shape == (1, 54, 6)
    assert torch.isfinite(output["ownership_logits"]).all()
    loss = output["ownership_logits"].sum()
    loss.backward()
    grads = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert grads
    assert all(torch.isfinite(grad).all() for grad in grads)


def test_padding_does_not_change_real_token_outputs() -> None:
    torch.manual_seed(0)
    model = OwnershipTransformer()
    model.eval()
    observation = parse_observation(make_observation())
    vector = torch.tensor(
        np.stack(
            [
                encode_observation_vector(observation, 1.0),
                encode_observation_vector(observation, 1.0),
            ]
        ),
        dtype=torch.float32,
    )
    from literature_ai.contracts.events import ObservedEvent

    event = ObservedEvent(
        event_id="e1",
        observed_revision=1,
        observation_index=0,
        event_type="turn_started",
        actor_id="A1",
    )
    short = batch_event_tensors([[event], [event]], [1, 1])
    long = batch_event_tensors([[event], [event, event]], [1, 2])
    with torch.no_grad():
        first = model(vector[:1], batch_event_tensors([[event]], [1]))
        padded = model(vector, long)
    assert torch.allclose(first["ownership_logits"][0], padded["ownership_logits"][0], atol=1e-5)
    _ = short


def test_actor_masks_illegal_actions_and_handles_single_candidate() -> None:
    agent = LiteratureAgent.create("A1", 100, 3)
    observation = make_observation(
        legal={
            "kind": "question",
            "requests": [{"cardId": "S:3", "targetId": "B1"}],
            "canStartDeclaration": False,
        }
    )
    decision = agent.select_action(observation)
    assert decision is not None
    assert decision["action"]["type"] == "REQUEST_CARD"
    assert decision["probabilities"] == [1.0]


def test_all_supported_phases_have_scoring_interfaces() -> None:
    agent = LiteratureAgent.create("A1", 100, 4)
    cases = [
        make_observation(),
        make_observation(
            phase_kind="set_selection",
            legal={"kind": "set_selection", "eligibleSetIds": [1]},
        ),
        make_observation(
            phase_kind="assignment",
            own_hand=["S:2", "C:2", "H:2", "D:2", "S:9", "C:9", "H:9", "D:9", "S:10"],
            legal={
                "kind": "assignment",
                "setId": 1,
                "fixedSelfCards": ["S:2"],
                "choices": [
                    {"cardId": card, "ownerOptions": ["A2", "A3"]}
                    for card in ["S:3", "S:4", "S:5", "S:6", "S:7"]
                ],
            },
        ),
        make_observation(
            phase_kind="teammate_selection",
            legal={"kind": "teammate_selection", "eligibleTeammateIds": ["A2", "A3"]},
        ),
        make_observation(
            phase_kind="endgame_idle",
            legal={"kind": "endgame_idle", "eligibleSetIds": [1]},
        ),
        make_observation(
            phase_kind="turn_vote",
            legal={
                "kind": "voting",
                "round": 1,
                "canVote": True,
                "candidateIds": ["B1", "B2"],
                "ownBallot": None,
                "canVolunteer": False,
            },
        ),
        make_observation(
            phase_kind="endgame_vote",
            legal={
                "kind": "voting",
                "round": 1,
                "canVote": True,
                "candidateIds": ["A2"],
                "ownBallot": None,
                "canVolunteer": True,
            },
        ),
    ]
    for index, observation in enumerate(cases, start=1):
        observation["public"]["revision"] = index
        observation["public"]["phaseId"] = index
        observation["public"]["phase"]["phaseId"] = index
        decision = agent.select_action(observation)
        assert decision is not None
        assert decision["action"]["type"]


def test_critic_is_finite_and_independent_of_actor_path() -> None:
    agent = LiteratureAgent.create("A1", 50, 5)
    value = agent.critic_value(
        CriticInput(
            acting_seat="A1",
            phase_kind="question",
            scores=(1, 0),
            card_counts=(9, 9, 9, 9, 9, 9),
            hands=tuple(tuple() for _ in range(6)),
            true_owners=tuple([-1] * 54),
            difficulty=0.5,
        )
    )
    assert np.isfinite(value)
    observation = make_observation()
    first = agent.select_action(observation)
    agent.critic_value(
        CriticInput(
            acting_seat="A1",
            phase_kind="question",
            scores=(4, 3),
            card_counts=(1, 1, 1, 1, 1, 1),
            hands=tuple(tuple() for _ in range(6)),
            true_owners=tuple([0] * 54),
            difficulty=0.5,
        )
    )
    agent._last_key = None
    second = agent.select_action(observation)
    assert first is not None and second is not None
    assert first["action"] == second["action"]


def test_checkpoint_round_trip_preserves_outputs(tmp_path) -> None:
    agent = LiteratureAgent.create("A1", 100, 6)
    observation = make_observation()
    before = agent.select_action(observation)
    path = tmp_path / "model.pt"
    agent.save(path)
    loaded = LiteratureAgent.create("A1", 100, 6)
    loaded.load(path)
    after = loaded.select_action(observation)
    assert before is not None and after is not None
    assert before["action"] == after["action"]
    report = parameter_report(agent)
    assert report["actor_total"] < 1_000_000
