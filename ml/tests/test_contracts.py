from __future__ import annotations

import pytest
from literature_ai.contracts.actions import enumerate_legal_candidates
from literature_ai.contracts.catalog import CARD_IDS, card_index, cards_in_set, set_id_of
from literature_ai.contracts.critic import CriticInput
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.observation import parse_observation
from literature_ai.contracts.seats import SeatMap, ego_relative_order
from tests.helpers import make_observation


def test_canonical_card_order_matches_engine_catalog() -> None:
    assert CARD_IDS[0] == "S:2"
    assert CARD_IDS[5] == "S:7"
    assert CARD_IDS[6] == "C:2"
    assert CARD_IDS[24] == "S:9"
    assert CARD_IDS[48:] == ("C:8", "H:8", "D:8", "S:8", "JOKER:RED", "JOKER:BLACK")
    assert set_id_of("S:3") == 1
    assert set_id_of("JOKER:RED") == 9
    assert cards_in_set(9)[-1] == "JOKER:BLACK"
    assert card_index("S:2") == 0


def test_seat_map_round_trip() -> None:
    mapping = SeatMap("B2")
    for player_id in mapping.relative_ids:
        assert mapping.to_absolute(mapping.to_relative(player_id)) == player_id
    assert ego_relative_order("A1")[0] == "A1"
    assert set(ego_relative_order("A1")[1:3]) == {"A2", "A3"}


def test_observation_rejects_privileged_and_malformed_inputs() -> None:
    payload = make_observation()
    parse_observation(payload)
    leaked = make_observation()
    leaked["hands"] = {"B1": ["S:3"]}
    with pytest.raises(ContractError):
        parse_observation(leaked)
    bad_card = make_observation(own_hand=["S:2", "NOT:A:CARD"] + ["S:4"] * 7)
    with pytest.raises(ContractError):
        parse_observation(bad_card)
    bad_player = make_observation()
    bad_player["playerId"] = "Z9"
    with pytest.raises(ContractError):
        parse_observation(bad_player)


def test_assignment_candidates_are_joint_and_bounded() -> None:
    legal = {
        "kind": "assignment",
        "setId": 1,
        "fixedSelfCards": ["S:2"],
        "choices": [
            {"cardId": "S:3", "ownerOptions": ["A2", "A3"]},
            {"cardId": "S:4", "ownerOptions": ["A2", "A3"]},
            {"cardId": "S:5", "ownerOptions": ["A2", "A3"]},
            {"cardId": "S:6", "ownerOptions": ["A2", "A3"]},
            {"cardId": "S:7", "ownerOptions": ["A2", "A3"]},
        ],
    }
    observation = parse_observation(
        make_observation(
            phase_kind="assignment",
            legal=legal,
            own_hand=["S:2", "C:2", "H:2", "D:2", "S:9", "C:9", "H:9", "D:9", "S:10"],
        )
    )
    candidates = enumerate_legal_candidates(observation)
    assert len(candidates) == 32
    assert all(len(candidate.payload["assignments"]) == 6 for candidate in candidates)


def test_critic_contract_is_separate_from_actor_observation() -> None:
    critic = CriticInput(
        acting_seat="A1",
        phase_kind="question",
        scores=(0, 0),
        card_counts=(9, 9, 9, 9, 9, 9),
        hands=tuple(tuple(CARD_IDS[index * 9 : (index + 1) * 9]) for index in range(6)),
        true_owners=tuple(index // 9 for index in range(54)),
        difficulty=1.0,
    )
    critic.validate()
    observation = parse_observation(make_observation())
    assert not hasattr(observation, "hands")
    assert not hasattr(observation, "true_owners")
