from __future__ import annotations

import numpy as np

from literature_ai.contracts.catalog import CARD_COUNT, cards_in_set, set_index
from literature_ai.contracts.events import ObservedEvent
from literature_ai.contracts.observation import AuthorizedObservation
from literature_ai.contracts.outputs import FEATURE_COUNT, BeliefOutput, StrategicFeatures
from literature_ai.contracts.seats import (
    SeatMap,
    opponents_of,
    seat_index,
    team_of,
    teammates_of,
)
from literature_ai.contracts.version import FEATURE_SCHEMA_VERSION
from literature_ai.memory.relationships import continuation_holds
from literature_ai.reasoning.constraints import IMPOSSIBLE
from literature_ai.reasoning.joint import CONTESTED, OPPONENT_TEAM, OWN_TEAM


def extract_strategic_features(
    observation: AuthorizedObservation,
    beliefs: BeliefOutput,
    events: tuple[ObservedEvent, ...] | list[ObservedEvent],
    current_index: int,
    history_complete: bool = True,
) -> StrategicFeatures:
    values = np.zeros((6, 9, FEATURE_COUNT), dtype=np.float64)
    available = np.ones((6, 9, FEATURE_COUNT), dtype=bool)
    request_events = [event for event in events if event.event_type == "request"]
    seat_map = SeatMap(observation.player_id)
    observer_team = team_of(observation.player_id)
    for relative, player_id in enumerate(seat_map.relative_ids):
        teammates = [seat_index(other) for other in teammates_of(player_id)]
        opponents = [seat_index(other) for other in opponents_of(player_id)]
        player = seat_index(player_id)
        for set_id in range(1, 10):
            sidx = set_index(set_id)
            card_indices = [_card_index(card_id) for card_id in cards_in_set(set_id)]
            if all(beliefs.resolved_mask[card] for card in card_indices):
                available[relative, sidx, :] = False
                continue
            marginals = beliefs.ownership[card_indices]
            player_marginals = marginals[:, player]
            expected = float(player_marginals.sum())
            possession = _poisson_at_least(player_marginals, 1)
            near = _poisson_at_least(player_marginals, 5)
            teammate_expected = float(marginals[:, teammates].sum())
            opponent_expected = float(marginals[:, opponents].sum())
            related = [
                event
                for event in request_events
                if event.set_id == set_id and player_id in event.involved_players()
            ]
            frequency = min(1.0, len(related) / 6.0)
            chain = _chain_progress(request_events, player_id, set_id, history_complete)
            inactivity = _inactivity(events, set_id, current_index)
            uncertainty = _uncertainty(marginals)
            acquisition = _acquisition_potential(
                observation, beliefs, player_id, set_id, card_indices
            )
            team_completion, team_available = _team_completion(
                beliefs, player_id, sidx, observer_team
            )
            declaration = _declaration_feasibility(
                observation, beliefs, player_id, set_id, expected, possession
            )
            values[relative, sidx] = np.array(
                [
                    expected / 6.0,
                    possession,
                    near,
                    teammate_expected / 12.0,
                    opponent_expected / 18.0,
                    frequency,
                    chain,
                    inactivity,
                    uncertainty,
                    acquisition,
                    team_completion,
                    declaration,
                ],
                dtype=np.float64,
            )
            if not team_available:
                available[relative, sidx, 10] = False
                values[relative, sidx, 10] = 0.0
    features = StrategicFeatures(
        schema_version=FEATURE_SCHEMA_VERSION,
        values=np.clip(values, 0.0, 1.0),
        available=available,
    )
    features.validate()
    return features


def diagnostic_matrices(features: StrategicFeatures) -> dict[str, np.ndarray]:
    values = features.values
    progress = values[:, :, 0]
    intent = np.clip(0.6 * values[:, :, 5] + 0.4 * values[:, :, 6], 0.0, 1.0)
    threat = np.clip(
        0.45 * values[:, :, 0]
        + 0.25 * values[:, :, 2]
        + 0.15 * values[:, :, 5]
        + 0.15 * values[:, :, 11],
        0.0,
        1.0,
    )
    opportunity = np.clip(
        0.4 * values[:, :, 9] + 0.3 * values[:, :, 6] + 0.3 * values[:, :, 10],
        0.0,
        1.0,
    )
    return {
        "collection_progress": progress,
        "collection_intent": intent,
        "opponent_threat": threat,
        "teammate_opportunity": opportunity,
    }


def _poisson_at_least(probabilities: np.ndarray, threshold: int) -> float:
    distribution = np.array([1.0], dtype=np.float64)
    for probability in probabilities:
        p = float(np.clip(probability, 0.0, 1.0))
        nxt = np.zeros(distribution.shape[0] + 1, dtype=np.float64)
        nxt[:-1] += distribution * (1.0 - p)
        nxt[1:] += distribution * p
        distribution = nxt
    if threshold <= 0:
        return 1.0
    if threshold >= distribution.shape[0]:
        return 0.0
    return float(np.clip(distribution[threshold:].sum(), 0.0, 1.0))


def _chain_progress(
    events: list[ObservedEvent],
    player_id: str,
    set_id: int,
    history_complete: bool,
) -> float:
    relevant = [
        event
        for event in events
        if event.event_type == "request"
        and event.requester_id == player_id
        and event.set_id == set_id
    ]
    if not relevant:
        return 0.0
    best = 0
    current = 0
    previous: ObservedEvent | None = None
    for event in relevant:
        if event.request_succeeded:
            continued = previous is not None and continuation_holds(
                previous, event, events, history_complete
            )
            current = current + 1 if continued else 1
            best = max(best, current)
        else:
            current = 0
        previous = event
    return min(1.0, best / 5.0)


def _inactivity(
    events: tuple[ObservedEvent, ...] | list[ObservedEvent],
    set_id: int,
    current_index: int,
) -> float:
    related = [event.observation_index for event in events if event.set_id == set_id]
    if not related:
        return 1.0
    return float(np.clip((current_index - max(related)) / 20.0, 0.0, 1.0))


def _uncertainty(marginals: np.ndarray) -> float:
    entropy = 0.0
    unresolved = 0
    for row in marginals:
        if row.sum() <= 0:
            continue
        unresolved += 1
        clipped = np.clip(row, 1e-12, 1.0)
        entropy += float(-(clipped * np.log(clipped)).sum() / np.log(6))
    if unresolved == 0:
        return 0.0
    return float(np.clip(entropy / unresolved, 0.0, 1.0))


def _acquisition_potential(
    observation: AuthorizedObservation,
    beliefs: BeliefOutput,
    player_id: str,
    set_id: int,
    card_indices: list[int],
) -> float:
    counts = {player.player_id: player.card_count for player in observation.players}
    if counts[player_id] == 0:
        return 0.0
    expected_held = float(
        sum(beliefs.ownership[card, seat_index(player_id)] for card in card_indices)
    )
    if expected_held <= 0 and player_id != observation.player_id:
        return 0.0
    missing = 0.0
    for card in card_indices:
        own = beliefs.ownership[card, seat_index(player_id)]
        opponent_mass = sum(
            beliefs.ownership[card, seat_index(opponent)]
            for opponent in opponents_of(player_id)
            if counts[opponent] > 0
        )
        missing += (1.0 - own) * opponent_mass
    return float(np.clip(missing / 6.0, 0.0, 1.0))


def _team_completion(
    beliefs: BeliefOutput,
    player_id: str,
    set_index_value: int,
    observer_team: str,
) -> tuple[float, bool]:
    if not beliefs.set_available[set_index_value]:
        return 0.0, False
    if team_of(player_id) == observer_team:
        return float(beliefs.set_beliefs[set_index_value, OWN_TEAM]), True
    return float(beliefs.set_beliefs[set_index_value, OPPONENT_TEAM]), True


def _declaration_feasibility(
    observation: AuthorizedObservation,
    beliefs: BeliefOutput,
    player_id: str,
    set_id: int,
    expected: float,
    possession: float,
) -> float:
    counts = {player.player_id: player.card_count for player in observation.players}
    if counts[player_id] == 0:
        return 0.0
    team_cards = expected + sum(
        float(
            sum(
                beliefs.ownership[_card_index(card_id), seat_index(teammate)]
                for card_id in cards_in_set(set_id)
            )
        )
        for teammate in teammates_of(player_id)
    )
    knowledge_uncertainty = 0.0 if player_id == observation.player_id else 0.35
    score = 0.5 * possession + 0.5 * np.clip(team_cards / 6.0, 0.0, 1.0)
    return float(np.clip(score * (1.0 - knowledge_uncertainty), 0.0, 1.0))


def _card_index(card_id: str) -> int:
    from literature_ai.contracts.catalog import card_index

    return card_index(card_id)


_ = (CARD_COUNT, CONTESTED, IMPOSSIBLE)
