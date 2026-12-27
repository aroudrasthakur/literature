from __future__ import annotations

import random
from typing import Any

from literature_ai.contracts.actions import enumerate_legal_candidates
from literature_ai.contracts.observation import parse_observation
from literature_ai.contracts.seats import SEAT_IDS, team_of
from literature_ai.inference.agent import LiteratureAgent
from literature_ai.models.config import ModelConfig
from literature_ai.training.population import OpponentPopulation, OpponentSpec


class RandomLegalAgent:
    def __init__(self, seat_id: str, rng: random.Random) -> None:
        self.seat_id = seat_id
        self.rng = rng

    def select_action(self, observation_payload: dict[str, Any]) -> dict[str, Any] | None:
        observation = parse_observation(observation_payload)
        candidates = enumerate_legal_candidates(observation)
        if not candidates:
            return None
        return candidates[self.rng.randrange(len(candidates))].payload


def build_seat_agents(
    seed: int,
    difficulty: int,
    config: ModelConfig | None = None,
) -> dict[str, LiteratureAgent]:
    shared = LiteratureAgent.create("A1", difficulty, seed, config)
    agents = {"A1": shared}
    for index, seat in enumerate(SEAT_IDS[1:], start=1):
        agent = LiteratureAgent.create(seat, difficulty, seed + index, config)
        agent.transformer = shared.transformer
        agent.actor = shared.actor
        agent.critic = shared.critic
        agents[seat] = agent
    return agents


def rotate_seats(offset: int) -> tuple[str, ...]:
    return SEAT_IDS[offset % len(SEAT_IDS) :] + SEAT_IDS[: offset % len(SEAT_IDS)]


def rotate_teams(swap: bool) -> dict[str, str]:
    if not swap:
        return {seat: team_of(seat) for seat in SEAT_IDS}
    return {seat: ("B" if team_of(seat) == "A" else "A") for seat in SEAT_IDS}


def assign_match_controllers(
    population: OpponentPopulation,
    game_index: int,
    rotation: int = 0,
) -> dict[str, OpponentSpec]:
    seats = rotate_seats(rotation)
    assignment: dict[str, OpponentSpec] = {}
    for index, seat in enumerate(seats):
        assignment[seat] = population.sample(game_index + index)
    return assignment


def current_policy_seats(assignment: dict[str, OpponentSpec]) -> set[str]:
    return {seat for seat, spec in assignment.items() if spec.kind == "current"}


def sample_match_kind(population: OpponentPopulation, index: int) -> str:
    return population.sample(index).kind


def mixed_difficulty_assignment(base: int, offsets: dict[str, int]) -> dict[str, int]:
    ratings = {}
    for seat in SEAT_IDS:
        rating = base + offsets.get(seat, 0)
        ratings[seat] = min(100, max(0, rating))
    return ratings
