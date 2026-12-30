from __future__ import annotations

from typing import Any

from gymnasium import spaces
from pettingzoo import AECEnv

from literature_ai.contracts.actions import enumerate_legal_candidates
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.observation import parse_observation
from literature_ai.contracts.seats import SEAT_IDS
from literature_ai.environments.bridge import EngineBridge


class LiteratureAECEnv(AECEnv):
    metadata = {"name": "literature_v1", "is_parallelizable": False}

    def __init__(self, max_transitions: int = 40) -> None:
        super().__init__()
        self.possible_agents = list(SEAT_IDS)
        self.agents = list(SEAT_IDS)
        self.max_transitions = max_transitions
        self.bridge = EngineBridge()
        self.agent_selection = self.agents[0]
        self.rewards = {agent: 0.0 for agent in self.agents}
        self._cumulative_rewards = {agent: 0.0 for agent in self.agents}
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.infos = {agent: {} for agent in self.agents}
        self._status: dict[str, Any] = {}
        # The status after each engine transition of the last reset or step. A
        # step can cause several, because stages that nobody can act in expire.
        self.transitions: list[dict[str, Any]] = []
        self._observation_spaces = {
            agent: spaces.Dict({"authorized": spaces.Discrete(1)}) for agent in self.possible_agents
        }
        self._action_spaces = {agent: spaces.Discrete(1) for agent in self.possible_agents}

    def observation_space(self, agent: str):  # noqa: ANN201
        return self._observation_spaces[agent]

    def action_space(self, agent: str):  # noqa: ANN201
        return self._action_spaces[agent]

    def reset(self, seed: int | None = None, options: dict | None = None) -> None:
        """`options["ratings"]` maps seats to the memory ratings of this game."""
        self.agents = list(SEAT_IDS)
        self.rewards = {agent: 0.0 for agent in self.agents}
        self._cumulative_rewards = {agent: 0.0 for agent in self.agents}
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.infos = {agent: {} for agent in self.agents}
        ratings = (options or {}).get("ratings")
        self._status = self.bridge.reset(
            1 if seed is None else seed,
            ratings=None if ratings is None else [int(ratings[seat]) for seat in SEAT_IDS],
        )
        self.transitions = []
        self._settle()

    def observe(self, agent: str) -> dict[str, Any]:
        return self.bridge.observe(agent)

    def actor_input(self, agent: str) -> dict[str, Any]:
        return self.bridge.actor_input(agent)

    def critic_state(self, agent: str) -> dict[str, Any]:
        return self.bridge.critic(agent)

    def legal_candidates(self, agent: str):
        observation = parse_observation(self.observe(agent), now_ms=self._status.get("nowMs", 0))
        return enumerate_legal_candidates(observation)

    def last(self, observe: bool = True):  # noqa: ANN201
        agent = self.agent_selection
        observation = self.observe(agent) if observe else None
        return (
            observation,
            self.rewards[agent],
            self.terminations[agent],
            self.truncations[agent],
            self.infos[agent],
        )

    def state(self) -> dict[str, Any]:
        return {
            "gameId": self._status.get("gameId"),
            "phaseKind": self._status.get("phaseKind"),
            "scores": self._status.get("awardedSets"),
            "finished": self._status.get("finished"),
            "transitions": self._status.get("transitions"),
        }

    def render(self) -> None:
        return None

    def step(self, action: dict[str, Any] | None) -> None:
        agent = self.agent_selection
        if self.terminations[agent] or self.truncations[agent]:
            self._was_dead_step(action)
            return
        if action is None:
            raise ContractError("the selected seat has a legal action and must act")
        self.transitions = []
        self._accept(self.bridge.step(agent, action))
        self._settle()

    def close(self) -> None:
        self.bridge.close()

    def _accept(self, status: dict[str, Any]) -> None:
        self._status = status
        self.transitions.append(status)

    def _settle(self) -> None:
        """Let stages expire until a seat can act, the game ends or the cap is reached."""
        while True:
            finished = bool(self._status["finished"])
            truncated = not finished and self._status["transitions"] >= self.max_transitions
            if finished or truncated:
                self.terminations = {agent: finished for agent in self.possible_agents}
                self.truncations = {agent: truncated for agent in self.possible_agents}
                self.agents = []
                return
            eligible = self._status["eligibleSeats"]
            if eligible:
                self.agent_selection = eligible[0]
                return
            if not self._status["deadline"]:
                raise ContractError("the environment stalled without an actor or a deadline")
            self.bridge.advance_clock()
            self._accept(self.bridge.timer())
