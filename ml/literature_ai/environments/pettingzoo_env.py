from __future__ import annotations

from typing import Any

from gymnasium import spaces
from pettingzoo import AECEnv

from literature_ai.contracts.actions import enumerate_legal_candidates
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
        self._observation_spaces = {
            agent: spaces.Dict({"authorized": spaces.Discrete(1)}) for agent in self.possible_agents
        }
        self._action_spaces = {agent: spaces.Discrete(1) for agent in self.possible_agents}

    def observation_space(self, agent: str):  # noqa: ANN201
        return self._observation_spaces[agent]

    def action_space(self, agent: str):  # noqa: ANN201
        return self._action_spaces[agent]

    def reset(self, seed: int | None = None, options: dict | None = None) -> None:
        del options
        self.agents = list(SEAT_IDS)
        self.rewards = {agent: 0.0 for agent in self.agents}
        self._cumulative_rewards = {agent: 0.0 for agent in self.agents}
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.infos = {agent: {} for agent in self.agents}
        self._status = self.bridge.reset(seed or 1)
        self._select_next_actor()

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
            self._advance_system()
        else:
            self._status = self.bridge.step(agent, action)
        self._after_transition()

    def close(self) -> None:
        self.bridge.close()

    def _advance_system(self) -> None:
        if self._status.get("eligibleSeats"):
            return
        if self._status.get("deadline"):
            self._status = self.bridge.advance_clock()
            self._status = self.bridge.timer()

    def _after_transition(self) -> None:
        finished = bool(self._status.get("finished"))
        truncated = int(self._status.get("transitions", 0)) >= self.max_transitions and not finished
        for agent in self.possible_agents:
            self.terminations[agent] = finished
            self.truncations[agent] = truncated
        if finished or truncated:
            self.agents = []
            return
        self._select_next_actor()

    def _select_next_actor(self) -> None:
        guard = 0
        while guard < 16:
            guard += 1
            self._status = self.bridge.status()
            if self._status.get("finished"):
                for agent in SEAT_IDS:
                    self.terminations[agent] = True
                self.agents = []
                return
            eligible = list(self._status.get("eligibleSeats") or [])
            if eligible:
                self.agent_selection = eligible[0]
                return
            self._advance_system()
        raise RuntimeError("environment stalled without an eligible actor")
