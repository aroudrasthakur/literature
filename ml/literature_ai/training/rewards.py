from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.seats import team_of


@dataclass(frozen=True)
class RewardConfig:
    name: str
    terminal_win: float
    terminal_loss: float
    own_set_award: float
    opponent_set_award: float
    shaping_enabled: bool = False

    def validate(self) -> None:
        if self.shaping_enabled:
            raise ContractError("R2 shaping is disabled until validated")

    @classmethod
    def load(cls, name: str, root: Path | None = None) -> RewardConfig:
        base = root or Path(__file__).resolve().parents[2] / "configs" / "rewards"
        payload = json.loads((base / f"{name}.json").read_text(encoding="utf-8"))
        config = cls(
            name=str(payload["name"]),
            terminal_win=float(payload["terminalWin"]),
            terminal_loss=float(payload["terminalLoss"]),
            own_set_award=float(payload["ownSetAward"]),
            opponent_set_award=float(payload["opponentSetAward"]),
            shaping_enabled=bool(payload.get("shapingEnabled", False)),
        )
        config.validate()
        return config


class RewardTracker:
    def __init__(self, config: RewardConfig) -> None:
        self.config = config
        self._seen_awards: set[int] = set()
        self._terminal_applied = False

    def reset(self) -> None:
        self._seen_awards.clear()
        self._terminal_applied = False

    def rewards_for_transition(
        self,
        awarded_sets: list[dict[str, object]],
        finished: bool,
        winning_team_id: str | None,
        truncated: bool,
    ) -> dict[str, float]:
        rewards = {seat: 0.0 for seat in ("A1", "B1", "A2", "B2", "A3", "B3")}
        for award in awarded_sets:
            set_id = int(award["setId"])
            if set_id in self._seen_awards:
                continue
            self._seen_awards.add(set_id)
            winning = str(award["winningTeamId"])
            for seat in rewards:
                if team_of(seat) == winning:
                    rewards[seat] += self.config.own_set_award
                else:
                    rewards[seat] += self.config.opponent_set_award
        if finished and not truncated and winning_team_id and not self._terminal_applied:
            self._terminal_applied = True
            for seat in rewards:
                if team_of(seat) == winning_team_id:
                    rewards[seat] += self.config.terminal_win
                else:
                    rewards[seat] += self.config.terminal_loss
        return rewards
