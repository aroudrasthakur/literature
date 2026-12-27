from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from literature_ai.contracts.errors import ContractError

SUPPORTED_SCENARIOS = (
    "progressive_opponent_threat",
    "uncertain_dangerous_opponent",
    "confirmed_dangerous_opponent",
    "risk_sensitive_target",
    "teammate_opportunity",
    "multiple_set_acquisition",
    "strategic_sacrifice",
    "forced_endgame_win",
    "immediate_losing_sacrifice",
    "weak_teammate_knowledge",
    "opponent_match_point",
    "declaration_uncertainty",
    "selective_forgetting",
)


@dataclass(frozen=True)
class CurriculumConfig:
    name: str
    normal_self_play_fraction: float
    curriculum_fraction: float
    scenarios: tuple[str, ...]

    def validate(self) -> None:
        if self.curriculum_fraction > 0.2:
            raise ContractError("curriculum fraction must remain rare relative to self-play")
        if abs((self.normal_self_play_fraction + self.curriculum_fraction) - 1.0) > 1e-6:
            raise ContractError("curriculum fractions must sum to 1")
        unknown = [name for name in self.scenarios if name not in SUPPORTED_SCENARIOS]
        if unknown:
            raise ContractError(f"unsupported curriculum scenarios: {unknown}")

    @classmethod
    def load(cls, name: str, root: Path | None = None) -> CurriculumConfig:
        base = root or Path(__file__).resolve().parents[2] / "configs" / "curriculum"
        payload = json.loads((base / f"{name}.json").read_text(encoding="utf-8"))
        config = cls(
            name=str(payload["name"]),
            normal_self_play_fraction=float(payload["normalSelfPlayFraction"]),
            curriculum_fraction=float(payload["curriculumFraction"]),
            scenarios=tuple(payload.get("scenarios", [])),
        )
        config.validate()
        return config


@dataclass(frozen=True)
class ScenarioFixture:
    scenario_id: str
    description: str
    preferred_action: str | None = None


def load_scenario_fixtures(path: str | Path) -> list[ScenarioFixture]:
    file_path = Path(path)
    if not file_path.exists():
        raise ContractError(f"curriculum fixture file is missing: {file_path}")
    payload = json.loads(file_path.read_text(encoding="utf-8"))
    fixtures = []
    for item in payload.get("fixtures", []):
        scenario_id = str(item["scenarioId"])
        if scenario_id not in SUPPORTED_SCENARIOS:
            raise ContractError(f"unsupported curriculum scenario: {scenario_id}")
        if item.get("preferredAction"):
            raise ContractError("curriculum fixtures must not hardcode preferred actions")
        fixtures.append(
            ScenarioFixture(
                scenario_id=scenario_id,
                description=str(item.get("description", "")),
            )
        )
    return fixtures


class CurriculumScheduler:
    def __init__(self, config: CurriculumConfig) -> None:
        self.config = config
        self._index = 0

    def next_mode(self, draw: float) -> str:
        if draw < self.config.curriculum_fraction and self.config.scenarios:
            scenario = self.config.scenarios[self._index % len(self.config.scenarios)]
            self._index += 1
            return scenario
        return "self_play"

    def state(self) -> dict[str, int | str]:
        return {"index": self._index, "name": self.config.name}
