from literature_ai.contracts.errors import ContractError

PLAYER_COUNT = 6
SEAT_IDS: tuple[str, ...] = ("A1", "B1", "A2", "B2", "A3", "B3")
TEAM_IDS: tuple[str, ...] = ("A", "B")
_SEAT_INDEX = {player_id: index for index, player_id in enumerate(SEAT_IDS)}
_TEAM_OF = {
    "A1": "A",
    "B1": "B",
    "A2": "A",
    "B2": "B",
    "A3": "A",
    "B3": "B",
}


def is_player_id(value: object) -> bool:
    return isinstance(value, str) and value in _SEAT_INDEX


def require_player_id(value: object) -> str:
    if not is_player_id(value):
        raise ContractError(f"unsupported player identifier: {value!r}")
    return str(value)


def seat_index(player_id: str) -> int:
    require_player_id(player_id)
    return _SEAT_INDEX[player_id]


def team_of(player_id: str) -> str:
    require_player_id(player_id)
    return _TEAM_OF[player_id]


def teammates_of(player_id: str) -> tuple[str, ...]:
    team = team_of(player_id)
    return tuple(other for other in SEAT_IDS if other != player_id and _TEAM_OF[other] == team)


def opponents_of(player_id: str) -> tuple[str, ...]:
    team = team_of(player_id)
    return tuple(other for other in SEAT_IDS if _TEAM_OF[other] != team)


def ego_relative_order(observer_id: str) -> tuple[str, ...]:
    """Self, teammates in seat order, then opponents in seat order."""
    require_player_id(observer_id)
    return (observer_id, *teammates_of(observer_id), *opponents_of(observer_id))


class SeatMap:
    """Forward and inverse mapping between absolute seats and ego-relative slots."""

    def __init__(self, observer_id: str) -> None:
        self.observer_id = require_player_id(observer_id)
        self.relative_ids = ego_relative_order(observer_id)
        self._to_relative = {player_id: index for index, player_id in enumerate(self.relative_ids)}
        self._to_absolute = {index: player_id for index, player_id in enumerate(self.relative_ids)}

    def to_relative(self, player_id: str) -> int:
        require_player_id(player_id)
        return self._to_relative[player_id]

    def to_absolute(self, relative_index: int) -> str:
        if relative_index not in self._to_absolute:
            raise ContractError(f"unsupported relative seat: {relative_index!r}")
        return self._to_absolute[relative_index]

    def permute_owners(self, absolute_row: list[float]) -> list[float]:
        if len(absolute_row) != PLAYER_COUNT:
            raise ContractError("owner row must have length 6")
        return [absolute_row[seat_index(player_id)] for player_id in self.relative_ids]
