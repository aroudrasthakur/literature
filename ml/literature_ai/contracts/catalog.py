from literature_ai.contracts.errors import ContractError

SUITS = ("S", "C", "H", "D")
LOW_RANKS = ("2", "3", "4", "5", "6", "7")
HIGH_RANKS = ("9", "10", "J", "Q", "K", "A")
SET9_CARDS = ("C:8", "H:8", "D:8", "S:8", "JOKER:RED", "JOKER:BLACK")


def _build_card_ids() -> tuple[str, ...]:
    cards: list[str] = []
    for suit in SUITS:
        for rank in LOW_RANKS:
            cards.append(f"{suit}:{rank}")
    for suit in SUITS:
        for rank in HIGH_RANKS:
            cards.append(f"{suit}:{rank}")
    cards.extend(SET9_CARDS)
    return tuple(cards)


CARD_IDS: tuple[str, ...] = _build_card_ids()
CARD_COUNT = 54
SET_IDS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9)
SET_COUNT = 9
CARDS_PER_SET = 6

_CARD_INDEX = {card_id: index for index, card_id in enumerate(CARD_IDS)}
_SET_OF_CARD: dict[str, int] = {}
for suit_index, suit in enumerate(SUITS):
    for rank in LOW_RANKS:
        _SET_OF_CARD[f"{suit}:{rank}"] = suit_index + 1
    for rank in HIGH_RANKS:
        _SET_OF_CARD[f"{suit}:{rank}"] = suit_index + 5
for card_id in SET9_CARDS:
    _SET_OF_CARD[card_id] = 9

_CARDS_IN_SET: dict[int, tuple[str, ...]] = {
    set_id: tuple(card_id for card_id in CARD_IDS if _SET_OF_CARD[card_id] == set_id)
    for set_id in SET_IDS
}


def is_card_id(value: object) -> bool:
    return isinstance(value, str) and value in _CARD_INDEX


def is_set_id(value: object) -> bool:
    return isinstance(value, int) and value in SET_IDS


def require_card_id(value: object) -> str:
    if not is_card_id(value):
        raise ContractError(f"unsupported card identifier: {value!r}")
    return str(value)


def require_set_id(value: object) -> int:
    if not is_set_id(value):
        raise ContractError(f"unsupported set identifier: {value!r}")
    return int(value)


def card_index(card_id: str) -> int:
    require_card_id(card_id)
    return _CARD_INDEX[card_id]


def set_id_of(card_id: str) -> int:
    require_card_id(card_id)
    return _SET_OF_CARD[card_id]


def cards_in_set(set_id: int) -> tuple[str, ...]:
    require_set_id(set_id)
    return _CARDS_IN_SET[set_id]


def set_index(set_id: int) -> int:
    require_set_id(set_id)
    return set_id - 1
