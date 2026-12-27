from __future__ import annotations

from literature_ai.contracts.catalog import set_id_of
from literature_ai.contracts.errors import ContractError
from literature_ai.contracts.events import ObservedEvent
from literature_ai.contracts.memory import DifficultyConfig, MemoryConfig
from literature_ai.contracts.observation import AuthorizedObservation
from literature_ai.memory.forgetting import apply_forgetting
from literature_ai.memory.importance import compute_importance
from literature_ai.memory.relationships import relationship_map
from literature_ai.memory.rng import MemoryRng
from literature_ai.memory.saturation import saturation_multipliers


class SeatMemory:
    def __init__(
        self,
        seat_id: str,
        difficulty: DifficultyConfig,
        seed: int,
        config: MemoryConfig | None = None,
    ) -> None:
        difficulty.validate()
        self.seat_id = seat_id
        self.difficulty = difficulty
        self.config = config or MemoryConfig()
        self.config.validate()
        self.rng = MemoryRng(seed)
        self._events: list[ObservedEvent] = []
        self._seen_ids: set[str] = set()
        self._next_index = 0
        self._last_revision = -1
        self._last_request_key: tuple[object, ...] | None = None
        self._last_request_succeeded: bool | None = None
        self._forgotten_request = False
        self._forgetting_passes = 0
        self._processed_keys: set[tuple[str, int, int]] = set()
        self._turn_seq = 0
        self._turn_player: str | None = None
        self._turn_id: str | None = None

    @property
    def events(self) -> tuple[ObservedEvent, ...]:
        return tuple(self._events)

    @property
    def forgotten_request(self) -> bool:
        return self._forgotten_request

    @property
    def forgetting_passes(self) -> int:
        return self._forgetting_passes

    @property
    def next_index(self) -> int:
        return self._next_index

    def event_ids(self) -> tuple[str, ...]:
        return tuple(event.event_id for event in self._events)

    def relationships(self) -> dict[str, list[tuple[str, str, float]]]:
        return relationship_map(list(self._events))

    def events_for_card(self, card_id: str) -> tuple[ObservedEvent, ...]:
        return tuple(event for event in self._events if event.card_id == card_id)

    def events_for_set(self, set_id: int) -> tuple[ObservedEvent, ...]:
        return tuple(event for event in self._events if event.set_id == set_id)

    def events_for_player(self, player_id: str) -> tuple[ObservedEvent, ...]:
        return tuple(event for event in self._events if player_id in event.involved_players())

    def ingest_observation(self, observation: AuthorizedObservation) -> list[ObservedEvent]:
        if observation.player_id != self.seat_id:
            raise ContractError("observation seat does not match memory seat")
        inserted: list[ObservedEvent] = []
        request = observation.latest_request
        if request is not None:
            key = (
                request.requester_id,
                request.target_id,
                request.card_id,
                request.outcome,
            )
            event_id = (
                f"{observation.game_id}:request:{request.requester_id}:"
                f"{request.target_id}:{request.card_id}:{request.outcome}:{observation.revision}"
            )
            if key != self._last_request_key and event_id not in self._seen_ids:
                self._ensure_turn(observation.game_id, request.requester_id)
                event = ObservedEvent(
                    event_id=event_id,
                    observed_revision=observation.revision,
                    observation_index=self._next_index,
                    event_type="request",
                    card_id=request.card_id,
                    set_id=set_id_of(request.card_id),
                    requester_id=request.requester_id,
                    target_id=request.target_id,
                    actor_id=request.requester_id,
                    request_succeeded=request.outcome == "success",
                    observed_turn_id=self._turn_id,
                )
                self._append(event)
                inserted.append(event)
                self._next_index += 1
                self._last_request_succeeded = request.outcome == "success"
            self._last_request_key = key
        public_event = observation.current_public_event
        if public_event is not None:
            kind = str(public_event.get("kind"))
            event_id = f"{observation.game_id}:public:{observation.revision}:{kind}"
            if event_id not in self._seen_ids:
                if kind == "turn_started":
                    active = public_event.get("activePlayerId")
                    if isinstance(active, str):
                        self._observe_turn_start(observation.game_id, active)
                event = ObservedEvent(
                    event_id=event_id,
                    observed_revision=observation.revision,
                    observation_index=self._next_index,
                    event_type=kind,
                    set_id=public_event.get("setId"),
                    actor_id=public_event.get("declarerId")
                    or public_event.get("outgoingPlayerId")
                    or public_event.get("teammateId")
                    or public_event.get("selectedPlayerId")
                    or public_event.get("activePlayerId"),
                    observed_turn_id=self._turn_id,
                )
                event.validate()
                self._append(event)
                inserted.append(event)
                self._next_index += 1
        self._last_revision = observation.revision
        return inserted

    def apply_forgetting_pass(
        self,
        observation: AuthorizedObservation,
        observation_key: tuple[str, int, int],
        set_beliefs: object | None = None,
        set_available: object | None = None,
    ) -> bool:
        if observation_key in self._processed_keys:
            return False
        self._processed_keys.add(observation_key)
        if self.difficulty.retains_complete_history:
            self._forgetting_passes += 1
            return False
        importance = compute_importance(
            list(self._events),
            observation,
            self._next_index,
            self.config.reinforcement_cap,
        )
        multipliers = None
        if set_beliefs is not None and set_available is not None:
            multipliers = saturation_multipliers(
                set_beliefs,  # type: ignore[arg-type]
                set_available,  # type: ignore[arg-type]
                self.config,
                self.difficulty.rating,
            )
        retained, evicted = apply_forgetting(
            list(self._events),
            importance,
            self._next_index,
            self.difficulty,
            self.config,
            self.rng,
            multipliers,
        )
        self._forgetting_passes += 1
        if not evicted:
            return False
        if any(event.event_type == "request" for event in evicted):
            self._forgotten_request = True
        self._events = retained
        return True

    def _ensure_turn(self, game_id: str, player_id: str) -> None:
        if self._turn_id is None or self._turn_player != player_id:
            self._start_turn(game_id, player_id)

    def _observe_turn_start(self, game_id: str, active_player_id: str) -> None:
        continued = self._turn_player == active_player_id and self._last_request_succeeded is True
        if not continued:
            self._start_turn(game_id, active_player_id)

    def _start_turn(self, game_id: str, player_id: str) -> None:
        self._turn_seq += 1
        self._turn_player = player_id
        self._turn_id = f"{game_id}:turn:{self._turn_seq}:{player_id}"

    def _append(self, event: ObservedEvent) -> None:
        event.validate()
        if event.event_id in self._seen_ids:
            return
        self._events.append(event)
        self._seen_ids.add(event.event_id)
        self._events.sort(key=lambda item: item.observation_index)

    def reset(self) -> None:
        self._events.clear()
        self._seen_ids.clear()
        self._next_index = 0
        self._last_revision = -1
        self._last_request_key = None
        self._last_request_succeeded = None
        self._forgotten_request = False
        self._forgetting_passes = 0
        self._processed_keys.clear()
        self._turn_seq = 0
        self._turn_player = None
        self._turn_id = None
