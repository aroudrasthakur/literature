import type { DomainEvent, GameState } from '@literature/game-engine'
import type { Doc } from '../_generated/dataModel'

export function toStoredEngineState(
  state: GameState,
): Doc<'games'>['engineState'] {
  return JSON.parse(JSON.stringify(state)) as Doc<'games'>['engineState']
}

export function toStoredEvent(
  event: DomainEvent,
): Doc<'gameEvents'>['privatePayload'] {
  return JSON.parse(
    JSON.stringify(event),
  ) as Doc<'gameEvents'>['privatePayload']
}
