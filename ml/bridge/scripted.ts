/**
 * Lets the dataset generator's own policies play seats of a live game.
 *
 * `packages/simulator/src/runner/game.ts` drives the same policies, but keeps
 * this step private. Its sources are hashed into every dataset, so exporting it
 * from there would make existing datasets refuse to resume. `scripted.test.ts`
 * checks that both play the same games.
 */
import { getPlayerObservation } from '../../packages/game-engine/src/index.ts'
import type {
  GameState,
  PlayerAction,
} from '../../packages/game-engine/src/index.ts'
import type { PolicyMemory } from '../../packages/simulator/src/agents/types.ts'
import type { SeatMemoryState } from '../../packages/simulator/src/memory/types.ts'
import { buildMemoryView } from '../../packages/simulator/src/memory/view.ts'
import type { RandomStream } from '../../packages/simulator/src/rng/streams.ts'
import { DEFAULT_CONFIG } from '../../packages/simulator/src/runner/config.ts'
import { policyObservation } from '../../packages/simulator/src/runner/observation.ts'
import { POLICIES } from '../../packages/simulator/src/runner/policies.ts'

export interface ScriptedSeat {
  readonly policy: string
  readonly stream: RandomStream
  /** Times the policy was asked. Each question has its own random numbers. */
  decisions: number
}

export function scriptedSeat(
  policy: unknown,
  stream: () => RandomStream,
): ScriptedSeat | null {
  if (policy === null || policy === undefined) return null
  if (typeof policy !== 'string' || !Object.hasOwn(POLICIES, policy)) {
    throw new Error(
      `unknown policy; choose one of ${Object.keys(POLICIES).join(', ')}`,
    )
  }
  return { policy, stream: stream(), decisions: 0 }
}

function memoryOf(state: SeatMemoryState, cursor: number, awarded: number) {
  const view = buildMemoryView(state.entries, cursor, awarded)
  const seen = new Map(
    [...view.publicEntries, ...view.privateEntries].map((entry) => [
      entry.id,
      entry,
    ]),
  )
  const publicEvents: PolicyMemory['publicEvents'][number][] = []
  const ownEvents: PolicyMemory['ownEvents'][number][] = []
  for (const entry of state.entries) {
    const known = seen.get(entry.id)
    const shared = {
      eventsAgo:
        known?.eventsAgo ??
        cursor -
          (entry.channel === 'public'
            ? entry.eventIndex
            : entry.afterEventIndex),
      missingLater: known?.missingLater ?? 0,
      ...(known?.requestsAgo === undefined
        ? {}
        : { requestsAgo: known.requestsAgo }),
      ...(known?.context === undefined ? {} : { context: known.context }),
    }
    if (entry.channel === 'public') {
      publicEvents.push({
        eventIndex: entry.eventIndex,
        event: entry.event,
        cardCountChanges: entry.cardCountChanges,
        ...shared,
      })
    } else {
      ownEvents.push({
        afterEventIndex: entry.afterEventIndex,
        event: entry.event,
        seatEventIndex: entry.seatEventIndex,
        ...shared,
      })
    }
  }
  return { pacing: view.pacing, memory: { publicEvents, ownEvents } }
}

/** What the policy does now, or null when it waits. It sees only its own seat. */
export function scriptedAction(
  seat: ScriptedSeat,
  state: GameState,
  playerId: string,
  nowMs: number,
  memory: SeatMemoryState,
): PlayerAction | null {
  const observation = getPlayerObservation(state, playerId, nowMs)
  const seen = memoryOf(
    memory,
    observation.public.revision,
    observation.public.awardedSets.length,
  )
  const chosen = POLICIES[seat.policy].decide({
    observation: policyObservation(observation, nowMs),
    memory: seen.memory,
    random: seat.stream.source(seat.decisions),
    rating: memory.rating,
    pacing: seen.pacing,
    confidenceHalfLife: DEFAULT_CONFIG.memory.confidenceHalfLife,
    confidenceCap: DEFAULT_CONFIG.memory.confidenceCap,
  })
  seat.decisions += 1
  return chosen === null ? null : structuredClone(chosen.action)
}
