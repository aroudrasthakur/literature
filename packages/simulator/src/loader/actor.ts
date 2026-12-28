/**
 * The actor loader: the only route from stored rows to actor features. It reads
 * the `actor/` tables, names every field it uses and builds a new object.
 */
import type { CardId } from '@literature/game-engine/client'
import { SchemaError, SEAT_IDS } from '../record/schema.ts'
import type {
  ActorInputRow,
  PublicEventRow,
  SeatEventRow,
} from '../record/schema.ts'
import { egoView } from './ego.ts'
import type { EgoRecord } from './ego.ts'

export interface ActorInput {
  readonly difficulty: number
  readonly remainingMs: number
  readonly ownHand: readonly CardId[]
  readonly legalActions: EgoRecord
  /** The public table as it stands now. Always available. */
  readonly table: {
    readonly phase: EgoRecord
    readonly cardCounts: readonly number[]
    readonly scores: { readonly own: number; readonly opponent: number }
    readonly awardedSets: readonly EgoRecord[]
    readonly latestRequest: EgoRecord | null
  }
  /** Remembered public events, oldest first. */
  readonly history: readonly {
    readonly eventsAgo: number
    readonly msAgo: number
    readonly missingLater: number
    readonly requestsAgo?: number
    readonly event: EgoRecord
    readonly cardCountChanges: readonly number[]
    readonly context?: EgoRecord
  }[]
  /** Remembered private events of this seat, oldest first. */
  readonly privateHistory: readonly {
    readonly eventsAgo: number
    readonly missingLater: number
    readonly requestsAgo?: number
    readonly event: EgoRecord
    readonly context?: EgoRecord
  }[]
  readonly pacing:
    | { readonly known: true; readonly events: number }
    | { readonly known: false }
}

function fail(detail: string): never {
  throw new SchemaError(`actor input: ${detail}`)
}

function remembered(
  selection: 'all' | readonly number[],
  cursor: number,
): readonly number[] {
  if (selection === 'all') {
    return Array.from({ length: cursor + 1 }, (_, index) => index)
  }
  selection.forEach((index, position) => {
    if (index > cursor) fail('a remembered event is in the future')
    if (position > 0 && index <= selection[position - 1]) {
      fail('remembered events must be in order, without repeats')
    }
  })
  return selection
}

/**
 * `publicEvents` and `seatEvents` hold one game. Rows after the cursors are
 * never read, and another seat's private rows are never used.
 */
export function buildActorInput(
  input: ActorInputRow,
  publicEvents: readonly PublicEventRow[],
  seatEvents: readonly SeatEventRow[],
): ActorInput {
  const { gameId, seatId, eventCursor, seatEventCursor } = input
  const eventAt = (index: number): PublicEventRow => {
    const row = publicEvents[index]
    if (!row || row.eventIndex !== index || row.gameId !== gameId) {
      return fail(`public event ${index} is missing or misplaced`)
    }
    return row
  }
  const ownEvents = seatEvents.filter((row) => row.seatId === seatId)
  const ownEventAt = (index: number): SeatEventRow => {
    const row = ownEvents[index]
    if (!row || row.seatEventIndex !== index || row.gameId !== gameId) {
      return fail(`private event ${index} is missing or misplaced`)
    }
    if (row.afterEventIndex > eventCursor) {
      return fail('a private event is in the future')
    }
    return row
  }

  const keptPublic = new Set(remembered(input.retainedEvents, eventCursor))
  const now = eventAt(eventCursor)
  const { view } = now
  if (view.phase.kind === 'finished') return fail('the game is already over')
  const decisionMs = view.phase.deadline.expiresAtMs - input.remainingMs
  if (decisionMs < now.atMs) fail('the decision precedes its last event')
  const self = SEAT_IDS.indexOf(seatId)
  if (view.cardCounts[self] !== input.ownHand.length) {
    fail('the hand does not match the public card count')
  }

  const ego = egoView(seatId)
  const own = seatId[0] as 'A' | 'B'
  const opponent = own === 'A' ? 'B' : 'A'
  return {
    difficulty: input.difficulty,
    remainingMs: input.remainingMs,
    ownHand: input.ownHand.slice(),
    legalActions: ego.record(input.legalActions),
    table: {
      phase: ego.record(view.phase),
      cardCounts: ego.perSeat(view.cardCounts),
      scores: { own: view.scores[own], opponent: view.scores[opponent] },
      awardedSets: view.awardedSets.map(ego.record),
      latestRequest: view.latestRequest && ego.record(view.latestRequest),
    },
    // Past views are not included: an old view repeats the request before it,
    // which the seat may have forgotten.
    history: remembered(input.retainedEvents, eventCursor).map((index) => {
      const row = eventAt(index)
      let missingLater = 0
      for (let later = index + 1; later <= eventCursor; later += 1) {
        if (!keptPublic.has(later)) missingLater += 1
      }
      const requestsAgo =
        missingLater === 0
          ? [...keptPublic].filter(
              (later) =>
                later > index &&
                eventAt(later).event.kind === 'request_resolved',
            ).length
          : undefined
      return {
        eventsAgo: eventCursor - index,
        msAgo: decisionMs - row.atMs,
        missingLater,
        ...(requestsAgo === undefined ? {} : { requestsAgo }),
        event: ego.record(row.event),
        cardCountChanges: ego.perSeat(row.cardCountChanges),
        ...contextField(row.event, row.view.phase, ego),
      }
    }),
    privateHistory: remembered(input.retainedSeatEvents, seatEventCursor).map(
      (index) => {
        const row = ownEventAt(index)
        let missingLater = 0
        for (
          let later = row.afterEventIndex + 1;
          later <= eventCursor;
          later += 1
        ) {
          if (!keptPublic.has(later)) missingLater += 1
        }
        const requestsAgo =
          missingLater === 0
            ? [...keptPublic].filter(
                (later) =>
                  later > row.afterEventIndex &&
                  eventAt(later).event.kind === 'request_resolved',
              ).length
            : undefined
        return {
          eventsAgo: eventCursor - row.afterEventIndex,
          missingLater,
          ...(requestsAgo === undefined ? {} : { requestsAgo }),
          event: ego.record(row.event),
          ...(row.event.kind === 'own_ballot'
            ? {
                context: ego.record({
                  purpose: row.event.purpose,
                  round: row.event.round,
                }),
              }
            : row.event.kind === 'own_declaration'
              ? { context: ego.record({ setId: row.event.setId }) }
              : {}),
        }
      },
    ),
    pacing: pacingOf(
      view.awardedSets.length,
      remembered(input.retainedEvents, eventCursor),
      eventCursor,
      (index) => eventAt(index).event.kind,
    ),
  }
}

function contextField(
  event: PublicEventRow['event'],
  phase: PublicEventRow['view']['phase'],
  ego: ReturnType<typeof egoView>,
): { context?: EgoRecord } {
  if (event.kind === 'volunteered' && 'setId' in phase) {
    return { context: ego.record({ setId: phase.setId }) }
  }
  if (event.kind === 'ballot_counted') {
    if (phase.kind === 'turn_vote') {
      return { context: ego.record({ purpose: 'turn', round: phase.round }) }
    }
    if (phase.kind === 'endgame_vote') {
      return {
        context: ego.record({
          purpose: 'endgame',
          round: phase.round,
          setId: phase.setId,
        }),
      }
    }
  }
  if (event.kind === 'vote_result') {
    if (phase.kind === 'turn_vote') {
      return { context: ego.record({ purpose: 'turn' }) }
    }
    if (phase.kind === 'endgame_vote') {
      return { context: ego.record({ purpose: 'endgame' }) }
    }
  }
  return {}
}

function pacingOf(
  awarded: number,
  retained: readonly number[],
  cursor: number,
  kindOf: (index: number) => string,
): ActorInput['pacing'] {
  if (awarded === 0) return { known: true, events: cursor }
  const kept = new Set(retained)
  const latest = [...retained]
    .reverse()
    .find((index) => kindOf(index) === 'declaration_result')
  if (latest === undefined) return { known: false }
  for (let index = latest + 1; index <= cursor; index += 1) {
    if (!kept.has(index)) return { known: false }
  }
  return { known: true, events: cursor - latest }
}
