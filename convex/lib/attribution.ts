import type { Doc } from '../_generated/dataModel'
import type { MutationCtx } from '../_generated/server'

const EVENT_BATCH_SIZE = 100

export type ControllerSegment = {
  controllerKind: 'human' | 'bot'
  controllerEpoch: number
  startSequence: number
  endSequence: number
  actionCount: number
}

export type SeatAttribution = {
  humanActionCount: number
  botActionCount: number
  humanEvidence: 'complete' | 'partial' | 'insufficient' | 'not_applicable'
  segments: ControllerSegment[]
}

type OpenSegment = ControllerSegment & {
  lastRevision: number
}

type SeatBuildState = {
  openSegments: OpenSegment[]
  humanActionCount: number
  botActionCount: number
  lastCountedRevision: number | null
  lastCountedKind: 'human' | 'bot' | null
}

function humanEvidenceForSeat(
  seat: Doc<'gameSeats'>,
  humanActionCount: number,
  botActionCount: number,
): SeatAttribution['humanEvidence'] {
  if (seat.originalUserId === null) {
    return 'not_applicable'
  }
  if (humanActionCount === 0) {
    return 'insufficient'
  }
  if (botActionCount > 0) {
    return 'partial'
  }
  return 'complete'
}

function recordSeatAction(
  state: SeatBuildState,
  controllerKind: 'human' | 'bot',
  controllerEpoch: number,
  sequence: number,
  revision: number,
): void {
  const current = state.openSegments[state.openSegments.length - 1]
  if (
    current !== undefined &&
    current.controllerKind === controllerKind &&
    current.controllerEpoch === controllerEpoch
  ) {
    current.endSequence = sequence
    if (current.lastRevision !== revision) {
      current.actionCount += 1
      current.lastRevision = revision
    }
  } else {
    state.openSegments.push({
      controllerKind,
      controllerEpoch,
      startSequence: sequence,
      endSequence: sequence,
      actionCount: 1,
      lastRevision: revision,
    })
  }

  if (
    state.lastCountedRevision === revision &&
    state.lastCountedKind === controllerKind
  ) {
    return
  }
  state.lastCountedRevision = revision
  state.lastCountedKind = controllerKind
  if (controllerKind === 'human') {
    state.humanActionCount += 1
  } else {
    state.botActionCount += 1
  }
}

export async function buildSeatAttribution(
  ctx: MutationCtx,
  gameId: Doc<'games'>['_id'],
  seats: Doc<'gameSeats'>[],
): Promise<Map<string, SeatAttribution>> {
  const states = new Map<string, SeatBuildState>()
  for (const seat of seats) {
    states.set(seat.enginePlayerId, {
      openSegments: [],
      humanActionCount: 0,
      botActionCount: 0,
      lastCountedRevision: null,
      lastCountedKind: null,
    })
  }

  let afterSequence = 0
  while (true) {
    const batch = await ctx.db
      .query('gameEvents')
      .withIndex('by_game_sequence', (q) =>
        q.eq('gameId', gameId).gt('sequence', afterSequence),
      )
      .take(EVENT_BATCH_SIZE)
    if (batch.length === 0) {
      break
    }

    for (const event of batch) {
      if (event.enginePlayerId === null) {
        continue
      }
      if (event.controllerKind !== 'human' && event.controllerKind !== 'bot') {
        continue
      }
      const state = states.get(event.enginePlayerId)
      if (state === undefined) {
        continue
      }
      recordSeatAction(
        state,
        event.controllerKind,
        event.controllerEpoch ?? 0,
        event.sequence,
        event.revision,
      )
    }

    afterSequence = batch[batch.length - 1]?.sequence ?? afterSequence
    if (batch.length < EVENT_BATCH_SIZE) {
      break
    }
  }

  const attribution = new Map<string, SeatAttribution>()
  for (const seat of seats) {
    const state = states.get(seat.enginePlayerId)
    const humanActionCount = state?.humanActionCount ?? 0
    const botActionCount = state?.botActionCount ?? 0
    attribution.set(seat.enginePlayerId, {
      humanActionCount,
      botActionCount,
      humanEvidence: humanEvidenceForSeat(
        seat,
        humanActionCount,
        botActionCount,
      ),
      segments:
        state?.openSegments.map((segment) => ({
          controllerKind: segment.controllerKind,
          controllerEpoch: segment.controllerEpoch,
          startSequence: segment.startSequence,
          endSequence: segment.endSequence,
          actionCount: segment.actionCount,
        })) ?? [],
    })
  }

  return attribution
}
