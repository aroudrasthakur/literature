/**
 * Natural mining. The walker may use the engine to rebuild observations, but
 * observable detectors receive only the actor observation and retained memory.
 */
import {
  applyAction,
  getPlayerObservation,
  getPublicState,
  initializeGame,
} from '@literature/game-engine'
import type { GameState } from '@literature/game-engine'
import type { CardId, PlayerId } from '@literature/game-engine/client'
import type { OwnEvent, PolicyMemory } from '../agents/types.ts'
import {
  contextFromView,
  privateEvidence,
  publicEvidence,
} from '../memory/evidence.ts'
import { buildMemoryView } from '../memory/view.ts'
import type { Evidence } from '../memory/types.ts'
import { projectPrivate, projectPublic } from '../record/project.ts'
import type { ReplayRow } from '../record/replay.ts'
import { policyObservation } from '../runner/observation.ts'
import { detectAll } from './detectors.ts'
import { CONCEPTS } from './registry.ts'
import type { MinedDecision, MiningReport } from './types.ts'

function emptyCounts(): {
  [K in MiningReport['hits'][number]['hits'][number]['concept']]: {
    positive: number
    negative: number
    ambiguous: number
    near_boundary: number
  }
} {
  const counts = {} as {
    [K in MiningReport['hits'][number]['hits'][number]['concept']]: {
      positive: number
      negative: number
      ambiguous: number
      near_boundary: number
    }
  }
  for (const concept of CONCEPTS) {
    counts[concept.id] = {
      positive: 0,
      negative: 0,
      ambiguous: 0,
      near_boundary: 0,
    }
  }
  return counts
}

export function mineReplay(
  replay: ReplayRow,
  options: { readonly privileged?: boolean } = {},
): MinedDecision[] {
  const started = initializeGame(
    { gameId: replay.gameId, seats: replay.init.seats },
    { nowMs: replay.init.startTimeMs, randomWords: replay.init.randomWords },
  )
  if (!started.ok) throw new Error(started.error.code)
  let state: GameState = started.state
  let view = getPublicState(state)
  const publicRows = [projectPublic(null, view, replay.init.startTimeMs)]
  const privateRows = new Map<
    string,
    { afterEventIndex: number; event: OwnEvent }[]
  >()
  for (const seat of replay.init.seats) {
    const cards = state.hands.find((hand) => hand.playerId === seat.playerId)
      ?.cards as readonly CardId[] | undefined
    privateRows.set(seat.playerId, [
      {
        afterEventIndex: 0,
        event: { kind: 'initial_hand', cards: cards ?? [] },
      },
    ])
  }

  const mined: MinedDecision[] = []
  const consider = (
    actorId: PlayerId,
    atMs: number,
    snapshot: NonNullable<ReplayRow['steps'][number]['actorMemory']>,
    stepIndex: number,
  ) => {
    const observation = getPlayerObservation(state, actorId, atMs)
    const seat = replay.roster.find((entry) => entry.seatId === actorId)
    const rating = seat?.difficulty ?? 100
    mined.push({
      gameId: replay.gameId,
      stepIndex,
      actorId,
      rating,
      hits: detectAll(
        {
          observation: policyObservation(observation, atMs),
          memory: memoryAt(
            publicRows,
            privateRows.get(actorId) ?? [],
            snapshot,
            state.revision,
            view.awardedSets.length,
          ),
          legalActions: observation.legalActions,
          rating,
          actorId,
        },
        options.privileged
          ? { hands: state.hands, scores: view.scores }
          : undefined,
      ),
    })
  }

  replay.steps.forEach((step, stepIndex) => {
    for (const turn of step.turns) {
      if (turn.disposition === 'WAIT' && turn.memory && turn.atMs !== null) {
        consider(turn.seatId, turn.atMs, turn.memory, stepIndex)
      }
    }
    if (step.command.actor.kind === 'player' && step.actorMemory) {
      consider(
        step.command.actor.playerId,
        step.nowMs,
        step.actorMemory,
        stepIndex,
      )
    }
    const before = view
    const result = applyAction(state, step.command, {
      nowMs: step.nowMs,
      randomWords: step.randomWords,
    })
    if (!result.ok) throw new Error(result.error.code)
    state = result.state
    view = getPublicState(state)
    publicRows.push(projectPublic(before, view, step.nowMs))
    const known = projectPrivate(before, step.command)
    if (known && step.command.actor.kind === 'player') {
      privateRows.get(step.command.actor.playerId)?.push({
        afterEventIndex: state.revision,
        event: known,
      })
    }
  })
  return mined
}

export function decisionMemory(
  replay: ReplayRow,
  stepIndex: number,
  actorId: string,
): PolicyMemory {
  const started = initializeGame(
    { gameId: replay.gameId, seats: replay.init.seats },
    { nowMs: replay.init.startTimeMs, randomWords: replay.init.randomWords },
  )
  if (!started.ok) throw new Error(started.error.code)
  let state: GameState = started.state
  let view = getPublicState(state)
  const publicRows = [projectPublic(null, view, replay.init.startTimeMs)]
  const privateRows = new Map<
    string,
    { afterEventIndex: number; event: OwnEvent }[]
  >()
  for (const seat of replay.init.seats) {
    const cards = state.hands.find((hand) => hand.playerId === seat.playerId)
      ?.cards as readonly CardId[] | undefined
    privateRows.set(seat.playerId, [
      {
        afterEventIndex: 0,
        event: { kind: 'initial_hand', cards: cards ?? [] },
      },
    ])
  }
  const step = replay.steps[stepIndex]
  if (!step) throw new Error('Missing decision step')
  for (const [index, current] of replay.steps.entries()) {
    if (index === stepIndex) {
      const snapshot =
        current.command.actor.kind === 'player' &&
        current.command.actor.playerId === actorId
          ? current.actorMemory
          : current.turns.find((turn) => turn.seatId === actorId)?.memory
      if (!snapshot) throw new Error('Missing memory snapshot')
      return memoryAt(
        publicRows,
        privateRows.get(actorId) ?? [],
        snapshot,
        state.revision,
        view.awardedSets.length,
      )
    }
    const before = view
    const result = applyAction(state, current.command, {
      nowMs: current.nowMs,
      randomWords: current.randomWords,
    })
    if (!result.ok) throw new Error(result.error.code)
    state = result.state
    view = getPublicState(state)
    publicRows.push(projectPublic(before, view, current.nowMs))
    const known = projectPrivate(before, current.command)
    if (known && current.command.actor.kind === 'player') {
      privateRows.get(current.command.actor.playerId)?.push({
        afterEventIndex: state.revision,
        event: known,
      })
    }
  }
  throw new Error('Decision was not reached')
}

export function summarizeMining(
  games: readonly (readonly MinedDecision[])[],
): MiningReport {
  const counts = emptyCounts()
  const hits = games.flat()
  for (const decision of hits) {
    for (const hit of decision.hits) {
      if (hit.evidenceRegime !== 'observable') continue
      counts[hit.concept][hit.polarity] += 1
    }
  }
  return {
    games: games.length,
    decisions: hits.length,
    hits,
    counts,
  }
}

export function coverageGaps(report: MiningReport): string[] {
  const gaps: string[] = []
  for (const concept of CONCEPTS) {
    const counts = report.counts[concept.id]
    for (const polarity of ['positive', 'negative', 'ambiguous'] as const) {
      if (counts[polarity] === 0) {
        gaps.push(`${concept.id} has no ${polarity} example`)
      }
    }
  }
  return gaps
}

function memoryAt(
  publicRows: readonly ReturnType<typeof projectPublic>[],
  privateRows: readonly { afterEventIndex: number; event: OwnEvent }[],
  snapshot: NonNullable<ReplayRow['steps'][number]['actorMemory']>,
  cursor: number,
  awarded: number,
): PolicyMemory {
  const keptPublic =
    snapshot.public === 'all'
      ? publicRows
          .filter((row) => row.eventIndex <= cursor)
          .map((row) => row.eventIndex)
      : snapshot.public.filter((index) => index <= cursor)
  const keptOwn =
    snapshot.own === 'all' ? privateRows.map((_, index) => index) : snapshot.own
  const entries: Evidence[] = []
  for (const index of keptPublic) {
    const row = publicRows[index]
    if (!row) continue
    entries.push(
      publicEvidence(
        row.eventIndex,
        row.event,
        row.cardCountChanges,
        0,
        contextFromView(row.event, row.view.phase),
      ),
    )
  }
  for (const index of keptOwn) {
    const row = privateRows[index]
    if (!row || row.afterEventIndex > cursor) continue
    entries.push(privateEvidence(index, row.afterEventIndex, row.event, 0))
  }
  const view = buildMemoryView(entries, cursor, awarded)
  const publicById = new Map(
    view.publicEntries.map((entry) => [entry.id, entry]),
  )
  const privateById = new Map(
    view.privateEntries.map((entry) => [entry.id, entry]),
  )
  return {
    publicEvents: entries.flatMap((entry) => {
      if (entry.channel !== 'public') return []
      const seen = publicById.get(entry.id)
      return [
        {
          eventIndex: entry.eventIndex,
          event: entry.event,
          cardCountChanges: entry.cardCountChanges,
          eventsAgo: seen?.eventsAgo ?? cursor - entry.eventIndex,
          missingLater: seen?.missingLater ?? 0,
          ...(seen?.requestsAgo === undefined
            ? {}
            : { requestsAgo: seen.requestsAgo }),
          ...(seen?.context === undefined ? {} : { context: seen.context }),
        },
      ]
    }),
    ownEvents: entries.flatMap((entry) => {
      if (entry.channel !== 'private') return []
      const seen = privateById.get(entry.id)
      return [
        {
          afterEventIndex: entry.afterEventIndex,
          event: entry.event,
          seatEventIndex: entry.seatEventIndex,
          eventsAgo: seen?.eventsAgo ?? cursor - entry.afterEventIndex,
          missingLater: seen?.missingLater ?? 0,
          ...(seen?.requestsAgo === undefined
            ? {}
            : { requestsAgo: seen.requestsAgo }),
          ...(seen?.context === undefined ? {} : { context: seen.context }),
        },
      ]
    }),
  }
}
