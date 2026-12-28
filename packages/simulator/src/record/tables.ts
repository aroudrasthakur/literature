/**
 * Derives every other table from one replay. Generation and verification both
 * use this, so stored tables can always be rebuilt byte for byte.
 */
import {
  applyAction,
  canonicalCardIds,
  getPlayerObservation,
  getPublicState,
  initializeGame,
} from '@literature/game-engine'
import type { GameState } from '@literature/game-engine'
import { sha256Hex } from './canonical.ts'
import { projectPrivate, projectPublic } from './project.ts'
import type { ReplayRow } from './replay.ts'
import {
  actorInputRow,
  behaviorRow,
  DATASET_SCHEMA,
  gameRow,
  labelRow,
  publicEventRow,
  seatEventRow,
} from './schema.ts'
import type {
  ActorInputRow,
  BehaviorRow,
  GameRow,
  LabelRow,
  PublicEventRow,
  SeatEventRow,
} from './schema.ts'
import { splitOf } from './split.ts'

export interface DerivedTables {
  readonly public_events: readonly PublicEventRow[]
  readonly seat_events: readonly SeatEventRow[]
  readonly actor_inputs: readonly ActorInputRow[]
  readonly behavior: readonly BehaviorRow[]
  readonly labels: readonly LabelRow[]
  readonly games: readonly GameRow[]
}

const CARDS = canonicalCardIds()

/** Several seats may decide at one cursor, but each of them only once. */
export function decisionIdOf(
  gameId: string,
  eventCursor: number,
  seatId: string,
): string {
  return sha256Hex(
    `literature-decision/1|${gameId}|${eventCursor}|${seatId}`,
  ).slice(0, 32)
}

export function deriveTables(
  replay: ReplayRow,
  splitSalt: string,
): DerivedTables {
  const { gameId, roster } = replay
  const base = { schemaVersion: DATASET_SCHEMA, gameId }
  const publicEvents: PublicEventRow[] = []
  const seatEvents: SeatEventRow[] = []
  const actorInputs: ActorInputRow[] = []
  const behavior: BehaviorRow[] = []
  const labels: LabelRow[] = []
  const scoreEvents: unknown[] = []
  const nextSeatEvent = new Map<string, number>()

  function seatEntry(seatId: string) {
    const seat = roster.find((entry) => entry.seatId === seatId)
    if (!seat) throw new Error('a seat is not in the roster')
    return seat
  }

  function addSeatEvent(
    seatId: string,
    afterEventIndex: number,
    event: unknown,
  ): void {
    const seatEventIndex = nextSeatEvent.get(seatId) ?? 0
    nextSeatEvent.set(seatId, seatEventIndex + 1)
    const row = { ...base, seatId, seatEventIndex, afterEventIndex, event }
    seatEvents.push(seatEventRow(row, 'seat_events'))
  }

  const started = initializeGame(
    { gameId, seats: replay.init.seats },
    {
      nowMs: replay.init.startTimeMs,
      randomWords: replay.init.randomWords,
    },
  )
  if (!started.ok) throw new Error(`initialization: ${started.error.code}`)
  let state: GameState = started.state
  let view = getPublicState(state)
  publicEvents.push(
    publicEventRow(
      { ...base, ...projectPublic(null, view, replay.init.startTimeMs) },
      'public_events',
    ),
  )
  for (const { playerId, cards } of state.hands) {
    addSeatEvent(playerId, 0, { kind: 'initial_hand', cards })
  }

  /** Stores what one seat saw when its policy was asked, and the labels. */
  function addDecision(
    seatId: string,
    eventCursor: number,
    atMs: number,
    retainedMemory: {
      readonly public: 'all' | readonly number[]
      readonly own: 'all' | readonly number[]
    },
  ): string {
    const seat = seatEntry(seatId)
    if (view.phase.kind === 'finished') throw new Error('game is over')
    const observation = getPlayerObservation(state, seatId, atMs)
    const decisionId = decisionIdOf(gameId, eventCursor, seatId)
    actorInputs.push(
      actorInputRow(
        {
          ...base,
          decisionId,
          seatId,
          eventCursor,
          seatEventCursor: (nextSeatEvent.get(seatId) ?? 0) - 1,
          ownHand: observation.ownHand,
          legalActions: observation.legalActions,
          remainingMs: view.phase.deadline.expiresAtMs - atMs,
          difficulty: seat.difficulty,
          memoryConfigId: seat.memoryConfigId,
          retainedEvents: retainedMemory.public,
          retainedSeatEvents: retainedMemory.own,
        },
        'actor_inputs',
      ),
    )
    const ownerOf = new Map<string, number>()
    state.hands.forEach((hand, index) =>
      hand.cards.forEach((card) => ownerOf.set(card, index)),
    )
    const owners = CARDS.map((card) => ownerOf.get(card) ?? null)
    const own = new Set<string>(observation.ownHand)
    labels.push(
      labelRow(
        {
          ...base,
          decisionId,
          owners,
          unknownMask: CARDS.map(
            (card, index) => owners[index] !== null && !own.has(card),
          ),
        },
        'labels',
      ),
    )
    return decisionId
  }

  for (const [eventCursor, step] of replay.steps.entries()) {
    if (state.revision !== eventCursor) throw new Error('revision out of step')
    const { actor, action } = step.command
    const eventIndex = eventCursor + 1

    const turnBase = (seatId: string) => {
      const { policyId, informationRegime } = seatEntry(seatId)
      return { ...base, seatId, policyId, informationRegime }
    }

    for (const {
      seatId,
      disposition,
      atMs,
      probability,
      memory,
    } of step.turns) {
      if (atMs === null) continue
      if (!memory) throw new Error('a wait is missing its memory snapshot')
      behavior.push(
        behaviorRow(
          {
            ...turnBase(seatId),
            decisionId: addDecision(seatId, eventCursor, atMs, memory),
            disposition,
            action: null,
            actionProbability: probability,
            resultEventIndex: null,
          },
          'behavior',
        ),
      )
    }
    if (actor.kind === 'player') {
      behavior.push(
        behaviorRow(
          {
            ...turnBase(actor.playerId),
            decisionId: addDecision(
              actor.playerId,
              eventCursor,
              step.nowMs,
              step.actorMemory ??
                (() => {
                  throw new Error('an action is missing its memory snapshot')
                })(),
            ),
            disposition: 'ACT',
            action,
            actionProbability: step.actionProbability,
            resultEventIndex: eventIndex,
          },
          'behavior',
        ),
      )
    }
    for (const { seatId, disposition, atMs } of step.turns) {
      if (atMs !== null) continue
      behavior.push(
        behaviorRow(
          {
            ...turnBase(seatId),
            decisionId: null,
            disposition,
            action: null,
            actionProbability: null,
            resultEventIndex: null,
          },
          'behavior',
        ),
      )
    }

    const before = state
    const result = applyAction(before, step.command, {
      nowMs: step.nowMs,
      randomWords: step.randomWords,
    })
    if (!result.ok) {
      throw new Error(`step ${eventCursor}: ${result.error.code}`)
    }
    state = result.state

    const nextView = getPublicState(state)
    publicEvents.push(
      publicEventRow(
        { ...base, ...projectPublic(view, nextView, step.nowMs) },
        'public_events',
      ),
    )
    const known = projectPrivate(view, step.command)
    if (known && actor.kind === 'player') {
      addSeatEvent(actor.playerId, eventIndex, known)
    }
    view = nextView

    for (const award of state.awards.slice(before.awards.length)) {
      scoreEvents.push({
        eventIndex,
        setId: award.setId,
        declarerId: award.declaringPlayerId,
        outcome: award.outcome,
        winningTeamId: award.winningTeamId,
      })
    }
  }

  const finished = state.phase.kind === 'finished'
  const game = gameRow(
    {
      ...base,
      dealGroupId: replay.dealGroupId,
      split:
        replay.seeds.corpus === 'tactical-holdout'
          ? 'tactical_holdout'
          : splitOf(replay.dealGroupId, splitSalt),
      provenance: replay.provenance,
      tags: replay.tags,
      roster,
      scoreEvents,
      termination: replay.termination,
      truncation: replay.truncation,
      winner:
        state.phase.kind === 'finished' ? state.phase.winningTeamId : null,
      scoresAtEnd: view.scores,
      finalHands: finished ? state.hands.map((hand) => hand.cards) : null,
    },
    'games',
  )
  return {
    public_events: publicEvents,
    seat_events: seatEvents,
    actor_inputs: actorInputs,
    behavior,
    labels,
    games: [game],
  }
}
