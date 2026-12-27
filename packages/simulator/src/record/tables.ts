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
import { projectPublic } from './project.ts'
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

export function decisionIdOf(gameId: string, eventCursor: number): string {
  return sha256Hex(`literature-decision/1|${gameId}|${eventCursor}`).slice(
    0,
    32,
  )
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

  for (const [eventCursor, step] of replay.steps.entries()) {
    if (state.revision !== eventCursor) throw new Error('revision out of step')
    const { actor, action } = step.command
    const eventIndex = eventCursor + 1

    if (actor.kind === 'player') {
      const seatId = actor.playerId
      const seat = roster.find((entry) => entry.seatId === seatId)
      if (!seat) throw new Error('acting seat is not in the roster')
      if (state.phase.kind === 'finished') throw new Error('game is over')
      const deadline =
        state.phase.kind === 'turn_vote' || state.phase.kind === 'endgame_vote'
          ? state.phase.vote.deadline
          : state.phase.deadline
      const observation = getPlayerObservation(state, seatId, step.nowMs)
      const decisionId = decisionIdOf(gameId, eventCursor)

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
            remainingMs: deadline.expiresAtMs - step.nowMs,
            difficulty: seat.difficulty,
            memoryConfigId: seat.memoryConfigId,
            // Adaptive memory (Phase 4) will list retained indices here.
            retainedEvents: 'all',
            retainedSeatEvents: 'all',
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
      behavior.push(
        behaviorRow(
          {
            ...base,
            decisionId,
            seatId,
            disposition: 'ACT',
            action,
            policyId: seat.policyId,
            informationRegime: seat.informationRegime,
            actionProbability: step.actionProbability,
            resultEventIndex: eventIndex,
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
    view = nextView

    if (actor.kind === 'player' && action.type === 'CAST_VOTE') {
      const { phase } = before
      if (phase.kind !== 'turn_vote' && phase.kind !== 'endgame_vote') {
        throw new Error('ballot outside a vote')
      }
      // Kept privately even when the ballot closed a round and was never shown.
      addSeatEvent(actor.playerId, eventIndex, {
        kind: 'own_ballot',
        purpose: phase.kind === 'turn_vote' ? 'turn' : 'endgame',
        round: phase.vote.round,
        candidateId: action.candidateId,
      })
    }
    if (
      actor.kind === 'player' &&
      action.type === 'SUBMIT_DECLARATION' &&
      before.phase.kind === 'assignment'
    ) {
      addSeatEvent(actor.playerId, eventIndex, {
        kind: 'own_declaration',
        setId: before.phase.setId,
        assignments: action.assignments,
      })
    }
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
      split: splitOf(replay.dealGroupId, splitSalt),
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
