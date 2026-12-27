/**
 * Plays one game by driving the engine. Every result is a pure function of the
 * master seed, the configuration and the game index.
 */
import {
  applyAction,
  getCurrentDeadline,
  getPlayerObservation,
  getPublicState,
  initializeGame,
  isGameFinished,
} from '@literature/game-engine'
import type {
  Command,
  DomainEvent,
  PlayerAction,
  Seat,
  TeamId,
} from '@literature/game-engine'
import type { PlayerId } from '@literature/game-engine/client'
import { hasLegalAction, randomPolicy } from '../agents/random.ts'
import type { AgentAction, Policy } from '../agents/types.ts'
import { stateHash } from '../record/replay.ts'
import type { ReplayRow, ReplayStep, Versions } from '../record/replay.ts'
import { createStream } from '../rng/streams.ts'
import type { StreamName, StreamScope } from '../rng/streams.ts'
import { DATASET_SCHEMA, SEAT_IDS } from '../record/schema.ts'
import { candidateSeats } from './actors.ts'
import { thinkingTimeMs } from './clock.ts'
import type { GenerationConfig } from './config.ts'

// Compile-time check: the policy-side action type matches the engine's.
type Identical<A, B> = [A] extends [B]
  ? [B] extends [A]
    ? true
    : never
  : never
const actionTypesMatch: Identical<AgentAction, PlayerAction> = true
void actionTypesMatch

export const SEATS: readonly Seat[] = Object.freeze(
  SEAT_IDS.map((playerId, index) =>
    Object.freeze({
      playerId,
      teamId: playerId[0] as TeamId,
      seatIndex: index as Seat['seatIndex'],
    }),
  ),
)

/** Every event is kept. Adaptive memory arrives in Phase 4. */
const FULL_HISTORY = { difficulty: 100, memoryConfigId: 'full-history/1' }

/** Far more than rejection sampling can use for one deal or one transition. */
const DEAL_WORDS = 96
const TRANSITION_WORDS = 8

export interface GameRequest {
  /** Restricted: stays inside the runner. */
  readonly masterSeed: string
  readonly config: GenerationConfig
  readonly gameIndex: number
  readonly versions: Versions
}

export interface GameSummary {
  readonly gameIndex: number
  readonly gameId: string
  readonly termination: ReplayRow['termination']
  readonly winner: TeamId | null
  readonly transitions: number
  /** Recorded player actions. A skipped decision is not counted. */
  readonly decisions: number
  readonly timeouts: number
  readonly phases: readonly string[]
  /** Phases that ended because their deadline passed. */
  readonly expired: readonly string[]
  /** Event types, with the method or outcome where there is more than one. */
  readonly events: readonly string[]
}

export interface GameResult {
  readonly replay: ReplayRow
  readonly summary: GameSummary
}

export interface PlayOptions {
  /** Defaults to the random policy for every seat. */
  readonly policyFor?: (playerId: PlayerId) => Policy
}

function eventLabel(event: DomainEvent): string {
  switch (event.type) {
    case 'VOTE_RESOLVED':
    case 'TEAMMATE_SELECTED':
      return `${event.type}:${event.method}`
    case 'DECLARATION_RESOLVED':
      return `${event.type}:${event.outcome}`
    default:
      return event.type
  }
}

function deepFreeze<T>(value: T): T {
  if (typeof value === 'object' && value !== null) {
    Object.values(value).forEach(deepFreeze)
    Object.freeze(value)
  }
  return value
}

/** One-way IDs: the seed cannot be recovered from them. */
export function opaqueId(
  masterSeed: string,
  corpus: string,
  scope: StreamScope,
  index: number,
): string {
  return createStream({
    masterSeed,
    corpus,
    scope,
    index,
    stream: 'id',
  })
    .words(4)
    .map((word) => word.toString(16).padStart(8, '0'))
    .join('')
}

export function playGame(
  request: GameRequest,
  options: PlayOptions = {},
): GameResult {
  const { masterSeed, config, gameIndex, versions } = request
  const { corpus } = config
  const gameId = opaqueId(masterSeed, corpus, 'game', gameIndex)
  const stream = (name: StreamName, seat?: number) =>
    createStream({
      masterSeed,
      corpus,
      scope: name === 'deal' ? 'deal' : 'game',
      index: gameIndex,
      stream: name,
      seat,
    })
  const fallback = stream('fallback')
  const order = stream('order')
  const seats = SEATS.map((seat) => ({
    ...seat,
    policy: options.policyFor?.(seat.playerId) ?? randomPolicy,
    policyStream: stream('policy', seat.seatIndex),
    timingStream: stream('timing', seat.seatIndex),
    waitStream: stream('wait', seat.seatIndex),
    decisions: 0,
  }))

  const dealWords = stream('deal').words(DEAL_WORDS)
  const started = initializeGame(
    { gameId, seats: SEATS },
    { nowMs: config.startTimeMs, randomWords: dealWords },
  )
  if (!started.ok) {
    throw new Error(`Game ${gameIndex}: ${started.error.code}`)
  }

  let state = started.state
  let now = config.startTimeMs
  let timeouts = 0
  const steps: ReplayStep[] = []
  const phases = new Set<string>()
  const events = new Set(started.events.map(eventLabel))
  const expired = new Set<string>()

  function apply(
    command: Command,
    atMs: number,
    actionProbability: number | null,
  ): void {
    const words = fallback.words(TRANSITION_WORDS, state.revision)
    const result = applyAction(state, command, {
      nowMs: atMs,
      randomWords: words,
    })
    if (!result.ok) {
      // A policy chose from the engine's own legal actions, so this is a bug.
      throw new Error(
        `Game ${gameIndex} step ${steps.length}: ${command.action.type} rejected with ${result.error.code}`,
      )
    }
    steps.push({
      command,
      nowMs: atMs,
      randomWords: words.slice(0, result.randomWordsConsumed),
      trigger: command.actor.kind === 'system' ? 'deadline' : 'player',
      actionProbability,
    })
    result.events.forEach((event) => events.add(eventLabel(event)))
    state = result.state
    now = atMs
  }

  while (!isGameFinished(state) && steps.length < config.transitionLimit) {
    const view = getPublicState(state)
    const kind = view.phase.kind
    if (kind === 'finished') break
    phases.add(kind)
    const deadline = getCurrentDeadline(state)
    if (!deadline) throw new Error(`Game ${gameIndex}: no deadline in ${kind}`)

    const remaining = deadline.expiresAtMs - now
    const ties = order.words(SEATS.length, state.revision)
    const schedule = candidateSeats(view)
      .map((playerId) => {
        const seat = seats.find((entry) => entry.playerId === playerId)
        if (!seat) throw new Error(`Game ${gameIndex}: unknown seat`)
        const delay = thinkingTimeMs(
          config.thinkingTimeMs[kind],
          remaining,
          seat.timingStream.source(state.revision),
        )
        return { seat, atMs: now + delay }
      })
      .sort(
        (a, b) =>
          a.atMs - b.atMs ||
          ties[a.seat.seatIndex] - ties[b.seat.seatIndex] ||
          a.seat.seatIndex - b.seat.seatIndex,
      )

    let acted = false
    for (const { seat, atMs } of schedule) {
      const observation = getPlayerObservation(state, seat.playerId, atMs)
      if (!hasLegalAction(observation.legalActions)) continue
      const decision = seat.decisions
      seat.decisions += 1
      if (seat.waitStream.source(decision).int(1000) < config.idlePerMille) {
        continue
      }
      // The policy gets a private copy and its own stream, nothing else.
      const chosen = seat.policy.decide(
        Object.freeze({
          observation: deepFreeze(structuredClone(observation)),
          random: seat.policyStream.source(decision),
        }),
      )
      if (chosen === null) continue
      apply(
        {
          actionId: `a${steps.length}`,
          expectedPhaseId: state.phase.phaseId,
          actor: { kind: 'player', playerId: seat.playerId },
          // Copied so a policy cannot keep a reference into the replay.
          action: structuredClone(chosen.action),
        },
        atMs,
        chosen.probability,
      )
      acted = true
      break
    }
    if (!acted) {
      timeouts += 1
      expired.add(kind)
      apply(
        {
          actionId: `a${steps.length}`,
          expectedPhaseId: state.phase.phaseId,
          actor: { kind: 'system' },
          action: { type: 'TIMER_EXPIRED' },
        },
        deadline.expiresAtMs,
        null,
      )
    }
  }

  const winner =
    state.phase.kind === 'finished' ? state.phase.winningTeamId : null
  const termination = winner === null ? 'truncated' : 'finished'
  if (winner !== null) phases.add('finished')

  return {
    replay: {
      schemaVersion: DATASET_SCHEMA,
      gameId,
      versions,
      seeds: {
        corpus,
        dealIndex: gameIndex,
        gameIndex,
        streamVersion: versions.streamVersion,
      },
      dealGroupId: opaqueId(masterSeed, corpus, 'deal', gameIndex),
      provenance: 'natural',
      tags: [],
      roster: seats.map((seat, index) => ({
        seatId: SEAT_IDS[index],
        policyId: seat.policy.id,
        informationRegime: 'authorized',
        ...FULL_HISTORY,
      })),
      init: {
        seats: SEATS,
        startTimeMs: config.startTimeMs,
        randomWords: dealWords.slice(0, started.randomWordsConsumed),
      },
      steps,
      termination,
      truncation:
        termination === 'truncated'
          ? { reason: 'transition_limit', transitions: steps.length }
          : null,
      finalHash: stateHash(state),
      parent: null,
    },
    summary: {
      gameIndex,
      gameId,
      termination,
      winner,
      transitions: steps.length,
      decisions: steps.length - timeouts,
      timeouts,
      phases: [...phases].sort(),
      expired: [...expired].sort(),
      events: [...events].sort(),
    },
  }
}
