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
import { hasLegalAction } from '../agents/legal.ts'
import type { AgentAction, Policy, PolicyMemory } from '../agents/types.ts'
import { automaticResultOf, expiryCauseOf } from '../record/actors.ts'
import type { OtherTurn } from '../record/actors.ts'
import { projectPrivate, projectPublic } from '../record/project.ts'
import { stateHash } from '../record/replay.ts'
import type { ReplayRow, ReplayStep, Versions } from '../record/replay.ts'
import { createStream } from '../rng/streams.ts'
import type { StreamName, StreamScope } from '../rng/streams.ts'
import { DATASET_SCHEMA, SEAT_IDS } from '../record/schema.ts'
import { scheduleSeats } from './clock.ts'
import type { GenerationConfig } from './config.ts'
import { drawRoster } from './policies.ts'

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
  /** Final scores only when the game finished. */
  readonly scores: Readonly<Record<TeamId, number>>
  readonly transitions: number
  /** Times a policy was asked: it acted or chose to wait. */
  readonly decisions: number
  readonly timeouts: number
  /** Turns by what became of them, and deadlines by cause and by result. */
  readonly dispositions: Readonly<Record<string, number>>
  readonly expiryCauses: Readonly<Record<string, number>>
  readonly automaticResults: Readonly<Record<string, number>>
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
  /** Defaults to a roster drawn from the configuration. */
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
  const roster = options.policyFor
    ? null
    : drawRoster(config.rosterMix, stream('roster'))
  const seats = SEATS.map((seat) => ({
    ...seat,
    policy:
      roster?.[seat.seatIndex] ??
      (options.policyFor as (playerId: PlayerId) => Policy)(seat.playerId),
    policyStream: stream('policy', seat.seatIndex),
    waitStream: stream('wait', seat.seatIndex),
    decisions: 0,
    ownEvents: [] as PolicyMemory['ownEvents'][number][],
  }))
  const timing = SEATS.map((seat) => stream('timing', seat.seatIndex))

  const dealWords = stream('deal').words(DEAL_WORDS)
  const started = initializeGame(
    { gameId, seats: SEATS },
    { nowMs: config.startTimeMs, randomWords: dealWords },
  )
  if (!started.ok) {
    throw new Error(`Game ${gameIndex}: ${started.error.code}`)
  }

  let state = started.state
  let view = getPublicState(state)
  let now = config.startTimeMs
  let timeouts = 0
  const steps: ReplayStep[] = []
  const phases = new Set<string>()
  const events = new Set(started.events.map(eventLabel))
  const expired = new Set<string>()
  const dispositions: Record<string, number> = {}
  const expiryCauses: Record<string, number> = {}
  const automaticResults: Record<string, number> = {}
  const publicEvents: PolicyMemory['publicEvents'][number][] = []
  const tally = (totals: Record<string, number>, key: string) => {
    totals[key] = (totals[key] ?? 0) + 1
  }

  /** Every seat remembers the public event. Frozen, since seats share it. */
  function remember(previous: typeof view | null): void {
    const { eventIndex, event, cardCountChanges } = projectPublic(
      previous,
      view,
      now,
    )
    publicEvents.push(
      deepFreeze(structuredClone({ eventIndex, event, cardCountChanges })),
    )
  }
  remember(null)
  for (const { playerId, cards } of state.hands) {
    const event = { kind: 'initial_hand', cards } as const
    seats
      .find((seat) => seat.playerId === playerId)
      ?.ownEvents.push(
        deepFreeze(structuredClone({ afterEventIndex: 0, event })),
      )
  }

  function apply(
    command: Command,
    atMs: number,
    actionProbability: number | null,
    turns: readonly OtherTurn[],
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
    const { actor } = command
    const deadline = actor.kind === 'system'
    const expiryCause = deadline ? expiryCauseOf(turns) : null
    const automaticResult = deadline ? automaticResultOf(result.events) : null
    steps.push({
      command,
      nowMs: atMs,
      randomWords: words.slice(0, result.randomWordsConsumed),
      trigger: deadline ? 'deadline' : 'player',
      actionProbability,
      turns,
      expiryCause,
      automaticResult,
    })
    turns.forEach((turn) => tally(dispositions, turn.disposition))
    if (!deadline) tally(dispositions, 'ACT')
    if (expiryCause) tally(expiryCauses, expiryCause)
    if (automaticResult) tally(automaticResults, automaticResult)
    result.events.forEach((event) => events.add(eventLabel(event)))

    const before = view
    state = result.state
    view = getPublicState(state)
    now = atMs
    remember(before)
    const known = projectPrivate(before, command)
    if (known && actor.kind === 'player') {
      seats
        .find((seat) => seat.playerId === actor.playerId)
        ?.ownEvents.push(
          deepFreeze(
            structuredClone({ afterEventIndex: state.revision, event: known }),
          ),
        )
    }
  }

  while (!isGameFinished(state) && steps.length < config.transitionLimit) {
    const { kind } = view.phase
    if (kind === 'finished') break
    phases.add(kind)
    const deadline = getCurrentDeadline(state)
    if (!deadline) throw new Error(`Game ${gameIndex}: no deadline in ${kind}`)

    // Fixed before any observation is built, from public facts alone.
    const schedule = scheduleSeats({
      view,
      nowMs: now,
      deadlineMs: deadline.expiresAtMs,
      config,
      timing,
      order,
    })
    const waits: OtherTurn[] = []
    const waitChance = config.waitPerMille[kind]
    let acted: {
      readonly playerId: PlayerId
      readonly atMs: number
      readonly action: AgentAction
      readonly probability: number | null
    } | null = null
    for (const { seatIndex, playerId, atMs } of schedule) {
      if (atMs === null) continue
      const observation = getPlayerObservation(state, playerId, atMs)
      if (!hasLegalAction(observation.legalActions)) continue
      const seat = seats[seatIndex]
      const decision = seat.decisions
      seat.decisions += 1
      // The policy gets a private copy, what it remembers and its own stream.
      const chosen = seat.policy.decide(
        Object.freeze({
          observation: deepFreeze(structuredClone(observation)),
          memory: Object.freeze({
            publicEvents: Object.freeze(publicEvents.slice()),
            ownEvents: Object.freeze(seat.ownEvents.slice()),
          }),
          random: seat.policyStream.source(decision),
        }),
      )
      const held = seat.waitStream.source(decision).int(1000) < waitChance
      if (chosen === null || held) {
        waits.push({
          seatId: playerId,
          disposition: 'WAIT',
          atMs,
          probability: chosen === null ? 1 : waitChance / 1000,
        })
        continue
      }
      acted = {
        playerId,
        atMs,
        // Copied so a policy cannot keep a reference into the replay.
        action: structuredClone(chosen.action),
        probability:
          chosen.probability === null
            ? null
            : (chosen.probability * (1000 - waitChance)) / 1000,
      }
      break
    }

    const rest = schedule
      .filter(
        ({ playerId }) =>
          playerId !== acted?.playerId &&
          !waits.some((turn) => turn.seatId === playerId),
      )
      .sort((a, b) => a.seatIndex - b.seatIndex)
      .map(({ playerId }): OtherTurn => {
        const legal = getPlayerObservation(state, playerId, now).legalActions
        return {
          seatId: playerId,
          disposition: !hasLegalAction(legal)
            ? 'NO_LEGAL_ACTION'
            : acted
              ? 'SUPERSEDED'
              : 'OVERRUN',
          atMs: null,
          probability: null,
        }
      })
    const envelope = {
      actionId: `a${steps.length}`,
      expectedPhaseId: state.phase.phaseId,
    }
    const turns = [...waits, ...rest]
    if (acted) {
      const { playerId, action } = acted
      const actor = { kind: 'player', playerId } as const
      apply(
        { ...envelope, actor, action },
        acted.atMs,
        acted.probability,
        turns,
      )
    } else {
      timeouts += 1
      expired.add(kind)
      const actor = { kind: 'system' } as const
      const action = { type: 'TIMER_EXPIRED' } as const
      apply({ ...envelope, actor, action }, deadline.expiresAtMs, null, turns)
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
      scores: view.scores,
      transitions: steps.length,
      decisions: seats.reduce((total, seat) => total + seat.decisions, 0),
      timeouts,
      dispositions,
      expiryCauses,
      automaticResults,
      phases: [...phases].sort(),
      expired: [...expired].sort(),
      events: [...events].sort(),
    },
  }
}
