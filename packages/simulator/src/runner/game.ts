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
import { capacityFor } from '../memory/config.ts'
import {
  contextFromView,
  privateEvidence,
  publicEvidence,
} from '../memory/evidence.ts'
import { applyBatch, emptyMemory, snapshotOf } from '../memory/store.ts'
import type { ObservationFacts, SeatMemoryState } from '../memory/types.ts'
import { buildMemoryView } from '../memory/view.ts'
import { automaticResultOf, expiryCauseOf } from '../record/actors.ts'
import type { OtherTurn } from '../record/actors.ts'
import { projectPrivate, projectPublic } from '../record/project.ts'
import { stateHash } from '../record/replay.ts'
import type { ReplayRow, ReplayStep, Versions } from '../record/replay.ts'
import { createStream } from '../rng/streams.ts'
import type { RandomStream, StreamName, StreamScope } from '../rng/streams.ts'
import { DATASET_SCHEMA, SEAT_IDS } from '../record/schema.ts'
import { scheduleSeats } from './clock.ts'
import type { DifficultyRule, GenerationConfig } from './config.ts'
import { policyObservation } from './observation.ts'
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
  /** Engine deal words. Used by authored deals and by branches of those deals. */
  readonly authored?: {
    readonly randomWords: readonly number[]
    readonly provenance: ReplayRow['provenance']
    readonly dealGroupId: string
    readonly gameId: string
  }
  /**
   * Re-simulates the parent prefix, then substitutes one legal action.
   * The child keeps the parent deal group and records provenance `branch`.
   */
  readonly branch?: {
    readonly stepIndex: number
    readonly action: AgentAction
    readonly gameId: string
    readonly dealGroupId: string
    readonly parent: ReplayRow
  }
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

function drawRating(
  rule: DifficultyRule,
  stream: RandomStream,
  position: number,
): number {
  if (rule.kind === 'fixed') return rule.rating
  const random = stream.source(position)
  const total = rule.ratings.reduce((sum, entry) => sum + entry.weight, 0)
  let left = random.int(total)
  const chosen = rule.ratings.find(({ weight }) => {
    left -= weight
    return left < 0
  })
  return (chosen ?? rule.ratings[0]).rating
}

function ratingsFrom(rule: DifficultyRule, stream: RandomStream): number[] {
  if (rule.kind === 'fixed') return [0, 1, 2, 3, 4, 5].map(() => rule.rating)
  if (rule.kind === 'per_seat') {
    return [0, 1, 2, 3, 4, 5].map((seat) => drawRating(rule, stream, seat))
  }
  if (rule.kind === 'per_team') {
    const first = drawRating(rule, stream, 0)
    const second = drawRating(rule, stream, 1)
    return [first, second, first, second, first, second]
  }
  const rating = drawRating(rule, stream, 0)
  return [0, 1, 2, 3, 4, 5].map(() => rating)
}

function ratingsFor(
  config: GenerationConfig,
  stream: RandomStream,
  rule: {
    difficulty?: DifficultyRule
    teamRatings?: readonly [number, number]
  } | null,
  side: number,
): number[] {
  if (rule?.teamRatings) {
    const [first, second] = rule.teamRatings
    const even = side === 0 ? first : second
    const odd = side === 0 ? second : first
    return [even, odd, even, odd, even, odd]
  }
  return ratingsFrom(rule?.difficulty ?? config.difficulty, stream)
}

function factsFrom(
  observation: ReturnType<typeof getPlayerObservation>,
  seatIndex: number,
): ObservationFacts {
  const { phase } = observation.public
  const lockedSet =
    phase.kind === 'assignment' || phase.kind === 'endgame_vote'
      ? phase.setId
      : null
  return {
    self: seatIndex,
    hand: observation.ownHand,
    cardCounts: observation.public.players.map((player) => player.cardCount),
    awardedSets: observation.public.awardedSets.map(({ setId }) => setId),
    scores: observation.public.scores,
    lockedSet,
  }
}

function memoryDraw(stream: RandomStream, revision: number) {
  return (_revision: number, code: number) => {
    const sub = Math.floor(code / 8)
    const word = code % 8
    return stream.words(word + 1, revision, sub)[word]
  }
}

function policyMemoryOf(
  state: SeatMemoryState,
  cursor: number,
  awarded: number,
): {
  memory: PolicyMemory
  pacing: ReturnType<typeof buildMemoryView>['pacing']
} {
  const view = buildMemoryView(state.entries, cursor, awarded)
  const publicById = new Map(
    view.publicEntries.map((entry) => [entry.id, entry]),
  )
  const privateById = new Map(
    view.privateEntries.map((entry) => [entry.id, entry]),
  )
  return {
    pacing: view.pacing,
    memory: {
      publicEvents: state.entries.flatMap((entry) => {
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
      ownEvents: state.entries.flatMap((entry) => {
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
    },
  }
}

export function playGame(
  request: GameRequest,
  options: PlayOptions = {},
): GameResult {
  const { masterSeed, config, gameIndex, versions } = request
  const { corpus } = config
  const gameId =
    options.branch?.gameId ??
    options.authored?.gameId ??
    opaqueId(masterSeed, corpus, 'game', gameIndex)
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
  const drawn = options.policyFor
    ? null
    : drawRoster(config.rosterMix, stream('roster'))
  const ratings = ratingsFor(
    config,
    stream('difficulty'),
    drawn?.rule ?? null,
    drawn?.side ?? 0,
  )
  const seats = SEATS.map((seat) => ({
    ...seat,
    policy:
      drawn?.policies[seat.seatIndex] ??
      (options.policyFor as (playerId: PlayerId) => Policy)(seat.playerId),
    policyStream: stream('policy', seat.seatIndex),
    waitStream: stream('wait', seat.seatIndex),
    memoryStream: stream('memory', seat.seatIndex),
    rating: ratings[seat.seatIndex],
    decisions: 0,
    ownEvents: [] as PolicyMemory['ownEvents'][number][],
    memory: emptyMemory(config.memoryConfigId, ratings[seat.seatIndex]),
  }))
  const timing = SEATS.map((seat) => stream('timing', seat.seatIndex))

  const dealWords =
    options.branch?.parent.init.randomWords ??
    options.authored?.randomWords ??
    stream('deal').words(DEAL_WORDS)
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
  const opening = publicEvents[0]
  for (const seat of seats) {
    const observation = getPlayerObservation(state, seat.playerId, now)
    const own = seat.ownEvents[0]
    seat.memory = applyBatch(
      seat.memory,
      {
        revision: 0,
        publicEvent: publicEvidence(
          0,
          opening.event as never,
          opening.cardCountChanges,
          0,
          contextFromView(opening.event as never, view.phase),
        ),
        privateEvents: own
          ? [privateEvidence(0, 0, own.event as never, 0)]
          : [],
      },
      factsFrom(observation, seat.seatIndex),
      memoryDraw(seat.memoryStream, 0),
      config.memory,
      seat.playerId,
    )
  }

  let pendingActorMemory: ReplayStep['actorMemory'] = null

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
      actorMemory: pendingActorMemory,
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
    const latest = publicEvents[publicEvents.length - 1]
    for (const seat of seats) {
      const observation = getPlayerObservation(state, seat.playerId, now)
      const privateIndex = seat.memory.nextPrivateIndex
      seat.memory = applyBatch(
        seat.memory,
        {
          revision: state.revision,
          publicEvent: publicEvidence(
            latest.eventIndex,
            latest.event as never,
            latest.cardCountChanges,
            seat.memory.requestCount +
              (latest.event.kind === 'request_resolved' ? 1 : 0),
            contextFromView(latest.event as never, view.phase),
          ),
          privateEvents:
            known && actor.kind === 'player' && actor.playerId === seat.playerId
              ? [
                  privateEvidence(
                    privateIndex,
                    state.revision,
                    known as never,
                    seat.memory.requestCount +
                      (latest.event.kind === 'request_resolved' ? 1 : 0),
                  ),
                ]
              : [],
        },
        factsFrom(
          observation.public.phase.kind === 'finished'
            ? { ...observation, ownHand: observation.ownHand }
            : observation,
          seat.seatIndex,
        ),
        memoryDraw(seat.memoryStream, state.revision),
        config.memory,
        seat.playerId,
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
    pendingActorMemory = null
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
      const seen = policyMemoryOf(
        seat.memory,
        view.revision,
        view.awardedSets.length,
      )
      const chosen = seat.policy.decide(
        Object.freeze({
          observation: deepFreeze(policyObservation(observation, atMs)),
          memory: deepFreeze(seen.memory),
          random: seat.policyStream.source(decision),
          rating: seat.rating,
          pacing: seen.pacing,
          confidenceHalfLife: config.memory.confidenceHalfLife,
          confidenceCap: config.memory.confidenceCap,
        }),
      )
      const snapshot = snapshotOf(seat.memory)
      const held = seat.waitStream.source(decision).int(1000) < waitChance
      if (chosen === null || held) {
        waits.push({
          seatId: playerId,
          disposition: 'WAIT',
          atMs,
          probability: chosen === null ? 1 : waitChance / 1000,
          memory: snapshot,
        })
        continue
      }
      pendingActorMemory = snapshot
      const branching =
        options.branch !== undefined &&
        steps.length === options.branch.stepIndex
      acted = {
        playerId,
        atMs,
        // Copied so a policy cannot keep a reference into the replay.
        action: structuredClone(
          branching ? options.branch.action : chosen.action,
        ),
        probability: branching
          ? null
          : chosen.probability === null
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
          memory: null,
        }
      })
    const envelope = {
      actionId: `a${steps.length}`,
      expectedPhaseId: state.phase.phaseId,
    }
    const turns = [...waits, ...rest]
    if (acted) {
      const { playerId, action } = acted
      const parentActor =
        options.branch?.parent.steps[options.branch.stepIndex]?.command.actor
      if (
        options.branch &&
        steps.length === options.branch.stepIndex &&
        parentActor?.kind === 'player' &&
        parentActor.playerId !== playerId
      ) {
        throw new Error('The branch actor does not match the parent decision')
      }
      const actor = { kind: 'player', playerId } as const
      apply(
        { ...envelope, actor, action },
        acted.atMs,
        acted.probability,
        turns,
      )
    } else {
      if (options.branch && steps.length === options.branch.stepIndex) {
        throw new Error('Cannot branch a deadline step')
      }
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
      dealGroupId:
        options.branch?.dealGroupId ??
        options.authored?.dealGroupId ??
        opaqueId(masterSeed, corpus, 'deal', gameIndex),
      provenance: options.branch
        ? 'branch'
        : (options.authored?.provenance ?? 'natural'),
      tags: [],
      roster: seats.map((seat, index) => ({
        seatId: SEAT_IDS[index],
        policyId: seat.policy.id,
        informationRegime: 'authorized',
        difficulty: seat.rating,
        memoryConfigId: config.memoryConfigId,
        capacity: capacityFor(seat.rating),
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
