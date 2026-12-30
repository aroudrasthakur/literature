import { createHash } from 'node:crypto'
import readline from 'node:readline'
import {
  applyAction,
  getCurrentDeadline,
  getLegalActions,
  getPlayerObservation,
  getPublicState,
  initializeGame,
  isGameFinished,
  canonicalCardIds,
  RULESET,
  type Command,
  type GameState,
  type PlayerAction,
} from '../../packages/game-engine/src/index.ts'
import { hasLegalAction } from '../../packages/simulator/src/agents/legal.ts'
import { createStream } from '../../packages/simulator/src/rng/streams.ts'
import type {
  RandomStream,
  StreamName,
} from '../../packages/simulator/src/rng/streams.ts'
import { scheduleSeats } from '../../packages/simulator/src/runner/clock.ts'
import { DEFAULT_CONFIG } from '../../packages/simulator/src/runner/config.ts'
import { LiveActorSession } from '../../packages/simulator/src/runner/live-actor.ts'

const SEATS = [
  { playerId: 'A1', teamId: 'A' as const, seatIndex: 0 as const },
  { playerId: 'B1', teamId: 'B' as const, seatIndex: 1 as const },
  { playerId: 'A2', teamId: 'A' as const, seatIndex: 2 as const },
  { playerId: 'B2', teamId: 'B' as const, seatIndex: 3 as const },
  { playerId: 'A3', teamId: 'A' as const, seatIndex: 4 as const },
  { playerId: 'B3', teamId: 'B' as const, seatIndex: 5 as const },
]
const PLAYER_IDS = SEATS.map((seat) => seat.playerId)
const CARD_ORDER = canonicalCardIds()

type BridgeState = {
  state: GameState
  nowMs: number
  transitions: number
  /** Stages that ended because nobody could act before the deadline. */
  timeouts: number
  /** Seats that can act, soonest first. */
  eligible: string[]
  fallback: RandomStream
  timing: RandomStream[]
  order: RandomStream
  live: LiveActorSession
}

const DEAL_WORDS = 256
const TRANSITION_WORDS = 16
// Every seat acts in time. A stage only expires when no seat has an action.
const SCHEDULE = {
  thinkingTimeMs: DEFAULT_CONFIG.thinkingTimeMs,
  overrunPerMille: 0,
}

function masterSeedOf(seed: number): string {
  return createHash('sha256')
    .update(`literature-bridge/v1|${seed}`)
    .digest('hex')
}

let current: BridgeState | null = null
let gamesStarted = 0

function requireState(): BridgeState {
  if (!current) {
    throw new Error('environment is not reset')
  }
  return current
}

/**
 * Finds who acts next and moves the clock to that moment, with the thinking
 * times and tie-breaks that the dataset generator uses.
 */
function scheduleNext(bridge: BridgeState): void {
  bridge.eligible = []
  const deadline = getCurrentDeadline(bridge.state)
  if (!deadline) return
  const ready = scheduleSeats({
    view: getPublicState(bridge.state),
    nowMs: bridge.nowMs,
    deadlineMs: deadline.expiresAtMs,
    config: SCHEDULE,
    timing: bridge.timing,
    order: bridge.order,
  }).filter(
    ({ playerId, atMs }) =>
      atMs !== null &&
      hasLegalAction(getLegalActions(bridge.state, playerId, atMs)),
  )
  bridge.eligible = ready.map(({ playerId }) => playerId)
  bridge.nowMs = ready[0]?.atMs ?? bridge.nowMs
}

function apply(bridge: BridgeState, command: Command) {
  const result = applyAction(bridge.state, command, {
    nowMs: bridge.nowMs,
    randomWords: bridge.fallback.words(TRANSITION_WORDS, bridge.state.revision),
  })
  if (!result.ok) {
    return { ok: false, error: result.error }
  }
  const before = bridge.state
  bridge.state = result.state
  bridge.live.record(before, bridge.state, command, bridge.nowMs)
  bridge.transitions += 1
  if (command.actor.kind === 'system') bridge.timeouts += 1
  scheduleNext(bridge)
  return { ok: true, status: publicStatus(bridge) }
}

function ratingsOf(value: unknown): number[] | undefined {
  if (value === undefined) return undefined
  const valid =
    Array.isArray(value) &&
    value.length === SEATS.length &&
    value.every(
      (rating) => Number.isInteger(rating) && rating >= 0 && rating <= 100,
    )
  if (!valid) throw new Error('ratings must be six whole numbers from 0 to 100')
  return value as number[]
}

function criticPayload(state: GameState, seat: string) {
  const hands = PLAYER_IDS.map((playerId) => {
    const hand = state.hands.find((entry) => entry.playerId === playerId)
    return hand ? [...hand.cards] : []
  })
  const owners = CARD_ORDER.map((cardId) => {
    const owner = state.hands.find((hand) =>
      hand.cards.includes(cardId as never),
    )
    return owner ? PLAYER_IDS.indexOf(owner.playerId) : -1
  })
  const scores = {
    A: state.awards.filter((award) => award.winningTeamId === 'A').length,
    B: state.awards.filter((award) => award.winningTeamId === 'B').length,
  }
  return {
    actingSeat: seat,
    phaseKind: state.phase.kind,
    scores: [scores.A, scores.B],
    cardCounts: hands.map((hand) => hand.length),
    hands,
    trueOwners: owners,
  }
}

function publicStatus(bridge: BridgeState) {
  const view = getPublicState(bridge.state)
  const deadline = getCurrentDeadline(bridge.state)
  return {
    gameId: bridge.state.gameId,
    revision: bridge.state.revision,
    phaseId: bridge.state.phase.phaseId,
    phaseKind: bridge.state.phase.kind,
    nowMs: bridge.nowMs,
    transitions: bridge.transitions,
    finished: isGameFinished(bridge.state),
    winningTeamId:
      bridge.state.phase.kind === 'finished'
        ? bridge.state.phase.winningTeamId
        : null,
    awardedSets: bridge.state.awards.map((award) => ({
      setId: award.setId,
      winningTeamId: award.winningTeamId,
    })),
    timeouts: bridge.timeouts,
    latestRequest: view.latestRequest,
    currentPublicEvent: view.currentPublicEvent,
    scores: view.scores,
    eligibleSeats: bridge.eligible,
    deadline,
    rulesetId: RULESET.id,
    rulesetVersion: RULESET.version,
  }
}

function handle(message: Record<string, unknown>) {
  const op = message.op
  if (op === 'reset') {
    const seed = Number(message.seed ?? 1)
    // The ID is part of every seat's observation, so it must not hold the seed.
    gamesStarted += 1
    const gameId = String(message.gameId ?? `train-game-${gamesStarted}`)
    const masterSeed = masterSeedOf(seed)
    const stream = (name: StreamName, seat?: number) =>
      createStream({
        masterSeed,
        corpus: 'live',
        scope: 'game',
        index: 0,
        stream: name,
        seat,
      })
    const init = initializeGame(
      { gameId, seats: SEATS },
      { nowMs: 0, randomWords: stream('deal').words(DEAL_WORDS) },
    )
    if (!init.ok) {
      return { ok: false, error: init.error }
    }
    current = {
      state: init.state,
      nowMs: 0,
      transitions: 0,
      timeouts: 0,
      eligible: [],
      fallback: stream('fallback'),
      timing: SEATS.map((entry) => stream('timing', entry.seatIndex)),
      order: stream('order'),
      live: new LiveActorSession({
        gameId,
        state: init.state,
        nowMs: 0,
        masterSeed,
        ratings: ratingsOf(message.ratings),
      }),
    }
    scheduleNext(current)
    return { ok: true, status: publicStatus(current) }
  }
  const bridge = requireState()
  if (op === 'status') {
    return { ok: true, status: publicStatus(bridge) }
  }
  if (op === 'observe') {
    const seat = String(message.seat)
    return {
      ok: true,
      observation: getPlayerObservation(bridge.state, seat, bridge.nowMs),
    }
  }
  if (op === 'actor_input') {
    const seat = String(message.seat)
    return { ok: true, actorInput: bridge.live.observe(seat, bridge.nowMs) }
  }
  if (op === 'legal') {
    const seat = String(message.seat)
    return {
      ok: true,
      legalActions: getLegalActions(bridge.state, seat, bridge.nowMs),
    }
  }
  if (op === 'critic') {
    const seat = String(message.seat)
    return { ok: true, critic: criticPayload(bridge.state, seat) }
  }
  if (op === 'advance_clock') {
    const deadline = getCurrentDeadline(bridge.state)
    if (!deadline) {
      return { ok: false, error: { code: 'NO_DEADLINE' } }
    }
    bridge.nowMs = deadline.expiresAtMs
    bridge.eligible = []
    return { ok: true, status: publicStatus(bridge) }
  }
  if (op === 'timer') {
    return apply(bridge, {
      actionId: `t${bridge.transitions}`,
      expectedPhaseId: bridge.state.phase.phaseId,
      actor: { kind: 'system' },
      action: { type: 'TIMER_EXPIRED' },
    })
  }
  if (op === 'step') {
    return apply(bridge, {
      actionId: `s${bridge.transitions}`,
      expectedPhaseId: bridge.state.phase.phaseId,
      actor: { kind: 'player', playerId: String(message.seat) },
      action: message.action as PlayerAction,
    })
  }
  if (op === 'close') {
    current = null
    return { ok: true }
  }
  return { ok: false, error: { code: 'UNKNOWN_OP' } }
}

const reader = readline.createInterface({ input: process.stdin })
reader.on('line', (line) => {
  try {
    const message = JSON.parse(line) as Record<string, unknown>
    process.stdout.write(`${JSON.stringify(handle(message))}\n`)
  } catch (error) {
    const text = error instanceof Error ? error.message : 'bridge failure'
    process.stdout.write(
      `${JSON.stringify({ ok: false, error: { code: 'BRIDGE', message: text } })}\n`,
    )
  }
})
