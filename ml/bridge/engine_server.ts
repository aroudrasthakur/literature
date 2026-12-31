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
import { scriptedAction, scriptedSeat } from './scripted.ts'
import type { ScriptedSeat } from './scripted.ts'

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
  /** Who made the last transition, and how. The clock has no seat. */
  last: { readonly seat: string | null; readonly action: string } | null
  /** Seats that can act, soonest first. */
  ready: { readonly playerId: string; readonly atMs: number }[]
  /** Seats that a generator policy plays, for `open` and `play`. */
  scripts: (ScriptedSeat | null)[]
  /** Accepted transitions at which `open` and `play` stop. */
  limit: number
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

/** Independent games by environment. A single game uses environment 0. */
const games = new Map<number, BridgeState>()
let gamesStarted = 0

function environmentOf(message: Record<string, unknown>): number {
  const env = message.env ?? 0
  if (typeof env !== 'number' || !Number.isInteger(env) || env < 0) {
    throw new Error('env must be a whole number')
  }
  return env
}

function requireState(env: number): BridgeState {
  const bridge = games.get(env)
  if (!bridge) {
    throw new Error('environment is not reset')
  }
  return bridge
}

/**
 * Finds who acts next and moves the clock to that moment, with the thinking
 * times and tie-breaks that the dataset generator uses.
 */
function scheduleNext(bridge: BridgeState): void {
  bridge.ready = []
  const deadline = getCurrentDeadline(bridge.state)
  if (!deadline) return
  bridge.ready = scheduleSeats({
    view: getPublicState(bridge.state),
    nowMs: bridge.nowMs,
    deadlineMs: deadline.expiresAtMs,
    config: SCHEDULE,
    timing: bridge.timing,
    order: bridge.order,
  }).flatMap(({ playerId, atMs }) =>
    atMs !== null &&
    hasLegalAction(getLegalActions(bridge.state, playerId, atMs))
      ? [{ playerId, atMs }]
      : [],
  )
  bridge.nowMs = bridge.ready[0]?.atMs ?? bridge.nowMs
}

function apply(bridge: BridgeState, command: Command) {
  const result = applyAction(bridge.state, command, {
    nowMs: bridge.nowMs,
    randomWords: bridge.fallback.words(TRANSITION_WORDS, bridge.state.revision),
  })
  if (!result.ok) {
    return { ok: false as const, error: result.error }
  }
  const before = bridge.state
  bridge.state = result.state
  bridge.live.record(before, bridge.state, command, bridge.nowMs)
  bridge.transitions += 1
  if (command.actor.kind === 'system') bridge.timeouts += 1
  bridge.last = {
    seat: command.actor.kind === 'player' ? command.actor.playerId : null,
    action: command.action.type,
  }
  scheduleNext(bridge)
  return { ok: true as const }
}

function withStatus(bridge: BridgeState, result: ReturnType<typeof apply>) {
  return result.ok ? { ok: true, status: publicStatus(bridge) } : result
}

function applyTimer(bridge: BridgeState) {
  return apply(bridge, {
    actionId: `t${bridge.transitions}`,
    expectedPhaseId: bridge.state.phase.phaseId,
    actor: { kind: 'system' },
    action: { type: 'TIMER_EXPIRED' },
  })
}

function applyMove(bridge: BridgeState, seat: string, action: PlayerAction) {
  return apply(bridge, {
    actionId: `s${bridge.transitions}`,
    expectedPhaseId: bridge.state.phase.phaseId,
    actor: { kind: 'player', playerId: seat },
    action,
  })
}

/** Ends the stage of a game in which nobody acts any more. */
function skipToDeadline(bridge: BridgeState): boolean {
  const deadline = getCurrentDeadline(bridge.state)
  if (!deadline) return false
  bridge.nowMs = deadline.expiresAtMs
  bridge.ready = []
  return true
}

/** What each seat still remembers, as its actor input counts it. */
function memorySizes(bridge: BridgeState) {
  // The session keeps this private, and its file is hashed into every dataset.
  return bridge.live['seats'].map(({ rating, memory, events }) => {
    if (rating === 100) {
      return { public: bridge.transitions + 1, private: events.length }
    }
    const kept = memory.entries.filter(({ channel }) => channel === 'public')
    return {
      public: kept.length,
      private: memory.entries.length - kept.length,
    }
  })
}

/**
 * Plays on until a seat without a script has to act, the game ends or the limit
 * is reached. Returns every transition on the way, and what the next seat sees.
 */
function advance(bridge: BridgeState, first: unknown[]) {
  const transitions = first
  const accept = (result: ReturnType<typeof apply>) => {
    if (!result.ok) {
      throw new Error(`rejected: ${JSON.stringify(result.error)}`)
    }
    transitions.push(transitionStatus(bridge))
  }
  while (!isGameFinished(bridge.state) && bridge.transitions < bridge.limit) {
    const next = bridge.ready[0]
    if (!next) {
      if (!skipToDeadline(bridge)) {
        throw new Error('the game stalled without an actor or a deadline')
      }
      accept(applyTimer(bridge))
      continue
    }
    const index = PLAYER_IDS.indexOf(next.playerId)
    const script = bridge.scripts[index]
    if (!script) {
      return {
        transitions,
        next: {
          seat: next.playerId,
          nowMs: bridge.nowMs,
          actorInput: bridge.live.observe(next.playerId, bridge.nowMs),
          critic: criticPayload(bridge.state, next.playerId),
        },
      }
    }
    const action = scriptedAction(
      script,
      bridge.state,
      next.playerId,
      bridge.nowMs,
      bridge.live['seats'][index].memory,
    )
    if (action === null) {
      // This seat waits, so the turn goes to whoever is ready after it.
      bridge.ready.shift()
      bridge.nowMs = bridge.ready[0]?.atMs ?? bridge.nowMs
      continue
    }
    accept(applyMove(bridge, next.playerId, action))
  }
  return { transitions, next: null, ...boundary(bridge) }
}

/** What the trainer needs where a game stops. */
function boundary(bridge: BridgeState) {
  return {
    memory: memorySizes(bridge),
    critics: isGameFinished(bridge.state)
      ? []
      : PLAYER_IDS.map((seat) => criticPayload(bridge.state, seat)),
  }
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

function transitionStatus(bridge: BridgeState) {
  const view = getPublicState(bridge.state)
  return {
    gameId: bridge.state.gameId,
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
    last: bridge.last,
    latestRequest: view.latestRequest,
    currentPublicEvent: view.currentPublicEvent,
    scores: view.scores,
  }
}

function publicStatus(bridge: BridgeState) {
  return {
    ...transitionStatus(bridge),
    revision: bridge.state.revision,
    phaseId: bridge.state.phase.phaseId,
    eligibleSeats: bridge.ready.map(({ playerId }) => playerId),
    deadline: getCurrentDeadline(bridge.state),
    rulesetId: RULESET.id,
    rulesetVersion: RULESET.version,
  }
}

type Message = Record<string, unknown>

/** One failing request does not stop the others, and each answer names its game. */
function handleBatch(message: Message) {
  if (!Array.isArray(message.requests)) {
    throw new Error('a batch needs a list of requests')
  }
  const responses = (message.requests as Message[]).map((request) => {
    try {
      if (request.op === 'batch') throw new Error('batches cannot be nested')
      return { ...handle(request), env: request.env }
    } catch (error) {
      return { ...failure(error), env: request.env }
    }
  })
  return { ok: true, responses }
}

function failure(error: unknown) {
  const text = error instanceof Error ? error.message : 'bridge failure'
  return { ok: false, error: { code: 'BRIDGE', message: text } }
}

function handle(message: Message): Message {
  const op = message.op
  const env = environmentOf(message)
  if (op === 'reset' || op === 'open') {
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
    const scripts = (message.scripts ?? []) as unknown[]
    const limit = Number(message.limit ?? Infinity)
    if (!Array.isArray(scripts) || !(limit >= 1)) {
      throw new Error('scripts must be a list and limit a positive number')
    }
    const bridge: BridgeState = {
      state: init.state,
      nowMs: 0,
      transitions: 0,
      timeouts: 0,
      last: null,
      ready: [],
      scripts: SEATS.map(({ seatIndex }) =>
        scriptedSeat(scripts[seatIndex], () => stream('policy', seatIndex)),
      ),
      limit,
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
    games.set(env, bridge)
    scheduleNext(bridge)
    return op === 'open'
      ? { ok: true, ...advance(bridge, []) }
      : { ok: true, status: publicStatus(bridge) }
  }
  if (op === 'close') {
    games.delete(env)
    return { ok: true }
  }
  const bridge = requireState(env)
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
    if (!skipToDeadline(bridge)) {
      return { ok: false, error: { code: 'NO_DEADLINE' } }
    }
    return { ok: true, status: publicStatus(bridge) }
  }
  if (op === 'timer') {
    return withStatus(bridge, applyTimer(bridge))
  }
  if (op === 'step') {
    const action = message.action as PlayerAction
    return withStatus(bridge, applyMove(bridge, String(message.seat), action))
  }
  if (op === 'play') {
    const seat = String(message.seat)
    // Only the seat whose decision was handed out may act.
    if (bridge.ready[0]?.playerId !== seat) {
      return { ok: false, error: { code: 'NOT_NEXT' } }
    }
    const result = applyMove(bridge, seat, message.action as PlayerAction)
    if (!result.ok) return result
    return { ok: true, ...advance(bridge, [transitionStatus(bridge)]) }
  }
  if (op === 'boundary') {
    return { ok: true, ...boundary(bridge) }
  }
  return { ok: false, error: { code: 'UNKNOWN_OP' } }
}

const reader = readline.createInterface({ input: process.stdin })
reader.on('line', (line) => {
  try {
    const message = JSON.parse(line) as Message
    const answer =
      message.op === 'batch' ? handleBatch(message) : handle(message)
    process.stdout.write(`${JSON.stringify(answer)}\n`)
  } catch (error) {
    process.stdout.write(`${JSON.stringify(failure(error))}\n`)
  }
})
