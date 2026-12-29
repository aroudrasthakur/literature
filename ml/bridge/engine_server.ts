import { createHash } from 'node:crypto'
import readline from 'node:readline'
import {
  applyAction,
  getCurrentDeadline,
  getLegalActions,
  getPlayerObservation,
  initializeGame,
  isGameFinished,
  canonicalCardIds,
  RULESET,
  type Command,
  type GameState,
  type PlayerAction,
} from '../../packages/game-engine/src/index.ts'
import { LiveActorSession } from '../../packages/simulator/src/runner/live-actor.ts'

const SEATS = [
  { playerId: 'A1', teamId: 'A' as const, seatIndex: 0 },
  { playerId: 'B1', teamId: 'B' as const, seatIndex: 1 },
  { playerId: 'A2', teamId: 'A' as const, seatIndex: 2 },
  { playerId: 'B2', teamId: 'B' as const, seatIndex: 3 },
  { playerId: 'A3', teamId: 'A' as const, seatIndex: 4 },
  { playerId: 'B3', teamId: 'B' as const, seatIndex: 5 },
]
const PLAYER_IDS = SEATS.map((seat) => seat.playerId)
const CARD_ORDER = canonicalCardIds()

type BridgeState = {
  state: GameState
  nowMs: number
  seed: number
  transitions: number
  live: LiveActorSession
}

function masterSeedOf(seed: number): string {
  return createHash('sha256')
    .update(`literature-bridge/v1|${seed}`)
    .digest('hex')
}

let current: BridgeState | null = null
let gamesStarted = 0

function tapeFromSeed(seed: number, count: number): number[] {
  let value = seed >>> 0
  return Array.from({ length: count }, () => {
    value = (Math.imul(value, 1664525) + 1013904223) >>> 0
    return value
  })
}

function requireState(): BridgeState {
  if (!current) {
    throw new Error('environment is not reset')
  }
  return current
}

function eligibleSeats(state: GameState, nowMs: number): string[] {
  return PLAYER_IDS.filter(
    (playerId) => getLegalActions(state, playerId, nowMs).kind !== 'none',
  )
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
    eligibleSeats: eligibleSeats(bridge.state, bridge.nowMs),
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
    const init = initializeGame(
      { gameId, seats: SEATS },
      { nowMs: 0, randomWords: tapeFromSeed(seed, 256) },
    )
    if (!init.ok) {
      return { ok: false, error: init.error }
    }
    current = {
      state: init.state,
      nowMs: 0,
      seed,
      transitions: 0,
      live: new LiveActorSession({
        gameId,
        state: init.state,
        nowMs: 0,
        masterSeed: masterSeedOf(seed),
      }),
    }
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
    return { ok: true, actorInput: bridge.live.observe(seat) }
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
    return { ok: true, status: publicStatus(bridge) }
  }
  if (op === 'timer') {
    const command: Command = {
      actionId: `t${bridge.transitions}`,
      expectedPhaseId: bridge.state.phase.phaseId,
      actor: { kind: 'system' },
      action: { type: 'TIMER_EXPIRED' },
    }
    const result = applyAction(bridge.state, command, {
      nowMs: bridge.nowMs,
      randomWords: tapeFromSeed(bridge.seed + 999 + bridge.transitions, 16),
    })
    if (!result.ok) {
      return { ok: false, error: result.error }
    }
    const before = bridge.state
    bridge.state = result.state
    bridge.live.record(before, bridge.state, command, bridge.nowMs)
    bridge.transitions += 1
    return { ok: true, status: publicStatus(bridge) }
  }
  if (op === 'step') {
    const seat = String(message.seat)
    const action = message.action as PlayerAction
    const command: Command = {
      actionId: `s${bridge.transitions}`,
      expectedPhaseId: bridge.state.phase.phaseId,
      actor: { kind: 'player', playerId: seat },
      action,
    }
    const result = applyAction(bridge.state, command, {
      nowMs: bridge.nowMs,
      randomWords: tapeFromSeed(bridge.seed + bridge.transitions + 1, 16),
    })
    if (!result.ok) {
      return { ok: false, error: result.error }
    }
    const before = bridge.state
    bridge.state = result.state
    bridge.live.record(before, bridge.state, command, bridge.nowMs)
    bridge.transitions += 1
    return { ok: true, status: publicStatus(bridge) }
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
