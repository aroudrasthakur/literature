import {
  applyAction,
  initializeGame,
  validateInvariants,
} from '../../src/index.ts'
import type {
  CardId,
  Command,
  GameState,
  PlayerAction,
  Seat,
  TransitionResult,
} from '../../src/types.ts'

export const SEATS: readonly Seat[] = [
  { playerId: 'A1', teamId: 'A', seatIndex: 0 },
  { playerId: 'B1', teamId: 'B', seatIndex: 1 },
  { playerId: 'A2', teamId: 'A', seatIndex: 2 },
  { playerId: 'B2', teamId: 'B', seatIndex: 3 },
  { playerId: 'A3', teamId: 'A', seatIndex: 4 },
  { playerId: 'B3', teamId: 'B', seatIndex: 5 },
]

export function words(count: number, start = 1): number[] {
  return Array.from({ length: count }, (_, index) => (start + index * 17) >>> 0)
}

export function startGame(
  tape: readonly number[] = words(80),
  nowMs = 1_000,
): GameState {
  const result = initializeGame(
    { gameId: 'game-1', seats: SEATS },
    { nowMs, randomWords: tape },
  )
  if (!result.ok) {
    throw new Error(`init failed: ${result.error.code}`)
  }
  expectInvariants(result.state)
  return result.state
}

export function expectInvariants(state: GameState): void {
  const violations = validateInvariants(state)
  if (violations.length > 0) {
    throw new Error(violations.map((item) => item.code).join(','))
  }
}

export function playerCommand(
  state: GameState,
  playerId: string,
  action: PlayerAction,
  actionId = 'act',
): Command {
  return {
    actionId,
    expectedPhaseId: state.phase.phaseId,
    actor: { kind: 'player', playerId },
    action,
  }
}

export function timeoutCommand(
  state: GameState,
  actionId = 'timeout',
): Command {
  return {
    actionId,
    expectedPhaseId: state.phase.phaseId,
    actor: { kind: 'system' },
    action: { type: 'TIMER_EXPIRED' },
  }
}

export function apply(
  state: GameState,
  command: Command,
  nowMs: number,
  tape: readonly number[] = [],
): TransitionResult {
  return applyAction(state, command, { nowMs, randomWords: tape })
}

export function mustApply(
  state: GameState,
  command: Command,
  nowMs: number,
  tape: readonly number[] = [],
): GameState {
  const before = JSON.stringify(state)
  const result = apply(state, command, nowMs, tape)
  if (!result.ok) {
    throw new Error(`apply failed: ${result.error.code}`)
  }
  if (JSON.stringify(state) !== before) {
    throw new Error('apply mutated the previous state')
  }
  expectInvariants(result.state)
  return result.state
}

export function handOf(state: GameState, playerId: string): readonly CardId[] {
  return state.hands.find((hand) => hand.playerId === playerId)?.cards ?? []
}

export function activePlayer(state: GameState): string {
  if (state.phase.kind !== 'question') {
    throw new Error('not a question phase')
  }
  return state.phase.activePlayerId
}

export function teamOf(state: GameState, playerId: string): 'A' | 'B' {
  const seat = state.seats.find((entry) => entry.playerId === playerId)
  if (!seat) throw new Error('missing seat')
  return seat.teamId
}

export function legalRequest(state: GameState): {
  cardId: CardId
  targetId: string
} {
  const actor = activePlayer(state)
  const hand = handOf(state, actor)
  const opponents = state.seats.filter(
    (seat) => seat.teamId !== teamOf(state, actor),
  )
  for (const held of hand) {
    const setCards = cardsOfSet(held)
    for (const cardId of setCards) {
      if (hand.includes(cardId)) continue
      for (const opponent of opponents) {
        if (handOf(state, opponent.playerId).length === 0) continue
        return { cardId, targetId: opponent.playerId }
      }
    }
  }
  throw new Error('no legal request')
}

function cardsOfSet(cardId: CardId): CardId[] {
  const sets: CardId[][] = [
    ['S:2', 'S:3', 'S:4', 'S:5', 'S:6', 'S:7'],
    ['C:2', 'C:3', 'C:4', 'C:5', 'C:6', 'C:7'],
    ['H:2', 'H:3', 'H:4', 'H:5', 'H:6', 'H:7'],
    ['D:2', 'D:3', 'D:4', 'D:5', 'D:6', 'D:7'],
    ['S:9', 'S:10', 'S:J', 'S:Q', 'S:K', 'S:A'],
    ['C:9', 'C:10', 'C:J', 'C:Q', 'C:K', 'C:A'],
    ['H:9', 'H:10', 'H:J', 'H:Q', 'H:K', 'H:A'],
    ['D:9', 'D:10', 'D:J', 'D:Q', 'D:K', 'D:A'],
    ['C:8', 'H:8', 'D:8', 'S:8', 'JOKER:RED', 'JOKER:BLACK'],
  ]
  const found = sets.find((set) => set.includes(cardId))
  if (!found) throw new Error('unknown card')
  return found
}

export function deepFreeze<T>(value: T): T {
  if (value && typeof value === 'object') {
    Object.freeze(value)
    for (const nested of Object.values(value)) {
      deepFreeze(nested)
    }
  }
  return value
}
