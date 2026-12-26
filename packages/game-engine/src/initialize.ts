import { canonicalCardIds, sortCardIds } from './catalog.ts'
import { selectPublicEvent } from './events.ts'
import { validateInvariants } from './invariants.ts'
import { RandomTape, shuffleDeck, validateRandomTape } from './randomness.ts'
import { RULESET } from './ruleset.ts'
import { deadlineFrom, isGameTime } from './time.ts'
import type {
  DomainEvent,
  EngineErrorCode,
  GameState,
  InitializeGameInput,
  PlayerHand,
  Seat,
  TransitionResult,
  TrustedContext,
} from './types.ts'

function fail(code: EngineErrorCode): TransitionResult {
  return { ok: false, error: { code } }
}

function validSeats(seats: readonly Seat[]): boolean {
  if (seats.length !== RULESET.playerCount) return false
  const players = new Set<string>()
  const indexes = new Set<number>()
  let teamA = 0
  let teamB = 0
  for (const seat of seats) {
    if (typeof seat.playerId !== 'string' || seat.playerId.length === 0) {
      return false
    }
    if (seat.teamId !== 'A' && seat.teamId !== 'B') return false
    if (
      !Number.isInteger(seat.seatIndex) ||
      seat.seatIndex < 0 ||
      seat.seatIndex > 5
    ) {
      return false
    }
    if (players.has(seat.playerId) || indexes.has(seat.seatIndex)) return false
    players.add(seat.playerId)
    indexes.add(seat.seatIndex)
    if (seat.teamId === 'A') teamA += 1
    else teamB += 1
  }
  if (teamA !== 3 || teamB !== 3 || indexes.size !== 6) return false
  const ordered = seats.slice().sort((a, b) => a.seatIndex - b.seatIndex)
  for (let index = 1; index < ordered.length; index += 1) {
    if (ordered[index].teamId === ordered[index - 1].teamId) return false
  }
  return true
}

export function initializeGame(
  input: InitializeGameInput,
  ctx: TrustedContext,
): TransitionResult {
  if (
    typeof input !== 'object' ||
    input === null ||
    typeof input.gameId !== 'string' ||
    input.gameId.length === 0 ||
    !Array.isArray(input.seats)
  ) {
    return fail('INVALID_INPUT')
  }
  if (!validSeats(input.seats)) {
    return fail('INVALID_INITIALIZATION')
  }
  if (!isGameTime(ctx?.nowMs) || !Array.isArray(ctx?.randomWords)) {
    return fail('INVALID_TIME')
  }
  if (!validateRandomTape(ctx.randomWords)) {
    return fail('INVALID_INPUT')
  }

  const tape = new RandomTape(ctx.randomWords)
  const shuffled = shuffleDeck(canonicalCardIds(), tape)
  if (shuffled === null) {
    return fail('RANDOMNESS_EXHAUSTED')
  }
  const starterIndex = tape.draw(RULESET.playerCount)
  if (starterIndex === null) {
    return fail('RANDOMNESS_EXHAUSTED')
  }

  const seats = input.seats
    .slice()
    .sort((left, right) => left.seatIndex - right.seatIndex)
    .map((seat) => ({
      playerId: seat.playerId,
      teamId: seat.teamId,
      seatIndex: seat.seatIndex,
    }))

  const dealt: string[][] = seats.map(() => [])
  for (let round = 0; round < RULESET.cardsPerPlayer; round += 1) {
    for (let seat = 0; seat < RULESET.playerCount; seat += 1) {
      dealt[seat].push(shuffled[round * RULESET.playerCount + seat])
    }
  }
  const hands: PlayerHand[] = seats.map((seat, index) => ({
    playerId: seat.playerId,
    cards: sortCardIds(dealt[index] as PlayerHand['cards']),
  }))

  const startingPlayerId = seats[starterIndex].playerId
  const deadline = deadlineFrom(ctx.nowMs, RULESET.questionMs)
  const events: DomainEvent[] = [
    {
      type: 'GAME_INITIALIZED',
      gameId: input.gameId,
      startingPlayerId,
      seats,
    },
    {
      type: 'TURN_STARTED',
      activePlayerId: startingPlayerId,
      deadline,
    },
  ]
  const state: GameState = {
    gameId: input.gameId,
    rulesetId: RULESET.id,
    revision: 0,
    lastAcceptedAtMs: ctx.nowMs,
    seats,
    hands,
    awards: [],
    latestRequest: null,
    currentPublicEvent: selectPublicEvent(events),
    phase: {
      kind: 'question',
      phaseId: 0,
      activePlayerId: startingPlayerId,
      deadline,
    },
  }
  if (validateInvariants(state).length > 0) {
    return fail('INVARIANT_VIOLATION')
  }
  return {
    ok: true,
    state,
    events,
    randomWordsConsumed: tape.consumed(),
  }
}
