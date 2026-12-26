import { canonicalCardIds, sortCardIds } from '../../src/catalog.ts'
import { RULESET } from '../../src/ruleset.ts'
import { validateInvariants } from '../../src/invariants.ts'
import type {
  CardId,
  GamePhase,
  GameState,
  PlayerId,
  SetAward,
} from '../../src/types.ts'
import { SEATS } from './harness.ts'

export function dealHands(
  assignment: Readonly<Record<PlayerId, readonly CardId[]>>,
): GameState['hands'] {
  return SEATS.map((seat) => ({
    playerId: seat.playerId,
    cards: sortCardIds(assignment[seat.playerId] ?? []),
  }))
}

export function buildState(options: {
  hands: Readonly<Record<PlayerId, readonly CardId[]>>
  phase: GamePhase
  awards?: readonly SetAward[]
  revision?: number
  nowMs?: number
}): GameState {
  const state: GameState = {
    gameId: 'fixture',
    rulesetId: RULESET.id,
    revision: options.revision ?? 4,
    lastAcceptedAtMs: options.nowMs ?? 5_000,
    seats: SEATS.map((seat) => ({ ...seat })),
    hands: dealHands(options.hands),
    awards: options.awards ? options.awards.map((award) => ({ ...award })) : [],
    latestRequest: null,
    currentPublicEvent: null,
    phase: options.phase,
  }
  const violations = validateInvariants(state)
  if (violations.length > 0) {
    throw new Error(
      `invalid fixture: ${violations.map((item) => `${item.code}:${item.detail}`).join('; ')}`,
    )
  }
  const owned = state.hands.flatMap((hand) => hand.cards)
  const awardedCards = state.awards.flatMap((award) => {
    void award
    return []
  })
  void owned
  void awardedCards
  void canonicalCardIds
  return state
}

export function partition(
  owners: Readonly<Record<CardId, PlayerId>>,
): Record<PlayerId, CardId[]> {
  const hands: Record<PlayerId, CardId[]> = {
    A1: [],
    B1: [],
    A2: [],
    B2: [],
    A3: [],
    B3: [],
  }
  for (const [cardId, playerId] of Object.entries(owners) as [
    CardId,
    PlayerId,
  ][]) {
    hands[playerId].push(cardId)
  }
  return hands
}
