import {
  cardsInSet,
  type CardId,
  type GameState,
  type PlayerId,
  type SetId,
} from '@literature/game-engine'
import { setIdOf } from '@literature/game-engine/client'

function handOf(state: GameState, playerId: PlayerId): readonly CardId[] {
  return state.hands.find((hand) => hand.playerId === playerId)?.cards ?? []
}

function teamOf(state: GameState, playerId: PlayerId): 'A' | 'B' | null {
  return state.seats.find((seat) => seat.playerId === playerId)?.teamId ?? null
}

function awardedSets(state: GameState): Set<SetId> {
  return new Set(state.awards.map((award) => award.setId))
}

export function requestLegalByRules(
  state: GameState,
  actorId: PlayerId,
  cardId: CardId,
  targetId: PlayerId,
  nowMs: number,
): boolean {
  if (state.phase.kind !== 'question') return false
  if (state.phase.activePlayerId !== actorId) return false
  if (nowMs >= state.phase.deadline.expiresAtMs) return false
  const actorHand = handOf(state, actorId)
  if (actorHand.includes(cardId)) return false
  const setId = setIdOf(cardId)
  if (awardedSets(state).has(setId)) return false
  if (!actorHand.some((held) => setIdOf(held) === setId)) return false
  if (teamOf(state, actorId) === teamOf(state, targetId)) return false
  if (handOf(state, targetId).length === 0) return false
  return true
}

export function assignmentLegalByRules(
  state: GameState,
  actorId: PlayerId,
  assignments: readonly { cardId: CardId; ownerId: PlayerId }[],
  nowMs: number,
): boolean {
  if (state.phase.kind !== 'assignment') return false
  if (state.phase.declarerId !== actorId) return false
  if (nowMs >= state.phase.deadline.expiresAtMs) return false
  const setCards = cardsInSet(state.phase.setId)
  if (assignments.length !== setCards.length) return false
  const seen = new Set<CardId>()
  const actorTeam = teamOf(state, actorId)
  for (const entry of assignments) {
    if (!setCards.includes(entry.cardId) || seen.has(entry.cardId)) return false
    seen.add(entry.cardId)
    if (teamOf(state, entry.ownerId) !== actorTeam) return false
    const heldByDeclarer = handOf(state, actorId).includes(entry.cardId)
    if (heldByDeclarer && entry.ownerId !== actorId) return false
    if (!heldByDeclarer && entry.ownerId === actorId) return false
    if (handOf(state, entry.ownerId).length === 0) return false
  }
  return seen.size === setCards.length
}

export function voteLegalByRules(
  state: GameState,
  actorId: PlayerId,
  candidateId: PlayerId,
  nowMs: number,
): boolean {
  if (state.phase.kind !== 'turn_vote' && state.phase.kind !== 'endgame_vote') {
    return false
  }
  if (nowMs >= state.phase.vote.deadline.expiresAtMs) return false
  if (state.phase.vote.ballots.some((ballot) => ballot.voterId === actorId)) {
    return false
  }
  const actorTeam = teamOf(state, actorId)
  if (state.phase.kind === 'turn_vote') {
    if (actorTeam !== state.phase.votingTeamId) return false
    return (
      teamOf(state, candidateId) === state.phase.votingTeamId &&
      handOf(state, candidateId).length > 0
    )
  }
  if (actorTeam !== state.phase.remainingTeamId) return false
  return state.phase.volunteers.includes(candidateId)
}

export function teammateLegalByRules(
  state: GameState,
  actorId: PlayerId,
  teammateId: PlayerId,
  nowMs: number,
): boolean {
  if (state.phase.kind !== 'teammate_selection') return false
  if (state.phase.outgoingPlayerId !== actorId) return false
  if (nowMs >= state.phase.deadline.expiresAtMs) return false
  if (teamOf(state, actorId) !== teamOf(state, teammateId)) return false
  if (actorId === teammateId) return false
  return handOf(state, teammateId).length > 0
}

export function selectSetLegalByRules(
  state: GameState,
  actorId: PlayerId,
  setId: SetId,
  nowMs: number,
): boolean {
  if (state.phase.kind !== 'set_selection') return false
  if (state.phase.declarerId !== actorId) return false
  if (nowMs >= state.phase.deadline.expiresAtMs) return false
  if (awardedSets(state).has(setId)) return false
  return handOf(state, actorId).some((cardId) => setIdOf(cardId) === setId)
}
