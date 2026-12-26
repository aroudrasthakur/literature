import { cardsInSet, isCardId, setIdOf } from './catalog.ts'
import type {
  CardId,
  Deadline,
  GamePhase,
  GameState,
  Millis,
  PlayerHand,
  PlayerId,
  Seat,
  SetId,
  TeamId,
} from './types.ts'

export function seatOf(state: GameState, playerId: PlayerId): Seat | undefined {
  return state.seats.find((seat) => seat.playerId === playerId)
}

export function handOf(
  state: GameState,
  playerId: PlayerId,
): PlayerHand | undefined {
  return state.hands.find((hand) => hand.playerId === playerId)
}

export function cardsOf(
  state: GameState,
  playerId: PlayerId,
): readonly CardId[] {
  return handOf(state, playerId)?.cards ?? []
}

export function cardCount(state: GameState, playerId: PlayerId): number {
  return cardsOf(state, playerId).length
}

export function teamOf(
  state: GameState,
  playerId: PlayerId,
): TeamId | undefined {
  return seatOf(state, playerId)?.teamId
}

export function playersOnTeam(
  state: GameState,
  teamId: TeamId,
): readonly PlayerId[] {
  return state.seats
    .filter((seat) => seat.teamId === teamId)
    .slice()
    .sort((left, right) => left.seatIndex - right.seatIndex)
    .map((seat) => seat.playerId)
}

export function opposingTeam(teamId: TeamId): TeamId {
  return teamId === 'A' ? 'B' : 'A'
}

export function teamCardCount(state: GameState, teamId: TeamId): number {
  return playersOnTeam(state, teamId).reduce(
    (total, playerId) => total + cardCount(state, playerId),
    0,
  )
}

export function scoreOf(state: GameState, teamId: TeamId): number {
  return state.awards.filter((award) => award.winningTeamId === teamId).length
}

export function scoresOf(state: GameState): Readonly<Record<TeamId, number>> {
  return { A: scoreOf(state, 'A'), B: scoreOf(state, 'B') }
}

export function isSetResolved(state: GameState, setId: SetId): boolean {
  return state.awards.some((award) => award.setId === setId)
}

export function ownerOf(
  state: GameState,
  cardId: CardId,
): PlayerId | undefined {
  return state.hands.find((hand) => hand.cards.includes(cardId))?.playerId
}

export function holdsCard(
  state: GameState,
  playerId: PlayerId,
  cardId: CardId,
): boolean {
  return cardsOf(state, playerId).includes(cardId)
}

export function holdsSetCard(
  state: GameState,
  playerId: PlayerId,
  setId: SetId,
): boolean {
  const owned = new Set(cardsOf(state, playerId))
  return cardsInSet(setId).some((cardId) => owned.has(cardId))
}

export function unresolvedSetIds(state: GameState): readonly SetId[] {
  const awarded = new Set(state.awards.map((award) => award.setId))
  return ([1, 2, 3, 4, 5, 6, 7, 8, 9] as const).filter(
    (setId) => !awarded.has(setId),
  )
}

export function eligibleDeclarationSets(
  state: GameState,
  playerId: PlayerId,
): readonly SetId[] {
  return unresolvedSetIds(state).filter((setId) =>
    holdsSetCard(state, playerId, setId),
  )
}

export function phaseDeadline(phase: GamePhase): Deadline | null {
  switch (phase.kind) {
    case 'question':
    case 'set_selection':
    case 'assignment':
    case 'teammate_selection':
    case 'endgame_idle':
      return phase.deadline
    case 'turn_vote':
    case 'endgame_vote':
      return phase.vote.deadline
    case 'finished':
      return null
  }
}

export function remainingMs(deadline: Deadline, nowMs: Millis): Millis {
  return Math.max(0, deadline.expiresAtMs - nowMs)
}

export function winnerTeam(state: GameState): TeamId | null {
  if (scoreOf(state, 'A') >= 5) return 'A'
  if (scoreOf(state, 'B') >= 5) return 'B'
  return null
}

export function emptyTeam(state: GameState): TeamId | null {
  if (teamCardCount(state, 'A') === 0) return 'A'
  if (teamCardCount(state, 'B') === 0) return 'B'
  return null
}

export function knownCard(cardId: string): cardId is CardId {
  return isCardId(cardId)
}

export function cardSet(cardId: CardId): SetId {
  return setIdOf(cardId)
}
