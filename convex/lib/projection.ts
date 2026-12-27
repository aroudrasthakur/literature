import type {
  DomainEvent,
  GameState,
  PublicEvent,
} from '@literature/game-engine'

export type AuthorizedSeatProjection = {
  publicEvent: PublicEvent | null
  latestRequest: {
    requesterId: string
    targetId: string
    cardId: string
    outcome: 'success' | 'failure'
  } | null
  ownHand: string[]
  ownHandChanged: boolean
  projectionKind: string
  scores: { A: number; B: number } | null
}

function publicEventFromDomain(event: DomainEvent): PublicEvent | null {
  switch (event.type) {
    case 'TURN_STARTED':
      return {
        kind: 'turn_started',
        activePlayerId: event.activePlayerId,
        expiresAtMs: event.deadline.expiresAtMs,
      }
    case 'SET_SELECTION_STARTED':
      return {
        kind: 'selection_opened',
        declarerId: event.declarerId,
        expiresAtMs: event.deadline.expiresAtMs,
      }
    case 'SET_SELECTION_CANCELLED':
      return {
        kind: 'selection_cancelled',
        declarerId: event.declarerId,
        remainingQuestionMs: event.remainingQuestionMs,
      }
    case 'SET_LOCKED':
      return {
        kind: 'set_locked',
        setId: event.setId,
        mode: event.mode,
      }
    case 'ASSIGNMENT_STARTED':
      return {
        kind: 'assignment_started',
        declarerId: event.declarerId,
        setId: event.setId,
        expiresAtMs: event.deadline.expiresAtMs,
      }
    case 'DECLARATION_RESOLVED':
      return {
        kind: 'declaration_result',
        declarerId: event.declarerId,
        setId: event.setId,
        outcome: event.outcome,
        winningTeamId: event.winningTeamId,
      }
    case 'TEAMMATE_SELECTION_REQUIRED':
      return {
        kind: 'teammate_selection_required',
        outgoingPlayerId: event.outgoingPlayerId,
      }
    case 'TEAMMATE_SELECTED':
      return {
        kind: 'teammate_selected',
        teammateId: event.teammateId,
        method: event.method,
      }
    case 'VOTE_ROUND_STARTED':
      return {
        kind: 'voting_status',
        purpose: event.purpose,
        round: event.round,
        expiresAtMs: event.deadline.expiresAtMs,
      }
    case 'VOTE_RESOLVED':
      return {
        kind: 'vote_result',
        selectedPlayerId: event.selectedPlayerId,
        method: event.method,
      }
    case 'ENDGAME_STARTED':
      return {
        kind: 'endgame_started',
        remainingTeamId: event.remainingTeamId,
      }
    case 'GAME_FINISHED':
      return {
        kind: 'game_finished',
        winningTeamId: event.winningTeamId,
        lastDeclaration: null,
      }
    default:
      return null
  }
}

export function projectDomainEventForSeat(
  event: DomainEvent,
  seatPlayerId: string,
  previousHand: readonly string[],
  nextHand: readonly string[],
  nextState: GameState,
): AuthorizedSeatProjection | null {
  if (event.type === 'VOTE_CAST' && event.voterId !== seatPlayerId) {
    return null
  }
  if (event.type === 'SCORE_UPDATED') {
    return null
  }

  const ownHandChanged =
    previousHand.length !== nextHand.length ||
    previousHand.some((cardId, index) => cardId !== nextHand[index])
  const latestRequest =
    event.type === 'CARD_REQUEST_RESOLVED'
      ? {
          requesterId: event.requesterId,
          targetId: event.targetId,
          cardId: event.cardId,
          outcome: event.outcome,
        }
      : null
  const publicEvent = publicEventFromDomain(event)
  const scores =
    event.type === 'SET_AWARDED' || event.type === 'GAME_FINISHED'
      ? {
          A: nextState.awards.filter((award) => award.winningTeamId === 'A')
            .length,
          B: nextState.awards.filter((award) => award.winningTeamId === 'B')
            .length,
        }
      : null

  if (
    publicEvent === null &&
    latestRequest === null &&
    event.type !== 'GAME_INITIALIZED' &&
    event.type !== 'SET_AWARDED' &&
    event.type !== 'QUESTION_TIMED_OUT' &&
    event.type !== 'VOTE_ROUND_FAILED' &&
    event.type !== 'VOLUNTEER_REGISTERED' &&
    event.type !== 'VOTE_CAST' &&
    !ownHandChanged
  ) {
    return null
  }

  return {
    publicEvent,
    latestRequest,
    ownHand: [...nextHand],
    ownHandChanged,
    projectionKind: event.type,
    scores,
  }
}
