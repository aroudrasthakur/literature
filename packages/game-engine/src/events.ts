import type { DomainEvent, PublicEvent } from './types.ts'

export function selectPublicEvent(
  events: readonly DomainEvent[],
): PublicEvent | null {
  const finished = events.find((event) => event.type === 'GAME_FINISHED')
  const declaration = events.find(
    (event) => event.type === 'DECLARATION_RESOLVED',
  )
  if (finished && finished.type === 'GAME_FINISHED') {
    return {
      kind: 'game_finished',
      winningTeamId: finished.winningTeamId,
      lastDeclaration:
        declaration && declaration.type === 'DECLARATION_RESOLVED'
          ? {
              declarerId: declaration.declarerId,
              setId: declaration.setId,
              outcome: declaration.outcome,
              winningTeamId: declaration.winningTeamId,
            }
          : null,
    }
  }
  if (declaration && declaration.type === 'DECLARATION_RESOLVED') {
    return {
      kind: 'declaration_result',
      declarerId: declaration.declarerId,
      setId: declaration.setId,
      outcome: declaration.outcome,
      winningTeamId: declaration.winningTeamId,
    }
  }
  const vote = events.find((event) => event.type === 'VOTE_RESOLVED')
  if (vote && vote.type === 'VOTE_RESOLVED') {
    return {
      kind: 'vote_result',
      selectedPlayerId: vote.selectedPlayerId,
      method: vote.method,
    }
  }
  const cancelled = events.find(
    (event) => event.type === 'SET_SELECTION_CANCELLED',
  )
  if (cancelled && cancelled.type === 'SET_SELECTION_CANCELLED') {
    return {
      kind: 'selection_cancelled',
      declarerId: cancelled.declarerId,
      remainingQuestionMs: cancelled.remainingQuestionMs,
    }
  }
  const endgame = events.find((event) => event.type === 'ENDGAME_STARTED')
  if (endgame && endgame.type === 'ENDGAME_STARTED') {
    return {
      kind: 'endgame_started',
      remainingTeamId: endgame.remainingTeamId,
    }
  }
  const assignment = events.find((event) => event.type === 'ASSIGNMENT_STARTED')
  if (assignment && assignment.type === 'ASSIGNMENT_STARTED') {
    return {
      kind: 'assignment_started',
      declarerId: assignment.declarerId,
      setId: assignment.setId,
      expiresAtMs: assignment.deadline.expiresAtMs,
    }
  }
  const locked = events.find((event) => event.type === 'SET_LOCKED')
  if (locked && locked.type === 'SET_LOCKED') {
    return {
      kind: 'set_locked',
      setId: locked.setId,
      mode: locked.mode,
    }
  }
  const selection = events.find(
    (event) => event.type === 'SET_SELECTION_STARTED',
  )
  if (selection && selection.type === 'SET_SELECTION_STARTED') {
    return {
      kind: 'selection_opened',
      declarerId: selection.declarerId,
      expiresAtMs: selection.deadline.expiresAtMs,
    }
  }
  const teammateSelected = events.find(
    (event) => event.type === 'TEAMMATE_SELECTED',
  )
  if (teammateSelected && teammateSelected.type === 'TEAMMATE_SELECTED') {
    return {
      kind: 'teammate_selected',
      teammateId: teammateSelected.teammateId,
      method: teammateSelected.method,
    }
  }
  const teammate = events.find(
    (event) => event.type === 'TEAMMATE_SELECTION_REQUIRED',
  )
  if (teammate && teammate.type === 'TEAMMATE_SELECTION_REQUIRED') {
    return {
      kind: 'teammate_selection_required',
      outgoingPlayerId: teammate.outgoingPlayerId,
    }
  }
  const round = events.find((event) => event.type === 'VOTE_ROUND_STARTED')
  if (round && round.type === 'VOTE_ROUND_STARTED') {
    return {
      kind: 'voting_status',
      purpose: round.purpose,
      round: round.round,
      expiresAtMs: round.deadline.expiresAtMs,
    }
  }
  const turn = events.find((event) => event.type === 'TURN_STARTED')
  if (turn && turn.type === 'TURN_STARTED') {
    return {
      kind: 'turn_started',
      activePlayerId: turn.activePlayerId,
      expiresAtMs: turn.deadline.expiresAtMs,
    }
  }
  return null
}
