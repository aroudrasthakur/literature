import type { PublicEvent, PublicRequest } from '@literature/game-engine/client'
import { SET_NAMES, cardName } from './cards'
import { objectName, subjectName, teamName, type Viewer } from './viewer'

type DeclarationResult = Omit<
  Extract<PublicEvent, { kind: 'declaration_result' }>,
  'kind'
>

export function describeRequest(
  request: PublicRequest,
  viewer: Viewer,
): { ask: string; outcome: string } {
  const requester = subjectName(viewer, request.requesterId)
  const target = objectName(viewer, request.targetId)
  return {
    ask: `${requester} asked ${target} for the ${cardName(request.cardId)}.`,
    outcome:
      request.outcome === 'success'
        ? `${requester} got it.`
        : `${subjectName(viewer, request.targetId)} didn’t have it.`,
  }
}

export function describeDeclaration(
  result: DeclarationResult,
  viewer: Viewer,
): string {
  const declarer = subjectName(viewer, result.declarerId)
  const setName = SET_NAMES[result.setId]
  const winner = `${teamName(viewer, result.winningTeamId)} takes the set.`
  switch (result.outcome) {
    case 'correct':
      return `${declarer} declared ${setName} correctly. ${winner}`
    case 'incorrect':
      return `${declarer} got ${setName} wrong. ${winner}`
    case 'assignment_timeout':
      return `${declarer} ran out of time on ${setName}. ${winner}`
    default: {
      const exhaustive: never = result.outcome
      return exhaustive
    }
  }
}

export function describePublicEvent(
  event: PublicEvent,
  viewer: Viewer,
): string {
  const isViewer = (playerId: string): boolean => playerId === viewer.playerId
  switch (event.kind) {
    case 'turn_started':
      return isViewer(event.activePlayerId)
        ? 'It’s your turn.'
        : `It’s ${viewer.nameFor(event.activePlayerId)}’s turn.`
    case 'selection_opened':
      return isViewer(event.declarerId)
        ? 'You are picking a set to declare.'
        : `${viewer.nameFor(event.declarerId)} is picking a set to declare.`
    case 'selection_cancelled':
      return `${subjectName(viewer, event.declarerId)} didn’t pick a set in time, so the turn carries on.`
    case 'set_locked':
      return `${SET_NAMES[event.setId]} is locked in.`
    case 'assignment_started':
      return isViewer(event.declarerId)
        ? `You are declaring ${SET_NAMES[event.setId]}.`
        : `${viewer.nameFor(event.declarerId)} is declaring ${SET_NAMES[event.setId]}.`
    case 'declaration_result':
      return describeDeclaration(event, viewer)
    case 'teammate_selection_required':
      return `${subjectName(viewer, event.outgoingPlayerId)} ran out of cards and must pass the turn.`
    case 'teammate_selected':
      return event.method === 'random'
        ? `The turn went to ${objectName(viewer, event.teammateId)} at random.`
        : `The turn went to ${objectName(viewer, event.teammateId)}.`
    case 'vote_result':
      return event.method === 'random'
        ? `No majority, so ${objectName(viewer, event.selectedPlayerId)} was picked at random.`
        : `The vote went to ${objectName(viewer, event.selectedPlayerId)}.`
    case 'voting_status':
      return `Voting round ${event.round} is open.`
    case 'endgame_started':
      return `${teamName(viewer, event.remainingTeamId)} holds every card left, so only declarations remain.`
    case 'game_finished':
      return `${teamName(viewer, event.winningTeamId)} wins the match.`
    default: {
      const exhaustive: never = event
      return exhaustive
    }
  }
}
