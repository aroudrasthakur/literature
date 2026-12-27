import type { PublicEvent, SetId } from '@literature/game-engine/client'
import { SET_NAMES } from './cards'

export function describePublicEvent(
  event: PublicEvent | null,
  nameFor: (playerId: string) => string,
): string {
  if (event === null) {
    return 'The table is quiet.'
  }
  switch (event.kind) {
    case 'turn_started':
      return `${nameFor(event.activePlayerId)} is asking.`
    case 'selection_opened':
      return `${nameFor(event.declarerId)} is choosing a set to declare.`
    case 'selection_cancelled':
      return `${nameFor(event.declarerId)} let the declaration window close.`
    case 'set_locked':
      return `${SET_NAMES[event.setId as SetId]} is locked for declaration.`
    case 'assignment_started':
      return `${nameFor(event.declarerId)} is assigning ${SET_NAMES[event.setId as SetId]}.`
    case 'declaration_result':
      return `${nameFor(event.declarerId)} declared ${SET_NAMES[event.setId as SetId]} — ${event.outcome.replace('_', ' ')}. Team ${event.winningTeamId} takes the set.`
    case 'teammate_selection_required':
      return `${nameFor(event.outgoingPlayerId)} must pass the turn to a teammate.`
    case 'teammate_selected':
      return `${nameFor(event.teammateId)} takes the turn${event.method === 'random' ? ' at random' : ''}.`
    case 'vote_result':
      return `${nameFor(event.selectedPlayerId)} wins the vote${event.method === 'random' ? ' at random' : ''}.`
    case 'voting_status':
      return `Voting round ${event.round} is open.`
    case 'endgame_started':
      return `Endgame: Team ${event.remainingTeamId} still holds cards.`
    case 'game_finished':
      return `Team ${event.winningTeamId} wins the match.`
    default: {
      const exhaustive: never = event
      return exhaustive
    }
  }
}
