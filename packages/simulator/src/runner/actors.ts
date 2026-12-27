/**
 * Which seats to offer a turn, read from the public phase. This only schedules:
 * whether a seat may do anything is always decided by the engine.
 */
import type {
  PlayerId,
  PublicGameView,
  TeamId,
} from '@literature/game-engine/client'

export function candidateSeats(view: PublicGameView): PlayerId[] {
  const team = (teamId: TeamId) =>
    view.players
      .filter((player) => player.teamId === teamId)
      .map((player) => player.playerId)
  const phase = view.phase
  switch (phase.kind) {
    case 'question':
      return [phase.activePlayerId]
    case 'set_selection':
    case 'assignment':
      return [phase.declarerId]
    case 'teammate_selection':
      return [phase.outgoingPlayerId]
    case 'turn_vote':
      return team(phase.votingTeamId)
    case 'endgame_idle':
    case 'endgame_vote':
      return team(phase.remainingTeamId)
    case 'finished':
      return []
  }
}
