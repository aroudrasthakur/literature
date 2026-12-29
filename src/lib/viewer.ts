import type { TeamId } from '@literature/game-engine/client'

/** Who is looking at the table, so copy can say "you" and "your team". */
export type Viewer = {
  playerId: string
  teamId: TeamId
  nameFor: (playerId: string) => string
}

export function subjectName(viewer: Viewer, playerId: string): string {
  return playerId === viewer.playerId ? 'You' : viewer.nameFor(playerId)
}

export function objectName(viewer: Viewer, playerId: string): string {
  return playerId === viewer.playerId ? 'you' : viewer.nameFor(playerId)
}

export function teamName(viewer: Viewer, teamId: TeamId): string {
  return teamId === viewer.teamId ? 'Your team' : 'The other team'
}
