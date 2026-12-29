import {
  RULESET,
  type PublicGameView,
  type PublicPhaseView,
  type PublicPlayerView,
  type TeamId,
} from '@literature/game-engine/client'
import type { ReactNode } from 'react'
import { SetMark, TeamMark } from '../components/Marks'
import { SET_NAMES } from '../lib/cards'
import { seatActivity } from '../lib/phase'
import type { Viewer } from '../lib/viewer'

/** One team's half of the table: its score, the sets it has won, and its players. */
export function TeamSide({
  teamId,
  label,
  score,
  awardedSets,
  children,
}: {
  teamId: TeamId
  label: string
  score: number
  awardedSets: PublicGameView['awardedSets']
  children: ReactNode
}): ReactNode {
  const wonSetIds = awardedSets
    .filter((award) => award.winningTeamId === teamId)
    .map((award) => award.setId)
  const emptySpaces = Math.max(0, RULESET.winningScore - wonSetIds.length)

  return (
    <section className="team-side">
      <div className="team-summary">
        <h2>
          <TeamMark teamId={teamId} />
          {label}
        </h2>
        <p className="team-score">
          {score}
          <span className="sr-only">
            {' '}
            of {RULESET.winningScore} sets needed to win
          </span>
        </p>
        <ul
          className={`rack team-${teamId.toLowerCase()}`}
          aria-label="Sets won"
        >
          {wonSetIds.map((setId) => (
            <li key={setId} title={SET_NAMES[setId]}>
              <SetMark setId={setId} />
              <span className="sr-only">{SET_NAMES[setId]}</span>
            </li>
          ))}
          {Array.from({ length: emptySpaces }, (_, index) => (
            <li key={`empty-${index}`} className="is-empty" aria-hidden />
          ))}
        </ul>
      </div>
      {children}
    </section>
  )
}

export function Seats({
  players,
  phase,
  viewer,
}: {
  players: readonly PublicPlayerView[]
  /** Null once the match is over, when nobody has a move left. */
  phase: PublicPhaseView | null
  viewer: Viewer
}): ReactNode {
  return (
    <ul className="seats">
      {players.map((player) => {
        const activity = phase === null ? null : seatActivity(phase, player)
        const name =
          player.playerId === viewer.playerId
            ? 'You'
            : viewer.nameFor(player.playerId)
        return (
          <li
            key={player.playerId}
            className={`seat${activity !== null ? ' is-lit' : ''}${
              player.cardCount === 0 ? ' is-out' : ''
            }`}
          >
            <p className="seat-name" title={name}>
              {name}
            </p>
            <p className="seat-meta">
              <span className="seat-cards">{cardCount(player.cardCount)}</span>
              {activity !== null && (
                <span className="seat-activity">{activity}</span>
              )}
            </p>
          </li>
        )
      })}
    </ul>
  )
}

function cardCount(count: number): string {
  if (count === 0) {
    return 'No cards'
  }
  return count === 1 ? '1 card' : `${count} cards`
}
