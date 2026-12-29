import type { SetId, Suit, TeamId } from '@literature/game-engine/client'
import type { ReactNode } from 'react'
import { setShortName, setSuit } from '../lib/cards'

// Drawn as shapes so suits look the same everywhere and never become emoji.
const SUIT_PATHS: Record<Suit, string> = {
  S: 'M12 2C9 7 3 10.2 3 15a4.6 4.6 0 0 0 7.7 3.4C10.5 20 9.7 21.2 8.5 22h7c-1.2-.8-2-2-2.2-3.6A4.6 4.6 0 0 0 21 15c0-4.8-6-8-9-13Z',
  H: 'M12 21.5C5.5 16.5 2.5 12.7 2.5 8.7a5.1 5.1 0 0 1 9.5-2.5 5.1 5.1 0 0 1 9.5 2.5c0 4-3 7.8-9.5 12.8Z',
  D: 'M12 1.8 20 12l-8 10.2L4 12Z',
  C: 'M12 2a4.7 4.7 0 0 0-3.9 7.3A4.7 4.7 0 1 0 10.8 17c-.2 2.2-1 3.9-2.3 5h7c-1.3-1.1-2.1-2.8-2.3-5a4.7 4.7 0 1 0 2.7-7.7A4.7 4.7 0 0 0 12 2Z',
}

const STAR_PATH =
  'm12 2.5 2.9 6.3 6.9.8-5.1 4.7 1.4 6.8L12 17.7l-6.1 3.4 1.4-6.8-5.1-4.7 6.9-.8Z'

export function SuitMark({ suit }: { suit: Suit }): ReactNode {
  return (
    <svg className="mark" viewBox="0 0 24 24" aria-hidden focusable="false">
      <path d={SUIT_PATHS[suit]} fill="currentColor" />
    </svg>
  )
}

/** The red joker is a solid star and the black joker an outlined one. */
export function JokerMark({ color }: { color: 'red' | 'black' }): ReactNode {
  return (
    <svg className="mark" viewBox="0 0 24 24" aria-hidden focusable="false">
      <path
        d={STAR_PATH}
        fill={color === 'red' ? 'currentColor' : 'none'}
        stroke="currentColor"
        strokeWidth="2"
        strokeLinejoin="round"
      />
    </svg>
  )
}

/** Compact set name: a suit with "Low" or "High", or "8s" for the mixed set. */
export function SetMark({ setId }: { setId: SetId }): ReactNode {
  const suit = setSuit(setId)
  return (
    <span
      className={`set-mark${suit === 'H' || suit === 'D' ? ' is-red' : ''}`}
      aria-hidden
    >
      {suit === null ? <JokerMark color="red" /> : <SuitMark suit={suit} />}
      <span>{setShortName(setId)}</span>
    </span>
  )
}

/** Team A is a circle and Team B a square, so color is never the only cue. */
export function TeamMark({ teamId }: { teamId: TeamId }): ReactNode {
  return (
    <span className={`team-mark team-${teamId.toLowerCase()}`} aria-hidden />
  )
}
