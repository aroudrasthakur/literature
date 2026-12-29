import type { ReactNode } from 'react'
import { useNow } from '../hooks/useNow'

const URGENT_SECONDS = 10

/** Display only: the server decides when time is really up. */
export function Countdown({
  remainingAt,
  totalMs,
  announce = false,
}: {
  remainingAt: (nowMs: number) => number
  totalMs: number
  announce?: boolean
}): ReactNode {
  const now = useNow()
  const remaining = Math.min(remainingAt(now), totalMs)
  const seconds = Math.ceil(remaining / 1000)
  const isUrgent = seconds <= URGENT_SECONDS

  return (
    <div className={`countdown${isUrgent ? ' is-urgent' : ''}`}>
      <p role="timer">
        <span className="countdown-number">{seconds}</span>
        <span className="countdown-unit">
          <span aria-hidden>sec</span>
          <span className="sr-only">seconds left</span>
        </span>
      </p>
      <span className="countdown-track" aria-hidden>
        <span style={{ transform: `scaleX(${remaining / totalMs})` }} />
      </span>
      {announce && (
        <span className="sr-only" role="status">
          {isUrgent && seconds > 0 ? `${URGENT_SECONDS} seconds left` : ''}
        </span>
      )}
    </div>
  )
}
