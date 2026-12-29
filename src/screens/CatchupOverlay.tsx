import {
  isCardId,
  type PublicEvent,
  type PublicRequest,
} from '@literature/game-engine/client'
import { useMutation, useQuery } from 'convex/react'
import type { FunctionReturnType } from 'convex/server'
import { type ReactNode, useEffect, useRef, useState } from 'react'
import { api } from '../../convex/_generated/api'
import type { Id } from '../../convex/_generated/dataModel'
import { CardRow } from '../game/Hand'
import { errorMessage } from '../lib/errors'
import { describePublicEvent, describeRequest } from '../lib/events'
import type { Viewer } from '../lib/viewer'

type MissedPlay = Extract<
  FunctionReturnType<typeof api.catchup.getNext>,
  { status: 'event' }
>['payload']

export function CatchupOverlay({
  gameId,
  sessionEpoch,
  viewer,
}: {
  gameId: Id<'games'>
  sessionEpoch: number
  viewer: Viewer
}): ReactNode {
  const next = useQuery(api.catchup.getNext, { gameId, sessionEpoch })
  const acknowledge = useMutation(api.catchup.acknowledge)
  const complete = useMutation(api.catchup.complete)
  const [error, setError] = useState<string | null>(null)
  const [pending, setPending] = useState(false)
  const dialogRef = useRef<HTMLDialogElement>(null)

  // A modal dialog keeps focus inside and the table behind it inert.
  useEffect(() => {
    const dialog = dialogRef.current
    dialog?.showModal()
    return () => dialog?.close()
  }, [])

  async function onAcknowledge(sequence: number): Promise<void> {
    setPending(true)
    setError(null)
    try {
      await acknowledge({ gameId, sessionEpoch, sequence })
    } catch (ackError) {
      setError(errorMessage(ackError))
    } finally {
      setPending(false)
    }
  }

  async function onComplete(): Promise<void> {
    setPending(true)
    setError(null)
    try {
      await complete({ gameId, sessionEpoch })
    } catch (completeError) {
      setError(errorMessage(completeError))
    } finally {
      setPending(false)
    }
  }

  return (
    <dialog
      ref={dialogRef}
      className="panel catchup"
      aria-labelledby="catchup-title"
      onCancel={(event) => event.preventDefault()}
      onKeyDown={(event) => {
        // Browsers can force a dialog shut on a repeated Escape.
        if (event.key === 'Escape') {
          event.preventDefault()
        }
      }}
    >
      <h2 id="catchup-title">While you were away</h2>
      <p className="soft">
        A bot is playing your seat. Go through what you missed to take it back.
      </p>
      <div className="catchup-play" aria-live="polite">
        {next === undefined ? (
          <p className="soft">Finding what you missed…</p>
        ) : next.status === 'event' ? (
          <>
            <p className="catchup-text">
              {describeMissedPlay(next.payload, viewer)}
            </p>
            <h3>Your hand then</h3>
            <CardRow cards={next.payload.ownHand.filter(isCardId)} />
          </>
        ) : (
          <p className="catchup-text">You’re all caught up.</p>
        )}
      </div>
      {error !== null && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      <button
        type="button"
        className="button-primary"
        disabled={pending || next === undefined}
        onClick={() => {
          if (next?.status === 'event') {
            void onAcknowledge(next.sequence)
          } else {
            void onComplete()
          }
        }}
      >
        {next === undefined || next.status === 'event'
          ? 'Next'
          : next.status === 'finished'
            ? 'See the result'
            : 'Take your seat back'}
      </button>
    </dialog>
  )
}

function describeMissedPlay(play: MissedPlay, viewer: Viewer): string {
  if (play.latestRequest) {
    const { ask, outcome } = describeRequest(
      play.latestRequest as PublicRequest,
      viewer,
    )
    return `${ask} ${outcome}`
  }
  if (play.publicEvent !== null) {
    return describePublicEvent(play.publicEvent as PublicEvent, viewer)
  }
  switch (play.projectionKind) {
    case 'GAME_INITIALIZED':
      return 'The cards were dealt.'
    case 'QUESTION_TIMED_OUT':
      return 'Time ran out on the turn.'
    case 'VOTE_ROUND_FAILED':
      return 'A voting round ended without a majority.'
    case 'VOLUNTEER_REGISTERED':
      return 'A player volunteered to declare.'
    case 'VOTE_CAST':
      return 'The bot voted on your behalf.'
    case 'SET_AWARDED': {
      const other = viewer.teamId === 'A' ? 'B' : 'A'
      return play.scores
        ? `The score is now ${play.scores[viewer.teamId]} to ${play.scores[other]}.`
        : 'A set was won.'
    }
    default:
      return 'Your hand changed.'
  }
}
