import { useMutation, useQuery } from 'convex/react'
import { type ReactNode, useState } from 'react'
import {
  isCardId,
  type CardId,
  type PublicEvent,
} from '@literature/game-engine/client'
import { api } from '../../convex/_generated/api'
import type { Id } from '../../convex/_generated/dataModel'
import { PlayingCard } from '../components/PlayingCard'
import { errorMessage } from '../lib/errors'
import { describePublicEvent } from '../lib/events'

export function CatchupOverlay({
  gameId,
  sessionEpoch,
  nameFor,
}: {
  gameId: Id<'games'>
  sessionEpoch: number
  nameFor: (playerId: string) => string
}): ReactNode {
  const next = useQuery(api.catchup.getNext, { gameId, sessionEpoch })
  const acknowledge = useMutation(api.catchup.acknowledge)
  const complete = useMutation(api.catchup.complete)
  const [error, setError] = useState<string | null>(null)
  const [pending, setPending] = useState(false)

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
    <div className="catchup-overlay">
      <section className="paper-card">
        <p className="eyebrow">Catching up</p>
        <h2>You missed a few plays</h2>
        <p>Review each missed moment before taking your seat back.</p>
        {next === undefined ? (
          <p>Loading the next missed event…</p>
        ) : next.status === 'event' ? (
          <>
            <p>
              {next.payload.latestRequest
                ? `${nameFor(next.payload.latestRequest.requesterId)} asked ${nameFor(next.payload.latestRequest.targetId)} for ${next.payload.latestRequest.cardId}${
                    next.payload.latestRequest.outcome === 'success'
                      ? ' and received it'
                      : ' and did not receive it'
                  }.`
                : describePublicEvent(
                    next.payload.publicEvent as PublicEvent | null,
                    nameFor,
                  )}
            </p>
            <div className="hand-row">
              {next.payload.ownHand.filter(isCardId).map((cardId: CardId) => (
                <PlayingCard key={cardId} cardId={cardId} />
              ))}
            </div>
            <button
              type="button"
              className="primary-button"
              disabled={pending}
              onClick={() => void onAcknowledge(next.sequence)}
            >
              Next
            </button>
          </>
        ) : (
          <button
            type="button"
            className="primary-button"
            disabled={pending}
            onClick={() => void onComplete()}
          >
            {next.status === 'finished'
              ? 'See the result'
              : 'Return to the table'}
          </button>
        )}
        {error !== null && <p role="alert">{error}</p>}
      </section>
    </div>
  )
}
