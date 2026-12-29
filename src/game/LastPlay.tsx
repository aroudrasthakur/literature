import type { PublicEvent, PublicRequest } from '@literature/game-engine/client'
import type { ReactNode } from 'react'
import { PlayingCard } from '../components/PlayingCard'
import { describePublicEvent, describeRequest } from '../lib/events'
import type { Viewer } from '../lib/viewer'

/** Events that only restate the current phase, which the table already shows. */
const PHASE_EVENTS: ReadonlySet<PublicEvent['kind']> = new Set([
  'turn_started',
  'selection_opened',
  'set_locked',
  'assignment_started',
  'teammate_selection_required',
  'voting_status',
])

/** The one current request, plus the latest result when it is something else. */
export function LastPlay({
  request,
  event,
  viewer,
}: {
  request: PublicRequest | null
  event: PublicEvent | null
  viewer: Viewer
}): ReactNode {
  const news =
    event !== null && !PHASE_EVENTS.has(event.kind)
      ? describePublicEvent(event, viewer)
      : null
  const asked = request === null ? null : describeRequest(request, viewer)

  return (
    <div className="last-play">
      {request !== null && <PlayingCard cardId={request.cardId} />}
      <div>
        {news !== null && <p className="last-play-news">{news}</p>}
        {asked !== null && (
          <p className={news === null ? undefined : 'soft'}>
            {asked.ask} <strong>{asked.outcome}</strong>
          </p>
        )}
        {news === null && asked === null && (
          <p className="soft">No cards have been asked for yet.</p>
        )}
      </div>
    </div>
  )
}
