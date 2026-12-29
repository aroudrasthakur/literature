import { useConvexConnectionState } from 'convex/react'
import type { ReactNode } from 'react'

/** Shown only when the live connection drops or cannot be made. */
export function ConnectionNotice(): ReactNode {
  const { hasEverConnected, isWebSocketConnected, connectionRetries } =
    useConvexConnectionState()
  const isDown =
    !isWebSocketConnected && (hasEverConnected || connectionRetries > 0)

  return (
    <div className="connection" role="status">
      {isDown && (
        <p>
          {hasEverConnected
            ? 'Connection lost. Reconnecting…'
            : 'Can’t reach the server. Trying again…'}
        </p>
      )}
    </div>
  )
}
