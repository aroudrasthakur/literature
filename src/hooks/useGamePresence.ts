import { useMutation } from 'convex/react'
import { useEffect, useState } from 'react'
import { api } from '../../convex/_generated/api'
import type { Id } from '../../convex/_generated/dataModel'
import { errorMessage } from '../lib/errors'

const HEARTBEAT_MS = 5_000

export function useGamePresence(gameId: Id<'games'> | null): {
  sessionEpoch: number | null
  error: string | null
} {
  const connect = useMutation(api.presence.connect)
  const heartbeat = useMutation(api.presence.heartbeat)
  const [session, setSession] = useState<{
    gameId: Id<'games'>
    sessionEpoch: number
  } | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (gameId === null) {
      return
    }

    let cancelled = false
    let timer: number | undefined

    void connect({ gameId })
      .then((connected) => {
        if (cancelled) {
          return
        }
        setSession({ gameId, sessionEpoch: connected.sessionEpoch })
        setError(null)
        timer = window.setInterval(() => {
          void heartbeat({
            gameId,
            sessionEpoch: connected.sessionEpoch,
          }).catch((heartbeatError: unknown) => {
            if (!cancelled) {
              setError(errorMessage(heartbeatError))
            }
          })
        }, HEARTBEAT_MS)
      })
      .catch((connectError: unknown) => {
        if (!cancelled) {
          setError(errorMessage(connectError))
        }
      })

    return () => {
      cancelled = true
      if (timer !== undefined) {
        window.clearInterval(timer)
      }
    }
  }, [connect, gameId, heartbeat])

  return {
    sessionEpoch:
      gameId !== null && session?.gameId === gameId
        ? session.sessionEpoch
        : null,
    error,
  }
}
