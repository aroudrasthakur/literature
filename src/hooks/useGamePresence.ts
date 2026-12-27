import { useMutation } from 'convex/react'
import { useEffect, useState } from 'react'
import { api } from '../../convex/_generated/api'
import type { Id } from '../../convex/_generated/dataModel'
import { errorMessage } from '../lib/errors'

const HEARTBEAT_MS = 5_000

export function useGamePresence(
  gameId: Id<'games'> | null,
  enabled = true,
): {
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
  const [visible, setVisible] = useState(
    () => document.visibilityState !== 'hidden',
  )

  useEffect(() => {
    const onVisibility = (): void => {
      setVisible(document.visibilityState !== 'hidden')
    }
    document.addEventListener('visibilitychange', onVisibility)
    return () => {
      document.removeEventListener('visibilitychange', onVisibility)
    }
  }, [])

  useEffect(() => {
    if (gameId === null || !enabled || !visible) {
      return
    }

    let cancelled = false
    let timer: number | undefined
    let attempts = 0

    const start = (): void => {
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
              if (cancelled) {
                return
              }
              const message = errorMessage(heartbeatError)
              setError(message)
              if (message.includes('no longer active')) {
                if (timer !== undefined) {
                  window.clearInterval(timer)
                }
              }
            })
          }, HEARTBEAT_MS)
        })
        .catch((connectError: unknown) => {
          if (cancelled) {
            return
          }
          setError(errorMessage(connectError))
          attempts += 1
          if (attempts < 3) {
            timer = window.setTimeout(start, 1_000 * attempts)
          }
        })
    }

    start()

    return () => {
      cancelled = true
      if (timer !== undefined) {
        window.clearInterval(timer)
        window.clearTimeout(timer)
      }
    }
  }, [connect, enabled, gameId, heartbeat, visible])

  return {
    sessionEpoch:
      gameId !== null && session?.gameId === gameId
        ? session.sessionEpoch
        : null,
    error,
  }
}
