import {
  useOauth,
  useSignInWithGoogle,
} from '@convex-dev/auth/methods/google/react'
import { useAuthActions } from '@convex-dev/auth/react'
import { useConvexAuth, useQuery } from 'convex/react'
import { type ReactNode, useState } from 'react'
import { api } from '../convex/_generated/api'
import type { Id } from '../convex/_generated/dataModel'
import { EmailAuth } from './auth/EmailAuth'
import {
  ConfirmEmailChangePage,
  ResetPasswordPage,
  ValidateEmailPage,
} from './auth/EmailLinkPages'
import { LivingRoom } from './components/LivingRoom'
import { RoomErrorBoundary } from './components/RoomErrorBoundary'
import { clearStoredRoomId, readStoredRoomId, storeRoomId } from './lib/session'
import { GameScreen } from './screens/GameScreen'
import { HomeScreen } from './screens/HomeScreen'
import { LobbyScreen } from './screens/LobbyScreen'
import './App.css'

function SignedOut(): ReactNode {
  const { signIn } = useSignInWithGoogle(api.auth)
  const { flowError } = useOauth()
  const emailDeliveryConfigured = useQuery(api.auth.emailDeliveryConfigured)
  const [startError, setStartError] = useState<string | null>(null)

  return (
    <main className="auth-screen">
      <section className="paper-card auth-card">
        <p className="eyebrow">College apartment table</p>
        <h1>Literature</h1>
        <p>Sign in to pull up a chair and play with friends.</p>
        {flowError !== null && (
          <p role="alert">
            {(() => {
              switch (flowError.error) {
                case 'ACCESS_DENIED':
                  return 'Sign-in was cancelled.'
                case 'EXPIRED':
                  return 'That sign-in took too long. Please try again.'
                case 'INVALID_FLOW':
                  return "This sign-in can't be completed here. Please try again."
                case 'OTHER_ERROR':
                  return 'Something went wrong during sign-in. Please try again.'
                default:
                  flowError satisfies never
                  return 'Something went wrong during sign-in. Please try again.'
              }
            })()}
          </p>
        )}
        {startError !== null && <p role="alert">{startError}</p>}
        <button
          type="button"
          className="primary-button"
          onClick={async () => {
            setStartError(null)
            const result = await signIn()
            if (result.status === 'redirect') {
              return
            }
            switch (result.userError.error) {
              case 'OTHER_ERROR':
                console.error(
                  'Google sign-in failed to start:',
                  result.userError.cause,
                )
                setStartError(
                  "Couldn't start Google sign-in. Please try again.",
                )
                return
              default:
                result.userError.error satisfies never
                console.error(
                  'Google sign-in failed to start:',
                  result.userError,
                )
                setStartError(
                  "Couldn't start Google sign-in. Please try again.",
                )
            }
          }}
        >
          Continue with Google
        </button>
        {emailDeliveryConfigured === undefined ? (
          <p>Checking email sign-in…</p>
        ) : emailDeliveryConfigured ? (
          <EmailAuth />
        ) : (
          <p>
            Email sign-in needs a Resend API key on the Convex deployment.
            Google sign-in still works.
          </p>
        )}
      </section>
    </main>
  )
}

function SignedIn(): ReactNode {
  const { signOut } = useAuthActions()
  const [roomId, setRoomId] = useState<string | null>(() => readStoredRoomId())
  const room = useQuery(
    api.rooms.get,
    roomId === null ? 'skip' : { roomId: roomId as Id<'rooms'> },
  )

  function enterRoom(nextRoomId: Id<'rooms'>): void {
    storeRoomId(nextRoomId)
    setRoomId(nextRoomId)
  }

  function leaveToHome(): void {
    clearStoredRoomId()
    setRoomId(null)
  }

  if (roomId === null) {
    return (
      <HomeScreen onEnterRoom={enterRoom} onSignOut={() => void signOut()} />
    )
  }

  return (
    <RoomErrorBoundary onReset={leaveToHome}>
      {room === undefined ? (
        <main className="home-screen">
          <p className="paper-card">Finding your seat…</p>
        </main>
      ) : room.status === 'lobby' ? (
        <LobbyScreen roomId={room.roomId} onLeave={leaveToHome} />
      ) : room.activeGameId !== null ? (
        <GameScreen roomId={room.roomId} onLeaveHome={leaveToHome} />
      ) : (
        <HomeScreen onEnterRoom={enterRoom} onSignOut={() => void signOut()} />
      )}
    </RoomErrorBoundary>
  )
}

export default function App(): ReactNode {
  const { isLoading, isAuthenticated } = useConvexAuth()
  const path = window.location.pathname

  let content: ReactNode
  if (path === '/validate-email') {
    content = <ValidateEmailPage />
  } else if (path === '/confirm-email-change') {
    content = <ConfirmEmailChangePage />
  } else if (path === '/reset-password') {
    content = <ResetPasswordPage />
  } else if (isLoading) {
    content = (
      <main className="auth-screen">
        <p className="paper-card">Lighting the lamps…</p>
      </main>
    )
  } else {
    content = isAuthenticated ? <SignedIn /> : <SignedOut />
  }

  return <LivingRoom>{content}</LivingRoom>
}
