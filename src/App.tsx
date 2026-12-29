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
import { ConnectionNotice } from './components/ConnectionNotice'
import { ErrorBoundary } from './components/ErrorBoundary'
import { LoadingPage, WelcomePage } from './components/Page'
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
    <WelcomePage pitch="A card game of memory for six friends in two teams. Ask for the cards you’re missing, and claim a set once your team holds all six.">
      <h2>Sign in to play</h2>
      {flowError !== null && (
        <p className="error" role="alert">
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
      {startError !== null && (
        <p className="error" role="alert">
          {startError}
        </p>
      )}
      <button
        type="button"
        className="button-primary button-wide"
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
              setStartError("Couldn't start Google sign-in. Please try again.")
              return
            default:
              result.userError.error satisfies never
              console.error('Google sign-in failed to start:', result.userError)
              setStartError("Couldn't start Google sign-in. Please try again.")
          }
        }}
      >
        Continue with Google
      </button>
      <div className="email-area">
        {emailDeliveryConfigured === undefined ? (
          <p className="loading">Checking email sign-in…</p>
        ) : emailDeliveryConfigured ? (
          <EmailAuth />
        ) : (
          <p className="soft">
            Email sign-in isn’t set up here yet. Google sign-in works.
          </p>
        )}
      </div>
    </WelcomePage>
  )
}

function SignedIn(): ReactNode {
  const { signOut } = useAuthActions()
  const [roomId, setRoomId] = useState<string | null>(() => readStoredRoomId())

  function enterRoom(nextRoomId: Id<'rooms'>): void {
    storeRoomId(nextRoomId)
    setRoomId(nextRoomId)
  }

  function leaveToHome(): void {
    clearStoredRoomId()
    setRoomId(null)
  }

  const home = (
    <HomeScreen onEnterRoom={enterRoom} onSignOut={() => void signOut()} />
  )
  if (roomId === null) {
    return home
  }

  return (
    <ErrorBoundary
      title="That room is no longer available"
      message="The table may have closed, or you are no longer seated there."
      actionLabel="Back to home"
      onReset={leaveToHome}
    >
      <Room roomId={roomId as Id<'rooms'>} home={home} onLeave={leaveToHome} />
    </ErrorBoundary>
  )
}

/** Loads the room inside the error boundary, so a closed room leads back home. */
function Room({
  roomId,
  home,
  onLeave,
}: {
  roomId: Id<'rooms'>
  home: ReactNode
  onLeave: () => void
}): ReactNode {
  const room = useQuery(api.rooms.get, { roomId })
  if (room === undefined) {
    return <LoadingPage label="Finding your seat…" />
  }
  if (room.status === 'lobby') {
    return <LobbyScreen roomId={room.roomId} onLeave={onLeave} />
  }
  return room.activeGameId !== null ? (
    <GameScreen roomId={room.roomId} onLeaveHome={onLeave} />
  ) : (
    home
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
    content = <LoadingPage label="Opening the table…" />
  } else {
    content = isAuthenticated ? <SignedIn /> : <SignedOut />
  }

  return (
    <>
      <ConnectionNotice />
      <ErrorBoundary
        key={isAuthenticated ? 'signed-in' : 'signed-out'}
        title="Something went wrong"
        message="Reload the page to get back to your table. Your match is safe on the server."
        actionLabel="Reload"
        onReset={() => window.location.reload()}
      >
        {content}
      </ErrorBoundary>
    </>
  )
}
