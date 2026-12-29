import { useMutation, useQuery } from 'convex/react'
import { type FormEvent, type ReactNode, useState } from 'react'
import { api } from '../../convex/_generated/api'
import type { Id } from '../../convex/_generated/dataModel'
import { AccountSettings } from '../auth/AccountSettings'
import { LoadingPage, WelcomePage } from '../components/Page'
import { errorMessage } from '../lib/errors'
import { storeRoomId } from '../lib/session'

export function HomeScreen({
  onEnterRoom,
  onSignOut,
}: {
  onEnterRoom: (roomId: Id<'rooms'>) => void
  onSignOut: () => void
}): ReactNode {
  const user = useQuery(api.users.me)
  const activeMatch = useQuery(api.games.activeMine)
  const createRoom = useMutation(api.rooms.create)
  const joinRoom = useMutation(api.rooms.joinByCode)
  const [code, setCode] = useState('')
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [showSettings, setShowSettings] = useState(false)

  async function onCreate(): Promise<void> {
    setPending(true)
    setError(null)
    try {
      const created = await createRoom({})
      storeRoomId(created.roomId)
      onEnterRoom(created.roomId)
    } catch (createError) {
      setError(errorMessage(createError))
    } finally {
      setPending(false)
    }
  }

  async function onJoin(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault()
    setPending(true)
    setError(null)
    try {
      const joined = await joinRoom({ code })
      storeRoomId(joined.roomId)
      onEnterRoom(joined.roomId)
    } catch (joinError) {
      setError(errorMessage(joinError))
    } finally {
      setPending(false)
    }
  }

  // Waiting for both keeps the page from shifting when a match turns up.
  if (user === undefined || activeMatch === undefined) {
    return <LoadingPage label="Opening the table…" />
  }

  return (
    <WelcomePage
      pitch="Six players, two teams, and a deck split into nine sets. Remember who asked for what, then claim the sets your team holds."
      aside={
        <details className="how-to">
          <summary>How to play</summary>
          <ol>
            <li>
              On your turn, ask an opponent for a card from a set you already
              hold part of.
            </li>
            <li>
              If they have it, you take it and go again. If not, the turn is
              theirs.
            </li>
            <li>
              When your team has all six cards of a set, declare it by naming
              who holds each one. One mistake gives the set to the other team.
            </li>
            <li>The first team to win five sets wins.</li>
          </ol>
        </details>
      }
    >
      {activeMatch !== null && (
        <div className="active-match">
          <h2>Your match is still going</h2>
          <button
            type="button"
            className="button-primary button-wide"
            onClick={() => {
              storeRoomId(activeMatch.roomId)
              onEnterRoom(activeMatch.roomId)
            }}
          >
            Return to your match
          </button>
        </div>
      )}
      <h2>Start a table</h2>
      <button
        type="button"
        className={`button-wide${activeMatch === null ? ' button-primary' : ''}`}
        disabled={pending}
        onClick={() => void onCreate()}
      >
        Create a private room
      </button>
      <form className="join" onSubmit={(event) => void onJoin(event)}>
        <label htmlFor="room-code">Or join with a room code</label>
        <div className="join-row">
          <input
            id="room-code"
            className="code-input"
            value={code}
            onChange={(event) => setCode(event.target.value.toUpperCase())}
            maxLength={12}
            autoComplete="off"
            autoCapitalize="characters"
            spellCheck={false}
            required
          />
          <button type="submit" disabled={pending}>
            Join
          </button>
        </div>
      </form>
      {error !== null && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      <footer className="signed-in">
        {user.avatar !== null && (
          <img src={user.avatar} alt="" width={32} height={32} />
        )}
        <p>{user.displayName}</p>
        {user.signInMethod === 'emailPassword' && (
          <button
            type="button"
            className="button-quiet"
            aria-expanded={showSettings}
            onClick={() => setShowSettings((open) => !open)}
          >
            Account
          </button>
        )}
        <button type="button" className="button-quiet" onClick={onSignOut}>
          Sign out
        </button>
      </footer>
      {showSettings && <AccountSettings />}
    </WelcomePage>
  )
}
