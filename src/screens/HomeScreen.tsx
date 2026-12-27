import { useMutation, useQuery } from 'convex/react'
import { type FormEvent, type ReactNode, useState } from 'react'
import { api } from '../../convex/_generated/api'
import type { Id } from '../../convex/_generated/dataModel'
import { AccountSettings } from '../auth/AccountSettings'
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

  return (
    <main className="home-screen">
      <section className="paper-card home-hero">
        <p className="eyebrow">College apartment table</p>
        <h1>Literature</h1>
        <p>
          Six friends, two teams, one coffee table. Create a private room or
          join with a code.
        </p>
        {user !== undefined && (
          <p className="home-user">
            {user.avatar !== null && (
              <img src={user.avatar} alt="" width={40} height={40} />
            )}
            Signed in as {user.displayName}
          </p>
        )}
        <div className="home-actions">
          {activeMatch !== null && activeMatch !== undefined && (
            <button
              type="button"
              className="primary-button"
              onClick={() => {
                storeRoomId(activeMatch.roomId)
                onEnterRoom(activeMatch.roomId)
              }}
            >
              Return to your match
            </button>
          )}
          <button
            type="button"
            className="primary-button"
            disabled={pending}
            onClick={() => void onCreate()}
          >
            Create a room
          </button>
          <form className="join-form" onSubmit={(event) => void onJoin(event)}>
            <label>
              Room code
              <input
                value={code}
                onChange={(event) => setCode(event.target.value.toUpperCase())}
                maxLength={12}
                autoComplete="off"
                required
              />
            </label>
            <button type="submit" disabled={pending}>
              Join
            </button>
          </form>
        </div>
        {error !== null && <p role="alert">{error}</p>}
        <div className="home-footer">
          {user?.signInMethod === 'emailPassword' && (
            <button
              type="button"
              onClick={() => setShowSettings((open) => !open)}
            >
              {showSettings ? 'Hide account' : 'Account'}
            </button>
          )}
          <button type="button" onClick={onSignOut}>
            Sign out
          </button>
        </div>
        {showSettings && <AccountSettings />}
      </section>
    </main>
  )
}
