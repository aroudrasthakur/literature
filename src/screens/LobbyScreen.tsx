import { useMutation, useQuery } from 'convex/react'
import { type ReactNode, useState } from 'react'
import { api } from '../../convex/_generated/api'
import type { Id } from '../../convex/_generated/dataModel'
import { errorMessage } from '../lib/errors'

const SEAT_INDEXES = [0, 1, 2, 3, 4, 5] as const

export function LobbyScreen({
  roomId,
  onLeave,
}: {
  roomId: Id<'rooms'>
  onLeave: () => void
}): ReactNode {
  const room = useQuery(api.rooms.get, { roomId })
  const user = useQuery(api.users.me)
  const setReady = useMutation(api.rooms.setReady)
  const addBot = useMutation(api.rooms.addBot)
  const configureBot = useMutation(api.rooms.configureBot)
  const startGame = useMutation(api.rooms.startGame)
  const leave = useMutation(api.rooms.leave)
  const removeMember = useMutation(api.rooms.removeMember)
  const moveSeat = useMutation(api.rooms.moveSeat)
  const [error, setError] = useState<string | null>(null)
  const [pending, setPending] = useState(false)

  if (room === undefined || user === undefined) {
    return (
      <main className="home-screen">
        <p className="paper-card">Setting the table…</p>
      </main>
    )
  }

  const isHost = room.hostUserId === user.id
  const self = room.members.find((member) => member.isSelf)
  const occupied = new Map(
    room.members.map((member) => [member.seatIndex, member]),
  )

  async function run(action: () => Promise<unknown>): Promise<void> {
    setPending(true)
    setError(null)
    try {
      await action()
    } catch (actionError) {
      setError(errorMessage(actionError))
    } finally {
      setPending(false)
    }
  }

  return (
    <main className="lobby-screen">
      <header className="table-hud">
        <div>
          <p className="eyebrow">Private room</p>
          <h1>Room {room.code}</h1>
        </div>
        <p>Share this code so friends can sit down.</p>
      </header>

      <section className="lobby-table">
        {SEAT_INDEXES.map((seatIndex) => {
          const member = occupied.get(seatIndex)
          const team = seatIndex % 2 === 0 ? 'A' : 'B'
          return (
            <article
              key={seatIndex}
              className={`lobby-seat team-${team.toLowerCase()} seat-${seatIndex}`}
            >
              <p className="seat-team">Team {team}</p>
              {member === undefined ? (
                <>
                  <h2>Open seat</h2>
                  {isHost && self !== undefined && (
                    <button
                      type="button"
                      disabled={pending}
                      onClick={() =>
                        void run(() =>
                          moveSeat({
                            roomId,
                            fromSeat: self.seatIndex,
                            toSeat: seatIndex,
                          }),
                        )
                      }
                    >
                      Sit here
                    </button>
                  )}
                </>
              ) : (
                <>
                  <h2>{member.displayName}</h2>
                  <p>
                    {member.kind === 'bot'
                      ? `Bot · ${member.botDifficulty ?? 50}`
                      : member.ready
                        ? 'Ready'
                        : 'Not ready'}
                    {member.isHost ? ' · Host' : ''}
                  </p>
                  {isHost && member.kind === 'bot' && (
                    <label className="bot-difficulty">
                      Skill
                      <input
                        type="range"
                        min={0}
                        max={100}
                        value={member.botDifficulty ?? 50}
                        disabled={pending}
                        onChange={(event) =>
                          void run(() =>
                            configureBot({
                              roomId,
                              seatIndex,
                              difficulty: Number(event.target.value),
                            }),
                          )
                        }
                      />
                    </label>
                  )}
                  {isHost && !member.isSelf && (
                    <div className="seat-host-actions">
                      {self !== undefined && (
                        <button
                          type="button"
                          disabled={pending}
                          onClick={() =>
                            void run(() =>
                              moveSeat({
                                roomId,
                                fromSeat: self.seatIndex,
                                toSeat: seatIndex,
                              }),
                            )
                          }
                        >
                          Swap with me
                        </button>
                      )}
                      <button
                        type="button"
                        disabled={pending}
                        onClick={() =>
                          void run(() => removeMember({ roomId, seatIndex }))
                        }
                      >
                        Remove
                      </button>
                    </div>
                  )}
                </>
              )}
            </article>
          )
        })}
      </section>

      <footer className="lobby-footer paper-card">
        {self !== undefined && (
          <button
            type="button"
            className="primary-button"
            disabled={pending}
            onClick={() =>
              void run(() => setReady({ roomId, ready: !self.ready }))
            }
          >
            {self.ready ? 'Not ready' : 'Ready'}
          </button>
        )}
        {isHost && room.members.length < 6 && (
          <button
            type="button"
            disabled={pending}
            onClick={() => void run(() => addBot({ roomId, difficulty: 50 }))}
          >
            Add bot
          </button>
        )}
        {isHost && (
          <button
            type="button"
            className="primary-button"
            disabled={pending}
            onClick={() => void run(() => startGame({ roomId }))}
          >
            Start match
          </button>
        )}
        <button
          type="button"
          disabled={pending}
          onClick={() =>
            void run(async () => {
              await leave({ roomId })
              onLeave()
            })
          }
        >
          Leave room
        </button>
        {error !== null && <p role="alert">{error}</p>}
      </footer>
    </main>
  )
}
