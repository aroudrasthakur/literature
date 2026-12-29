import { RULESET, type TeamId } from '@literature/game-engine/client'
import { useMutation, useQuery } from 'convex/react'
import type { FunctionReturnType } from 'convex/server'
import { type ReactNode, useState } from 'react'
import { api } from '../../convex/_generated/api'
import type { Id } from '../../convex/_generated/dataModel'
import { TeamMark } from '../components/Marks'
import { LoadingPage } from '../components/Page'
import { errorMessage } from '../lib/errors'
import { SEAT_INDEXES, distinctSeatNames, teamForSeat } from '../lib/seats'

type Member = FunctionReturnType<typeof api.rooms.get>['members'][number]

const DEFAULT_BOT_SKILL = 50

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
    return <LoadingPage label="Setting the table…" />
  }

  const isHost = room.hostUserId === user.id
  const self = room.members.find((member) => member.isSelf)
  const names = distinctSeatNames(room.members)
  const nameOf = (member: Member): string =>
    names.get(member.seatIndex) ?? member.displayName
  const openSeats = RULESET.playerCount - room.members.length
  const unready = room.members.filter(
    (member) => member.kind === 'human' && !member.ready,
  )
  const hostName = room.members.find((member) => member.isHost)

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

  const status =
    openSeats > 0
      ? `${openSeats} ${openSeats === 1 ? 'seat' : 'seats'} still open`
      : unready.length > 0
        ? `Waiting for ${unready
            .map((member) => (member.isSelf ? 'you' : nameOf(member)))
            .join(', ')} to be ready`
        : isHost
          ? 'Everyone is ready'
          : `Waiting for ${hostName === undefined ? 'the host' : nameOf(hostName)} to start`

  function renderSeat(seatIndex: (typeof SEAT_INDEXES)[number]): ReactNode {
    const member = room?.members.find((entry) => entry.seatIndex === seatIndex)
    const takeSeat = (label: string): ReactNode =>
      isHost &&
      self !== undefined && (
        <button
          type="button"
          className="button-small"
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
          {label}
        </button>
      )

    if (member === undefined) {
      return (
        <li key={seatIndex} className="lobby-seat is-open">
          <p className="lobby-name">Open seat</p>
          <div className="lobby-controls">{takeSeat('Sit here')}</div>
        </li>
      )
    }
    return (
      <li
        key={seatIndex}
        className={`lobby-seat${member.isSelf ? ' is-self' : ''}`}
      >
        <div className="lobby-person">
          <p className="lobby-name">
            {nameOf(member)}
            {member.isSelf && <span className="soft"> (you)</span>}
          </p>
          <p className="lobby-status">
            {member.kind === 'bot'
              ? 'Bot'
              : member.ready
                ? 'Ready'
                : 'Not ready'}
            {member.isHost ? ' · Host' : ''}
          </p>
        </div>
        {isHost && !member.isSelf && (
          <div className="lobby-controls">
            {takeSeat('Swap with me')}
            <button
              type="button"
              className="button-small button-quiet"
              disabled={pending}
              aria-label={`Remove ${nameOf(member)}`}
              onClick={() =>
                void run(() => removeMember({ roomId, seatIndex }))
              }
            >
              Remove
            </button>
          </div>
        )}
        {isHost && member.kind === 'bot' && (
          <BotSkill
            name={nameOf(member)}
            value={member.botDifficulty ?? DEFAULT_BOT_SKILL}
            onCommit={(difficulty) =>
              run(() => configureBot({ roomId, seatIndex, difficulty }))
            }
          />
        )}
      </li>
    )
  }

  function renderTeam(teamId: TeamId): ReactNode {
    return (
      <section className="panel lobby-team">
        <h2>
          <TeamMark teamId={teamId} />
          Team {teamId}
          {self !== undefined && teamForSeat(self.seatIndex) === teamId && (
            <span className="soft">Your team</span>
          )}
        </h2>
        <ul>
          {SEAT_INDEXES.filter(
            (seatIndex) => teamForSeat(seatIndex) === teamId,
          ).map(renderSeat)}
        </ul>
      </section>
    )
  }

  return (
    <main className="page lobby">
      <header className="lobby-header">
        <h1>
          <span className="lobby-label">Room code</span>
          <span className="room-code">{room.code}</span>
        </h1>
        <CopyCode code={room.code} />
      </header>

      <div className="lobby-teams">
        {renderTeam('A')}
        {renderTeam('B')}
      </div>
      {isHost && room.members.some((member) => member.kind === 'bot') && (
        <p className="soft lobby-note">
          Bot skill is saved for later. For now every bot plays the same way.
        </p>
      )}

      <section className="dock lobby-dock" aria-label="Get started">
        <div className="dock-text">
          <h2 role="status">{status}</h2>
        </div>
        <div className="dock-actions">
          <button
            type="button"
            className="button-quiet"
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
          {isHost && openSeats > 0 && (
            <button
              type="button"
              disabled={pending}
              onClick={() =>
                void run(() =>
                  addBot({ roomId, difficulty: DEFAULT_BOT_SKILL }),
                )
              }
            >
              Add a bot
            </button>
          )}
          {self !== undefined && (
            <button
              type="button"
              className={self.ready ? undefined : 'button-primary'}
              disabled={pending}
              onClick={() =>
                void run(() => setReady({ roomId, ready: !self.ready }))
              }
            >
              {self.ready ? 'Not ready' : 'I’m ready'}
            </button>
          )}
          {isHost && (
            <button
              type="button"
              className={self?.ready ? 'button-primary' : undefined}
              disabled={pending || openSeats > 0 || unready.length > 0}
              onClick={() => void run(() => startGame({ roomId }))}
            >
              Start match
            </button>
          )}
        </div>
        {error !== null && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
      </section>
    </main>
  )
}

/** Saves once when the slider is let go, rather than on every step of the drag. */
function BotSkill({
  name,
  value,
  onCommit,
}: {
  name: string
  value: number
  onCommit: (value: number) => Promise<void>
}): ReactNode {
  const [draft, setDraft] = useState<number | null>(null)
  const shown = draft ?? value

  function commit(): void {
    if (draft === null) {
      return
    }
    if (draft === value) {
      setDraft(null)
      return
    }
    void onCommit(draft).then(() => setDraft(null))
  }

  return (
    <label className="bot-skill">
      Skill
      <input
        type="range"
        min={0}
        max={100}
        value={shown}
        aria-label={`Skill of ${name}`}
        onChange={(event) => setDraft(Number(event.target.value))}
        onPointerUp={commit}
        onKeyUp={commit}
        onBlur={commit}
      />
      <span className="bot-skill-value">{shown}</span>
    </label>
  )
}

function CopyCode({ code }: { code: string }): ReactNode {
  const [status, setStatus] = useState<'idle' | 'copied' | 'failed'>('idle')

  async function copy(): Promise<void> {
    try {
      await navigator.clipboard.writeText(code)
      setStatus('copied')
    } catch {
      setStatus('failed')
    }
  }

  return (
    <div className="copy-code">
      <button type="button" onClick={() => void copy()}>
        {status === 'copied' ? 'Copied' : 'Copy code'}
      </button>
      <p className="soft" role="status">
        {status === 'failed'
          ? 'Couldn’t copy. Select the code instead.'
          : status === 'copied'
            ? 'Send it to your friends.'
            : 'Friends join with this code.'}
      </p>
    </div>
  )
}
