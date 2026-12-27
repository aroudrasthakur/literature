import {
  sortCardIds,
  type PublicPhaseView,
} from '@literature/game-engine/client'
import { useMutation, useQuery } from 'convex/react'
import { type ReactNode, useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../../convex/_generated/api'
import type { Id } from '../../convex/_generated/dataModel'
import { CardBack, PlayingCard } from '../components/PlayingCard'
import { ActionPanel } from '../game/ActionPanel'
import type { UiPlayerAction } from '../game/actions'
import { useGamePresence } from '../hooks/useGamePresence'
import { useNow } from '../hooks/useNow'
import { SET_NAMES, cardLabel } from '../lib/cards'
import { formatSeconds, remainingMs } from '../lib/clock'
import { errorMessage } from '../lib/errors'
import { describePublicEvent } from '../lib/events'
import { playerIdForSeat, visualSeatOffset } from '../lib/seats'
import { CatchupOverlay } from './CatchupOverlay'

export function GameScreen({
  roomId,
  onLeaveHome,
}: {
  roomId: Id<'rooms'>
  onLeaveHome: () => void
}): ReactNode {
  const room = useQuery(api.rooms.get, { roomId })
  const gameId = room?.activeGameId ?? null
  const view = useQuery(
    api.games.getView,
    gameId === null ? 'skip' : { gameId },
  )
  const result = useQuery(
    api.results.get,
    gameId === null ? 'skip' : { gameId },
  )
  const submitAction = useMutation(api.games.submitAction)
  const acknowledgeLive = useMutation(api.catchup.acknowledgeLive)
  const presence = useGamePresence(
    gameId,
    view?.runState === 'running' || view?.runState === 'paused',
  )
  const now = useNow()
  const [error, setError] = useState<string | null>(null)
  const [pending, setPending] = useState(false)
  const pendingActionId = useRef<string | null>(null)

  useEffect(() => {
    if (
      gameId === null ||
      view === undefined ||
      presence.sessionEpoch === null ||
      view.catchupRequired ||
      view.deliveryTail <= view.acknowledgedSequence
    ) {
      return
    }
    void acknowledgeLive({
      gameId,
      sessionEpoch: presence.sessionEpoch,
      sequence: view.deliveryTail,
    }).catch(() => undefined)
  }, [acknowledgeLive, gameId, presence.sessionEpoch, view])

  const names = useMemo(() => {
    const map = new Map<string, string>()
    if (room === undefined) {
      return map
    }
    for (const member of room.members) {
      map.set(playerIdForSeat(member.seatIndex), member.displayName)
    }
    return map
  }, [room])

  function nameFor(playerId: string): string {
    return names.get(playerId) ?? playerId
  }

  if (room === undefined || gameId === null || view === undefined) {
    return (
      <main className="home-screen">
        <p className="paper-card">Dealing the cards…</p>
      </main>
    )
  }

  const observation = view.observation
  const publicView = observation.public
  const activeGameId = gameId
  const activeView = view
  const self = publicView.players.find(
    (player) => player.playerId === observation.playerId,
  )
  const viewerSeat = self?.seatIndex ?? 0
  const canAct =
    activeView.runState === 'running' &&
    !activeView.catchupRequired &&
    presence.sessionEpoch !== null &&
    presence.error === null &&
    observation.legalActions.kind !== 'none'

  async function onSubmit(action: UiPlayerAction): Promise<void> {
    if (presence.sessionEpoch === null) {
      setError('This connection is no longer active.')
      return
    }
    setPending(true)
    setError(null)
    const actionId = pendingActionId.current ?? crypto.randomUUID()
    pendingActionId.current = actionId
    try {
      const outcome = await submitAction({
        gameId: activeGameId,
        actionId,
        expectedPhaseId: publicView.phaseId,
        expectedRevision: publicView.revision,
        controllerEpoch: activeView.controllerEpoch,
        sessionEpoch: presence.sessionEpoch,
        action,
      })
      pendingActionId.current = null
      if (outcome.status === 'rejected') {
        setError(`That play was not accepted (${outcome.code}).`)
      }
    } catch (submitError) {
      setError(errorMessage(submitError))
    } finally {
      setPending(false)
    }
  }

  const deadline = deadlineOf(publicView.phase)
  const timer =
    deadline === null
      ? null
      : formatSeconds(remainingMs(view.clock, deadline, now))

  return (
    <main className="game-screen">
      <header className="table-hud">
        <div className="score-pills">
          <span className="score-pill team-a">
            Team A · {publicView.scores.A}
          </span>
          <span className="score-pill team-b">
            Team B · {publicView.scores.B}
          </span>
        </div>
        <p className="turn-banner">
          {view.runState === 'paused'
            ? 'The table is paused while a friend reconnects.'
            : view.runState === 'cancelled'
              ? 'This match was cancelled.'
              : describePublicEvent(publicView.currentPublicEvent, nameFor)}
          {timer !== null && view.runState === 'running' ? ` · ${timer}` : ''}
        </p>
      </header>

      {view.runState === 'paused' && view.graceExpiresAt !== null && (
        <p className="status-banner">
          Reconnect window:{' '}
          {formatSeconds(Math.max(0, view.graceExpiresAt - now))}
        </p>
      )}

      {publicView.latestRequest !== null && (
        <p className="status-banner">
          {nameFor(publicView.latestRequest.requesterId)} asked{' '}
          {nameFor(publicView.latestRequest.targetId)} for{' '}
          {cardLabel(publicView.latestRequest.cardId)}
          {publicView.latestRequest.outcome === 'success'
            ? ' · the card changed hands'
            : ' · no luck that time'}
        </p>
      )}

      <section className="coffee-table">
        {publicView.players.map((player) => {
          const offset = visualSeatOffset(player.seatIndex, viewerSeat)
          const isSelf = player.playerId === observation.playerId
          return (
            <article
              key={player.playerId}
              className={`table-seat visual-${offset} team-${player.teamId.toLowerCase()}${
                isActivePlayer(publicView.phase, player.playerId)
                  ? ' is-active'
                  : ''
              }`}
            >
              <p className="seat-name">{nameFor(player.playerId)}</p>
              <p className="seat-meta">
                Team {player.teamId} · {player.cardCount} cards
              </p>
              {!isSelf && (
                <div className="opponent-backs">
                  {Array.from({ length: Math.min(player.cardCount, 5) }).map(
                    (_, index) => (
                      <CardBack key={index} compact />
                    ),
                  )}
                </div>
              )}
            </article>
          )
        })}

        <div className="table-center">
          {publicView.latestRequest !== null ? (
            <div className="latest-request">
              <PlayingCard cardId={publicView.latestRequest.cardId} />
            </div>
          ) : view.runState === 'finished' ? (
            <p>The last set is on the table.</p>
          ) : (
            <p>Ask an opponent for a card from a set you already hold.</p>
          )}
          <div className="set-tray">
            {publicView.awardedSets.map((award) => (
              <span
                key={award.setId}
                className={`set-chip team-${award.winningTeamId.toLowerCase()}`}
              >
                {SET_NAMES[award.setId]}
              </span>
            ))}
          </div>
        </div>
      </section>

      {publicView.finalHands !== null && (
        <section className="paper-card final-hands">
          <h2>Final hands</h2>
          {publicView.finalHands.map((hand) => (
            <div key={hand.playerId}>
              <p>{nameFor(hand.playerId)}</p>
              <div className="hand-row">
                {sortCardIds(hand.cards).map((cardId) => (
                  <PlayingCard key={cardId} cardId={cardId} />
                ))}
              </div>
            </div>
          ))}
        </section>
      )}

      {view.runState !== 'finished' && view.runState !== 'cancelled' && (
        <ActionPanel
          legalActions={observation.legalActions}
          selfId={observation.playerId}
          disabled={!canAct || pending}
          nameFor={nameFor}
          onSubmit={onSubmit}
        />
      )}

      <section className="own-hand">
        <p className="eyebrow">Your hand</p>
        <div className="hand-row">
          {sortCardIds(observation.ownHand).map((cardId) => (
            <PlayingCard key={cardId} cardId={cardId} />
          ))}
        </div>
      </section>

      {(view.runState === 'finished' || view.runState === 'cancelled') && (
        <section className="paper-card results-card">
          {view.runState === 'cancelled' ? (
            <h2>Match cancelled</h2>
          ) : (
            <h2>
              Team{' '}
              {result?.winnerTeam ??
                (publicView.phase.kind === 'finished'
                  ? publicView.phase.winningTeamId
                  : '')}{' '}
              wins
            </h2>
          )}
          {result !== null && result !== undefined && (
            <p>
              Final score {result.scoreA}–{result.scoreB}
            </p>
          )}
          <button
            type="button"
            className="primary-button"
            onClick={onLeaveHome}
          >
            Back to the apartment
          </button>
        </section>
      )}

      {(error !== null || presence.error !== null) && (
        <p className="status-banner" role="alert">
          {error ?? presence.error}
        </p>
      )}

      {view.catchupRequired && presence.sessionEpoch !== null && (
        <CatchupOverlay
          gameId={gameId}
          sessionEpoch={presence.sessionEpoch}
          nameFor={nameFor}
        />
      )}
    </main>
  )
}

function deadlineOf(phase: PublicPhaseView): number | null {
  if (phase.kind === 'finished') {
    return null
  }
  return phase.deadline.expiresAtMs
}

function isActivePlayer(phase: PublicPhaseView, playerId: string): boolean {
  switch (phase.kind) {
    case 'question':
      return phase.activePlayerId === playerId
    case 'set_selection':
    case 'assignment':
      return phase.declarerId === playerId
    case 'teammate_selection':
      return phase.outgoingPlayerId === playerId
    default:
      return false
  }
}
