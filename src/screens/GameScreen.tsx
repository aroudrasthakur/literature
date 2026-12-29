import type {
  CardId,
  PublicPhaseView,
  TeamId,
} from '@literature/game-engine/client'
import { useMutation, useQuery } from 'convex/react'
import { type ReactNode, useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../../convex/_generated/api'
import type { Id } from '../../convex/_generated/dataModel'
import { Countdown } from '../components/Countdown'
import { LoadingPage } from '../components/Page'
import { ActionPanel, type TurnDraft } from '../game/ActionPanel'
import type { UiPlayerAction } from '../game/actions'
import { DeclarationForm } from '../game/DeclarationForm'
import { CardRow, Hand } from '../game/Hand'
import { LastPlay } from '../game/LastPlay'
import { Seats, TeamSide } from '../game/TeamSide'
import { useGamePresence } from '../hooks/useGamePresence'
import { remainingMs, type GameClock } from '../lib/clock'
import { errorMessage, rejectedPlayMessage } from '../lib/errors'
import {
  describeDeclaration,
  describePublicEvent,
  describeRequest,
} from '../lib/events'
import { describePhase, waitingHint, type PhaseSummary } from '../lib/phase'
import {
  FAR_SIDE_OFFSETS,
  OWN_SIDE_OFFSETS,
  distinctSeatNames,
  playerIdForSeat,
  visualSeatOffset,
} from '../lib/seats'
import type { Viewer } from '../lib/viewer'
import { CatchupOverlay } from './CatchupOverlay'

const GRACE_MS = 30_000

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
  const [error, setError] = useState<string | null>(null)
  const [pending, setPending] = useState(false)
  const [phaseDraft, setPhaseDraft] = useState<{
    phaseId: number
    draft: TurnDraft
  } | null>(null)
  const pendingActionId = useRef<string | null>(null)
  const dockRef = useRef<HTMLElement>(null)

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
    const seatNames = distinctSeatNames(room?.members ?? [])
    return new Map(
      [...seatNames].map(([seatIndex, name]) => [
        playerIdForSeat(seatIndex),
        name,
      ]),
    )
  }, [room])

  if (room === undefined || gameId === null || view === undefined) {
    return <LoadingPage label="Dealing the cards…" />
  }

  const observation = view.observation
  const publicView = observation.public
  const { phase, players } = publicView
  const activeGameId = gameId
  const activeView = view
  const self = players.find(
    (player) => player.playerId === observation.playerId,
  )
  const viewerSeat = self?.seatIndex ?? 0
  const ownTeam: TeamId = self?.teamId ?? 'A'
  const otherTeam: TeamId = ownTeam === 'A' ? 'B' : 'A'
  const viewer: Viewer = {
    playerId: observation.playerId,
    teamId: ownTeam,
    nameFor: (playerId) => names.get(playerId) ?? playerId,
  }
  const isOver = view.runState === 'finished' || view.runState === 'cancelled'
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
        setError(rejectedPlayMessage(outcome.code))
      }
    } catch (submitError) {
      setError(errorMessage(submitError))
    } finally {
      setPending(false)
      // The pressed button is usually gone by now, so keep keyboard focus nearby.
      dockRef.current?.focus({ preventScroll: true })
    }
  }

  // A draft belongs to one phase, so it disappears as soon as the table moves on.
  const draft =
    phaseDraft?.phaseId === publicView.phaseId ? phaseDraft.draft : null

  function onDraft(next: TurnDraft): void {
    setError(null)
    setPhaseDraft({ phaseId: publicView.phaseId, draft: next })
    dockRef.current?.focus({ preventScroll: true })
  }

  const playersAt = (offsets: readonly number[]) =>
    offsets.flatMap((offset) =>
      players.filter(
        (player) => visualSeatOffset(player.seatIndex, viewerSeat) === offset,
      ),
    )

  const { legalActions } = observation
  const summary = summarize(view.runState, phase, viewer, players)
  const event = publicView.currentPublicEvent
  const timer = <PhaseTimer phase={phase} clock={view.clock} />
  const dockError = error ?? presence.error
  const announcement = [
    publicView.latestRequest !== null && event?.kind === 'turn_started'
      ? Object.values(describeRequest(publicView.latestRequest, viewer)).join(
          ' ',
        )
      : event !== null
        ? describePublicEvent(event, viewer)
        : '',
    summary.title,
  ].join(' ')

  const sides = [otherTeam, ownTeam].map((teamId) => ({
    teamId,
    label: teamId === ownTeam ? 'Your team' : 'Opponents',
    score: publicView.scores[teamId],
    awardedSets: publicView.awardedSets,
    players: playersAt(
      teamId === ownTeam ? OWN_SIDE_OFFSETS : FAR_SIDE_OFFSETS,
    ),
  }))

  if (isOver) {
    const winningTeam =
      result?.winnerTeam ??
      (phase.kind === 'finished' ? phase.winningTeamId : null)
    const lastDeclaration =
      event?.kind === 'game_finished' ? event.lastDeclaration : null
    return (
      <main className="page game">
        <section className="result" aria-live="polite">
          <h1>
            {view.runState === 'cancelled' || winningTeam === null
              ? 'Match cancelled'
              : winningTeam === ownTeam
                ? 'Your team wins'
                : 'The other team wins'}
          </h1>
          {view.runState === 'cancelled' ? (
            <p>Two players lost their connection, so nobody wins this one.</p>
          ) : (
            <p className="result-score">
              {publicView.scores[ownTeam]} to {publicView.scores[otherTeam]}
            </p>
          )}
          {lastDeclaration !== null && (
            <p className="soft">
              {describeDeclaration(lastDeclaration, viewer)}
            </p>
          )}
          <button
            type="button"
            className="button-primary"
            onClick={onLeaveHome}
          >
            Back to home
          </button>
        </section>
        {[...sides].reverse().map((side) => (
          <TeamSide key={side.teamId} {...side}>
            {publicView.finalHands === null ? (
              <Seats players={side.players} phase={null} viewer={viewer} />
            ) : (
              <ul className="final-hands">
                {side.players.map(({ playerId }) => (
                  <li key={playerId}>
                    <h3>
                      {playerId === viewer.playerId
                        ? 'You'
                        : viewer.nameFor(playerId)}
                    </h3>
                    <FinalHand
                      cards={
                        publicView.finalHands?.find(
                          (hand) => hand.playerId === playerId,
                        )?.cards ?? []
                      }
                    />
                  </li>
                ))}
              </ul>
            )}
          </TeamSide>
        ))}
        {publicView.finalHands === null && (
          <Hand cards={observation.ownHand} ask={null} />
        )}
      </main>
    )
  }

  const [opponents, teammates] = sides
  return (
    <main className="page game">
      <h1 className="sr-only">Literature match</h1>
      <p className="sr-only" role="status">
        {announcement}
      </p>
      <section className="table" aria-label="Table">
        <TeamSide {...opponents}>
          <Seats players={opponents.players} phase={phase} viewer={viewer} />
        </TeamSide>
        <div
          className={`table-center${
            legalActions.kind !== 'none' && view.runState === 'running'
              ? ' is-lit'
              : ''
          }`}
        >
          <div className="table-now">
            <h2>{summary.title}</h2>
            <p>{summary.detail}</p>
          </div>
          {view.runState === 'paused' ? (
            view.graceExpiresAt !== null && (
              <GraceTimer expiresAtMs={view.graceExpiresAt} />
            )
          ) : (
            <PhaseTimer
              phase={phase}
              clock={view.clock}
              announce={legalActions.kind !== 'none'}
            />
          )}
          <LastPlay
            request={publicView.latestRequest}
            event={event}
            viewer={viewer}
          />
        </div>
        <TeamSide {...teammates}>
          <Seats players={teammates.players} phase={phase} viewer={viewer} />
        </TeamSide>
      </section>

      {legalActions.kind === 'assignment' && (
        <DeclarationForm
          key={publicView.phaseId}
          actions={legalActions}
          viewer={viewer}
          disabled={!canAct || pending}
          error={dockError}
          timer={timer}
          onSubmit={onSubmit}
        />
      )}
      <Hand
        cards={observation.ownHand}
        ask={
          legalActions.kind === 'question'
            ? {
                askableCardIds: new Set<CardId>(
                  legalActions.requests.map((request) => request.cardId),
                ),
                selectedCardId: draft?.kind === 'ask' ? draft.cardId : null,
                disabled: !canAct || pending,
                onSelect: (cardId) =>
                  onDraft(
                    draft?.kind === 'ask' && draft.cardId === cardId
                      ? null
                      : { kind: 'ask', cardId },
                  ),
              }
            : null
        }
      />
      {legalActions.kind !== 'assignment' && (
        <ActionPanel
          legalActions={legalActions}
          phase={phase}
          players={players}
          ownHand={observation.ownHand}
          viewer={viewer}
          waitingText={
            view.runState === 'paused'
              ? 'Play picks up where it left off.'
              : waitingHint(phase, viewer)
          }
          disabled={!canAct || pending}
          error={dockError}
          timer={timer}
          draft={draft}
          onDraft={onDraft}
          onSubmit={onSubmit}
          dockRef={dockRef}
        />
      )}

      {view.catchupRequired && presence.sessionEpoch !== null && (
        <CatchupOverlay
          gameId={gameId}
          sessionEpoch={presence.sessionEpoch}
          viewer={viewer}
        />
      )}
    </main>
  )
}

function FinalHand({ cards }: { cards: readonly CardId[] }): ReactNode {
  return cards.length === 0 ? (
    <p className="soft">No cards left</p>
  ) : (
    <CardRow cards={cards} />
  )
}

function PhaseTimer({
  phase,
  clock,
  announce = false,
}: {
  phase: PublicPhaseView
  clock: GameClock
  announce?: boolean
}): ReactNode {
  if (phase.kind === 'finished') {
    return null
  }
  const { startsAtMs, expiresAtMs } = phase.deadline
  return (
    <Countdown
      remainingAt={(now) => remainingMs(clock, expiresAtMs, now)}
      totalMs={expiresAtMs - startsAtMs}
      announce={announce}
    />
  )
}

function GraceTimer({ expiresAtMs }: { expiresAtMs: number }): ReactNode {
  return (
    <Countdown
      remainingAt={(now) => Math.max(0, expiresAtMs - now)}
      totalMs={GRACE_MS}
    />
  )
}

function summarize(
  runState: 'running' | 'paused' | 'finished' | 'cancelled',
  phase: PublicPhaseView,
  viewer: Viewer,
  players: Parameters<typeof describePhase>[2],
): PhaseSummary {
  return runState === 'paused'
    ? {
        title: 'Game paused',
        detail:
          'A player lost their connection. A bot takes over if they don’t return in time.',
      }
    : describePhase(phase, viewer, players)
}
