import {
  RULESET,
  setIdOf,
  type CardId,
  type LegalActionsView,
  type PublicPhaseView,
  type PublicPlayerView,
  type SetId,
} from '@literature/game-engine/client'
import { type ReactNode, type Ref, useState } from 'react'
import { SetMark } from '../components/Marks'
import { SET_NAMES, cardName } from '../lib/cards'
import type { Viewer } from '../lib/viewer'
import type { UiPlayerAction } from './actions'
import { Dock } from './Dock'

/** What the active player is lining up. Nothing is sent until they confirm. */
export type TurnDraft =
  { kind: 'ask'; cardId: CardId } | { kind: 'declare' } | null

type Submit = (action: UiPlayerAction) => Promise<void>

export function ActionPanel({
  legalActions,
  phase,
  players,
  ownHand,
  viewer,
  waitingText,
  disabled,
  error,
  timer,
  draft,
  onDraft,
  onSubmit,
  dockRef,
}: {
  legalActions: Exclude<LegalActionsView, { kind: 'assignment' }>
  phase: PublicPhaseView
  players: readonly PublicPlayerView[]
  ownHand: readonly CardId[]
  viewer: Viewer
  waitingText: string
  disabled: boolean
  error: string | null
  timer: ReactNode
  draft: TurnDraft
  onDraft: (draft: TurnDraft) => void
  onSubmit: Submit
  dockRef: Ref<HTMLElement>
}): ReactNode {
  const shared = { ref: dockRef, error }

  switch (legalActions.kind) {
    case 'none':
      return <Dock {...shared} title="Sit tight" detail={waitingText} />

    case 'question': {
      if (draft?.kind === 'ask') {
        const targetIds = legalActions.requests
          .filter((request) => request.cardId === draft.cardId)
          .map((request) => request.targetId)
        return (
          <Dock
            {...shared}
            isLit
            timer={timer}
            title={`Ask for the ${cardName(draft.cardId)}`}
            detail="A miss passes the turn to the player you ask."
          >
            {targetIds.map((targetId) => (
              <button
                key={targetId}
                type="button"
                className="button-primary button-stacked"
                disabled={disabled}
                onClick={() =>
                  void onSubmit({
                    type: 'REQUEST_CARD',
                    cardId: draft.cardId,
                    targetId,
                  })
                }
              >
                <span>Ask {viewer.nameFor(targetId)}</span>
                <small>{cardCountOf(players, targetId)}</small>
              </button>
            ))}
          </Dock>
        )
      }
      if (draft?.kind === 'declare') {
        return (
          <Dock
            {...shared}
            isLit
            timer={timer}
            title="Declare a set?"
            detail="You get 10 seconds to pick one. Once picked, you can’t back out."
          >
            <button type="button" onClick={() => onDraft(null)}>
              Not yet
            </button>
            <button
              type="button"
              className="button-primary"
              disabled={disabled}
              onClick={() => void onSubmit({ type: 'START_DECLARATION' })}
            >
              Pick a set
            </button>
          </Dock>
        )
      }
      return (
        <Dock
          {...shared}
          isLit
          timer={timer}
          title={
            legalActions.requests.length > 0
              ? 'Tap an empty space in your hand to ask for that card'
              : 'You hold every card in your sets, so declare one'
          }
        >
          {legalActions.canStartDeclaration && (
            <button
              type="button"
              disabled={disabled}
              onClick={() => onDraft({ kind: 'declare' })}
            >
              Declare a set
            </button>
          )}
        </Dock>
      )
    }

    case 'set_selection':
      return (
        <Dock
          {...shared}
          isLit
          timer={timer}
          title="Which set are you declaring?"
          detail="Once you lock it in, it can’t be changed."
        >
          <SetPicker
            key={phase.phaseId}
            setIds={legalActions.eligibleSetIds}
            ownHand={ownHand}
            disabled={disabled}
            confirmLabel={(setName) => `Lock in ${setName}`}
            onConfirm={(setId) => void onSubmit({ type: 'SELECT_SET', setId })}
          />
        </Dock>
      )

    case 'endgame_idle':
      if (legalActions.eligibleSetIds.length === 0) {
        return (
          <Dock
            {...shared}
            title="Your team picks the next set"
            detail="You have no cards, so a teammate has to choose."
          />
        )
      }
      return (
        <Dock
          {...shared}
          isLit
          timer={timer}
          title="Which set should your team declare?"
          detail="Your team then votes on who declares it."
        >
          <SetPicker
            key={phase.phaseId}
            setIds={legalActions.eligibleSetIds}
            ownHand={ownHand}
            disabled={disabled}
            confirmLabel={(setName) => `Start with ${setName}`}
            onConfirm={(setId) =>
              void onSubmit({ type: 'INITIATE_ENDGAME_VOTE', setId })
            }
          />
        </Dock>
      )

    case 'teammate_selection':
      return (
        <Dock
          {...shared}
          isLit
          timer={timer}
          title="Who plays next?"
          detail="You are out of cards, so pass the turn to a teammate."
        >
          {legalActions.eligibleTeammateIds.map((teammateId) => (
            <button
              key={teammateId}
              type="button"
              className="button-primary button-stacked"
              disabled={disabled}
              onClick={() =>
                void onSubmit({ type: 'SELECT_TEAMMATE', teammateId })
              }
            >
              <span>Pass to {viewer.nameFor(teammateId)}</span>
              <small>{cardCountOf(players, teammateId)}</small>
            </button>
          ))}
        </Dock>
      )

    case 'voting': {
      const canAct = legalActions.canVote || legalActions.canVolunteer
      return (
        <Dock
          {...shared}
          isLit={canAct}
          timer={canAct ? timer : undefined}
          title={
            phase.kind === 'endgame_vote'
              ? `Who should declare ${SET_NAMES[phase.setId]}?`
              : 'Who should play next?'
          }
          detail={votingDetail(legalActions, viewer)}
        >
          {legalActions.canVolunteer && (
            <button
              type="button"
              disabled={disabled}
              onClick={() => void onSubmit({ type: 'VOLUNTEER' })}
            >
              Volunteer
            </button>
          )}
          {legalActions.candidateIds.map((candidateId) => (
            <button
              key={candidateId}
              type="button"
              className="button-primary button-stacked"
              disabled={disabled || !legalActions.canVote}
              onClick={() => void onSubmit({ type: 'CAST_VOTE', candidateId })}
            >
              <span>
                Vote for{' '}
                {candidateId === viewer.playerId
                  ? 'yourself'
                  : viewer.nameFor(candidateId)}
              </span>
              <small>{voteCountOf(phase, candidateId)}</small>
            </button>
          ))}
        </Dock>
      )
    }

    default: {
      const exhaustive: never = legalActions
      return exhaustive
    }
  }
}

function SetPicker({
  setIds,
  ownHand,
  disabled,
  confirmLabel,
  onConfirm,
}: {
  setIds: readonly SetId[]
  ownHand: readonly CardId[]
  disabled: boolean
  confirmLabel: (setName: string) => string
  onConfirm: (setId: SetId) => void
}): ReactNode {
  const [selected, setSelected] = useState<SetId | null>(null)

  return (
    <>
      <div className="set-choices" role="radiogroup" aria-label="Set">
        {setIds.map((setId) => {
          const held = ownHand.filter((id) => setIdOf(id) === setId).length
          return (
            <label key={setId}>
              <input
                type="radio"
                name="set"
                value={setId}
                checked={selected === setId}
                disabled={disabled}
                aria-label={`${SET_NAMES[setId]}, you hold ${held} of ${RULESET.cardsPerSet}`}
                onChange={() => setSelected(setId)}
              />
              <SetMark setId={setId} />
              <small aria-hidden>
                {held} of {RULESET.cardsPerSet}
              </small>
            </label>
          )
        })}
      </div>
      <button
        type="button"
        className="button-primary"
        disabled={disabled || selected === null}
        onClick={() => {
          if (selected !== null) {
            onConfirm(selected)
          }
        }}
      >
        {selected === null ? 'Choose a set' : confirmLabel(SET_NAMES[selected])}
      </button>
    </>
  )
}

function cardCountOf(
  players: readonly PublicPlayerView[],
  playerId: string,
): string {
  const count =
    players.find((player) => player.playerId === playerId)?.cardCount ?? 0
  return count === 1 ? '1 card' : `${count} cards`
}

function voteCountOf(phase: PublicPhaseView, candidateId: string): string {
  if (phase.kind !== 'turn_vote' && phase.kind !== 'endgame_vote') {
    return ''
  }
  const votes =
    phase.tally.find((entry) => entry.candidateId === candidateId)?.votes ?? 0
  return votes === 1 ? '1 vote' : `${votes} votes`
}

function votingDetail(
  actions: Extract<LegalActionsView, { kind: 'voting' }>,
  viewer: Viewer,
): string {
  if (actions.ownBallot !== null) {
    const choice =
      actions.ownBallot === viewer.playerId
        ? 'yourself'
        : viewer.nameFor(actions.ownBallot)
    return `You voted for ${choice}. Waiting for your teammates.`
  }
  if (actions.candidateIds.length === 0) {
    return 'Nobody has volunteered yet.'
  }
  return `${RULESET.majorityVotes} votes decide it. You vote once a round.`
}
