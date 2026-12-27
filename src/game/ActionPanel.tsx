import type {
  CardId,
  LegalActionsView,
  PlayerId,
  SetId,
} from '@literature/game-engine/client'
import { cardsInSet } from '@literature/game-engine/client'
import { type ReactNode, useMemo, useState } from 'react'
import { PlayingCard } from '../components/PlayingCard'
import { SET_NAMES } from '../lib/cards'
import type { UiPlayerAction } from './actions'

export function ActionPanel({
  legalActions,
  selfId,
  disabled,
  nameFor,
  onSubmit,
}: {
  legalActions: LegalActionsView
  selfId: string
  disabled: boolean
  nameFor: (playerId: string) => string
  onSubmit: (action: UiPlayerAction) => Promise<void>
}): ReactNode {
  if (legalActions.kind === 'none') {
    return (
      <section className="action-panel paper-card">
        <p>Waiting for the table…</p>
      </section>
    )
  }

  if (legalActions.kind === 'question') {
    return (
      <QuestionActions
        requests={legalActions.requests}
        canStartDeclaration={legalActions.canStartDeclaration}
        disabled={disabled}
        nameFor={nameFor}
        onSubmit={onSubmit}
      />
    )
  }

  if (legalActions.kind === 'set_selection') {
    return (
      <section className="action-panel paper-card">
        <h2>Choose a set to declare</h2>
        <div className="chip-row">
          {legalActions.eligibleSetIds.map((setId) => (
            <button
              key={setId}
              type="button"
              disabled={disabled}
              onClick={() => void onSubmit({ type: 'SELECT_SET', setId })}
            >
              {SET_NAMES[setId]}
            </button>
          ))}
        </div>
      </section>
    )
  }

  if (legalActions.kind === 'assignment') {
    return (
      <AssignmentActions
        setId={legalActions.setId}
        fixedSelfCards={legalActions.fixedSelfCards}
        choices={legalActions.choices}
        selfId={selfId}
        disabled={disabled}
        nameFor={nameFor}
        onSubmit={onSubmit}
      />
    )
  }

  if (legalActions.kind === 'teammate_selection') {
    return (
      <section className="action-panel paper-card">
        <h2>Pass the turn</h2>
        <div className="chip-row">
          {legalActions.eligibleTeammateIds.map((teammateId) => (
            <button
              key={teammateId}
              type="button"
              disabled={disabled}
              onClick={() =>
                void onSubmit({ type: 'SELECT_TEAMMATE', teammateId })
              }
            >
              {nameFor(teammateId)}
            </button>
          ))}
        </div>
      </section>
    )
  }

  if (legalActions.kind === 'endgame_idle') {
    return (
      <section className="action-panel paper-card">
        <h2>Start an endgame declaration</h2>
        <div className="chip-row">
          {legalActions.eligibleSetIds.map((setId) => (
            <button
              key={setId}
              type="button"
              disabled={disabled}
              onClick={() =>
                void onSubmit({ type: 'INITIATE_ENDGAME_VOTE', setId })
              }
            >
              {SET_NAMES[setId]}
            </button>
          ))}
        </div>
      </section>
    )
  }

  return (
    <section className="action-panel paper-card">
      <h2>Vote</h2>
      {legalActions.ownBallot !== null && (
        <p>You voted for {nameFor(legalActions.ownBallot)}.</p>
      )}
      {legalActions.canVolunteer && (
        <button
          type="button"
          disabled={disabled}
          onClick={() => void onSubmit({ type: 'VOLUNTEER' })}
        >
          Volunteer to declare
        </button>
      )}
      {legalActions.canVote && (
        <div className="chip-row">
          {legalActions.candidateIds.map((candidateId) => (
            <button
              key={candidateId}
              type="button"
              disabled={disabled}
              onClick={() => void onSubmit({ type: 'CAST_VOTE', candidateId })}
            >
              {nameFor(candidateId)}
            </button>
          ))}
        </div>
      )}
    </section>
  )
}

function QuestionActions({
  requests,
  canStartDeclaration,
  disabled,
  nameFor,
  onSubmit,
}: {
  requests: readonly { cardId: CardId; targetId: PlayerId }[]
  canStartDeclaration: boolean
  disabled: boolean
  nameFor: (playerId: string) => string
  onSubmit: (action: UiPlayerAction) => Promise<void>
}): ReactNode {
  const targets = useMemo(() => {
    return [...new Set(requests.map((request) => request.targetId))]
  }, [requests])
  const [targetId, setTargetId] = useState<string | null>(targets[0] ?? null)
  const cardsForTarget = requests
    .filter((request) => request.targetId === targetId)
    .map((request) => request.cardId)

  return (
    <section className="action-panel paper-card">
      <h2>Ask for a card</h2>
      <div className="chip-row">
        {targets.map((id) => (
          <button
            key={id}
            type="button"
            className={id === targetId ? 'is-selected' : ''}
            disabled={disabled}
            onClick={() => setTargetId(id)}
          >
            {nameFor(id)}
          </button>
        ))}
      </div>
      <div className="hand-row">
        {cardsForTarget.map((cardId) => (
          <PlayingCard
            key={cardId}
            cardId={cardId}
            disabled={disabled || targetId === null}
            onClick={() => {
              if (targetId !== null) {
                void onSubmit({ type: 'REQUEST_CARD', cardId, targetId })
              }
            }}
          />
        ))}
      </div>
      {canStartDeclaration && (
        <button
          type="button"
          disabled={disabled}
          onClick={() => void onSubmit({ type: 'START_DECLARATION' })}
        >
          Declare a set
        </button>
      )}
    </section>
  )
}

function AssignmentActions({
  setId,
  fixedSelfCards,
  choices,
  selfId,
  disabled,
  nameFor,
  onSubmit,
}: {
  setId: SetId
  fixedSelfCards: readonly CardId[]
  choices: readonly { cardId: CardId; ownerOptions: readonly PlayerId[] }[]
  selfId: string
  disabled: boolean
  nameFor: (playerId: string) => string
  onSubmit: (action: UiPlayerAction) => Promise<void>
}): ReactNode {
  const [owners, setOwners] = useState<Record<string, string>>({})
  const complete = choices.every(
    (choice) => owners[choice.cardId] !== undefined,
  )

  return (
    <section className="action-panel paper-card">
      <h2>Assign {SET_NAMES[setId]}</h2>
      <ul className="assignment-list">
        {cardsInSet(setId).map((cardId) => {
          const selfOwned = fixedSelfCards.includes(cardId)
          const choice = choices.find((entry) => entry.cardId === cardId)
          return (
            <li key={cardId}>
              <PlayingCard cardId={cardId} />
              {selfOwned ? (
                <p>You hold this card.</p>
              ) : (
                <div className="chip-row">
                  {choice?.ownerOptions.map((ownerId) => (
                    <button
                      key={ownerId}
                      type="button"
                      className={
                        owners[cardId] === ownerId ? 'is-selected' : ''
                      }
                      disabled={disabled}
                      onClick={() =>
                        setOwners((current) => ({
                          ...current,
                          [cardId]: ownerId,
                        }))
                      }
                    >
                      {nameFor(ownerId)}
                    </button>
                  ))}
                </div>
              )}
            </li>
          )
        })}
      </ul>
      <button
        type="button"
        className="primary-button"
        disabled={disabled || !complete}
        onClick={() => {
          void onSubmit({
            type: 'SUBMIT_DECLARATION',
            assignments: cardsInSet(setId).map((cardId) => ({
              cardId,
              ownerId: fixedSelfCards.includes(cardId)
                ? selfId
                : (owners[cardId] ?? ''),
            })),
          })
        }}
      >
        Submit declaration
      </button>
    </section>
  )
}
