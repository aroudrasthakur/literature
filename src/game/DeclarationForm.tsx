import {
  cardsInSet,
  type LegalActionsView,
} from '@literature/game-engine/client'
import {
  type FormEvent,
  type ReactNode,
  useEffect,
  useRef,
  useState,
} from 'react'
import { PlayingCard } from '../components/PlayingCard'
import { SET_NAMES, cardName } from '../lib/cards'
import type { Viewer } from '../lib/viewer'
import type { UiPlayerAction } from './actions'
import { Dock } from './Dock'

type AssignmentActions = Extract<LegalActionsView, { kind: 'assignment' }>

export function DeclarationForm({
  actions,
  viewer,
  disabled,
  error,
  timer,
  onSubmit,
}: {
  actions: AssignmentActions
  viewer: Viewer
  disabled: boolean
  error: string | null
  timer: ReactNode
  onSubmit: (action: UiPlayerAction) => Promise<void>
}): ReactNode {
  const { setId, fixedSelfCards, choices } = actions
  const [owners, setOwners] = useState<Record<string, string>>({})
  const formRef = useRef<HTMLFormElement>(null)
  const missing = choices.filter(
    (choice) => owners[choice.cardId] === undefined,
  ).length
  const isImpossible = choices.some(
    (choice) => choice.ownerOptions.length === 0,
  )

  useEffect(() => {
    formRef.current?.scrollIntoView({ block: 'start' })
    formRef.current?.focus({ preventScroll: true })
  }, [])

  function submit(event: FormEvent<HTMLFormElement>): void {
    event.preventDefault()
    void onSubmit({
      type: 'SUBMIT_DECLARATION',
      assignments: cardsInSet(setId).map((cardId) => ({
        cardId,
        ownerId: fixedSelfCards.includes(cardId)
          ? viewer.playerId
          : (owners[cardId] ?? ''),
      })),
    })
  }

  return (
    <form
      ref={formRef}
      className="declaration"
      aria-labelledby="declaration-title"
      tabIndex={-1}
      onSubmit={submit}
    >
      <h2 id="declaration-title">Who holds {SET_NAMES[setId]}?</h2>
      <ul className="declaration-cards">
        {cardsInSet(setId).map((cardId) => {
          const choice = choices.find((entry) => entry.cardId === cardId)
          return (
            <li key={cardId}>
              <PlayingCard cardId={cardId} />
              {choice === undefined ? (
                <p className="declaration-own">You</p>
              ) : (
                <div
                  className="segments"
                  role="radiogroup"
                  aria-label={`Who holds the ${cardName(cardId)}?`}
                >
                  {choice.ownerOptions.map((ownerId) => (
                    <label key={ownerId}>
                      <input
                        type="radio"
                        name={cardId}
                        value={ownerId}
                        checked={owners[cardId] === ownerId}
                        disabled={disabled}
                        onChange={() =>
                          setOwners((current) => ({
                            ...current,
                            [cardId]: ownerId,
                          }))
                        }
                      />
                      <span>{viewer.nameFor(ownerId)}</span>
                    </label>
                  ))}
                </div>
              )}
            </li>
          )
        })}
      </ul>
      <Dock
        isLit
        title={
          isImpossible
            ? 'This set can’t be completed'
            : missing === 0
              ? 'Every card is placed'
              : `${missing} ${missing === 1 ? 'card' : 'cards'} left to place`
        }
        detail={
          isImpossible
            ? 'Your teammates have no cards, so the other team takes it when time runs out.'
            : 'One wrong name gives the set to the other team.'
        }
        error={error}
        timer={timer}
      >
        <button
          type="submit"
          className="button-primary"
          disabled={disabled || missing > 0}
        >
          Declare {SET_NAMES[setId]}
        </button>
      </Dock>
    </form>
  )
}
