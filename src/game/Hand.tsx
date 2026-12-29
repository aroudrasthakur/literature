import {
  RULESET,
  SET_IDS,
  cardsInSet,
  setIdOf,
  sortCardIds,
  type CardId,
} from '@literature/game-engine/client'
import type { ReactNode } from 'react'
import { SetMark } from '../components/Marks'
import { CardSlot, PlayingCard } from '../components/PlayingCard'
import { SET_NAMES } from '../lib/cards'

export type AskControls = {
  askableCardIds: ReadonlySet<CardId>
  selectedCardId: CardId | null
  disabled: boolean
  onSelect: (cardId: CardId) => void
}

/** The player's own cards, one row per set, with a space for each card they are missing. */
export function Hand({
  cards,
  ask,
}: {
  cards: readonly CardId[]
  ask: AskControls | null
}): ReactNode {
  const heldSetIds = SET_IDS.filter((setId) =>
    cards.some((cardId) => setIdOf(cardId) === setId),
  )

  return (
    <section className="hand" aria-labelledby="hand-title">
      <h2 id="hand-title">
        Your hand <span className="soft">{cards.length}</span>
      </h2>
      {cards.length === 0 && (
        <p className="soft">You have no cards left. Your team plays on.</p>
      )}
      <ul className="hand-sets">
        {heldSetIds.map((setId) => {
          const setCards = cardsInSet(setId)
          const heldCount = setCards.filter((id) => cards.includes(id)).length
          return (
            <li
              key={setId}
              className="hand-set"
              aria-label={`${SET_NAMES[setId]}, you hold ${heldCount} of ${RULESET.cardsPerSet}`}
            >
              <SetMark setId={setId} />
              <div className="hand-row">
                {setCards.map((cardId) =>
                  cards.includes(cardId) ? (
                    <PlayingCard key={cardId} cardId={cardId} />
                  ) : (
                    <CardSlot
                      key={cardId}
                      cardId={cardId}
                      selected={ask?.selectedCardId === cardId}
                      disabled={ask?.disabled}
                      onSelect={
                        ask?.askableCardIds.has(cardId)
                          ? () => ask.onSelect(cardId)
                          : undefined
                      }
                    />
                  ),
                )}
              </div>
            </li>
          )
        })}
      </ul>
    </section>
  )
}

/** Cards laid out in order without the gaps, for catch-up and the final reveal. */
export function CardRow({ cards }: { cards: readonly CardId[] }): ReactNode {
  return (
    <div className="card-row">
      {sortCardIds(cards).map((cardId) => (
        <PlayingCard key={cardId} cardId={cardId} />
      ))}
    </div>
  )
}
