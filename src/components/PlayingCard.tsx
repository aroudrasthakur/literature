import { cardDefinition, type CardId } from '@literature/game-engine/client'
import type { ReactNode } from 'react'
import { cardName, isRedCard } from '../lib/cards'
import { JokerMark, SuitMark } from './Marks'

function CardFace({ cardId }: { cardId: CardId }): ReactNode {
  const card = cardDefinition(cardId)
  if (card.kind === 'joker') {
    return (
      <>
        <span className="card-joker">
          {card.color === 'red' ? 'Red' : 'Black'}
          <br />
          Joker
        </span>
        <JokerMark color={card.color} />
      </>
    )
  }
  return (
    <>
      <span className="card-rank">{card.rank}</span>
      <SuitMark suit={card.suit} />
    </>
  )
}

export function PlayingCard({ cardId }: { cardId: CardId }): ReactNode {
  return (
    <span
      className={`card${isRedCard(cardId) ? ' is-red' : ''}`}
      role="img"
      aria-label={cardName(cardId)}
    >
      <CardFace cardId={cardId} />
    </span>
  )
}

/** The place of a card the player does not hold. It becomes a button when the server allows asking for it. */
export function CardSlot({
  cardId,
  selected = false,
  disabled = false,
  onSelect,
}: {
  cardId: CardId
  selected?: boolean
  disabled?: boolean
  onSelect?: () => void
}): ReactNode {
  const className = `card card-slot${isRedCard(cardId) ? ' is-red' : ''}`
  if (onSelect === undefined) {
    return (
      <span className={className} aria-hidden>
        <CardFace cardId={cardId} />
      </span>
    )
  }
  return (
    <button
      type="button"
      className={className}
      aria-pressed={selected}
      aria-label={`Ask for the ${cardName(cardId)}`}
      disabled={disabled}
      onClick={onSelect}
    >
      <CardFace cardId={cardId} />
    </button>
  )
}
