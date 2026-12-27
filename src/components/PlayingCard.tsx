import type { CardId } from '@literature/game-engine/client'
import type { ReactNode } from 'react'
import { cardRank, cardSuitMark, cardTone } from '../lib/cards'

export function PlayingCard({
  cardId,
  selected = false,
  disabled = false,
  onClick,
}: {
  cardId: CardId
  selected?: boolean
  disabled?: boolean
  onClick?: () => void
}): ReactNode {
  const tone = cardTone(cardId)
  const className = [
    'playing-card',
    `playing-card-${tone}`,
    selected ? 'is-selected' : '',
  ]
    .filter((part) => part.length > 0)
    .join(' ')

  const content = (
    <>
      <span className="playing-card-corner">
        <strong>{cardRank(cardId)}</strong>
        <span>{cardSuitMark(cardId)}</span>
      </span>
      <span className="playing-card-pip">{cardSuitMark(cardId)}</span>
      <span className="playing-card-corner is-bottom">
        <strong>{cardRank(cardId)}</strong>
        <span>{cardSuitMark(cardId)}</span>
      </span>
    </>
  )

  if (onClick === undefined) {
    return <div className={className}>{content}</div>
  }

  return (
    <button
      type="button"
      className={className}
      disabled={disabled}
      onClick={onClick}
    >
      {content}
    </button>
  )
}

export function CardBack({
  compact = false,
}: {
  compact?: boolean
}): ReactNode {
  return (
    <div className={compact ? 'card-back is-compact' : 'card-back'} aria-hidden>
      <span />
    </div>
  )
}
