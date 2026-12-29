import {
  cardDefinition,
  cardsInSet,
  type CardId,
  type SetId,
  type Suit,
} from '@literature/game-engine/client'

export const SET_NAMES: Record<SetId, string> = {
  1: 'Low Spades',
  2: 'Low Clubs',
  3: 'Low Hearts',
  4: 'Low Diamonds',
  5: 'High Spades',
  6: 'High Clubs',
  7: 'High Hearts',
  8: 'High Diamonds',
  9: 'Eights & Jokers',
}

const SUIT_NAMES: Record<Suit, string> = {
  S: 'Spades',
  C: 'Clubs',
  H: 'Hearts',
  D: 'Diamonds',
}

const RANK_NAMES: Record<string, string> = {
  J: 'Jack',
  Q: 'Queen',
  K: 'King',
  A: 'Ace',
}

export function cardName(cardId: CardId): string {
  const card = cardDefinition(cardId)
  if (card.kind === 'joker') {
    return card.color === 'red' ? 'Red Joker' : 'Black Joker'
  }
  return `${RANK_NAMES[card.rank] ?? card.rank} of ${SUIT_NAMES[card.suit]}`
}

/** The suit shared by a whole set, or null for the mixed Eights & Jokers set. */
export function setSuit(setId: SetId): Suit | null {
  if (setId === 9) {
    return null
  }
  const [first] = cardsInSet(setId)
  const card = cardDefinition(first)
  return card.kind === 'standard' ? card.suit : null
}

export function setShortName(setId: SetId): string {
  if (setId === 9) {
    return '8s'
  }
  return setId <= 4 ? 'Low' : 'High'
}

export function isRedCard(cardId: CardId): boolean {
  const card = cardDefinition(cardId)
  return card.kind === 'joker'
    ? card.color === 'red'
    : card.suit === 'H' || card.suit === 'D'
}
