import {
  cardDefinition,
  type CardId,
  type SetId,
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

const SUIT_MARK: Record<string, string> = {
  S: '♠',
  C: '♣',
  H: '♥',
  D: '♦',
}

export function cardLabel(cardId: CardId): string {
  const card = cardDefinition(cardId)
  if (card.kind === 'joker') {
    return card.color === 'red' ? 'Red Joker' : 'Black Joker'
  }
  return `${card.rank}${SUIT_MARK[card.suit]}`
}

export function cardRank(cardId: CardId): string {
  const card = cardDefinition(cardId)
  return card.kind === 'joker' ? 'Jk' : card.rank
}

export function cardSuitMark(cardId: CardId): string {
  const card = cardDefinition(cardId)
  if (card.kind === 'joker') {
    return card.color === 'red' ? '★' : '✦'
  }
  return SUIT_MARK[card.suit] ?? ''
}

export function cardTone(
  cardId: CardId,
): 'red' | 'black' | 'joker-red' | 'joker-black' {
  const card = cardDefinition(cardId)
  if (card.kind === 'joker') {
    return card.color === 'red' ? 'joker-red' : 'joker-black'
  }
  return card.suit === 'H' || card.suit === 'D' ? 'red' : 'black'
}
