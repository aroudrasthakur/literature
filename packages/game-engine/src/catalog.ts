import type {
  CardDefinition,
  CardId,
  Rank,
  SetId,
  Suit,
} from './client-types.ts'

const SUITS: readonly Suit[] = ['S', 'C', 'H', 'D']
const LOW_RANKS: readonly Rank[] = ['2', '3', '4', '5', '6', '7']
const HIGH_RANKS: readonly Rank[] = ['9', '10', 'J', 'Q', 'K', 'A']
const SET9_CARDS: readonly CardId[] = [
  'C:8',
  'H:8',
  'D:8',
  'S:8',
  'JOKER:RED',
  'JOKER:BLACK',
]

function standard(suit: Suit, rank: Rank, setId: SetId): CardDefinition {
  return {
    kind: 'standard',
    id: `${suit}:${rank}`,
    suit,
    rank,
    setId,
  }
}

function buildCatalog(): readonly CardDefinition[] {
  const cards: CardDefinition[] = []
  for (let index = 0; index < SUITS.length; index += 1) {
    const suit = SUITS[index]
    const setId = (index + 1) as SetId
    for (const rank of LOW_RANKS) {
      cards.push(standard(suit, rank, setId))
    }
  }
  for (let index = 0; index < SUITS.length; index += 1) {
    const suit = SUITS[index]
    const setId = (index + 5) as SetId
    for (const rank of HIGH_RANKS) {
      cards.push(standard(suit, rank, setId))
    }
  }
  for (const id of SET9_CARDS) {
    if (id === 'JOKER:RED' || id === 'JOKER:BLACK') {
      cards.push({
        kind: 'joker',
        id,
        color: id === 'JOKER:RED' ? 'red' : 'black',
        setId: 9,
      })
    } else {
      const suit = id[0] as Suit
      cards.push(standard(suit, '8', 9))
    }
  }
  return cards
}

const CATALOG_LIST = buildCatalog()

const CATALOG_BY_ID: ReadonlyMap<string, CardDefinition> = new Map(
  CATALOG_LIST.map((card) => [card.id, card]),
)

const ORDER_BY_ID: ReadonlyMap<string, number> = new Map(
  CATALOG_LIST.map((card, index) => [card.id, index]),
)

const SET_CARDS: ReadonlyMap<SetId, readonly CardId[]> = (() => {
  const grouped = new Map<SetId, CardId[]>()
  for (const card of CATALOG_LIST) {
    const existing = grouped.get(card.setId)
    if (existing) {
      existing.push(card.id)
    } else {
      grouped.set(card.setId, [card.id])
    }
  }
  return grouped
})()

export const SET_IDS: readonly SetId[] = [1, 2, 3, 4, 5, 6, 7, 8, 9]

export function catalogCards(): readonly CardDefinition[] {
  return CATALOG_LIST.map((card) => ({ ...card }))
}

export function canonicalCardIds(): readonly CardId[] {
  return CATALOG_LIST.map((card) => card.id)
}

export function isCardId(value: string): value is CardId {
  return CATALOG_BY_ID.has(value)
}

export function cardDefinition(cardId: CardId): CardDefinition {
  const card = CATALOG_BY_ID.get(cardId)
  if (!card) {
    throw new Error('Unknown card')
  }
  return { ...card }
}

export function setIdOf(cardId: CardId): SetId {
  return cardDefinition(cardId).setId
}

export function cardsInSet(setId: SetId): readonly CardId[] {
  const cards = SET_CARDS.get(setId)
  if (!cards) {
    throw new Error('Unknown set')
  }
  return cards.slice()
}

export function isSetId(value: number): value is SetId {
  return Number.isInteger(value) && value >= 1 && value <= 9
}

export function compareCardIds(left: CardId, right: CardId): number {
  return (ORDER_BY_ID.get(left) ?? 0) - (ORDER_BY_ID.get(right) ?? 0)
}

export function sortCardIds(cards: readonly CardId[]): CardId[] {
  return cards.slice().sort(compareCardIds)
}
