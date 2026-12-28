/**
 * Authored deals. The engine remains the only dealer: this file chooses random
 * words, then calls `initializeGame`. Hands are never written into a GameState.
 */
import { canonicalCardIds, initializeGame } from '@literature/game-engine'
import type { GameState, Seat } from '@literature/game-engine'
import { sortCardIds } from '@literature/game-engine/client'
import type { CardId, PlayerId } from '@literature/game-engine/client'
import { createStream } from '../rng/streams.ts'
import { SEATS } from '../runner/game.ts'

const CARDS = canonicalCardIds()
const HAND_SIZE = 9

export interface AuthoredDeal {
  readonly hands: Readonly<Record<PlayerId, readonly CardId[]>>
  readonly starter: PlayerId
}

export interface InitializedDeal {
  readonly state: GameState
  readonly randomWords: readonly number[]
  readonly hands: AuthoredDeal['hands']
  readonly starter: PlayerId
}

export function wordsForHands(
  hands: readonly (readonly CardId[])[],
  starter: number,
): number[] {
  if (hands.length !== 6) throw new Error('A deal needs six hands')
  if (!Number.isInteger(starter) || starter < 0 || starter > 5) {
    throw new Error('Starter must be a seat index')
  }
  const seen = new Set<CardId>()
  const target = Array<CardId>(54)
  hands.forEach((hand, seat) => {
    if (hand.length !== HAND_SIZE) {
      throw new Error(`Seat ${seat} must hold ${HAND_SIZE} cards`)
    }
    hand.forEach((card, round) => {
      if (seen.has(card)) throw new Error(`Duplicate card ${card}`)
      seen.add(card)
      target[round * 6 + seat] = card
    })
  })
  if (seen.size !== 54) throw new Error('A deal must use every card once')
  const deck = CARDS.slice()
  const words: number[] = []
  for (let index = 53; index >= 1; index -= 1) {
    const from = deck.indexOf(target[index])
    if (from < 0 || from > index) {
      throw new Error('The requested deal cannot be inverted')
    }
    words.push(from)
    ;[deck[index], deck[from]] = [deck[from], deck[index]]
  }
  return [...words, starter]
}

export function initializeAuthoredDeal(input: {
  readonly gameId: string
  readonly deal: AuthoredDeal
  readonly nowMs: number
  readonly seats?: readonly Seat[]
}): InitializedDeal {
  const seats = input.seats ?? SEATS
  const ordered = seats
    .slice()
    .sort((left, right) => left.seatIndex - right.seatIndex)
  const hands = ordered.map((seat) => {
    const cards = input.deal.hands[seat.playerId]
    if (!cards) throw new Error(`Missing hand for ${seat.playerId}`)
    return sortCardIds(cards)
  })
  const starter = ordered.findIndex(
    (seat) => seat.playerId === input.deal.starter,
  )
  if (starter < 0) throw new Error('Starter is not seated')
  const randomWords = wordsForHands(hands, starter)
  const started = initializeGame(
    { gameId: input.gameId, seats: ordered },
    { nowMs: input.nowMs, randomWords },
  )
  if (!started.ok) throw new Error(started.error.code)
  for (const seat of ordered) {
    const dealt = started.state.hands.find(
      (hand) => hand.playerId === seat.playerId,
    )
    const wanted = sortCardIds(input.deal.hands[seat.playerId] ?? [])
    if (!dealt || dealt.cards.join() !== wanted.join()) {
      throw new Error('The engine deal did not match the authored hands')
    }
  }
  if (
    started.state.phase.kind !== 'question' ||
    started.state.phase.activePlayerId !== input.deal.starter
  ) {
    throw new Error('The engine starter did not match the authored starter')
  }
  return {
    state: started.state,
    randomWords: randomWords.slice(0, started.randomWordsConsumed),
    hands: input.deal.hands,
    starter: input.deal.starter,
  }
}

export function completePartialDeal(input: {
  readonly specified: Readonly<Partial<Record<PlayerId, readonly CardId[]>>>
  readonly masterSeed: string
  readonly corpus: string
  readonly index: number
  readonly starter?: PlayerId
}): AuthoredDeal {
  const assigned = new Map<PlayerId, CardId[]>()
  const used = new Set<CardId>()
  for (const seat of SEATS) {
    const cards = [...(input.specified[seat.playerId] ?? [])]
    if (cards.length > HAND_SIZE) {
      throw new Error(`${seat.playerId} has more than ${HAND_SIZE} cards`)
    }
    for (const card of cards) {
      if (used.has(card)) throw new Error(`Duplicate card ${card}`)
      used.add(card)
    }
    assigned.set(seat.playerId, cards)
  }
  const remaining = CARDS.filter((card) => !used.has(card))
  const stream = createStream({
    masterSeed: input.masterSeed,
    corpus: input.corpus,
    scope: 'deal',
    index: input.index,
    stream: 'deal',
  })
  const order = remaining.slice()
  for (let index = order.length - 1; index >= 1; index -= 1) {
    const swapWith = stream.source(index).int(index + 1)
    ;[order[index], order[swapWith]] = [order[swapWith], order[index]]
  }
  let next = 0
  const hands = {} as Record<PlayerId, CardId[]>
  for (const seat of SEATS) {
    const cards = assigned.get(seat.playerId) ?? []
    while (cards.length < HAND_SIZE) {
      const card = order[next]
      next += 1
      if (!card) throw new Error('Partial deal ran out of cards')
      cards.push(card)
    }
    hands[seat.playerId] = sortCardIds(cards)
  }
  const starter =
    input.starter ?? SEATS[stream.source(99).int(SEATS.length)].playerId
  return { hands, starter }
}

export function handsFromState(
  state: GameState,
): Readonly<Record<PlayerId, readonly CardId[]>> {
  return Object.fromEntries(
    state.hands.map((hand) => [hand.playerId, hand.cards]),
  )
}
