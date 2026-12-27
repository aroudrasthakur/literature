/**
 * What a seat can work out about hidden cards from its own observation and
 * memory. Facts are deduced exactly; the remaining chances are estimates.
 *
 * Every card movement is public. So with a complete memory, a card whose place
 * is unknown has not moved since the deal, and anything ruled out stays so.
 */
import {
  canonicalCardIds,
  SET_IDS,
  setIdOf,
} from '@literature/game-engine/client'
import type {
  CardId,
  PlayerId,
  PlayerObservation,
  PublicPlayerView,
  SetId,
} from '@literature/game-engine/client'
import type { PolicyMemory } from './types.ts'

export const CARDS: readonly CardId[] = canonicalCardIds()
const INDEX = new Map(CARDS.map((card, index) => [card, index]))
const CARDS_OF = new Map(
  SET_IDS.map((setId) => [
    setId,
    CARDS.flatMap((card, index) => (setIdOf(card) === setId ? [index] : [])),
  ]),
)
const SEATS = [0, 1, 2, 3, 4, 5] as const
const FITTING_ROUNDS = 12

export function cardIndex(card: CardId): number {
  return INDEX.get(card) as number
}

export function cardsOfSet(setId: SetId): readonly number[] {
  return CARDS_OF.get(setId) as readonly number[]
}

/**
 * How far a seat reasons. `facts` uses request results and card counts.
 * `full` adds that a requester must hold another card of the set, and follows
 * every consequence of the card counts.
 */
export type Depth = 'facts' | 'full'

export interface Beliefs {
  readonly self: number
  readonly players: readonly PublicPlayerView[]
  /** chance[card][seat]. Rows of settled cards are zero. */
  readonly chance: readonly (readonly number[])[]
  /** Cards in each hand whose identity is not known. */
  readonly unknownCount: readonly number[]
  /** Seat each card is known to be at, or -1. */
  readonly known: readonly number[]
  /** Seat each card was publicly seen to move to, or -1. */
  readonly shown: readonly number[]
  readonly eventsSinceSettled: number
  readonly seatOf: (playerId: PlayerId) => number
}

/** The seat was dealt at least one of these cards and still holds it. */
interface Holding {
  readonly seat: number
  cards: number[]
}

export function deduce(
  observation: PlayerObservation,
  memory: PolicyMemory,
  depth: Depth,
): Beliefs {
  const { players } = observation.public
  const seats = new Map(
    players.map((player) => [player.playerId, player.seatIndex as number]),
  )
  const seatOf = (playerId: PlayerId) => {
    const seat = seats.get(playerId)
    if (seat === undefined) throw new Error('Unknown player')
    return seat
  }
  const self = seatOf(observation.playerId)
  if (
    memory.publicEvents.length !== observation.public.revision + 1 ||
    memory.publicEvents.some(({ eventIndex }, index) => eventIndex !== index)
  ) {
    // With a gap, a move could have been missed and exclusions would be wrong.
    throw new Error('This reasoning needs a complete memory')
  }

  const known = Array<number>(54).fill(-1)
  const shown = Array<number>(54).fill(-1)
  const excluded = CARDS.map(() => SEATS.map((seat) => seat === self))
  let holdings: Holding[] = []
  let settledAt = 0
  let lockedSet: SetId | null = null

  for (const { event } of memory.ownEvents) {
    if (event.kind !== 'initial_hand') continue
    for (const card of event.cards) known[cardIndex(card)] = self
  }

  /** The seat holds a card of this set, other than `except`. */
  function noteHolding(seat: number, setId: SetId, except: number): void {
    if (seat === self || depth !== 'full') return
    const others = cardsOfSet(setId).filter((card) => card !== except)
    if (others.some((card) => known[card] === seat)) return
    holdings.push({ seat, cards: others.filter((card) => known[card] < 0) })
  }

  for (const { eventIndex, event } of memory.publicEvents) {
    switch (event.kind) {
      case 'request_resolved': {
        const card = cardIndex(event.cardId)
        const requester = seatOf(event.requesterId)
        const target = seatOf(event.targetId)
        noteHolding(requester, setIdOf(event.cardId), card)
        if (event.outcome === 'failure') {
          excluded[card][requester] = true
          excluded[card][target] = true
          break
        }
        // The target held it, which may settle why the target held the set.
        holdings = holdings.filter(
          ({ seat, cards }) => seat !== target || !cards.includes(card),
        )
        for (const holding of holdings) {
          holding.cards = holding.cards.filter((other) => other !== card)
        }
        known[card] = requester
        shown[card] = requester
        break
      }
      case 'set_locked':
      case 'assignment_started':
        lockedSet = event.setId
        break
      case 'volunteered':
        // Only a holder of the locked set may volunteer.
        if (lockedSet !== null) {
          noteHolding(seatOf(event.playerId), lockedSet, -1)
        }
        break
      case 'declaration_result': {
        const cards = cardsOfSet(event.setId)
        holdings = holdings.filter(
          (holding) => !holding.cards.some((card) => cards.includes(card)),
        )
        settledAt = eventIndex
        break
      }
    }
  }

  const live = CARDS.map(() => true)
  for (const { setId } of observation.public.awardedSets) {
    for (const card of cardsOfSet(setId)) {
      live[card] = false
      known[card] = -1
      shown[card] = -1
    }
  }
  const unknownCount = players.map((player) => player.cardCount)
  known.forEach((seat) => {
    if (seat >= 0) unknownCount[seat] -= 1
  })
  unknownCount[self] = 0

  const place = (card: number, seat: number) => {
    known[card] = seat
    unknownCount[seat] -= 1
  }
  const canHold = (card: number, seat: number) =>
    live[card] &&
    known[card] < 0 &&
    !excluded[card][seat] &&
    unknownCount[seat] > 0

  if (depth === 'full') {
    for (let changed = true; changed;) {
      changed = false
      for (let card = 0; card < 54; card += 1) {
        const options = SEATS.filter((seat) => canHold(card, seat))
        if (options.length === 1) {
          place(card, options[0])
          changed = true
        }
      }
      for (const seat of SEATS) {
        const options = CARDS.flatMap((_, card) =>
          canHold(card, seat) ? [card] : [],
        )
        if (options.length > 0 && options.length === unknownCount[seat]) {
          options.forEach((card) => place(card, seat))
          changed = true
        }
      }
      holdings = holdings.filter(({ seat, cards }) => {
        if (cards.some((card) => known[card] === seat)) return false
        const options = cards.filter((card) => canHold(card, seat))
        if (options.length !== 1) return true
        place(options[0], seat)
        changed = true
        return false
      })
    }
  }

  // Start from the room in each hand, then fit rows, hands and holdings.
  const chance = CARDS.map((_, card) =>
    SEATS.map((seat) => {
      if (known[card] >= 0) return known[card] === seat ? 1 : 0
      return canHold(card, seat) ? unknownCount[seat] : 0
    }),
  )
  const unknown = CARDS.flatMap((_, card) =>
    live[card] && known[card] < 0 ? [card] : [],
  )
  const fitCards = () => {
    for (const card of unknown) {
      const total = chance[card].reduce((sum, value) => sum + value, 0)
      if (total > 0) chance[card] = chance[card].map((value) => value / total)
    }
  }
  fitCards()
  for (let round = 0; depth === 'full' && round < FITTING_ROUNDS; round += 1) {
    for (const { seat, cards } of holdings) {
      let none = 1
      for (const card of cards) none *= 1 - chance[card][seat]
      if (none <= 0 || none >= 1) continue
      for (const card of cards) {
        chance[card][seat] = Math.min(1, chance[card][seat] / (1 - none))
      }
    }
    for (const seat of SEATS) {
      let total = 0
      for (const card of unknown) total += chance[card][seat]
      if (total <= 0) continue
      for (const card of unknown) {
        chance[card][seat] *= unknownCount[seat] / total
      }
    }
    fitCards()
  }

  return {
    self,
    players,
    chance,
    unknownCount,
    known,
    shown,
    eventsSinceSettled: observation.public.revision - settledAt,
    seatOf,
  }
}

export interface Assignment {
  /** Estimated chance that the whole assignment is right. */
  readonly chance: number
  /** Seats for the given cards, one list per equally good assignment. */
  readonly best: readonly (readonly number[])[]
}

/** The likeliest owners of these cards among the seats allowed for each. */
export function bestAssignment(
  beliefs: Beliefs,
  cards: readonly number[],
  allowed: readonly (readonly number[])[],
): Assignment {
  let chance = 0
  let best: number[][] = []
  const room = beliefs.unknownCount.slice()
  const chosen: number[] = []
  function visit(at: number, soFar: number): void {
    if (at === cards.length) {
      if (soFar > chance) {
        chance = soFar
        best = []
      }
      if (soFar === chance) best.push(chosen.slice())
      return
    }
    const card = cards[at]
    const isKnown = beliefs.known[card] >= 0
    for (const seat of allowed[at]) {
      if (!isKnown && room[seat] <= 0) continue
      if (!isKnown) room[seat] -= 1
      chosen.push(seat)
      visit(at + 1, soFar * beliefs.chance[card][seat])
      chosen.pop()
      if (!isKnown) room[seat] += 1
    }
  }
  visit(0, 1)
  if (best.length === 0) {
    // No assignment fits the card counts. One must still be submitted.
    best = [allowed.map((seats) => seats[0])]
  }
  return { chance, best }
}
