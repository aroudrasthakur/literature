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

function cursorOf(
  observation: PlayerObservation,
  memory: PolicyMemory,
): number {
  if (typeof observation.public.revision === 'number') {
    return observation.public.revision
  }
  return memory.publicEvents.reduce(
    (cursor, entry) =>
      Math.max(cursor, entry.eventIndex + (entry.eventsAgo ?? 0)),
    0,
  )
}

function memoryIsComplete(
  observation: PlayerObservation,
  memory: PolicyMemory,
): boolean {
  const cursor = cursorOf(observation, memory)
  if (memory.publicEvents.length !== cursor + 1) return false
  if (
    memory.publicEvents.some(({ eventIndex }, index) => eventIndex !== index)
  ) {
    return false
  }
  return memory.ownEvents.some(({ event }) => event.kind === 'initial_hand')
}

export function deduce(
  observation: PlayerObservation,
  memory: PolicyMemory,
  depth: Depth,
  rating = 100,
): Beliefs {
  if (!memoryIsComplete(observation, memory)) {
    return deducePartial(observation, memory, depth, rating)
  }
  return deduceComplete(observation, memory, depth)
}

function deduceComplete(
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
    eventsSinceSettled: cursorOf(observation, memory) - settledAt,
    seatOf,
  }
}

function laterMissing(
  eventIndex: number,
  retained: ReadonlySet<number>,
  cursor: number,
): boolean {
  for (let index = eventIndex + 1; index <= cursor; index += 1) {
    if (!retained.has(index)) return true
  }
  return false
}

function deducePartial(
  observation: PlayerObservation,
  memory: PolicyMemory,
  depth: Depth,
  rating: number,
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
  const cursor = cursorOf(observation, memory)
  const retained = new Set(
    memory.publicEvents.map(({ eventIndex }) => eventIndex),
  )
  const live = CARDS.map(() => true)
  for (const { setId } of observation.public.awardedSets) {
    for (const card of cardsOfSet(setId)) live[card] = false
  }

  const allowed = CARDS.map((_, card) =>
    SEATS.map((seat) => {
      if (!live[card]) return false
      if (players[seat].cardCount === 0) return false
      const held = observation.ownHand.includes(CARDS[card])
      if (seat === self) return held
      if (held) return false
      return true
    }),
  )
  const known = Array<number>(54).fill(-1)
  const shown = Array<number>(54).fill(-1)
  const hardExcluded = CARDS.map(() => SEATS.map(() => false))

  const place = (card: number, seat: number) => {
    if (!allowed[card][seat]) return
    known[card] = seat
    shown[card] = seat
    for (const other of SEATS) allowed[card][other] = other === seat
  }

  for (const cardId of observation.ownHand) {
    place(cardIndex(cardId), self)
  }

  const applyRequest = (
    event: {
      readonly requesterId: PlayerId
      readonly targetId: PlayerId
      readonly cardId: CardId
      readonly outcome: 'success' | 'failure'
    },
    hard: boolean,
  ) => {
    if (!hard) return
    const card = cardIndex(event.cardId)
    if (!live[card]) return
    const requester = seatOf(event.requesterId)
    const target = seatOf(event.targetId)
    if (event.outcome === 'failure') {
      hardExcluded[card][requester] = true
      hardExcluded[card][target] = true
      allowed[card][requester] = false
      allowed[card][target] = false
      return
    }
    // A historical transfer stays a past fact. Present ownership follows the
    // current mask: if that seat cannot hold the card now, do not place it.
    if (allowed[card][requester] || known[card] === requester) {
      place(card, requester)
    }
  }

  for (const { eventIndex, event } of memory.publicEvents) {
    if (event.kind !== 'request_resolved') continue
    applyRequest(event, !laterMissing(eventIndex, retained, cursor))
  }
  const latest = observation.public.latestRequest
  if (latest) applyRequest(latest, true)

  const unknownCount = players.map((player) => player.cardCount)
  known.forEach((seat) => {
    if (seat >= 0) unknownCount[seat] -= 1
  })
  unknownCount[self] = 0

  const canHold = (card: number, seat: number) =>
    live[card] &&
    known[card] < 0 &&
    allowed[card][seat] &&
    unknownCount[seat] > 0

  if (depth === 'full') {
    for (let changed = true; changed;) {
      changed = false
      for (let card = 0; card < 54; card += 1) {
        const options = SEATS.filter((seat) => canHold(card, seat))
        if (options.length === 1) {
          place(card, options[0])
          changed = true
        } else if (options.length === 0 && live[card] && known[card] < 0) {
          throw new Error('A card has no remaining candidate')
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
    }
  }

  const chance = CARDS.map((_, card) =>
    SEATS.map((seat) => {
      if (!live[card]) return 0
      if (known[card] >= 0) return known[card] === seat ? 1 : 0
      return canHold(card, seat) ? unknownCount[seat] : 0
    }),
  )
  const unknown = CARDS.flatMap((_, card) =>
    live[card] && known[card] < 0 ? [card] : [],
  )
  const fitCards = () => {
    for (const card of unknown) {
      for (const seat of SEATS) {
        if (!allowed[card][seat]) chance[card][seat] = 0
      }
      const total = chance[card].reduce((sum, value) => sum + value, 0)
      if (total <= 0) throw new Error('A live card has no allowed seat')
      chance[card] = chance[card].map((value) => value / total)
    }
  }
  fitCards()

  const confidence = (eventsAgo: number) =>
    Math.min(0.98, 2 ** ((-(1 - rating / 100) * eventsAgo) / 24))

  const softPlace = (card: number, seat: number, c: number) => {
    if (!allowed[card][seat] || known[card] >= 0) return
    chance[card] = chance[card].map((value, other) =>
      allowed[card][other] ? (1 - c) * value : 0,
    )
    chance[card][seat] += c
    const total = chance[card].reduce((sum, value) => sum + value, 0)
    if (total <= 0) throw new Error('Soft placement left no support')
    chance[card] = chance[card].map((value) => value / total)
  }
  const softExclude = (card: number, seat: number, c: number) => {
    if (!allowed[card][seat] || known[card] >= 0) return
    chance[card][seat] *= 1 - c
    const total = chance[card].reduce((sum, value) => sum + value, 0)
    if (total <= 0) return
    chance[card] = chance[card].map((value) => value / total)
  }

  for (const { eventIndex, event } of memory.publicEvents) {
    if (event.kind !== 'request_resolved') continue
    if (!laterMissing(eventIndex, retained, cursor)) continue
    const card = cardIndex(event.cardId)
    if (!live[card] || known[card] >= 0) continue
    const c = confidence(cursor - eventIndex)
    if (event.outcome === 'success') {
      softPlace(card, seatOf(event.requesterId), c)
    } else {
      softExclude(card, seatOf(event.requesterId), c)
      softExclude(card, seatOf(event.targetId), c)
    }
  }

  for (let round = 0; depth === 'full' && round < FITTING_ROUNDS; round += 1) {
    for (const seat of SEATS) {
      let total = 0
      for (const card of unknown) total += chance[card][seat]
      if (total <= 0) continue
      for (const card of unknown) {
        if (!allowed[card][seat]) {
          chance[card][seat] = 0
          continue
        }
        chance[card][seat] *= unknownCount[seat] / total
      }
    }
    fitCards()
  }

  for (const card of unknown) {
    for (const seat of SEATS) {
      const value = chance[card][seat]
      if (!Number.isFinite(value) || value < 0) {
        throw new Error('Belief reconstruction produced a non-finite chance')
      }
      if (!allowed[card][seat] && value !== 0) {
        throw new Error('A masked seat kept a positive chance')
      }
    }
  }

  let settledAt = 0
  for (const { eventIndex, event } of memory.publicEvents) {
    if (event.kind === 'declaration_result') settledAt = eventIndex
  }

  return {
    self,
    players,
    chance,
    unknownCount,
    known,
    shown,
    eventsSinceSettled: cursor - settledAt,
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
