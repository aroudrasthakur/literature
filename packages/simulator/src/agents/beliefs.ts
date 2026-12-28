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

/** What belief reconstruction reads. Extra observation fields are ignored. */
export interface BeliefObservation {
  readonly playerId: PlayerId
  readonly ownHand: readonly CardId[]
  readonly public: {
    readonly revision?: number
    readonly players: PlayerObservation['public']['players']
    readonly awardedSets: PlayerObservation['public']['awardedSets']
    readonly latestRequest: PlayerObservation['public']['latestRequest']
  }
}

export interface BeliefOptions {
  readonly confidenceHalfLife?: number
  readonly confidenceCap?: number
  /** Experimental V1 prior. Ablation may turn it off. */
  readonly initialHandPrior?: boolean
}

function cursorOf(
  observation: BeliefObservation,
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
  observation: BeliefObservation,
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
  observation: BeliefObservation,
  memory: PolicyMemory,
  depth: Depth,
  rating = 100,
  options: BeliefOptions = {},
): Beliefs {
  if (!memoryIsComplete(observation, memory)) {
    return deducePartial(observation, memory, depth, rating, options)
  }
  return deduceComplete(observation, memory, depth)
}

function deduceComplete(
  observation: BeliefObservation,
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

function missingAfter(
  retained: ReadonlySet<number>,
  cursor: number,
): boolean[] {
  const missing = Array<boolean>(cursor + 2).fill(false)
  let seen = false
  for (let index = cursor; index >= 0; index -= 1) {
    missing[index] = seen
    if (!retained.has(index)) seen = true
  }
  return missing
}

interface RequestClaim {
  readonly requesterId: PlayerId
  readonly targetId: PlayerId
  readonly cardId: CardId
  readonly outcome: 'success' | 'failure'
}

/**
 * Partial memory. Current hand, counts and the visible latest request come
 * first. A retained request is a fact only when no later public event is
 * missing. Otherwise it is soft evidence and cannot empty a card's support.
 */
function deducePartial(
  observation: BeliefObservation,
  memory: PolicyMemory,
  depth: Depth,
  rating: number,
  options: BeliefOptions,
): Beliefs {
  try {
    const beliefs = reconstructPartial(
      observation,
      memory,
      depth,
      rating,
      options,
      true,
    )
    assertBeliefs(beliefs)
    return beliefs
  } catch {
    const recovered = reconstructPartial(
      observation,
      memory,
      depth,
      rating,
      options,
      false,
    )
    assertBeliefs(recovered)
    return recovered
  }
}

function reconstructPartial(
  observation: BeliefObservation,
  memory: PolicyMemory,
  depth: Depth,
  rating: number,
  options: BeliefOptions,
  useSoft: boolean,
): Beliefs {
  const halfLife = options.confidenceHalfLife ?? 24
  const cap = options.confidenceCap ?? 0.98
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
  const gapAfter = missingAfter(retained, cursor)
  const live = CARDS.map(() => true)
  for (const { setId } of observation.public.awardedSets) {
    for (const card of cardsOfSet(setId)) live[card] = false
  }

  const baseAllowed = CARDS.map((_, card) =>
    SEATS.map((seat) => {
      if (!live[card] || players[seat].cardCount === 0) return false
      const held = observation.ownHand.includes(CARDS[card])
      if (seat === self) return held
      return !held
    }),
  )
  const allowed = baseAllowed.map((row) => row.slice())
  const excluded = CARDS.map(() => SEATS.map(() => false))
  const refresh = (card: number) => {
    if (known[card] >= 0) {
      allowed[card] = SEATS.map((seat) => seat === known[card])
      return
    }
    allowed[card] = baseAllowed[card].map(
      (ok, seat) => ok && !excluded[card][seat],
    )
  }
  const known = Array<number>(54).fill(-1)
  const shown = Array<number>(54).fill(-1)
  let holdings: Holding[] = []

  const place = (card: number, seat: number) => {
    if (!live[card] || !allowed[card][seat]) {
      throw new Error('A hard placement left the current mask')
    }
    known[card] = seat
    for (const other of SEATS) allowed[card][other] = other === seat
  }

  for (const cardId of observation.ownHand) {
    const card = cardIndex(cardId)
    if (!live[card]) continue
    place(card, self)
  }

  const noteHolding = (seat: number, setId: SetId, except: number) => {
    if (seat === self || depth !== 'full') return
    const others = cardsOfSet(setId).filter((card) => card !== except)
    if (others.some((card) => known[card] === seat)) return
    holdings.push({
      seat,
      cards: others.filter((card) => live[card] && known[card] < 0),
    })
  }

  const applyHard = (event: RequestClaim) => {
    const card = cardIndex(event.cardId)
    if (!live[card]) return
    const requester = seatOf(event.requesterId)
    const target = seatOf(event.targetId)
    noteHolding(requester, setIdOf(event.cardId), card)
    if (event.outcome === 'failure') {
      // The current hand wins over a historical exclusion of self.
      if (observation.ownHand.includes(event.cardId)) return
      excluded[card][requester] = true
      excluded[card][target] = true
      if (known[card] === requester || known[card] === target) known[card] = -1
      refresh(card)
      return
    }
    // The target held this card, which answers an earlier holding in this set.
    const moved = new Set(cardsOfSet(setIdOf(event.cardId)))
    holdings = holdings.filter(
      ({ seat, cards }) =>
        seat !== target ||
        (cards.length > 0 && !cards.some((other) => moved.has(other))),
    )
    for (const holding of holdings) {
      holding.cards = holding.cards.filter((other) => other !== card)
    }
    // The transfer happened. A later hard transfer replaces an earlier one.
    // The current hand still wins: a card held now is not moved by history.
    if (observation.ownHand.includes(event.cardId)) return
    if (known[card] === requester) {
      shown[card] = requester
      return
    }
    excluded[card] = SEATS.map(() => false)
    known[card] = -1
    refresh(card)
    if (!allowed[card][requester]) return
    place(card, requester)
    shown[card] = requester
  }

  const hardRequests: { eventIndex: number; event: RequestClaim }[] = []
  for (const { eventIndex, event } of memory.publicEvents) {
    if (event.kind !== 'request_resolved') continue
    if (gapAfter[eventIndex]) continue
    hardRequests.push({ eventIndex, event })
  }
  hardRequests.sort((left, right) => left.eventIndex - right.eventIndex)
  for (const { event } of hardRequests) applyHard(event)
  const latest = observation.public.latestRequest
  if (latest) applyHard(latest)

  const unknownCount = players.map((player) => player.cardCount)
  known.forEach((seat) => {
    if (seat >= 0) unknownCount[seat] -= 1
  })
  if (unknownCount.some((count) => count < 0)) {
    throw new Error('Hard placements exceed a hand count')
  }
  unknownCount[self] = 0

  const canHold = (card: number, seat: number) =>
    live[card] &&
    known[card] < 0 &&
    allowed[card][seat] &&
    unknownCount[seat] > 0

  const placeForced = (card: number, seat: number) => {
    place(card, seat)
    unknownCount[seat] -= 1
    if (unknownCount[seat] < 0) {
      throw new Error('Forced placement exceeded a hand count')
    }
  }

  if (depth === 'full') {
    for (let changed = true; changed;) {
      changed = false
      for (let card = 0; card < 54; card += 1) {
        if (!live[card] || known[card] >= 0) continue
        const choices = SEATS.filter((seat) => canHold(card, seat))
        if (choices.length === 1) {
          placeForced(card, choices[0])
          changed = true
        } else if (choices.length === 0) {
          throw new Error('A card has no remaining candidate')
        }
      }
      for (const seat of SEATS) {
        const choices = CARDS.flatMap((_, card) =>
          canHold(card, seat) ? [card] : [],
        )
        if (choices.length > 0 && choices.length === unknownCount[seat]) {
          choices.forEach((card) => placeForced(card, seat))
          changed = true
        }
      }
      holdings = holdings.filter(({ seat, cards }) => {
        if (cards.some((card) => known[card] === seat)) return false
        const choices = cards.filter((card) => canHold(card, seat))
        if (choices.length !== 1) return choices.length > 0
        placeForced(choices[0], seat)
        changed = true
        return false
      })
    }
  }

  if (!assignmentExists(live, known, allowed, unknownCount)) {
    throw new Error('Hard facts have no feasible assignment')
  }

  const chance = CARDS.map((_, card) =>
    SEATS.map((seat) => {
      if (!live[card]) return 0
      if (known[card] >= 0) return known[card] === seat ? 1 : 0
      return canHold(card, seat) ? Math.max(unknownCount[seat], 1) : 0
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
    Math.min(cap, 2 ** ((-(1 - rating / 100) * eventsAgo) / halfLife))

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

  if (useSoft) {
    const newest = new Map<
      string,
      { card: number; seat: number; c: number; place: boolean }
    >()
    for (const { eventIndex, event } of memory.publicEvents) {
      if (event.kind !== 'request_resolved' || !gapAfter[eventIndex]) continue
      const card = cardIndex(event.cardId)
      if (!live[card] || known[card] >= 0) continue
      const c = confidence(cursor - eventIndex)
      const requester = seatOf(event.requesterId)
      const target = seatOf(event.targetId)
      if (event.outcome === 'success') {
        newest.set(`${card}:${requester}`, {
          card,
          seat: requester,
          c,
          place: true,
        })
      } else {
        newest.set(`${card}:${requester}`, {
          card,
          seat: requester,
          c,
          place: false,
        })
        newest.set(`${card}:${target}`, {
          card,
          seat: target,
          c,
          place: false,
        })
      }
    }
    for (const claim of newest.values()) {
      if (claim.place) softPlace(claim.card, claim.seat, claim.c)
      else softExclude(claim.card, claim.seat, claim.c)
    }

    if (depth === 'full') {
      for (const { eventIndex, event } of memory.publicEvents) {
        if (event.kind !== 'request_resolved' || event.outcome !== 'failure') {
          continue
        }
        if (!gapAfter[eventIndex]) continue
        const requester = seatOf(event.requesterId)
        if (requester === self) continue
        const card = cardIndex(event.cardId)
        const candidates = cardsOfSet(setIdOf(event.cardId)).filter(
          (other) =>
            other !== card &&
            live[other] &&
            known[other] !== requester &&
            (known[other] < 0 ? allowed[other][requester] : false),
        )
        if (candidates.some((other) => known[other] === requester)) continue
        if (candidates.length === 0) continue
        let none = 1
        for (const other of candidates) none *= 1 - chance[other][requester]
        if (none >= 1 - 1e-12 || none <= 1e-12) continue
        const c = confidence(cursor - eventIndex)
        for (const other of candidates) {
          chance[other][requester] = Math.min(
            1,
            chance[other][requester] * (1 + c * (1 / (1 - none) - 1)),
          )
        }
        fitCards()
      }
    }

    // Owner-approved 2026-12-28: keep the experimental initial-hand prior.
    // Removal remains a separate decision. Tests may disable it with
    // `initialHandPrior: false`.
    if (options.initialHandPrior !== false) {
      const initial = memory.ownEvents.find(
        ({ event }) => event.kind === 'initial_hand',
      )
      if (initial && initial.event.kind === 'initial_hand') {
        const teammates = SEATS.filter(
          (seat) =>
            seat !== self && players[seat].teamId === players[self].teamId,
        )
        for (const cardId of initial.event.cards) {
          const card = cardIndex(cardId)
          if (!live[card] || known[card] === self) continue
          if (observation.ownHand.includes(cardId)) continue
          const named = memory.publicEvents.some(
            ({ event }) =>
              event.kind === 'request_resolved' && event.cardId === cardId,
          )
          if (named || latest?.cardId === cardId) continue
          const prior = confidence(cursor)
          for (const seat of teammates) softExclude(card, seat, prior)
        }
      }
    }
  }

  if (depth === 'full') {
    for (const { seat, cards } of holdings) {
      const open = cards.filter(
        (card) => live[card] && known[card] < 0 && allowed[card][seat],
      )
      if (open.some((card) => known[card] === seat)) continue
      if (open.length === 0) continue
      let none = 1
      for (const card of open) none *= 1 - chance[card][seat]
      if (none <= 1e-12 || none >= 1 - 1e-12) continue
      for (const card of open) {
        chance[card][seat] = Math.min(1, chance[card][seat] / (1 - none))
      }
    }
    fitCards()
    for (let round = 0; round < FITTING_ROUNDS; round += 1) {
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
  }

  let settledAt = 0
  let settledKnown = observation.public.awardedSets.length === 0
  for (const { eventIndex, event } of memory.publicEvents) {
    if (event.kind !== 'declaration_result') continue
    settledAt = eventIndex
    settledKnown = !gapAfter[eventIndex]
  }
  if (observation.public.awardedSets.length > 0 && !settledKnown) {
    settledAt = cursor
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

function assertBeliefs(beliefs: Beliefs): void {
  for (let card = 0; card < 54; card += 1) {
    const row = beliefs.chance[card]
    const total = row.reduce((sum, value) => sum + value, 0)
    if (total === 0) continue
    if (Math.abs(total - 1) > 1e-9) {
      throw new Error('A belief row does not sum to 1')
    }
    if (row.some((value) => !Number.isFinite(value) || value < 0)) {
      throw new Error('Belief reconstruction produced a non-finite chance')
    }
  }
}

/** True when unknown live cards can fill the remaining hand counts. */
function assignmentExists(
  live: readonly boolean[],
  known: readonly number[],
  allowed: readonly (readonly boolean[])[],
  unknownCount: readonly number[],
): boolean {
  const cards = CARDS.flatMap((_, card) =>
    live[card] && known[card] < 0 ? [card] : [],
  )
  const need = unknownCount.reduce((sum, count) => sum + count, 0)
  if (need !== cards.length) return false
  const source = 0
  const cardNode = (index: number) => 1 + index
  const seatNode = (seat: number) => 1 + cards.length + seat
  const sink = 1 + cards.length + 6
  const capacity = Array.from({ length: sink + 1 }, () =>
    Array<number>(sink + 1).fill(0),
  )
  const link = (from: number, to: number, amount: number) => {
    capacity[from][to] += amount
  }
  cards.forEach((card, index) => {
    link(source, cardNode(index), 1)
    for (const seat of SEATS) {
      if (allowed[card][seat] && unknownCount[seat] > 0) {
        link(cardNode(index), seatNode(seat), 1)
      }
    }
  })
  for (const seat of SEATS) link(seatNode(seat), sink, unknownCount[seat])
  let flow = 0
  for (;;) {
    const prev = Array<number>(sink + 1).fill(-1)
    const queue = [source]
    prev[source] = source
    for (let at = 0; at < queue.length; at += 1) {
      for (let next = 0; next <= sink; next += 1) {
        if (prev[next] !== -1 || capacity[queue[at]][next] <= 0) continue
        prev[next] = queue[at]
        queue.push(next)
      }
    }
    if (prev[sink] === -1) break
    for (let node = sink; node !== source; node = prev[node]) {
      capacity[prev[node]][node] -= 1
      capacity[node][prev[node]] += 1
    }
    flow += 1
  }
  return flow === cards.length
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
