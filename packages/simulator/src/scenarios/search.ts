/**
 * Deterministic bounded search over compiled initial-owner constraints.
 * A search that hits its budget is incomplete. Partial solutions are discarded.
 */
import type { CompiledConstraints } from './constraints.ts'
import {
  CARD_IDS,
  HAND_SIZE,
  SEAT_COUNT,
  cardSet,
  seatTeam,
  setCards,
} from './constraints.ts'

export interface SearchBudget {
  readonly maxNodes: number
  readonly maxMs: number
  readonly maxSolutions: number
}

export interface SearchResult {
  readonly complete: boolean
  readonly reason: string | null
  readonly solutions: readonly (readonly number[])[]
  readonly nodes: number
  readonly elapsedMs: number
}

interface Frame {
  readonly domains: number[][]
  readonly assigned: number[]
  readonly counts: number[]
}

function cloneFrame(frame: Frame): Frame {
  return {
    domains: frame.domains.map((domain) => domain.slice()),
    assigned: frame.assigned.slice(),
    counts: frame.counts.slice(),
  }
}

function holders(
  card: number,
  frame: Frame,
  movedOwner: readonly number[],
): readonly number[] {
  if (movedOwner[card] >= 0) return [movedOwner[card]]
  if (frame.assigned[card] >= 0) return [frame.assigned[card]]
  return frame.domains[card]
}

function canHold(
  card: number,
  seat: number,
  frame: Frame,
  movedOwner: readonly number[],
  live: readonly boolean[],
): boolean {
  return live[card] && holders(card, frame, movedOwner).includes(seat)
}

function declarationPossible(
  event: Extract<
    CompiledConstraints['events'][number],
    { kind: 'declaration' }
  >,
  frame: Frame,
  movedOwner: readonly number[],
  live: readonly boolean[],
): boolean {
  const cards = setCards(event.setId)
  if (cards.some((card) => !live[card])) return false
  const options = cards.map((card) => holders(card, frame, movedOwner))
  if (options.some((holder) => holder.length === 0)) return false

  const forced = options.map((holder) => (holder.length === 1 ? holder[0] : -1))
  if (event.actorAssignments) {
    if (
      forced.some(
        (seat, index) => seat >= 0 && seat !== event.actorAssignments?.[index],
      )
    ) {
      return false
    }
  }

  const team = seatTeam(event.declarer)
  if (event.outcome === 'correct') {
    if (forced.some((seat) => seat >= 0 && seatTeam(seat) !== team))
      return false
    if (
      options.some((holder) => holder.every((seat) => seatTeam(seat) !== team))
    ) {
      return false
    }
  }
  if (event.outcome === 'assignment_timeout') return true

  const declarerCanHold = cards.some((card) =>
    canHold(card, event.declarer, frame, movedOwner, live),
  )
  if (!declarerCanHold && forced.every((seat) => seat !== event.declarer)) {
    if (
      cards.every((card) => frame.assigned[card] >= 0 || movedOwner[card] >= 0)
    ) {
      return false
    }
  }
  return true
}

function historyPossible(
  constraints: CompiledConstraints,
  frame: Frame,
): boolean {
  const movedOwner = Array<number>(54).fill(-1)
  const live = Array<boolean>(54).fill(true)
  for (const event of constraints.events) {
    if (event.kind === 'request') {
      if (!live[event.card]) return false
      const current = holders(event.card, frame, movedOwner)
      if (current.length === 1 && current[0] === event.requester) return false
      if (event.success) {
        if (!current.includes(event.target)) return false
      } else if (current.length === 1 && current[0] === event.target) {
        return false
      }
      const mates = setCards(cardSet(event.card)).filter(
        (card) => card !== event.card && live[card],
      )
      if (
        !mates.some((card) =>
          canHold(card, event.requester, frame, movedOwner, live),
        )
      ) {
        return false
      }
      if (event.success) movedOwner[event.card] = event.requester
    } else if (event.kind === 'holds_set') {
      const cards = setCards(event.setId).filter((card) => live[card])
      if (
        cards.length > 0 &&
        cards.every(
          (card) =>
            (frame.assigned[card] >= 0 || movedOwner[card] >= 0) &&
            !canHold(card, event.player, frame, movedOwner, live),
        )
      ) {
        return false
      }
      if (
        cards.length > 0 &&
        !cards.some((card) =>
          canHold(card, event.player, frame, movedOwner, live),
        )
      ) {
        return false
      }
    } else if (event.kind === 'declaration') {
      if (!declarationPossible(event, frame, movedOwner, live)) return false
    } else {
      for (const card of setCards(event.setId)) live[card] = false
    }
  }

  const held = new Set(constraints.ownHand)
  for (let card = 0; card < 54; card += 1) {
    if (!live[card]) continue
    const current = holders(card, frame, movedOwner)
    if (current.length !== 1) continue
    const owned = current[0] === constraints.actorSeat
    if (held.has(CARD_IDS[card]) !== owned) return false
  }
  return true
}

function propagate(constraints: CompiledConstraints, frame: Frame): boolean {
  let changed = true
  while (changed) {
    changed = false
    for (let card = 0; card < 54; card += 1) {
      if (frame.assigned[card] >= 0) continue
      const open = frame.domains[card].filter(
        (seat) => frame.counts[seat] < HAND_SIZE,
      )
      if (open.length === 0) return false
      if (open.length !== frame.domains[card].length) {
        frame.domains[card] = open
        changed = true
      }
      if (open.length === 1) {
        frame.assigned[card] = open[0]
        frame.counts[open[0]] += 1
        frame.domains[card] = [open[0]]
        changed = true
      }
    }
    for (let seat = 0; seat < SEAT_COUNT; seat += 1) {
      const need = HAND_SIZE - frame.counts[seat]
      if (need < 0) return false
      const candidates = []
      for (let card = 0; card < 54; card += 1) {
        if (frame.assigned[card] < 0 && frame.domains[card].includes(seat)) {
          candidates.push(card)
        }
      }
      if (candidates.length < need) return false
      if (need > 0 && candidates.length === need) {
        for (const card of candidates) {
          if (
            frame.domains[card].length !== 1 ||
            frame.domains[card][0] !== seat
          ) {
            frame.domains[card] = [seat]
            changed = true
          }
        }
      }
    }
    if (!historyPossible(constraints, frame)) return false
  }
  return frame.counts.every((count) => count <= HAND_SIZE)
}

function completeAssignment(
  constraints: CompiledConstraints,
  owners: readonly number[],
): boolean {
  const counts = [0, 0, 0, 0, 0, 0]
  for (const seat of owners) {
    if (seat < 0 || seat > 5) return false
    counts[seat] += 1
  }
  if (counts.some((count) => count !== HAND_SIZE)) return false
  const frame: Frame = {
    domains: owners.map((seat) => [seat]),
    assigned: owners.slice(),
    counts,
  }
  if (!historyPossible(constraints, frame)) return false
  return declarationAssignmentsFeasible(constraints, owners)
}

function declarationAssignmentsFeasible(
  constraints: CompiledConstraints,
  owners: readonly number[],
): boolean {
  const current = owners.slice()
  const live = Array<boolean>(54).fill(true)
  const counts = [9, 9, 9, 9, 9, 9]
  for (const event of constraints.events) {
    if (event.kind === 'request' && event.success) {
      current[event.card] = event.requester
      counts[event.requester] += 1
      counts[event.target] -= 1
    } else if (event.kind === 'declaration') {
      const cards = setCards(event.setId)
      const holdersNow = cards.map((card) => current[card])
      if (event.actorAssignments) {
        if (
          holdersNow.some(
            (seat, index) => seat !== event.actorAssignments?.[index],
          )
        ) {
          return false
        }
      }
      if (!submittedDeclarationFeasible(event, holdersNow, counts)) return false
    } else if (event.kind === 'settle') {
      for (const card of setCards(event.setId)) {
        if (live[card]) counts[current[card]] -= 1
        live[card] = false
      }
    }
  }
  return true
}

function submittedDeclarationFeasible(
  event: Extract<
    CompiledConstraints['events'][number],
    { kind: 'declaration' }
  >,
  holdersNow: readonly number[],
  counts: readonly number[],
): boolean {
  if (event.outcome === 'assignment_timeout') return true
  const team = seatTeam(event.declarer)
  const teammates = [0, 1, 2, 3, 4, 5].filter(
    (seat) => seat !== event.declarer && seatTeam(seat) === team,
  )
  const legalOwner = (cardOffset: number, owner: number) => {
    const heldByDeclarer = holdersNow[cardOffset] === event.declarer
    if (heldByDeclarer) return owner === event.declarer
    if (owner === event.declarer) return false
    if (!teammates.includes(owner)) return false
    return counts[owner] > 0
  }
  const exists = (requireCorrect: boolean, requireIncorrect: boolean) => {
    const search = (offset: number, wrong: boolean): boolean => {
      if (offset === 6) {
        if (requireCorrect) return !wrong
        if (requireIncorrect) return wrong
        return true
      }
      const truth = holdersNow[offset]
      const choices = [event.declarer, ...teammates]
      for (const owner of choices) {
        if (!legalOwner(offset, owner)) continue
        if (search(offset + 1, wrong || owner !== truth)) return true
      }
      return false
    }
    return search(0, false)
  }
  const teamHoldsAll = holdersNow.every((seat) => seatTeam(seat) === team)
  if (event.outcome === 'correct') {
    return teamHoldsAll && exists(true, false)
  }
  return exists(false, true)
}

export function enumerateConstraints(
  constraints: CompiledConstraints,
  budget: SearchBudget,
): SearchResult {
  const started = Date.now()
  const initial: Frame = {
    domains: constraints.domains.map((domain) => domain.slice()),
    assigned: Array<number>(54).fill(-1),
    counts: [0, 0, 0, 0, 0, 0],
  }
  for (let card = 0; card < 54; card += 1) {
    if (initial.domains[card].length === 1) {
      initial.assigned[card] = initial.domains[card][0]
      initial.counts[initial.assigned[card]] += 1
    }
  }
  if (!propagate(constraints, initial)) {
    return {
      complete: true,
      reason: null,
      solutions: [],
      nodes: 1,
      elapsedMs: Date.now() - started,
    }
  }

  const solutions: number[][] = []
  let nodes = 0
  let stopped: string | null = null

  const search = (frame: Frame) => {
    if (stopped) return
    nodes += 1
    if (nodes > budget.maxNodes) {
      stopped = 'search node budget exceeded'
      return
    }
    if (Date.now() - started > budget.maxMs) {
      stopped = 'search time budget exceeded'
      return
    }
    let best = -1
    let bestSize = 99
    for (let card = 0; card < 54; card += 1) {
      if (frame.assigned[card] >= 0) continue
      const size = frame.domains[card].filter(
        (seat) => frame.counts[seat] < HAND_SIZE,
      ).length
      if (size < bestSize || (size === bestSize && (best < 0 || card < best))) {
        best = card
        bestSize = size
      }
    }
    if (best < 0) {
      if (completeAssignment(constraints, frame.assigned)) {
        solutions.push(frame.assigned.slice())
        if (solutions.length > budget.maxSolutions) {
          stopped = 'solution budget exceeded'
        }
      }
      return
    }
    const choices = frame.domains[best]
      .filter((seat) => frame.counts[seat] < HAND_SIZE)
      .slice()
      .sort((left, right) => left - right)
    for (const seat of choices) {
      const next = cloneFrame(frame)
      next.assigned[best] = seat
      next.domains[best] = [seat]
      next.counts[seat] += 1
      if (!propagate(constraints, next)) continue
      search(next)
      if (stopped) return
    }
  }

  search(initial)
  if (stopped) {
    return {
      complete: false,
      reason: stopped,
      solutions: [],
      nodes,
      elapsedMs: Date.now() - started,
    }
  }
  return {
    complete: true,
    reason: null,
    solutions,
    nodes,
    elapsedMs: Date.now() - started,
  }
}

export function ownersToHands(
  owners: readonly number[],
): Record<string, string[]> {
  const hands: Record<string, string[]> = {}
  for (const seat of [0, 1, 2, 3, 4, 5]) hands[String(seat)] = []
  owners.forEach((seat, card) => {
    hands[String(seat)].push(CARD_IDS[card])
  })
  return hands
}
