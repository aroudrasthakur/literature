/** Set-control class from retained claims. Recomputed; never stored. */
import { canonicalCardIds, setIdOf } from '@literature/game-engine/client'
import type { SetId } from '@literature/game-engine/client'
import type { Evidence, ObservationFacts } from './types.ts'

export type ControlClass =
  'settled' | 'proven' | 'suspected' | 'partial' | 'normal'

export interface ControlResult {
  readonly kind: ControlClass
  readonly calibrated: false
  readonly covered: number
}

const CARDS = canonicalCardIds()
const SEATS = ['A1', 'B1', 'A2', 'B2', 'A3', 'B3'] as const

function seatOf(playerId: string): number {
  return SEATS.indexOf(playerId as (typeof SEATS)[number])
}

function teamOf(seat: number): 'A' | 'B' {
  return seat % 2 === 0 ? 'A' : 'B'
}

function laterMissing(
  eventIndex: number,
  retainedPublic: ReadonlySet<number>,
  cursor: number,
): boolean {
  for (let index = eventIndex + 1; index <= cursor; index += 1) {
    if (!retainedPublic.has(index)) return true
  }
  return false
}

export function confidenceOf(
  rating: number,
  eventsAgo: number,
  halfLife = 24,
  cap = 0.98,
): number {
  return Math.min(cap, 2 ** ((-(1 - rating / 100) * eventsAgo) / halfLife))
}

interface CardClaim {
  readonly opponent: boolean
  readonly hard: boolean
  readonly confidence: number
}

/**
 * A card counts as covered when it is held by an opponent, or excluded from
 * self and both teammates. Soft claims use the V1 confidence default.
 */
export function controlOf(
  setId: SetId,
  entries: readonly Evidence[],
  facts: ObservationFacts,
  cursor: number,
  rating: number,
  confidence: { readonly halfLife: number; readonly cap: number } = {
    halfLife: 24,
    cap: 0.98,
  },
): ControlResult {
  if (facts.awardedSets.includes(setId)) {
    return { kind: 'settled', calibrated: false, covered: 6 }
  }
  const myTeam = teamOf(facts.self)
  const team = [0, 1, 2, 3, 4, 5].filter((seat) => teamOf(seat) === myTeam)
  const retainedPublic = new Set(
    entries.flatMap((entry) =>
      entry.channel === 'public' ? [entry.eventIndex] : [],
    ),
  )
  const cards = CARDS.flatMap((card, index) =>
    setIdOf(card) === setId ? [index] : [],
  )
  const claims: (CardClaim | null)[] = cards.map(() => null)
  const excluded = cards.map(() => team.map(() => false))
  const excludedHard = cards.map(() => team.map(() => false))
  const excludedConfidence = cards.map(() => team.map(() => 1))
  const holder = cards.map(() => -1)
  for (const card of facts.hand) {
    const slot = cards.indexOf(CARDS.indexOf(card))
    if (slot >= 0) holder[slot] = facts.self
  }

  const ordered = [...entries].sort((left, right) => {
    const leftIndex =
      left.channel === 'public' ? left.eventIndex : left.afterEventIndex
    const rightIndex =
      right.channel === 'public' ? right.eventIndex : right.afterEventIndex
    return leftIndex - rightIndex
  })

  for (const entry of ordered) {
    if (entry.channel !== 'public' || entry.event.kind !== 'request_resolved') {
      continue
    }
    const card = CARDS.indexOf(entry.event.cardId)
    const slot = cards.indexOf(card)
    if (slot < 0) continue
    const requester = seatOf(entry.event.requesterId)
    const target = seatOf(entry.event.targetId)
    const missing = laterMissing(entry.eventIndex, retainedPublic, cursor)
    const hard = !missing
    const weight = hard
      ? 1
      : confidenceOf(
          rating,
          cursor - entry.eventIndex,
          confidence.halfLife,
          confidence.cap,
        )
    if (entry.event.outcome === 'success') {
      holder[slot] = requester
      claims[slot] = {
        opponent: !team.includes(requester),
        hard,
        confidence: weight,
      }
      excluded[slot] = team.map(() => false)
      excludedHard[slot] = team.map(() => false)
      excludedConfidence[slot] = team.map(() => 1)
      continue
    }
    if (holder[slot] === requester || holder[slot] === target) holder[slot] = -1
    for (const seat of [requester, target]) {
      const teamSlot = team.indexOf(seat)
      if (teamSlot < 0) continue
      excluded[slot][teamSlot] = true
      if (hard) excludedHard[slot][teamSlot] = true
      excludedConfidence[slot][teamSlot] = Math.min(
        excludedConfidence[slot][teamSlot],
        weight,
      )
    }
  }

  // A card still in hand is a current team holding, whatever an older claim said.
  for (const card of facts.hand) {
    const slot = cards.indexOf(CARDS.indexOf(card))
    if (slot >= 0) holder[slot] = facts.self
  }
  const teamClaim = holder.some((seat) => seat >= 0 && team.includes(seat))

  for (let slot = 0; slot < cards.length; slot += 1) {
    if (claims[slot]?.opponent) continue
    if (!excluded[slot].every(Boolean)) continue
    const hard = excludedHard[slot].every(Boolean)
    claims[slot] = {
      opponent: true,
      hard,
      confidence: Math.min(...excludedConfidence[slot]),
    }
  }

  const covered = claims.filter((claim) => claim?.opponent).length
  if (teamClaim) {
    return {
      kind: covered > 0 && covered < 6 ? 'partial' : 'normal',
      calibrated: false,
      covered,
    }
  }
  if (covered === 0) return { kind: 'normal', calibrated: false, covered }
  if (covered < 6) return { kind: 'partial', calibrated: false, covered }
  if (claims.every((claim) => claim?.hard)) {
    return { kind: 'proven', calibrated: false, covered }
  }
  const product = claims.reduce(
    (value, claim) => value * (claim?.confidence ?? 0),
    1,
  )
  if (product >= 0.5) return { kind: 'suspected', calibrated: false, covered }
  return { kind: 'partial', calibrated: false, covered }
}
