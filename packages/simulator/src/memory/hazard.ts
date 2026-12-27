/** Forgetting hazard for one retained entry. */
import type { MemoryCoefficients } from './config.ts'
import { lambdaFor } from './config.ts'
import { claimValueOf, holdsSet, namedIn, setOfEntry } from './claims.ts'
import type { ControlClass } from './control.ts'
import { eventIndexOf } from './evidence.ts'
import type { Evidence, ObservationFacts } from './types.ts'

export interface HazardInput {
  readonly entry: Evidence
  readonly retained: readonly Evidence[]
  readonly facts: ObservationFacts
  readonly playerId: string
  readonly rating: number
  readonly requestCount: number
  readonly memory: MemoryCoefficients
  readonly control: ControlClass
}

export function requestAge(entry: Evidence, requestCount: number): number {
  return Math.max(0, requestCount - entry.observedAtRequest)
}

export function inactivity(
  entry: Evidence,
  retained: readonly Evidence[],
  requestCount: number,
): number {
  const setId = setOfEntry(entry)
  if (setId === null) return requestAge(entry, requestCount)
  let newest = entry.observedAtRequest
  for (const other of retained) {
    if (setOfEntry(other) !== setId) continue
    newest = Math.max(newest, other.observedAtRequest)
  }
  return Math.max(0, requestCount - newest)
}

function reinforcement(
  entry: Evidence,
  retained: readonly Evidence[],
  requestCount: number,
  memory: MemoryCoefficients,
): number {
  const setId = setOfEntry(entry)
  if (setId === null) return 0
  let sum = 0
  const seen = new Set<string>()
  for (const other of retained) {
    if (other.id === entry.id || setOfEntry(other) !== setId) continue
    const key = JSON.stringify(
      other.channel === 'public' ? other.event : other.event,
    )
    if (seen.has(key)) continue
    seen.add(key)
    let strength = memory.sameSetStrength
    if (
      entry.channel === 'public' &&
      other.channel === 'public' &&
      entry.event.kind === 'request_resolved' &&
      other.event.kind === 'request_resolved'
    ) {
      const contradicts =
        entry.event.cardId === other.event.cardId &&
        entry.event.outcome !== other.event.outcome
      if (contradicts) continue
      if (entry.event.cardId === other.event.cardId) {
        strength = memory.sameCardStrength
      } else if (
        Math.abs(entry.observedAtRequest - other.observedAtRequest) === 1 &&
        entry.event.requesterId === other.event.requesterId
      ) {
        strength =
          entry.event.targetId === other.event.targetId
            ? memory.consecutiveSameTarget
            : memory.consecutiveOtherTarget
      }
    }
    const age = requestAge(other, requestCount)
    sum += strength * 2 ** (-age / memory.reinforcementHalfLife)
  }
  return 1 - Math.exp(-sum)
}

export function hazardOf(input: HazardInput): {
  readonly hazard: number
  readonly probability: number
  readonly score: number
} {
  const { entry, retained, facts, rating, requestCount, memory } = input
  const lambda = lambdaFor(rating, memory)
  if (lambda === 0) return { hazard: 0, probability: 0, score: 0 }
  const setId = setOfEntry(entry)
  const relevance =
    (namedIn(entry, input.playerId) ? 0.5 : 0) +
    (setId !== null && holdsSet(facts, setId) ? 0.5 : 0)
  const claim = claimValueOf(entry, retained, facts, memory)
  const reinforced = reinforcement(entry, retained, requestCount, memory)
  const importance =
    memory.relevanceWeight * relevance +
    memory.claimWeight * claim +
    memory.reinforcementWeight * reinforced
  const age = requestAge(entry, requestCount)
  const idle = inactivity(entry, retained, requestCount)
  const failed =
    entry.channel === 'public' &&
    entry.event.kind === 'request_resolved' &&
    entry.event.outcome === 'failure'
      ? memory.failedRequestFactor
      : 1
  let strategic = 1
  if (input.control === 'settled') strategic = memory.settledMultiplier
  else if (input.control === 'proven') strategic = memory.provenMultiplier
  else if (input.control === 'suspected') strategic = memory.suspectedMultiplier
  const opponentsAhead =
    facts.scores.A >= 4 || facts.scores.B >= 4 || facts.lockedSet === setId
  if (
    (input.control === 'proven' || input.control === 'suspected') &&
    opponentsAhead
  ) {
    strategic = 1
  }
  const hazard =
    lambda *
    (1 - importance + memory.epsilon) *
    (1 + age / (age + memory.ageHalf)) *
    (1 + idle / (idle + memory.inactivityHalf)) *
    failed *
    strategic
  if (!Number.isFinite(hazard) || hazard < 0) {
    throw new Error(`Invalid hazard for ${entry.id}`)
  }
  const probability = 1 - Math.exp(-hazard)
  return {
    hazard,
    probability: Math.min(probability, 1 - Number.EPSILON),
    score: hazard / lambda,
  }
}

export function compareEviction(
  left: { entry: Evidence; score: number },
  right: { entry: Evidence; score: number },
): number {
  if (right.score !== left.score) return right.score - left.score
  const age = eventIndexOf(left.entry) - eventIndexOf(right.entry)
  if (age !== 0) return age
  if (left.entry.channel !== right.entry.channel) {
    return left.entry.channel === 'public' ? -1 : 1
  }
  return left.entry.id.localeCompare(right.entry.id)
}
