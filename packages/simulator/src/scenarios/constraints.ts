/**
 * Authorized-history constraints for rating-100 information sets.
 *
 * Hard exclusions come from the rules and from events the actor was allowed
 * to see. Belief chances are not used as impossibility proofs.
 *
 * Necessary and compiled:
 * - actor initial hand and current hand
 * - nine cards per seat
 * - first successful request fixes the initial owner
 * - a failed request before that move excludes the target
 * - request legality, including the witness-card disjunction
 * - public set locks, volunteers, and declaration outcomes
 * - the actor's own ballots and declaration assignments
 *
 * Sufficient only together with engine replay of a feasible public history.
 * Deferred: probabilities of unseen private commands. Those commands are
 * feasibility constraints, not a behavioural posterior.
 */
import {
  canonicalCardIds,
  cardsInSet,
  setIdOf,
} from '@literature/game-engine/client'
import type { CardId, PlayerId, SetId } from '@literature/game-engine/client'
import type { PlayerObservation } from '@literature/game-engine/client'
import type { PolicyMemory } from '../agents/types.ts'
import { SEATS } from '../runner/game.ts'

export const CARD_IDS = canonicalCardIds()
export const HAND_SIZE = 9
export const SEAT_COUNT = 6

export type ConstraintKind = 'request' | 'holds_set' | 'declaration' | 'settle'

export interface RequestConstraint {
  readonly kind: 'request'
  readonly card: number
  readonly requester: number
  readonly target: number
  readonly success: boolean
}

export interface HoldsSetConstraint {
  readonly kind: 'holds_set'
  readonly player: number
  readonly setId: SetId
}

export interface DeclarationConstraint {
  readonly kind: 'declaration'
  readonly declarer: number
  readonly setId: SetId
  readonly outcome: 'correct' | 'incorrect' | 'assignment_timeout'
  readonly counts: readonly number[]
  readonly actorAssignments: readonly number[] | null
}

export interface SettleConstraint {
  readonly kind: 'settle'
  readonly setId: SetId
}

export type ConstraintEvent =
  | RequestConstraint
  | HoldsSetConstraint
  | DeclarationConstraint
  | SettleConstraint

export interface CompiledConstraints {
  readonly actorId: PlayerId
  readonly actorSeat: number
  readonly starter: PlayerId
  readonly domains: readonly (readonly number[])[]
  readonly events: readonly ConstraintEvent[]
  readonly ownHand: readonly CardId[]
  readonly unknownCards: readonly number[]
  readonly key: string
}

const TEAM = SEATS.map((seat) => seat.teamId)

export function seatOf(playerId: string): number {
  const seat = SEATS.findIndex((entry) => entry.playerId === playerId)
  if (seat < 0) throw new Error(`Unknown seat ${playerId}`)
  return seat
}

export function cardIndex(cardId: string): number {
  const index = CARD_IDS.indexOf(cardId as CardId)
  if (index < 0) throw new Error(`Unknown card ${cardId}`)
  return index
}

function actorInitialHand(memory: PolicyMemory): readonly CardId[] {
  const initial = memory.ownEvents.find(
    (entry) => entry.event.kind === 'initial_hand',
  )
  if (!initial || initial.event.kind !== 'initial_hand') {
    throw new Error('Rating-100 memory is missing the initial hand')
  }
  return initial.event.cards
}

function starterOf(memory: PolicyMemory): PlayerId {
  const start = memory.publicEvents[0]
  if (!start || start.event.kind !== 'game_started') {
    throw new Error('Memory is missing the starting seat')
  }
  return start.event.activePlayerId
}

function withoutClock(
  event: PolicyMemory['publicEvents'][number]['event'],
): PolicyMemory['publicEvents'][number]['event'] {
  if (
    event.kind === 'selection_opened' ||
    event.kind === 'assignment_started' ||
    event.kind === 'voting_status'
  ) {
    return { ...event, expiresAtMs: 0 }
  }
  if (event.kind === 'selection_cancelled') {
    return { ...event, remainingQuestionMs: 0 }
  }
  return event
}

export function authorizedKey(
  actorId: PlayerId,
  memory: PolicyMemory,
  ownHand: readonly CardId[],
): string {
  return JSON.stringify({
    actorId,
    ownHand,
    publicEvents: memory.publicEvents.map((entry) => withoutClock(entry.event)),
    ownEvents: memory.ownEvents.map((entry) => entry.event),
  })
}

function actorAssignment(
  memory: PolicyMemory,
  actorId: PlayerId,
  declarerId: PlayerId,
  setId: SetId,
): readonly number[] | null {
  if (declarerId !== actorId) return null
  const found = memory.ownEvents.find(
    (entry) =>
      entry.event.kind === 'own_declaration' && entry.event.setId === setId,
  )
  if (!found || found.event.kind !== 'own_declaration') {
    const timedOut = memory.publicEvents.some(
      (entry) =>
        entry.event.kind === 'declaration_result' &&
        entry.event.declarerId === actorId &&
        entry.event.setId === setId &&
        entry.event.outcome === 'assignment_timeout',
    )
    if (timedOut) return null
    throw new Error('Actor declaration is missing from authorized memory')
  }
  const owners = Array<number>(6).fill(-1)
  const cards = cardsInSet(setId)
  for (const assignment of found.event.assignments) {
    const offset = cards.indexOf(assignment.cardId)
    if (offset < 0) throw new Error('Declaration assignment is outside the set')
    owners[offset] = seatOf(assignment.ownerId)
  }
  if (owners.some((seat) => seat < 0)) {
    throw new Error('Actor declaration is incomplete')
  }
  return owners
}

export function compileConstraints(
  actorId: PlayerId,
  memory: PolicyMemory,
  observation: PlayerObservation,
): CompiledConstraints {
  if (observation.playerId !== actorId) {
    throw new Error('Observation does not belong to the acting seat')
  }
  const actorSeat = seatOf(actorId)
  const own = new Set(actorInitialHand(memory))
  const domains = CARD_IDS.map((card) =>
    own.has(card)
      ? [actorSeat]
      : [0, 1, 2, 3, 4, 5].filter((seat) => seat !== actorSeat),
  )
  const moved = Array<boolean>(54).fill(false)
  const events: ConstraintEvent[] = []
  const counts = [9, 9, 9, 9, 9, 9]
  let pendingDeclarer: number | null = null
  let pendingSet: SetId | null = null

  for (const entry of memory.publicEvents) {
    const event = entry.event
    const countsBefore = counts.slice()
    if (event.kind === 'request_resolved') {
      const card = cardIndex(event.cardId)
      const requester = seatOf(event.requesterId)
      const target = seatOf(event.targetId)
      events.push({
        kind: 'request',
        card,
        requester,
        target,
        success: event.outcome === 'success',
      })
      if (!moved[card]) {
        if (event.outcome === 'success') domains[card] = [target]
        else domains[card] = domains[card].filter((seat) => seat !== target)
      }
      if (event.outcome === 'success') moved[card] = true
    } else if (event.kind === 'selection_opened') {
      pendingDeclarer = seatOf(event.declarerId)
    } else if (event.kind === 'assignment_started') {
      pendingDeclarer = seatOf(event.declarerId)
      pendingSet = event.setId
      events.push({
        kind: 'holds_set',
        player: pendingDeclarer,
        setId: event.setId,
      })
    } else if (event.kind === 'volunteered') {
      const locked = pendingSet
      if (locked === null) throw new Error('Volunteer has no locked set')
      events.push({
        kind: 'holds_set',
        player: seatOf(event.playerId),
        setId: locked,
      })
    } else if (event.kind === 'set_locked' && event.mode === 'endgame') {
      pendingSet = event.setId
    } else if (event.kind === 'declaration_result') {
      const declarer = seatOf(event.declarerId)
      events.push({
        kind: 'declaration',
        declarer,
        setId: event.setId,
        outcome: event.outcome,
        counts: countsBefore,
        actorAssignments: actorAssignment(
          memory,
          actorId,
          event.declarerId,
          event.setId,
        ),
      })
      events.push({ kind: 'settle', setId: event.setId })
      for (const card of cardsInSet(event.setId)) moved[cardIndex(card)] = true
      pendingDeclarer = null
      pendingSet = null
    } else if (event.kind === 'vote_result' && event.method === 'random') {
      if (pendingSet !== null) {
        events.push({
          kind: 'holds_set',
          player: seatOf(event.selectedPlayerId),
          setId: pendingSet,
        })
      }
    }
    void pendingDeclarer
    entry.cardCountChanges.forEach((change, seat) => {
      counts[seat] += change
    })
  }

  const live = Array<boolean>(54).fill(true)
  for (const awarded of observation.public.awardedSets) {
    for (const card of cardsInSet(awarded.setId)) live[cardIndex(card)] = false
  }
  const held = new Set(observation.ownHand)
  CARD_IDS.forEach((card, index) => {
    if (!live[index] || moved[index]) return
    if (held.has(card)) domains[index] = [actorSeat]
    else domains[index] = domains[index].filter((seat) => seat !== actorSeat)
  })

  if (domains.some((domain) => domain.length === 0)) {
    throw new Error('Authorized history produced an empty card domain')
  }

  return {
    actorId,
    actorSeat,
    starter: starterOf(memory),
    domains,
    events,
    ownHand: observation.ownHand,
    unknownCards: domains.flatMap((domain, index) =>
      domain.length > 1 ? [index] : [],
    ),
    key: authorizedKey(actorId, memory, observation.ownHand),
  }
}

export function setCards(setId: SetId): number[] {
  return cardsInSet(setId).map((card) => cardIndex(card))
}

export function cardSet(card: number): SetId {
  return setIdOf(CARD_IDS[card])
}

export function seatTeam(seat: number): 'A' | 'B' {
  return TEAM[seat]
}
