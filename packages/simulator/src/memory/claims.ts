/** Cheap claims used by forgetting. This is not a full belief reconstruction. */
import { setIdOf } from '@literature/game-engine/client'
import type { CardId, SetId } from '@literature/game-engine/client'
import type { Evidence, ObservationFacts, PublicEvidence } from './types.ts'

export interface ClaimSummary {
  readonly setOf: (entry: Evidence) => SetId | null
  readonly namesSeat: (entry: Evidence, seat: number) => boolean
  readonly claimValue: (entry: Evidence) => number
}

export function setOfEntry(entry: Evidence): SetId | null {
  if (entry.channel === 'private') {
    return entry.event.kind === 'own_declaration' ? entry.event.setId : null
  }
  const { event } = entry
  if (event.kind === 'request_resolved') return setIdOf(event.cardId)
  if (
    event.kind === 'set_locked' ||
    event.kind === 'assignment_started' ||
    event.kind === 'declaration_result'
  ) {
    return event.setId
  }
  return null
}

export function holdsSet(facts: ObservationFacts, setId: SetId): boolean {
  return facts.hand.some((card) => setIdOf(card) === setId)
}

export function claimValueOf(
  entry: Evidence,
  retained: readonly Evidence[],
  facts: ObservationFacts,
  values: {
    readonly claimPlacement: number
    readonly claimFailure: number
    readonly claimVolunteer: number
    readonly claimDeclaration: number
    readonly claimOwnDeclaration: number
    readonly claimInitialHand: number
    readonly claimVoteResult: number
    readonly claimOwnBallot: number
    readonly claimSetContext: number
    readonly claimBallot: number
    readonly claimTeammate: number
    readonly claimVotingStatus: number
    readonly claimGameStarted: number
  },
): number {
  if (entry.channel === 'private') {
    if (entry.event.kind === 'initial_hand') return values.claimInitialHand
    if (entry.event.kind === 'own_ballot') return values.claimOwnBallot
    return values.claimOwnDeclaration
  }
  const { event } = entry
  if (event.kind === 'request_resolved') {
    if (facts.awardedSets.includes(setIdOf(event.cardId))) return 0
    const newer = retained.some((other) => {
      if (
        other.channel !== 'public' ||
        other.event.kind !== 'request_resolved' ||
        other.event.cardId !== event.cardId ||
        other.eventIndex <= entry.eventIndex
      ) {
        return false
      }
      if (event.outcome === 'success') return true
      return (
        other.event.outcome === 'success' ||
        (other.event.requesterId === event.requesterId &&
          other.event.targetId === event.targetId)
      )
    })
    if (newer) return 0
    return event.outcome === 'success'
      ? values.claimPlacement
      : values.claimFailure
  }
  if (event.kind === 'volunteered') return values.claimVolunteer
  if (event.kind === 'declaration_result') return values.claimDeclaration
  if (event.kind === 'vote_result') return values.claimVoteResult
  if (
    event.kind === 'set_locked' ||
    event.kind === 'assignment_started' ||
    event.kind === 'selection_opened'
  ) {
    return values.claimSetContext
  }
  if (event.kind === 'ballot_counted') return values.claimBallot
  if (event.kind === 'teammate_selected') return values.claimTeammate
  if (event.kind === 'voting_status' || event.kind === 'selection_cancelled') {
    return values.claimVotingStatus
  }
  return values.claimGameStarted
}

export function namedIn(entry: Evidence, playerId: string): boolean {
  if (entry.channel === 'private') return true
  const event = entry.event as PublicEvidence['event'] & Record<string, unknown>
  return Object.values(event).includes(playerId)
}

export function cardOf(entry: Evidence): CardId | null {
  return entry.channel === 'public' && entry.event.kind === 'request_resolved'
    ? entry.event.cardId
    : null
}
