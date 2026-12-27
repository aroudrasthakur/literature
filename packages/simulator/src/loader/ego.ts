/**
 * Turns validated rows into what one seat sees: seats become 0 (self) to 5 in
 * table order, teams become own or opponent, and IDs and absolute times go.
 *
 * Every field must be listed. An unlisted field is an error, not a pass-through.
 */
import { canonicalCardIds, type CardId } from '@literature/game-engine/client'
import { SchemaError, SEAT_IDS } from '../record/schema.ts'
import type { SeatId } from '../record/schema.ts'

export type EgoValue =
  | string
  | number
  | boolean
  | null
  | readonly EgoValue[]
  | { readonly [field: string]: EgoValue }
export type EgoRecord = { readonly [field: string]: EgoValue }

type Rule =
  | 'keep'
  | 'drop'
  | 'seat'
  | 'seats'
  | 'seats-in-given-order'
  | 'team'
  | 'nested'
  | 'by-seat'
  | 'by-card'

const FIELDS: Readonly<Record<string, readonly [Rule, string?]>> = {
  // Dropped: identifiers and absolute times.
  phaseId: ['drop'],
  deadline: ['drop'],
  expiresAtMs: ['drop'],
  // Copied as they are.
  kind: ['keep'],
  type: ['keep'],
  cardId: ['keep'],
  cards: ['keep'],
  setId: ['keep'],
  eligibleSetIds: ['keep'],
  fixedSelfCards: ['keep'],
  outcome: ['keep'],
  mode: ['keep'],
  method: ['keep'],
  purpose: ['keep'],
  round: ['keep'],
  votes: ['keep'],
  remainingQuestionMs: ['keep'],
  canStartDeclaration: ['keep'],
  canVote: ['keep'],
  canVolunteer: ['keep'],
  // Seats.
  playerId: ['seat', 'seat'],
  activePlayerId: ['seat', 'activeSeat'],
  requesterId: ['seat', 'requester'],
  targetId: ['seat', 'target'],
  declarerId: ['seat', 'declarer'],
  outgoingPlayerId: ['seat', 'outgoingSeat'],
  teammateId: ['seat', 'teammate'],
  selectedPlayerId: ['seat', 'selectedSeat'],
  candidateId: ['seat', 'candidate'],
  ownerId: ['seat', 'owner'],
  ownBallot: ['seat', 'ownBallot'],
  // Sorted, so the list order does not show the absolute seat.
  candidateIds: ['seats', 'candidates'],
  eligibleTeammateIds: ['seats', 'eligibleTeammates'],
  ownerOptions: ['seats', 'ownerOptions'],
  // The order in which players volunteered is public.
  volunteerIds: ['seats-in-given-order', 'volunteers'],
  // Teams.
  winningTeamId: ['team', 'winningTeam'],
  votingTeamId: ['team', 'votingTeam'],
  remainingTeamId: ['team', 'remainingTeam'],
  // Nested records.
  lastDeclaration: ['nested'],
  tally: ['by-seat'],
  requests: ['by-card'],
  choices: ['by-card'],
  assignments: ['by-card'],
}

const CARD_ORDER = new Map<string, number>(
  canonicalCardIds().map((card, index) => [card, index]),
)
const cardOrder = (card: EgoValue) => CARD_ORDER.get(card as CardId) ?? -1

export interface EgoView {
  readonly seat: (seatId: SeatId) => number
  readonly team: (teamId: 'A' | 'B') => 'own' | 'opponent'
  /** Reorders a list indexed by absolute seat. */
  readonly perSeat: <T>(values: readonly T[]) => T[]
  /** Converts an absolute seat index. */
  readonly seatIndex: (index: number) => number
  readonly record: (value: object) => EgoRecord
}

export function egoView(self: SeatId): EgoView {
  const offset = SEAT_IDS.indexOf(self)
  const seatIndex = (index: number) => (index - offset + 6) % 6
  const seat = (seatId: SeatId) => seatIndex(SEAT_IDS.indexOf(seatId))
  const team = (teamId: 'A' | 'B') => (teamId === self[0] ? 'own' : 'opponent')

  function convert(rule: Rule, value: unknown): EgoValue {
    if (value === null) return null
    switch (rule) {
      case 'keep':
        return value as EgoValue
      case 'seat':
        return seat(value as SeatId)
      case 'seats':
        return (value as SeatId[]).map(seat).sort((a, b) => a - b)
      case 'seats-in-given-order':
        return (value as SeatId[]).map(seat)
      case 'team':
        return team(value as 'A' | 'B')
      case 'nested':
        return record(value as object)
      case 'by-seat':
        return (value as object[])
          .map(record)
          .sort((a, b) => Number(a.candidate) - Number(b.candidate))
      case 'by-card':
        return (value as object[])
          .map(record)
          .sort(
            (a, b) =>
              cardOrder(a.cardId) - cardOrder(b.cardId) ||
              Number(a.target ?? 0) - Number(b.target ?? 0),
          )
      case 'drop':
        throw new Error('dropped fields are not converted')
    }
  }

  function record(value: object): EgoRecord {
    const result: Record<string, EgoValue> = {}
    for (const [field, content] of Object.entries(value)) {
      const entry = Object.hasOwn(FIELDS, field) ? FIELDS[field] : undefined
      if (!entry) throw new SchemaError(`${field}: not on the actor allowlist`)
      const [rule, name = field] = entry
      if (rule !== 'drop') result[name] = convert(rule, content)
    }
    return result
  }

  return {
    seat,
    team,
    seatIndex,
    perSeat: (values) =>
      values.map((_, relative) => values[(relative + offset) % 6]),
    record,
  }
}
