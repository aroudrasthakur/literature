/**
 * Seat memory types. This folder may import only sibling files and the engine
 * client entry, so these types stay independent of the runner and the dataset.
 */
import type { CardId, PlayerId, SetId } from '@literature/game-engine/client'

export type PublicMemoryEvent =
  | { readonly kind: 'game_started'; readonly activePlayerId: PlayerId }
  | {
      readonly kind: 'request_resolved'
      readonly requesterId: PlayerId
      readonly targetId: PlayerId
      readonly cardId: CardId
      readonly outcome: 'success' | 'failure'
    }
  | { readonly kind: 'volunteered'; readonly playerId: PlayerId }
  | { readonly kind: 'ballot_counted'; readonly candidateId: PlayerId }
  | {
      readonly kind: 'selection_opened'
      readonly declarerId: PlayerId
      readonly expiresAtMs: number
    }
  | {
      readonly kind: 'selection_cancelled'
      readonly declarerId: PlayerId
      readonly remainingQuestionMs: number
    }
  | {
      readonly kind: 'set_locked'
      readonly setId: SetId
      readonly mode: 'normal' | 'endgame'
    }
  | {
      readonly kind: 'assignment_started'
      readonly declarerId: PlayerId
      readonly setId: SetId
      readonly expiresAtMs: number
    }
  | {
      readonly kind: 'declaration_result'
      readonly declarerId: PlayerId
      readonly setId: SetId
      readonly outcome: 'correct' | 'incorrect' | 'assignment_timeout'
      readonly winningTeamId: 'A' | 'B'
    }
  | {
      readonly kind: 'teammate_selected'
      readonly teammateId: PlayerId
      readonly method: 'choice' | 'random'
    }
  | {
      readonly kind: 'vote_result'
      readonly selectedPlayerId: PlayerId
      readonly method: 'majority' | 'random'
    }
  | {
      readonly kind: 'voting_status'
      readonly purpose: 'turn' | 'endgame'
      readonly round: 1 | 2 | 3
      readonly expiresAtMs: number
    }
  | {
      readonly kind: 'game_finished'
      readonly winningTeamId: 'A' | 'B'
      readonly lastDeclaration: {
        readonly declarerId: PlayerId
        readonly setId: SetId
        readonly outcome: 'correct' | 'incorrect' | 'assignment_timeout'
        readonly winningTeamId: 'A' | 'B'
      } | null
    }

export type PrivateMemoryEvent =
  | { readonly kind: 'initial_hand'; readonly cards: readonly CardId[] }
  | {
      readonly kind: 'own_ballot'
      readonly purpose: 'turn' | 'endgame'
      readonly round: 1 | 2 | 3
      readonly candidateId: PlayerId
    }
  | {
      readonly kind: 'own_declaration'
      readonly setId: SetId
      readonly assignments: readonly {
        readonly cardId: CardId
        readonly ownerId: PlayerId
      }[]
    }

export interface PublicEvidence {
  readonly id: string
  readonly channel: 'public'
  readonly eventIndex: number
  readonly event: PublicMemoryEvent
  readonly cardCountChanges: readonly number[]
  readonly observedAtRequest: number
  /** Allowlisted fields taken from this event's own public row. */
  readonly context?: Readonly<Record<string, string | number>>
}

export interface PrivateEvidence {
  readonly id: string
  readonly channel: 'private'
  readonly seatEventIndex: number
  readonly afterEventIndex: number
  readonly event: PrivateMemoryEvent
  readonly observedAtRequest: number
}

export type Evidence = PublicEvidence | PrivateEvidence

export interface SeatMemoryState {
  readonly memoryConfigId: string
  readonly rating: number
  readonly lastRevision: number
  readonly nextPrivateIndex: number
  readonly requestCount: number
  readonly entries: readonly Evidence[]
  /** Fingerprint of the batch just processed. Not part of retained memory. */
  readonly lastBatchFingerprint: string | null
}

export interface MemoryBatch {
  readonly revision: number
  readonly publicEvent: PublicEvidence | null
  readonly privateEvents: readonly PrivateEvidence[]
}

export interface ObservationFacts {
  readonly self: number
  readonly hand: readonly CardId[]
  readonly cardCounts: readonly number[]
  readonly awardedSets: readonly SetId[]
  readonly scores: { readonly A: number; readonly B: number }
  readonly lockedSet: SetId | null
}

export type MemoryDraw = (revision: number, entryCode: number) => number
