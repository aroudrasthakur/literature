/**
 * Everything a policy is allowed to see and return. Files in this folder may
 * import only each other and `@literature/game-engine/client` (lint enforced).
 */
import type {
  CardId,
  PlayerId,
  PlayerObservation,
  PublicEvent,
  PublicRequest,
  SetId,
  VoteRound,
} from '@literature/game-engine/client'

/**
 * Mirrors the engine's `PlayerAction`, which the client entry does not export.
 * The runner has a compile-time check that the two types stay identical.
 */
export type AgentAction =
  | {
      readonly type: 'REQUEST_CARD'
      readonly cardId: CardId
      readonly targetId: PlayerId
    }
  | { readonly type: 'START_DECLARATION' }
  | { readonly type: 'SELECT_SET'; readonly setId: SetId }
  | {
      readonly type: 'SUBMIT_DECLARATION'
      readonly assignments: readonly {
        readonly cardId: CardId
        readonly ownerId: PlayerId
      }[]
    }
  | { readonly type: 'SELECT_TEAMMATE'; readonly teammateId: PlayerId }
  | { readonly type: 'INITIATE_ENDGAME_VOTE'; readonly setId: SetId }
  | { readonly type: 'VOLUNTEER' }
  | { readonly type: 'CAST_VOTE'; readonly candidateId: PlayerId }

export interface PolicyRandom {
  /** Uniform integer in [0, bound), from this seat's own stream. */
  readonly int: (bound: number) => number
}

/** A public event as the dataset records it, in `public_events`. */
export type HistoryEvent =
  | { readonly kind: 'game_started'; readonly activePlayerId: PlayerId }
  | ({ readonly kind: 'request_resolved' } & PublicRequest)
  | { readonly kind: 'volunteered'; readonly playerId: PlayerId }
  /** The voter is not public. */
  | { readonly kind: 'ballot_counted'; readonly candidateId: PlayerId }
  | Exclude<
      PublicEvent,
      {
        readonly kind:
          'turn_started' | 'endgame_started' | 'teammate_selection_required'
      }
    >

/** Something only this seat knows, as the dataset records it. */
export type OwnEvent =
  | { readonly kind: 'initial_hand'; readonly cards: readonly CardId[] }
  | {
      readonly kind: 'own_ballot'
      readonly purpose: 'turn' | 'endgame'
      readonly round: VoteRound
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

/**
 * What the seat remembers, oldest first. It holds only events the seat was
 * allowed to see. Partial memory omits forgotten events.
 */
export interface PolicyMemory {
  readonly publicEvents: readonly {
    readonly eventIndex: number
    readonly event: HistoryEvent
    /** Change in each seat's card count caused by this event. */
    readonly cardCountChanges: readonly number[]
    readonly eventsAgo?: number
    readonly missingLater?: number
    readonly requestsAgo?: number
    readonly context?: Readonly<Record<string, string | number>>
  }[]
  readonly ownEvents: readonly {
    readonly afterEventIndex: number
    readonly event: OwnEvent
    readonly seatEventIndex?: number
    readonly eventsAgo?: number
    readonly missingLater?: number
    readonly requestsAgo?: number
    readonly context?: Readonly<Record<string, string | number>>
  }[]
}

export interface PolicyInput {
  readonly observation: PlayerObservation
  readonly memory: PolicyMemory
  readonly random: PolicyRandom
  readonly rating?: number
  readonly pacing?:
    | { readonly known: true; readonly events: number }
    | { readonly known: false }
  readonly confidenceHalfLife?: number
  readonly confidenceCap?: number
}

export interface PolicyDecision {
  readonly action: AgentAction
  /** Chance of this action under the policy, or null if it is not defined. */
  readonly probability: number | null
}

export interface Policy {
  readonly id: string
  /**
   * Returns null to wait: until the deadline when only this seat may act, or
   * until the next public event otherwise. Whether to wait must not depend on
   * `random`, because a wait is recorded as certain.
   */
  readonly decide: (input: PolicyInput) => PolicyDecision | null
}
