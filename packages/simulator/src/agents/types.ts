/**
 * Everything a policy is allowed to see and return. Files in this folder may
 * import only each other and `@literature/game-engine/client` (lint enforced).
 */
import type {
  CardId,
  PlayerId,
  PlayerObservation,
  SetId,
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

export interface PolicyInput {
  readonly observation: PlayerObservation
  readonly random: PolicyRandom
}

export interface PolicyDecision {
  readonly action: AgentAction
  /** Chance of this action under the policy, or null if it is not defined. */
  readonly probability: number | null
}

export interface Policy {
  readonly id: string
  /** Return null to submit nothing. */
  readonly decide: (input: PolicyInput) => PolicyDecision | null
}
