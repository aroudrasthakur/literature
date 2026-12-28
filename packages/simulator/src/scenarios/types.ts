/**
 * Tactical mining types. A detector result is a hint, never a quality label.
 */
import type {
  CardId,
  LegalActionsView,
  PlayerId,
  PlayerObservation,
  SetId,
} from '@literature/game-engine/client'
import type { PolicyMemory } from '../agents/types.ts'

export type EvidenceRegime = 'observable' | 'privileged'
export type DetectorPolarity =
  | 'positive'
  | 'negative'
  | 'ambiguous'
  | 'near_boundary'

export type ConceptId =
  | 'opponent_collection'
  | 'opponent_threat'
  | 'teammate_opportunity'
  | 'possible_sacrifice'
  | 'opponent_control'
  | 'memory_gap'
  | 'endgame_admin'

export interface DetectorHit {
  readonly concept: ConceptId
  readonly polarity: DetectorPolarity
  readonly evidenceRegime: EvidenceRegime
  readonly score: number
  readonly detail: string
}

export interface DetectorInput {
  readonly observation: PlayerObservation
  readonly memory: PolicyMemory
  readonly legalActions: LegalActionsView
  readonly rating: number
  readonly actorId: PlayerId
}

export interface PrivilegedView {
  readonly hands: readonly {
    readonly playerId: PlayerId
    readonly cards: readonly CardId[]
  }[]
  readonly scores: { readonly A: number; readonly B: number }
}

export interface ConceptDefinition {
  readonly id: ConceptId
  readonly summary: string
}

export interface MinedDecision {
  readonly gameId: string
  readonly stepIndex: number
  readonly actorId: PlayerId
  readonly rating: number
  readonly hits: readonly DetectorHit[]
}

export interface MiningReport {
  readonly games: number
  readonly decisions: number
  readonly hits: readonly MinedDecision[]
  readonly counts: Readonly<
    Record<
      ConceptId,
      Readonly<Record<DetectorPolarity, number>>
    >
  >
}

export type { CardId, PlayerId, SetId }
