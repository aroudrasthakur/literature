import type {
  CardId,
  Deadline,
  DeclarationOutcome,
  GameId,
  Millis,
  PhaseId,
  PlayerId,
  PublicEvent,
  PublicRequest,
  SeatIndex,
  SetId,
  TeamId,
  VoteRound,
} from './client-types.ts'
import type { RULESET } from './ruleset.ts'

import type { ActionId } from './client-types.ts'

export type {
  ActionId,
  CardDefinition,
  CardId,
  Deadline,
  DeclarationOutcome,
  GameId,
  Millis,
  PhaseId,
  PlayerId,
  PublicEvent,
  PublicRequest,
  Rank,
  SeatIndex,
  SetId,
  Suit,
  TeamId,
  VoteRound,
} from './client-types.ts'

export interface Seat {
  readonly playerId: PlayerId
  readonly teamId: TeamId
  readonly seatIndex: SeatIndex
}

export interface PlayerHand {
  readonly playerId: PlayerId
  readonly cards: readonly CardId[]
}

export interface SetAward {
  readonly setId: SetId
  readonly winningTeamId: TeamId
  readonly declaringPlayerId: PlayerId
  readonly outcome: DeclarationOutcome
}

export interface Ballot {
  readonly voterId: PlayerId
  readonly candidateId: PlayerId
}

export interface VoteRoundState {
  readonly round: VoteRound
  readonly deadline: Deadline
  readonly ballots: readonly Ballot[]
}

export type GamePhase =
  | {
      readonly kind: 'question'
      readonly phaseId: PhaseId
      readonly activePlayerId: PlayerId
      readonly deadline: Deadline
    }
  | {
      readonly kind: 'set_selection'
      readonly phaseId: PhaseId
      readonly declarerId: PlayerId
      readonly savedQuestionRemainingMs: Millis
      readonly deadline: Deadline
    }
  | {
      readonly kind: 'assignment'
      readonly phaseId: PhaseId
      readonly mode: 'normal'
      readonly declarerId: PlayerId
      readonly setId: SetId
      readonly deadline: Deadline
    }
  | {
      readonly kind: 'assignment'
      readonly phaseId: PhaseId
      readonly mode: 'endgame'
      readonly remainingTeamId: TeamId
      readonly declarerId: PlayerId
      readonly setId: SetId
      readonly deadline: Deadline
    }
  | {
      readonly kind: 'teammate_selection'
      readonly phaseId: PhaseId
      readonly outgoingPlayerId: PlayerId
      readonly deadline: Deadline
    }
  | {
      readonly kind: 'turn_vote'
      readonly phaseId: PhaseId
      readonly timedOutPlayerId: PlayerId
      readonly votingTeamId: TeamId
      readonly vote: VoteRoundState
    }
  | {
      readonly kind: 'endgame_idle'
      readonly phaseId: PhaseId
      readonly remainingTeamId: TeamId
      readonly deadline: Deadline
    }
  | {
      readonly kind: 'endgame_vote'
      readonly phaseId: PhaseId
      readonly remainingTeamId: TeamId
      readonly setId: SetId
      readonly volunteers: readonly PlayerId[]
      readonly vote: VoteRoundState
    }
  | {
      readonly kind: 'finished'
      readonly phaseId: PhaseId
      readonly winningTeamId: TeamId
    }

export interface GameState {
  readonly gameId: GameId
  readonly rulesetId: typeof RULESET.id
  readonly revision: number
  readonly lastAcceptedAtMs: Millis
  readonly seats: readonly Seat[]
  readonly hands: readonly PlayerHand[]
  readonly awards: readonly SetAward[]
  readonly latestRequest: PublicRequest | null
  readonly currentPublicEvent: PublicEvent | null
  readonly phase: GamePhase
}

export interface InitializeGameInput {
  readonly gameId: GameId
  readonly seats: readonly Seat[]
}

export interface TrustedContext {
  readonly nowMs: Millis
  readonly randomWords: readonly number[]
}

export type Assignment = {
  readonly cardId: CardId
  readonly ownerId: PlayerId
}

export type PlayerAction =
  | {
      readonly type: 'REQUEST_CARD'
      readonly cardId: CardId
      readonly targetId: PlayerId
    }
  | { readonly type: 'START_DECLARATION' }
  | { readonly type: 'SELECT_SET'; readonly setId: SetId }
  | {
      readonly type: 'SUBMIT_DECLARATION'
      readonly assignments: readonly Assignment[]
    }
  | { readonly type: 'SELECT_TEAMMATE'; readonly teammateId: PlayerId }
  | { readonly type: 'INITIATE_ENDGAME_VOTE'; readonly setId: SetId }
  | { readonly type: 'VOLUNTEER' }
  | { readonly type: 'CAST_VOTE'; readonly candidateId: PlayerId }

export type SystemAction = { readonly type: 'TIMER_EXPIRED' }

export type Command =
  | {
      readonly actionId: ActionId
      readonly expectedPhaseId: PhaseId
      readonly actor: { readonly kind: 'player'; readonly playerId: PlayerId }
      readonly action: PlayerAction
    }
  | {
      readonly actionId: ActionId
      readonly expectedPhaseId: PhaseId
      readonly actor: { readonly kind: 'system' }
      readonly action: SystemAction
    }

export type EngineErrorCode =
  | 'INVALID_INITIALIZATION'
  | 'INVALID_INPUT'
  | 'INVALID_TIME'
  | 'GAME_FINISHED'
  | 'STALE_PHASE'
  | 'UNKNOWN_PLAYER'
  | 'UNAUTHORIZED_ACTOR'
  | 'INVALID_PHASE'
  | 'DEADLINE_EXPIRED'
  | 'DEADLINE_NOT_REACHED'
  | 'INVALID_CARD'
  | 'INVALID_SET'
  | 'INVALID_TARGET'
  | 'ILLEGAL_REQUEST'
  | 'DECLARATION_NOT_ELIGIBLE'
  | 'INVALID_ASSIGNMENT'
  | 'INVALID_CANDIDATE'
  | 'ALREADY_VOLUNTEERED'
  | 'ALREADY_VOTED'
  | 'RANDOMNESS_EXHAUSTED'
  | 'INVARIANT_VIOLATION'

export interface EngineError {
  readonly code: EngineErrorCode
}

export type ValidationResult =
  { readonly ok: true } | { readonly ok: false; readonly error: EngineError }

export interface InvariantViolation {
  readonly code: string
  readonly detail: string
}

export type DomainEvent =
  | {
      readonly type: 'GAME_INITIALIZED'
      readonly gameId: GameId
      readonly startingPlayerId: PlayerId
      readonly seats: readonly Seat[]
    }
  | {
      readonly type: 'CARD_REQUEST_RESOLVED'
      readonly requesterId: PlayerId
      readonly targetId: PlayerId
      readonly cardId: CardId
      readonly outcome: 'success' | 'failure'
    }
  | {
      readonly type: 'TURN_STARTED'
      readonly activePlayerId: PlayerId
      readonly deadline: Deadline
    }
  | {
      readonly type: 'SET_SELECTION_STARTED'
      readonly declarerId: PlayerId
      readonly deadline: Deadline
    }
  | {
      readonly type: 'SET_SELECTION_CANCELLED'
      readonly declarerId: PlayerId
      readonly elapsedMs: Millis
      readonly remainingQuestionMs: Millis
    }
  | {
      readonly type: 'SET_LOCKED'
      readonly setId: SetId
      readonly mode: 'normal' | 'endgame'
    }
  | {
      readonly type: 'ASSIGNMENT_STARTED'
      readonly declarerId: PlayerId
      readonly setId: SetId
      readonly deadline: Deadline
    }
  | {
      readonly type: 'DECLARATION_RESOLVED'
      readonly declarerId: PlayerId
      readonly setId: SetId
      readonly outcome: DeclarationOutcome
      readonly winningTeamId: TeamId
    }
  | {
      readonly type: 'SET_AWARDED'
      readonly setId: SetId
      readonly winningTeamId: TeamId
    }
  | {
      readonly type: 'SCORE_UPDATED'
      readonly scores: Readonly<Record<TeamId, number>>
    }
  | {
      readonly type: 'TEAMMATE_SELECTION_REQUIRED'
      readonly outgoingPlayerId: PlayerId
    }
  | {
      readonly type: 'TEAMMATE_SELECTED'
      readonly teammateId: PlayerId
      readonly method: 'choice' | 'random'
    }
  | {
      readonly type: 'QUESTION_TIMED_OUT'
      readonly previousActivePlayerId: PlayerId
    }
  | {
      readonly type: 'VOTE_ROUND_STARTED'
      readonly purpose: 'turn' | 'endgame'
      readonly votingTeamId: TeamId
      readonly round: VoteRound
      readonly deadline: Deadline
    }
  | {
      readonly type: 'VOLUNTEER_REGISTERED'
      readonly playerId: PlayerId
      readonly setId: SetId
    }
  | {
      readonly type: 'VOTE_CAST'
      readonly voterId: PlayerId
      readonly candidateId: PlayerId
      readonly round: VoteRound
    }
  | { readonly type: 'VOTE_ROUND_FAILED'; readonly round: VoteRound }
  | {
      readonly type: 'VOTE_RESOLVED'
      readonly selectedPlayerId: PlayerId
      readonly method: 'majority' | 'random'
    }
  | { readonly type: 'ENDGAME_STARTED'; readonly remainingTeamId: TeamId }
  | {
      readonly type: 'GAME_FINISHED'
      readonly winningTeamId: TeamId
      readonly scores: Readonly<Record<TeamId, number>>
    }

export type TransitionResult =
  | {
      readonly ok: true
      readonly state: GameState
      readonly events: readonly DomainEvent[]
      readonly randomWordsConsumed: number
    }
  | {
      readonly ok: false
      readonly error: EngineError
    }
