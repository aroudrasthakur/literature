export type PlayerId = string
export type TeamId = 'A' | 'B'
export type SeatIndex = 0 | 1 | 2 | 3 | 4 | 5
export type SetId = 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9
export type Suit = 'S' | 'C' | 'H' | 'D'
export type Rank =
  '2' | '3' | '4' | '5' | '6' | '7' | '8' | '9' | '10' | 'J' | 'Q' | 'K' | 'A'

export type CardId = `${Suit}:${Rank}` | 'JOKER:RED' | 'JOKER:BLACK'

export type GameId = string
export type ActionId = string
export type PhaseId = number
export type Millis = number
export type VoteRound = 1 | 2 | 3

export type CardDefinition =
  | {
      readonly kind: 'standard'
      readonly id: `${Suit}:${Rank}`
      readonly suit: Suit
      readonly rank: Rank
      readonly setId: SetId
    }
  | {
      readonly kind: 'joker'
      readonly id: 'JOKER:RED' | 'JOKER:BLACK'
      readonly color: 'red' | 'black'
      readonly setId: 9
    }

export interface Deadline {
  readonly startsAtMs: Millis
  readonly expiresAtMs: Millis
}

export interface PublicRequest {
  readonly requesterId: PlayerId
  readonly targetId: PlayerId
  readonly cardId: CardId
  readonly outcome: 'success' | 'failure'
}

export type DeclarationOutcome = 'correct' | 'incorrect' | 'assignment_timeout'

export type PublicEvent =
  | {
      readonly kind: 'turn_started'
      readonly activePlayerId: PlayerId
      readonly expiresAtMs: Millis
    }
  | {
      readonly kind: 'selection_opened'
      readonly declarerId: PlayerId
      readonly expiresAtMs: Millis
    }
  | {
      readonly kind: 'selection_cancelled'
      readonly declarerId: PlayerId
      readonly remainingQuestionMs: Millis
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
      readonly expiresAtMs: Millis
    }
  | {
      readonly kind: 'declaration_result'
      readonly declarerId: PlayerId
      readonly setId: SetId
      readonly outcome: DeclarationOutcome
      readonly winningTeamId: TeamId
    }
  | {
      readonly kind: 'teammate_selection_required'
      readonly outgoingPlayerId: PlayerId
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
      readonly round: VoteRound
      readonly expiresAtMs: Millis
    }
  | {
      readonly kind: 'endgame_started'
      readonly remainingTeamId: TeamId
    }
  | {
      readonly kind: 'game_finished'
      readonly winningTeamId: TeamId
      readonly lastDeclaration: {
        readonly declarerId: PlayerId
        readonly setId: SetId
        readonly outcome: DeclarationOutcome
        readonly winningTeamId: TeamId
      } | null
    }

export type PublicPhaseView =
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
      readonly deadline: Deadline
    }
  | {
      readonly kind: 'assignment'
      readonly phaseId: PhaseId
      readonly mode: 'normal' | 'endgame'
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
      readonly votingTeamId: TeamId
      readonly round: VoteRound
      readonly deadline: Deadline
      readonly candidateIds: readonly PlayerId[]
      readonly tally: readonly {
        readonly candidateId: PlayerId
        readonly votes: number
      }[]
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
      readonly round: VoteRound
      readonly deadline: Deadline
      readonly volunteerIds: readonly PlayerId[]
      readonly tally: readonly {
        readonly candidateId: PlayerId
        readonly votes: number
      }[]
    }
  | {
      readonly kind: 'finished'
      readonly phaseId: PhaseId
      readonly winningTeamId: TeamId
    }

export interface PublicPlayerView {
  readonly playerId: PlayerId
  readonly teamId: TeamId
  readonly seatIndex: SeatIndex
  readonly cardCount: number
}

export interface PlayerHandView {
  readonly playerId: PlayerId
  readonly cards: readonly CardId[]
}

export interface PublicGameView {
  readonly gameId: GameId
  readonly revision: number
  readonly phaseId: PhaseId
  readonly phase: PublicPhaseView
  readonly players: readonly PublicPlayerView[]
  readonly scores: Readonly<Record<TeamId, number>>
  readonly awardedSets: readonly {
    readonly setId: SetId
    readonly winningTeamId: TeamId
  }[]
  readonly latestRequest: PublicRequest | null
  readonly currentPublicEvent: PublicEvent | null
  readonly finalHands: readonly PlayerHandView[] | null
}

export type LegalActionsView =
  | { readonly kind: 'none' }
  | {
      readonly kind: 'question'
      readonly requests: readonly {
        readonly cardId: CardId
        readonly targetId: PlayerId
      }[]
      readonly canStartDeclaration: boolean
    }
  | {
      readonly kind: 'set_selection'
      readonly eligibleSetIds: readonly SetId[]
    }
  | {
      readonly kind: 'assignment'
      readonly setId: SetId
      readonly fixedSelfCards: readonly CardId[]
      readonly choices: readonly {
        readonly cardId: CardId
        readonly ownerOptions: readonly PlayerId[]
      }[]
    }
  | {
      readonly kind: 'teammate_selection'
      readonly eligibleTeammateIds: readonly PlayerId[]
    }
  | {
      readonly kind: 'endgame_idle'
      readonly eligibleSetIds: readonly SetId[]
    }
  | {
      readonly kind: 'voting'
      readonly round: VoteRound
      readonly canVote: boolean
      readonly candidateIds: readonly PlayerId[]
      readonly ownBallot: PlayerId | null
      readonly canVolunteer: boolean
    }

export interface PlayerObservation {
  readonly playerId: PlayerId
  readonly public: PublicGameView
  readonly ownHand: readonly CardId[]
  readonly legalActions: LegalActionsView
}
