import { v } from 'convex/values'

export const teamIdValidator = v.union(v.literal('A'), v.literal('B'))

export const seatIndexValidator = v.union(
  v.literal(0),
  v.literal(1),
  v.literal(2),
  v.literal(3),
  v.literal(4),
  v.literal(5),
)

export const setIdValidator = v.union(
  v.literal(1),
  v.literal(2),
  v.literal(3),
  v.literal(4),
  v.literal(5),
  v.literal(6),
  v.literal(7),
  v.literal(8),
  v.literal(9),
)

export const voteRoundValidator = v.union(
  v.literal(1),
  v.literal(2),
  v.literal(3),
)

export const deadlineValidator = v.object({
  startsAtMs: v.number(),
  expiresAtMs: v.number(),
})

export const publicRequestValidator = v.object({
  requesterId: v.string(),
  targetId: v.string(),
  cardId: v.string(),
  outcome: v.union(v.literal('success'), v.literal('failure')),
})

export const declarationOutcomeValidator = v.union(
  v.literal('correct'),
  v.literal('incorrect'),
  v.literal('assignment_timeout'),
)

export const publicEventValidator = v.union(
  v.object({
    kind: v.literal('turn_started'),
    activePlayerId: v.string(),
    expiresAtMs: v.number(),
  }),
  v.object({
    kind: v.literal('selection_opened'),
    declarerId: v.string(),
    expiresAtMs: v.number(),
  }),
  v.object({
    kind: v.literal('selection_cancelled'),
    declarerId: v.string(),
    remainingQuestionMs: v.number(),
  }),
  v.object({
    kind: v.literal('set_locked'),
    setId: setIdValidator,
    mode: v.union(v.literal('normal'), v.literal('endgame')),
  }),
  v.object({
    kind: v.literal('assignment_started'),
    declarerId: v.string(),
    setId: setIdValidator,
    expiresAtMs: v.number(),
  }),
  v.object({
    kind: v.literal('declaration_result'),
    declarerId: v.string(),
    setId: setIdValidator,
    outcome: declarationOutcomeValidator,
    winningTeamId: teamIdValidator,
  }),
  v.object({
    kind: v.literal('teammate_selection_required'),
    outgoingPlayerId: v.string(),
  }),
  v.object({
    kind: v.literal('teammate_selected'),
    teammateId: v.string(),
    method: v.union(v.literal('choice'), v.literal('random')),
  }),
  v.object({
    kind: v.literal('vote_result'),
    selectedPlayerId: v.string(),
    method: v.union(v.literal('majority'), v.literal('random')),
  }),
  v.object({
    kind: v.literal('voting_status'),
    purpose: v.union(v.literal('turn'), v.literal('endgame')),
    round: voteRoundValidator,
    expiresAtMs: v.number(),
  }),
  v.object({
    kind: v.literal('endgame_started'),
    remainingTeamId: teamIdValidator,
  }),
  v.object({
    kind: v.literal('game_finished'),
    winningTeamId: teamIdValidator,
    lastDeclaration: v.union(
      v.object({
        declarerId: v.string(),
        setId: setIdValidator,
        outcome: declarationOutcomeValidator,
        winningTeamId: teamIdValidator,
      }),
      v.null(),
    ),
  }),
)

const ballotValidator = v.object({
  voterId: v.string(),
  candidateId: v.string(),
})

const voteRoundStateValidator = v.object({
  round: voteRoundValidator,
  deadline: deadlineValidator,
  ballots: v.array(ballotValidator),
})

export const gamePhaseValidator = v.union(
  v.object({
    kind: v.literal('question'),
    phaseId: v.number(),
    activePlayerId: v.string(),
    deadline: deadlineValidator,
  }),
  v.object({
    kind: v.literal('set_selection'),
    phaseId: v.number(),
    declarerId: v.string(),
    savedQuestionRemainingMs: v.number(),
    deadline: deadlineValidator,
  }),
  v.object({
    kind: v.literal('assignment'),
    phaseId: v.number(),
    mode: v.literal('normal'),
    declarerId: v.string(),
    setId: setIdValidator,
    deadline: deadlineValidator,
  }),
  v.object({
    kind: v.literal('assignment'),
    phaseId: v.number(),
    mode: v.literal('endgame'),
    remainingTeamId: teamIdValidator,
    declarerId: v.string(),
    setId: setIdValidator,
    deadline: deadlineValidator,
  }),
  v.object({
    kind: v.literal('teammate_selection'),
    phaseId: v.number(),
    outgoingPlayerId: v.string(),
    deadline: deadlineValidator,
  }),
  v.object({
    kind: v.literal('turn_vote'),
    phaseId: v.number(),
    timedOutPlayerId: v.string(),
    votingTeamId: teamIdValidator,
    vote: voteRoundStateValidator,
  }),
  v.object({
    kind: v.literal('endgame_idle'),
    phaseId: v.number(),
    remainingTeamId: teamIdValidator,
    deadline: deadlineValidator,
  }),
  v.object({
    kind: v.literal('endgame_vote'),
    phaseId: v.number(),
    remainingTeamId: teamIdValidator,
    setId: setIdValidator,
    volunteers: v.array(v.string()),
    vote: voteRoundStateValidator,
  }),
  v.object({
    kind: v.literal('finished'),
    phaseId: v.number(),
    winningTeamId: teamIdValidator,
  }),
)

export const gameStateValidator = v.object({
  gameId: v.string(),
  rulesetId: v.literal('literature-6p-v1.1'),
  revision: v.number(),
  lastAcceptedAtMs: v.number(),
  seats: v.array(
    v.object({
      playerId: v.string(),
      teamId: teamIdValidator,
      seatIndex: seatIndexValidator,
    }),
  ),
  hands: v.array(
    v.object({
      playerId: v.string(),
      cards: v.array(v.string()),
    }),
  ),
  awards: v.array(
    v.object({
      setId: setIdValidator,
      winningTeamId: teamIdValidator,
      declaringPlayerId: v.string(),
      outcome: declarationOutcomeValidator,
    }),
  ),
  latestRequest: v.union(publicRequestValidator, v.null()),
  currentPublicEvent: v.union(publicEventValidator, v.null()),
  phase: gamePhaseValidator,
})

export const playerActionValidator = v.union(
  v.object({
    type: v.literal('REQUEST_CARD'),
    cardId: v.string(),
    targetId: v.string(),
  }),
  v.object({
    type: v.literal('START_DECLARATION'),
  }),
  v.object({
    type: v.literal('SELECT_SET'),
    setId: setIdValidator,
  }),
  v.object({
    type: v.literal('SUBMIT_DECLARATION'),
    assignments: v.array(
      v.object({
        cardId: v.string(),
        ownerId: v.string(),
      }),
    ),
  }),
  v.object({
    type: v.literal('SELECT_TEAMMATE'),
    teammateId: v.string(),
  }),
  v.object({
    type: v.literal('INITIATE_ENDGAME_VOTE'),
    setId: setIdValidator,
  }),
  v.object({
    type: v.literal('VOLUNTEER'),
  }),
  v.object({
    type: v.literal('CAST_VOTE'),
    candidateId: v.string(),
  }),
)

export const domainEventValidator = v.union(
  v.object({
    type: v.literal('GAME_INITIALIZED'),
    gameId: v.string(),
    startingPlayerId: v.string(),
    seats: v.array(
      v.object({
        playerId: v.string(),
        teamId: teamIdValidator,
        seatIndex: seatIndexValidator,
      }),
    ),
  }),
  v.object({
    type: v.literal('CARD_REQUEST_RESOLVED'),
    requesterId: v.string(),
    targetId: v.string(),
    cardId: v.string(),
    outcome: v.union(v.literal('success'), v.literal('failure')),
  }),
  v.object({
    type: v.literal('TURN_STARTED'),
    activePlayerId: v.string(),
    deadline: deadlineValidator,
  }),
  v.object({
    type: v.literal('SET_SELECTION_STARTED'),
    declarerId: v.string(),
    deadline: deadlineValidator,
  }),
  v.object({
    type: v.literal('SET_SELECTION_CANCELLED'),
    declarerId: v.string(),
    elapsedMs: v.number(),
    remainingQuestionMs: v.number(),
  }),
  v.object({
    type: v.literal('SET_LOCKED'),
    setId: setIdValidator,
    mode: v.union(v.literal('normal'), v.literal('endgame')),
  }),
  v.object({
    type: v.literal('ASSIGNMENT_STARTED'),
    declarerId: v.string(),
    setId: setIdValidator,
    deadline: deadlineValidator,
  }),
  v.object({
    type: v.literal('DECLARATION_RESOLVED'),
    declarerId: v.string(),
    setId: setIdValidator,
    outcome: declarationOutcomeValidator,
    winningTeamId: teamIdValidator,
  }),
  v.object({
    type: v.literal('SET_AWARDED'),
    setId: setIdValidator,
    winningTeamId: teamIdValidator,
  }),
  v.object({
    type: v.literal('SCORE_UPDATED'),
    scores: v.object({
      A: v.number(),
      B: v.number(),
    }),
  }),
  v.object({
    type: v.literal('TEAMMATE_SELECTION_REQUIRED'),
    outgoingPlayerId: v.string(),
  }),
  v.object({
    type: v.literal('TEAMMATE_SELECTED'),
    teammateId: v.string(),
    method: v.union(v.literal('choice'), v.literal('random')),
  }),
  v.object({
    type: v.literal('QUESTION_TIMED_OUT'),
    previousActivePlayerId: v.string(),
  }),
  v.object({
    type: v.literal('VOTE_ROUND_STARTED'),
    purpose: v.union(v.literal('turn'), v.literal('endgame')),
    votingTeamId: teamIdValidator,
    round: voteRoundValidator,
    deadline: deadlineValidator,
  }),
  v.object({
    type: v.literal('VOLUNTEER_REGISTERED'),
    playerId: v.string(),
    setId: setIdValidator,
  }),
  v.object({
    type: v.literal('VOTE_CAST'),
    voterId: v.string(),
    candidateId: v.string(),
    round: voteRoundValidator,
  }),
  v.object({
    type: v.literal('VOTE_ROUND_FAILED'),
    round: voteRoundValidator,
  }),
  v.object({
    type: v.literal('VOTE_RESOLVED'),
    selectedPlayerId: v.string(),
    method: v.union(v.literal('majority'), v.literal('random')),
  }),
  v.object({
    type: v.literal('ENDGAME_STARTED'),
    remainingTeamId: teamIdValidator,
  }),
  v.object({
    type: v.literal('GAME_FINISHED'),
    winningTeamId: teamIdValidator,
    scores: v.object({
      A: v.number(),
      B: v.number(),
    }),
  }),
)
