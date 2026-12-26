import { decodeCommand } from './actions.ts'
import { cardsInSet, isCardId, isSetId, sortCardIds } from './catalog.ts'
import { cloneState } from './copy.ts'
import { selectPublicEvent } from './events.ts'
import { validateInvariants } from './invariants.ts'
import {
  cardCount,
  cardsOf,
  eligibleDeclarationSets,
  emptyTeam,
  holdsCard,
  holdsSetCard,
  isSetResolved,
  opposingTeam,
  ownerOf,
  phaseDeadline,
  playersOnTeam,
  remainingMs,
  scoresOf,
  seatOf,
  teamOf,
  unresolvedSetIds,
  winnerTeam,
} from './queries.ts'
import { RandomTape, validateRandomTape } from './randomness.ts'
import { RULESET } from './ruleset.ts'
import { deadlineFrom, isGameTime } from './time.ts'
import type {
  Assignment,
  Command,
  DomainEvent,
  EngineError,
  EngineErrorCode,
  GameState,
  Millis,
  PlayerId,
  SetId,
  TeamId,
  TransitionResult,
  TrustedContext,
  ValidationResult,
  VoteRound,
} from './types.ts'

function reject(code: EngineErrorCode): TransitionResult {
  return { ok: false, error: { code } }
}

type Draft = {
  state: GameState
  events: DomainEvent[]
  tape: RandomTape
}

function bump(draft: Draft, nowMs: Millis): void {
  draft.state = {
    ...draft.state,
    revision: draft.state.revision + 1,
    lastAcceptedAtMs: nowMs,
  }
}

function setHands(
  state: GameState,
  playerId: PlayerId,
  cards: readonly string[],
): GameState {
  return {
    ...state,
    hands: state.hands.map((hand) =>
      hand.playerId === playerId
        ? {
            playerId,
            cards: sortCardIds(cards as GameState['hands'][number]['cards']),
          }
        : hand,
    ),
  }
}

function startQuestion(
  draft: Draft,
  playerId: PlayerId,
  nowMs: Millis,
  durationMs: Millis,
): void {
  const deadline = deadlineFrom(nowMs, durationMs)
  draft.state = {
    ...draft.state,
    phase: {
      kind: 'question',
      phaseId: draft.state.revision,
      activePlayerId: playerId,
      deadline,
    },
  }
  draft.events.push({
    type: 'TURN_STARTED',
    activePlayerId: playerId,
    deadline,
  })
}

function votingTeamForTurn(
  state: GameState,
  timedOutPlayerId: PlayerId,
): TeamId {
  const team = teamOf(state, timedOutPlayerId)
  if (!team) throw new Error('Unknown player')
  return opposingTeam(team)
}

function turnCandidates(state: GameState, votingTeamId: TeamId): PlayerId[] {
  return playersOnTeam(state, votingTeamId).filter(
    (playerId) => cardCount(state, playerId) > 0,
  )
}

function endgameHolders(
  state: GameState,
  teamId: TeamId,
  setId: SetId,
): PlayerId[] {
  return playersOnTeam(state, teamId).filter((playerId) =>
    holdsSetCard(state, playerId, setId),
  )
}

function beginEndgameVote(
  draft: Draft,
  remainingTeamId: TeamId,
  setId: SetId,
  nowMs: Millis,
): void {
  const deadline = deadlineFrom(nowMs, RULESET.voteRoundMs)
  draft.state = {
    ...draft.state,
    phase: {
      kind: 'endgame_vote',
      phaseId: draft.state.revision,
      remainingTeamId,
      setId,
      volunteers: [],
      vote: { round: 1, deadline, ballots: [] },
    },
  }
  draft.events.push(
    { type: 'SET_LOCKED', setId, mode: 'endgame' },
    {
      type: 'VOTE_ROUND_STARTED',
      purpose: 'endgame',
      votingTeamId: remainingTeamId,
      round: 1,
      deadline,
    },
  )
}

function beginTurnVote(
  draft: Draft,
  timedOutPlayerId: PlayerId,
  nowMs: Millis,
): void {
  const votingTeamId = votingTeamForTurn(draft.state, timedOutPlayerId)
  const deadline = deadlineFrom(nowMs, RULESET.voteRoundMs)
  draft.events.push({
    type: 'QUESTION_TIMED_OUT',
    previousActivePlayerId: timedOutPlayerId,
  })
  draft.state = {
    ...draft.state,
    phase: {
      kind: 'turn_vote',
      phaseId: draft.state.revision,
      timedOutPlayerId,
      votingTeamId,
      vote: { round: 1, deadline, ballots: [] },
    },
  }
  draft.events.push({
    type: 'VOTE_ROUND_STARTED',
    purpose: 'turn',
    votingTeamId,
    round: 1,
    deadline,
  })
}

function finishIfWon(draft: Draft): boolean {
  const winner = winnerTeam(draft.state)
  if (!winner) return false
  draft.state = {
    ...draft.state,
    phase: {
      kind: 'finished',
      phaseId: draft.state.revision,
      winningTeamId: winner,
    },
  }
  draft.events.push({
    type: 'GAME_FINISHED',
    winningTeamId: winner,
    scores: scoresOf(draft.state),
  })
  return true
}

function routeAfterNormal(
  draft: Draft,
  activePlayerId: PlayerId,
  nowMs: Millis,
): void {
  if (finishIfWon(draft)) return
  const empty = emptyTeam(draft.state)
  if (empty) {
    const remainingTeamId = opposingTeam(empty)
    draft.state = {
      ...draft.state,
      phase: {
        kind: 'endgame_idle',
        phaseId: draft.state.revision,
        remainingTeamId,
        deadline: deadlineFrom(nowMs, RULESET.endgameIdleMs),
      },
    }
    draft.events.push({ type: 'ENDGAME_STARTED', remainingTeamId })
    return
  }
  if (cardCount(draft.state, activePlayerId) === 0) {
    draft.state = {
      ...draft.state,
      phase: {
        kind: 'teammate_selection',
        phaseId: draft.state.revision,
        outgoingPlayerId: activePlayerId,
        deadline: deadlineFrom(nowMs, RULESET.teammateSelectionMs),
      },
    }
    draft.events.push({
      type: 'TEAMMATE_SELECTION_REQUIRED',
      outgoingPlayerId: activePlayerId,
    })
    return
  }
  startQuestion(draft, activePlayerId, nowMs, RULESET.questionMs)
}

function settleSet(
  draft: Draft,
  outcome: 'correct' | 'incorrect' | 'assignment_timeout',
  nowMs: Millis,
): TransitionResult | null {
  const phase = draft.state.phase
  if (phase.kind !== 'assignment') {
    return reject('INVARIANT_VIOLATION')
  }
  if (isSetResolved(draft.state, phase.setId)) {
    return reject('INVARIANT_VIOLATION')
  }
  const declarerTeam = teamOf(draft.state, phase.declarerId)
  if (!declarerTeam) return reject('INVARIANT_VIOLATION')
  const winningTeamId =
    outcome === 'correct' ? declarerTeam : opposingTeam(declarerTeam)
  const setCards = cardsInSet(phase.setId)
  let removed = 0
  const hands = draft.state.hands.map((hand) => {
    const kept = hand.cards.filter((cardId) => {
      if (setCards.includes(cardId)) {
        removed += 1
        return false
      }
      return true
    })
    return { playerId: hand.playerId, cards: kept }
  })
  if (removed !== 6) return reject('INVARIANT_VIOLATION')
  draft.state = {
    ...draft.state,
    hands,
    awards: [
      ...draft.state.awards,
      {
        setId: phase.setId,
        winningTeamId,
        declaringPlayerId: phase.declarerId,
        outcome,
      },
    ],
  }
  draft.events.push(
    {
      type: 'DECLARATION_RESOLVED',
      declarerId: phase.declarerId,
      setId: phase.setId,
      outcome,
      winningTeamId,
    },
    {
      type: 'SET_AWARDED',
      setId: phase.setId,
      winningTeamId,
    },
    {
      type: 'SCORE_UPDATED',
      scores: scoresOf(draft.state),
    },
  )
  if (finishIfWon(draft)) return null
  if (phase.mode === 'endgame') {
    draft.state = {
      ...draft.state,
      phase: {
        kind: 'endgame_idle',
        phaseId: draft.state.revision,
        remainingTeamId: phase.remainingTeamId,
        deadline: deadlineFrom(nowMs, RULESET.endgameIdleMs),
      },
    }
    return null
  }
  routeAfterNormal(draft, phase.declarerId, nowMs)
  return null
}

function resolveVote(
  draft: Draft,
  selectedPlayerId: PlayerId,
  method: 'majority' | 'random',
  nowMs: Millis,
): TransitionResult | null {
  const phase = draft.state.phase
  draft.events.push({
    type: 'VOTE_RESOLVED',
    selectedPlayerId,
    method,
  })
  if (phase.kind === 'turn_vote') {
    if (cardCount(draft.state, selectedPlayerId) < 1) {
      return reject('INVARIANT_VIOLATION')
    }
    startQuestion(draft, selectedPlayerId, nowMs, RULESET.questionMs)
    return null
  }
  if (phase.kind === 'endgame_vote') {
    if (!holdsSetCard(draft.state, selectedPlayerId, phase.setId)) {
      return reject('INVARIANT_VIOLATION')
    }
    const deadline = deadlineFrom(nowMs, RULESET.assignmentMs)
    draft.state = {
      ...draft.state,
      phase: {
        kind: 'assignment',
        phaseId: draft.state.revision,
        mode: 'endgame',
        remainingTeamId: phase.remainingTeamId,
        declarerId: selectedPlayerId,
        setId: phase.setId,
        deadline,
      },
    }
    draft.events.push({
      type: 'ASSIGNMENT_STARTED',
      declarerId: selectedPlayerId,
      setId: phase.setId,
      deadline,
    })
    return null
  }
  return reject('INVARIANT_VIOLATION')
}

function fallbackPool(state: GameState): PlayerId[] {
  const phase = state.phase
  if (phase.kind === 'turn_vote') {
    return turnCandidates(state, phase.votingTeamId)
  }
  if (phase.kind === 'endgame_vote') {
    return endgameHolders(state, phase.remainingTeamId, phase.setId)
  }
  return []
}

function drawFallback(draft: Draft): PlayerId | null | 'exhausted' {
  const pool = fallbackPool(draft.state)
  if (pool.length === 0) return null
  const index = draft.tape.draw(pool.length)
  if (index === null) return 'exhausted'
  return pool[index]
}

function advanceOrFallback(
  draft: Draft,
  nowMs: Millis,
): TransitionResult | null {
  const phase = draft.state.phase
  if (phase.kind !== 'turn_vote' && phase.kind !== 'endgame_vote') {
    return reject('INVARIANT_VIOLATION')
  }
  draft.events.push({ type: 'VOTE_ROUND_FAILED', round: phase.vote.round })
  if (phase.vote.round < 3) {
    const nextRound = (phase.vote.round + 1) as VoteRound
    const deadline = deadlineFrom(nowMs, RULESET.voteRoundMs)
    if (phase.kind === 'turn_vote') {
      draft.state = {
        ...draft.state,
        phase: {
          ...phase,
          phaseId: draft.state.revision,
          vote: { round: nextRound, deadline, ballots: [] },
        },
      }
      draft.events.push({
        type: 'VOTE_ROUND_STARTED',
        purpose: 'turn',
        votingTeamId: phase.votingTeamId,
        round: nextRound,
        deadline,
      })
    } else {
      draft.state = {
        ...draft.state,
        phase: {
          ...phase,
          phaseId: draft.state.revision,
          vote: { round: nextRound, deadline, ballots: [] },
        },
      }
      draft.events.push({
        type: 'VOTE_ROUND_STARTED',
        purpose: 'endgame',
        votingTeamId: phase.remainingTeamId,
        round: nextRound,
        deadline,
      })
    }
    return null
  }
  const selected = drawFallback(draft)
  if (selected === 'exhausted') return reject('RANDOMNESS_EXHAUSTED')
  if (selected === null) return reject('INVARIANT_VIOLATION')
  return resolveVote(draft, selected, 'random', nowMs)
}

function assignmentLegal(
  state: GameState,
  declarerId: PlayerId,
  setId: SetId,
  assignments: readonly Assignment[],
): boolean {
  if (assignments.length !== 6) return false
  const expected = cardsInSet(setId)
  const seen = new Set<string>()
  const team = teamOf(state, declarerId)
  if (!team) return false
  const teammates = playersOnTeam(state, team).filter((id) => id !== declarerId)
  for (const entry of assignments) {
    if (!expected.includes(entry.cardId) || seen.has(entry.cardId)) return false
    seen.add(entry.cardId)
    const ownerTeam = teamOf(state, entry.ownerId)
    if (ownerTeam !== team) return false
    const heldByDeclarer = holdsCard(state, declarerId, entry.cardId)
    if (heldByDeclarer && entry.ownerId !== declarerId) return false
    if (!heldByDeclarer && entry.ownerId === declarerId) return false
    if (!heldByDeclarer && !teammates.includes(entry.ownerId)) return false
    if (
      !heldByDeclarer &&
      entry.ownerId !== declarerId &&
      cardCount(state, entry.ownerId) === 0
    ) {
      return false
    }
  }
  return seen.size === 6
}

function declarationCorrect(
  state: GameState,
  assignments: readonly Assignment[],
): boolean {
  return assignments.every(
    (entry) => ownerOf(state, entry.cardId) === entry.ownerId,
  )
}

function allowedAction(state: GameState, command: Command): boolean {
  const phase = state.phase.kind
  const type = command.action.type
  if (command.actor.kind === 'system') return type === 'TIMER_EXPIRED'
  switch (type) {
    case 'REQUEST_CARD':
    case 'START_DECLARATION':
      return phase === 'question'
    case 'SELECT_SET':
      return phase === 'set_selection'
    case 'SUBMIT_DECLARATION':
      return phase === 'assignment'
    case 'SELECT_TEAMMATE':
      return phase === 'teammate_selection'
    case 'INITIATE_ENDGAME_VOTE':
      return phase === 'endgame_idle'
    case 'VOLUNTEER':
      return phase === 'endgame_vote'
    case 'CAST_VOTE':
      return phase === 'turn_vote' || phase === 'endgame_vote'
    case 'TIMER_EXPIRED':
      return false
  }
}

function authorizedActor(
  state: GameState,
  command: Command,
): EngineErrorCode | null {
  if (command.actor.kind === 'system') {
    if (command.action.type !== 'TIMER_EXPIRED') return 'UNAUTHORIZED_ACTOR'
    return null
  }
  if (command.action.type === 'TIMER_EXPIRED') return 'UNAUTHORIZED_ACTOR'
  const playerId = command.actor.playerId
  if (!seatOf(state, playerId)) return 'UNKNOWN_PLAYER'
  const phase = state.phase
  switch (command.action.type) {
    case 'REQUEST_CARD':
    case 'START_DECLARATION':
      return phase.kind === 'question' && phase.activePlayerId === playerId
        ? null
        : 'UNAUTHORIZED_ACTOR'
    case 'SELECT_SET':
      return phase.kind === 'set_selection' && phase.declarerId === playerId
        ? null
        : 'UNAUTHORIZED_ACTOR'
    case 'SUBMIT_DECLARATION':
      return phase.kind === 'assignment' && phase.declarerId === playerId
        ? null
        : 'UNAUTHORIZED_ACTOR'
    case 'SELECT_TEAMMATE':
      return phase.kind === 'teammate_selection' &&
        phase.outgoingPlayerId === playerId
        ? null
        : 'UNAUTHORIZED_ACTOR'
    case 'INITIATE_ENDGAME_VOTE':
      return phase.kind === 'endgame_idle' &&
        teamOf(state, playerId) === phase.remainingTeamId
        ? null
        : 'UNAUTHORIZED_ACTOR'
    case 'VOLUNTEER':
      return phase.kind === 'endgame_vote' &&
        teamOf(state, playerId) === phase.remainingTeamId
        ? null
        : 'UNAUTHORIZED_ACTOR'
    case 'CAST_VOTE': {
      const votingTeam =
        phase.kind === 'turn_vote'
          ? phase.votingTeamId
          : phase.kind === 'endgame_vote'
            ? phase.remainingTeamId
            : null
      return votingTeam && teamOf(state, playerId) === votingTeam
        ? null
        : 'UNAUTHORIZED_ACTOR'
    }
  }
}

function checkActionDetails(
  state: GameState,
  command: Command,
): EngineErrorCode | null {
  const phase = state.phase
  const action = command.action
  if (action.type === 'TIMER_EXPIRED') {
    if (!phaseDeadline(phase)) return 'INVALID_PHASE'
    return null
  }
  if (command.actor.kind !== 'player') return 'UNAUTHORIZED_ACTOR'
  const playerId = command.actor.playerId
  switch (action.type) {
    case 'REQUEST_CARD': {
      if (phase.kind !== 'question') return 'INVALID_PHASE'
      if (!isCardId(action.cardId)) return 'INVALID_CARD'
      const setId = setOf(action.cardId)
      if (isSetResolved(state, setId)) return 'INVALID_SET'
      if (holdsCard(state, playerId, action.cardId)) return 'ILLEGAL_REQUEST'
      if (!holdsSetCard(state, playerId, setId)) return 'ILLEGAL_REQUEST'
      const targetTeam = teamOf(state, action.targetId)
      const actorTeam = teamOf(state, playerId)
      if (
        !targetTeam ||
        targetTeam === actorTeam ||
        action.targetId === playerId ||
        cardCount(state, action.targetId) < 1
      ) {
        return 'INVALID_TARGET'
      }
      return null
    }
    case 'START_DECLARATION':
      if (eligibleDeclarationSets(state, playerId).length === 0) {
        return 'DECLARATION_NOT_ELIGIBLE'
      }
      return null
    case 'SELECT_SET':
      if (!isSetId(action.setId) || isSetResolved(state, action.setId)) {
        return 'INVALID_SET'
      }
      if (!holdsSetCard(state, playerId, action.setId)) {
        return 'DECLARATION_NOT_ELIGIBLE'
      }
      return null
    case 'SUBMIT_DECLARATION':
      if (phase.kind !== 'assignment') return 'INVALID_PHASE'
      if (!assignmentLegal(state, playerId, phase.setId, action.assignments)) {
        return 'INVALID_ASSIGNMENT'
      }
      return null
    case 'SELECT_TEAMMATE': {
      const actorTeam = teamOf(state, playerId)
      if (
        teamOf(state, action.teammateId) !== actorTeam ||
        action.teammateId === playerId ||
        cardCount(state, action.teammateId) < 1
      ) {
        return 'INVALID_TARGET'
      }
      return null
    }
    case 'INITIATE_ENDGAME_VOTE':
      if (!isSetId(action.setId) || isSetResolved(state, action.setId)) {
        return 'INVALID_SET'
      }
      if (!holdsSetCard(state, playerId, action.setId)) {
        return 'DECLARATION_NOT_ELIGIBLE'
      }
      return null
    case 'VOLUNTEER':
      if (phase.kind !== 'endgame_vote') return 'INVALID_PHASE'
      if (phase.volunteers.includes(playerId)) return 'ALREADY_VOLUNTEERED'
      if (!holdsSetCard(state, playerId, phase.setId)) {
        return 'DECLARATION_NOT_ELIGIBLE'
      }
      return null
    case 'CAST_VOTE': {
      if (phase.kind !== 'turn_vote' && phase.kind !== 'endgame_vote') {
        return 'INVALID_PHASE'
      }
      if (phase.vote.ballots.some((ballot) => ballot.voterId === playerId)) {
        return 'ALREADY_VOTED'
      }
      const candidates =
        phase.kind === 'turn_vote'
          ? turnCandidates(state, phase.votingTeamId)
          : phase.volunteers.filter((id) =>
              holdsSetCard(state, id, phase.setId),
            )
      if (!candidates.includes(action.candidateId)) return 'INVALID_CANDIDATE'
      return null
    }
  }
}

function setOf(cardId: string): SetId {
  if (cardId === 'JOKER:RED' || cardId === 'JOKER:BLACK') return 9
  const suit = cardId[0]
  const rank = cardId.slice(2)
  const suits = ['S', 'C', 'H', 'D']
  const suitIndex = suits.indexOf(suit)
  if (rank === '8') return 9
  if (['2', '3', '4', '5', '6', '7'].includes(rank)) {
    return (suitIndex + 1) as SetId
  }
  return (suitIndex + 5) as SetId
}

function guardCommand(
  state: GameState,
  commandValue: unknown,
  nowMs: unknown,
):
  | { ok: true; command: Command; nowMs: Millis }
  | { ok: false; error: EngineError } {
  const decoded = decodeCommand(commandValue)
  if (!decoded.ok) return decoded
  if (!isGameTime(nowMs)) return { ok: false, error: { code: 'INVALID_TIME' } }
  if (nowMs < state.lastAcceptedAtMs) {
    return { ok: false, error: { code: 'INVALID_TIME' } }
  }
  const command = decoded.command
  if (state.phase.kind === 'finished') {
    return { ok: false, error: { code: 'GAME_FINISHED' } }
  }
  if (command.expectedPhaseId !== state.phase.phaseId) {
    return { ok: false, error: { code: 'STALE_PHASE' } }
  }
  if (
    command.actor.kind === 'player' &&
    !seatOf(state, command.actor.playerId)
  ) {
    return { ok: false, error: { code: 'UNKNOWN_PLAYER' } }
  }
  if (
    (command.actor.kind === 'player' &&
      command.action.type === 'TIMER_EXPIRED') ||
    (command.actor.kind === 'system' && command.action.type !== 'TIMER_EXPIRED')
  ) {
    return { ok: false, error: { code: 'UNAUTHORIZED_ACTOR' } }
  }
  if (!allowedAction(state, command)) {
    return { ok: false, error: { code: 'INVALID_PHASE' } }
  }
  const auth = authorizedActor(state, command)
  if (auth) return { ok: false, error: { code: auth } }
  const deadline = phaseDeadline(state.phase)
  if (command.action.type === 'TIMER_EXPIRED') {
    if (!deadline) return { ok: false, error: { code: 'INVALID_PHASE' } }
    if (nowMs < deadline.expiresAtMs) {
      return { ok: false, error: { code: 'DEADLINE_NOT_REACHED' } }
    }
  } else if (deadline && nowMs >= deadline.expiresAtMs) {
    return { ok: false, error: { code: 'DEADLINE_EXPIRED' } }
  }
  const detail = checkActionDetails(state, command)
  if (detail) return { ok: false, error: { code: detail } }
  return { ok: true, command, nowMs }
}

export function validateAction(
  state: GameState,
  command: unknown,
  nowMs: Millis,
): ValidationResult {
  const guarded = guardCommand(state, command, nowMs)
  if (!guarded.ok) return guarded
  return { ok: true }
}

function applyDecoded(
  state: GameState,
  command: Command,
  nowMs: Millis,
  tape: RandomTape,
): TransitionResult {
  const draft: Draft = {
    state: cloneState(state),
    events: [],
    tape,
  }
  bump(draft, nowMs)
  const phase = draft.state.phase
  const action = command.action

  if (action.type === 'REQUEST_CARD' && command.actor.kind === 'player') {
    const requesterId = command.actor.playerId
    const success = holdsCard(draft.state, action.targetId, action.cardId)
    if (success) {
      const targetCards = cardsOf(draft.state, action.targetId).filter(
        (cardId) => cardId !== action.cardId,
      )
      const requesterCards = [
        ...cardsOf(draft.state, requesterId),
        action.cardId,
      ]
      draft.state = setHands(draft.state, action.targetId, targetCards)
      draft.state = setHands(draft.state, requesterId, requesterCards)
    }
    draft.state = {
      ...draft.state,
      latestRequest: {
        requesterId,
        targetId: action.targetId,
        cardId: action.cardId,
        outcome: success ? 'success' : 'failure',
      },
    }
    draft.events.push({
      type: 'CARD_REQUEST_RESOLVED',
      requesterId,
      targetId: action.targetId,
      cardId: action.cardId,
      outcome: success ? 'success' : 'failure',
    })
    if (success) {
      routeAfterNormal(draft, requesterId, nowMs)
    } else {
      startQuestion(draft, action.targetId, nowMs, RULESET.questionMs)
    }
  } else if (action.type === 'START_DECLARATION' && phase.kind === 'question') {
    const saved = remainingMs(phase.deadline, nowMs)
    const deadline = deadlineFrom(nowMs, RULESET.setSelectionMs)
    draft.state = {
      ...draft.state,
      phase: {
        kind: 'set_selection',
        phaseId: draft.state.revision,
        declarerId: phase.activePlayerId,
        savedQuestionRemainingMs: saved,
        deadline,
      },
    }
    draft.events.push({
      type: 'SET_SELECTION_STARTED',
      declarerId: phase.activePlayerId,
      deadline,
    })
  } else if (action.type === 'SELECT_SET' && phase.kind === 'set_selection') {
    const deadline = deadlineFrom(nowMs, RULESET.assignmentMs)
    draft.state = {
      ...draft.state,
      phase: {
        kind: 'assignment',
        phaseId: draft.state.revision,
        mode: 'normal',
        declarerId: phase.declarerId,
        setId: action.setId,
        deadline,
      },
    }
    draft.events.push(
      { type: 'SET_LOCKED', setId: action.setId, mode: 'normal' },
      {
        type: 'ASSIGNMENT_STARTED',
        declarerId: phase.declarerId,
        setId: action.setId,
        deadline,
      },
    )
  } else if (
    action.type === 'SUBMIT_DECLARATION' &&
    phase.kind === 'assignment'
  ) {
    const outcome = declarationCorrect(draft.state, action.assignments)
      ? 'correct'
      : 'incorrect'
    const failed = settleSet(draft, outcome, nowMs)
    if (failed) return failed
  } else if (
    action.type === 'SELECT_TEAMMATE' &&
    phase.kind === 'teammate_selection'
  ) {
    draft.events.push({
      type: 'TEAMMATE_SELECTED',
      teammateId: action.teammateId,
      method: 'choice',
    })
    startQuestion(draft, action.teammateId, nowMs, RULESET.questionMs)
  } else if (
    action.type === 'INITIATE_ENDGAME_VOTE' &&
    phase.kind === 'endgame_idle'
  ) {
    beginEndgameVote(draft, phase.remainingTeamId, action.setId, nowMs)
  } else if (action.type === 'VOLUNTEER' && phase.kind === 'endgame_vote') {
    if (command.actor.kind !== 'player') return reject('UNAUTHORIZED_ACTOR')
    draft.state = {
      ...draft.state,
      phase: {
        ...phase,
        volunteers: [...phase.volunteers, command.actor.playerId],
      },
    }
    draft.events.push({
      type: 'VOLUNTEER_REGISTERED',
      playerId: command.actor.playerId,
      setId: phase.setId,
    })
  } else if (
    action.type === 'CAST_VOTE' &&
    (phase.kind === 'turn_vote' || phase.kind === 'endgame_vote') &&
    command.actor.kind === 'player'
  ) {
    const ballots = [
      ...phase.vote.ballots,
      { voterId: command.actor.playerId, candidateId: action.candidateId },
    ]
    draft.state = {
      ...draft.state,
      phase: {
        ...phase,
        vote: { ...phase.vote, ballots },
      },
    }
    draft.events.push({
      type: 'VOTE_CAST',
      voterId: command.actor.playerId,
      candidateId: action.candidateId,
      round: phase.vote.round,
    })
    const votes = ballots.filter(
      (ballot) => ballot.candidateId === action.candidateId,
    ).length
    if (votes >= RULESET.majorityVotes) {
      const failed = resolveVote(draft, action.candidateId, 'majority', nowMs)
      if (failed) return failed
    } else if (ballots.length >= 3) {
      const failed = advanceOrFallback(draft, nowMs)
      if (failed) return failed
    }
  } else if (action.type === 'TIMER_EXPIRED') {
    if (phase.kind === 'question') {
      beginTurnVote(draft, phase.activePlayerId, nowMs)
    } else if (phase.kind === 'set_selection') {
      const elapsed = RULESET.setSelectionMs
      const remaining = Math.max(0, phase.savedQuestionRemainingMs - elapsed)
      draft.events.push({
        type: 'SET_SELECTION_CANCELLED',
        declarerId: phase.declarerId,
        elapsedMs: elapsed,
        remainingQuestionMs: remaining,
      })
      if (remaining > 0) {
        startQuestion(draft, phase.declarerId, nowMs, remaining)
      } else {
        beginTurnVote(draft, phase.declarerId, nowMs)
      }
    } else if (phase.kind === 'assignment') {
      const failed = settleSet(draft, 'assignment_timeout', nowMs)
      if (failed) return failed
    } else if (phase.kind === 'turn_vote' || phase.kind === 'endgame_vote') {
      const failed = advanceOrFallback(draft, nowMs)
      if (failed) return failed
    } else if (phase.kind === 'teammate_selection') {
      const team = teamOf(draft.state, phase.outgoingPlayerId)
      if (!team) return reject('INVARIANT_VIOLATION')
      const eligible = playersOnTeam(draft.state, team).filter(
        (teammateId) =>
          teammateId !== phase.outgoingPlayerId &&
          cardCount(draft.state, teammateId) > 0,
      )
      if (eligible.length === 0) return reject('INVARIANT_VIOLATION')
      const index = draft.tape.draw(eligible.length)
      if (index === null) return reject('RANDOMNESS_EXHAUSTED')
      const teammateId = eligible[index]
      draft.events.push({
        type: 'TEAMMATE_SELECTED',
        teammateId,
        method: 'random',
      })
      startQuestion(draft, teammateId, nowMs, RULESET.questionMs)
    } else if (phase.kind === 'endgame_idle') {
      const eligible = unresolvedSetIds(draft.state).filter((setId) =>
        playersOnTeam(draft.state, phase.remainingTeamId).some((playerId) =>
          holdsSetCard(draft.state, playerId, setId),
        ),
      )
      if (eligible.length === 0) return reject('INVARIANT_VIOLATION')
      beginEndgameVote(draft, phase.remainingTeamId, eligible[0], nowMs)
    } else {
      return reject('INVALID_PHASE')
    }
  } else {
    return reject('INVALID_PHASE')
  }

  draft.state = {
    ...draft.state,
    currentPublicEvent: selectPublicEvent(draft.events),
  }
  if (validateInvariants(draft.state).length > 0) {
    return reject('INVARIANT_VIOLATION')
  }
  return {
    ok: true,
    state: draft.state,
    events: draft.events,
    randomWordsConsumed: tape.consumed(),
  }
}

export function applyAction(
  previous: GameState,
  command: unknown,
  ctx: TrustedContext,
): TransitionResult {
  if (
    !ctx ||
    !Array.isArray(ctx.randomWords) ||
    !validateRandomTape(ctx.randomWords)
  ) {
    if (!ctx || !isGameTime(ctx.nowMs)) {
      return reject('INVALID_TIME')
    }
    return reject('INVALID_INPUT')
  }
  const guarded = guardCommand(previous, command, ctx.nowMs)
  if (!guarded.ok) return { ok: false, error: guarded.error }
  const tape = new RandomTape(ctx.randomWords)
  return applyDecoded(previous, guarded.command, guarded.nowMs, tape)
}

export function getCurrentDeadline(state: GameState) {
  const deadline = phaseDeadline(state.phase)
  if (!deadline) return null
  return { phaseId: state.phase.phaseId, expiresAtMs: deadline.expiresAtMs }
}

export function isGameFinished(state: GameState): boolean {
  return state.phase.kind === 'finished'
}
