import { cardsInSet } from './catalog.ts'
import {
  cardCount,
  cardsOf,
  eligibleDeclarationSets,
  holdsCard,
  phaseDeadline,
  playersOnTeam,
  scoresOf,
  seatOf,
  teamOf,
} from './queries.ts'
import type {
  CardId,
  Deadline,
  GameState,
  Millis,
  PlayerId,
  TeamId,
} from './types.ts'
import type {
  LegalActionsView,
  PlayerObservation,
  PublicGameView,
  PublicPhaseView,
} from './client-types.ts'
import { validateAction } from './transition.ts'

function copyDeadline(deadline: Deadline): Deadline {
  return {
    startsAtMs: deadline.startsAtMs,
    expiresAtMs: deadline.expiresAtMs,
  }
}

function tally(
  candidateIds: readonly PlayerId[],
  ballots: readonly { candidateId: PlayerId }[],
) {
  return candidateIds.map((candidateId) => ({
    candidateId,
    votes: ballots.filter((ballot) => ballot.candidateId === candidateId)
      .length,
  }))
}

function publicPhase(state: GameState): PublicPhaseView {
  const phase = state.phase
  switch (phase.kind) {
    case 'question':
      return {
        kind: 'question',
        phaseId: phase.phaseId,
        activePlayerId: phase.activePlayerId,
        deadline: copyDeadline(phase.deadline),
      }
    case 'set_selection':
      return {
        kind: 'set_selection',
        phaseId: phase.phaseId,
        declarerId: phase.declarerId,
        deadline: copyDeadline(phase.deadline),
      }
    case 'assignment':
      return {
        kind: 'assignment',
        phaseId: phase.phaseId,
        mode: phase.mode,
        declarerId: phase.declarerId,
        setId: phase.setId,
        deadline: copyDeadline(phase.deadline),
      }
    case 'teammate_selection':
      return {
        kind: 'teammate_selection',
        phaseId: phase.phaseId,
        outgoingPlayerId: phase.outgoingPlayerId,
        deadline: copyDeadline(phase.deadline),
      }
    case 'turn_vote': {
      const candidateIds = playersOnTeam(state, phase.votingTeamId).filter(
        (playerId) => cardCount(state, playerId) > 0,
      )
      return {
        kind: 'turn_vote',
        phaseId: phase.phaseId,
        votingTeamId: phase.votingTeamId,
        round: phase.vote.round,
        deadline: copyDeadline(phase.vote.deadline),
        candidateIds,
        tally: tally(candidateIds, phase.vote.ballots),
      }
    }
    case 'endgame_idle':
      return {
        kind: 'endgame_idle',
        phaseId: phase.phaseId,
        remainingTeamId: phase.remainingTeamId,
        deadline: copyDeadline(phase.deadline),
      }
    case 'endgame_vote':
      return {
        kind: 'endgame_vote',
        phaseId: phase.phaseId,
        remainingTeamId: phase.remainingTeamId,
        setId: phase.setId,
        round: phase.vote.round,
        deadline: copyDeadline(phase.vote.deadline),
        volunteerIds: phase.volunteers.slice(),
        tally: tally(phase.volunteers, phase.vote.ballots),
      }
    case 'finished':
      return {
        kind: 'finished',
        phaseId: phase.phaseId,
        winningTeamId: phase.winningTeamId,
      }
  }
}

export function getPublicState(state: GameState): PublicGameView {
  const players = state.seats
    .slice()
    .sort((left, right) => left.seatIndex - right.seatIndex)
    .map((seat) => ({
      playerId: seat.playerId,
      teamId: seat.teamId,
      seatIndex: seat.seatIndex,
      cardCount: cardCount(state, seat.playerId),
    }))
  return {
    gameId: state.gameId,
    revision: state.revision,
    phaseId: state.phase.phaseId,
    phase: publicPhase(state),
    players,
    scores: { ...scoresOf(state) },
    awardedSets: state.awards.map((award) => ({
      setId: award.setId,
      winningTeamId: award.winningTeamId,
    })),
    latestRequest: state.latestRequest ? { ...state.latestRequest } : null,
    currentPublicEvent: state.currentPublicEvent
      ? ({
          ...state.currentPublicEvent,
        } as PublicGameView['currentPublicEvent'])
      : null,
    finalHands:
      state.phase.kind === 'finished'
        ? state.hands.map((hand) => ({
            playerId: hand.playerId,
            cards: hand.cards.slice(),
          }))
        : null,
  }
}

function commandFor(state: GameState, playerId: PlayerId, action: unknown) {
  return {
    actionId: 'legal',
    expectedPhaseId: state.phase.phaseId,
    actor: { kind: 'player' as const, playerId },
    action,
  }
}

function deadlinePassed(state: GameState, nowMs: Millis): boolean {
  const deadline = phaseDeadline(state.phase)
  return deadline !== null && nowMs >= deadline.expiresAtMs
}

export function getLegalActions(
  state: GameState,
  playerId: PlayerId,
  nowMs: Millis,
): LegalActionsView {
  if (!seatOf(state, playerId)) {
    throw new Error('Unknown player')
  }
  if (state.phase.kind === 'finished' || deadlinePassed(state, nowMs)) {
    return { kind: 'none' }
  }
  const phase = state.phase
  if (phase.kind === 'question' && phase.activePlayerId === playerId) {
    const requests: { cardId: CardId; targetId: PlayerId }[] = []
    const opponents = state.seats
      .filter((seat) => seat.teamId !== teamOf(state, playerId))
      .map((seat) => seat.playerId)
      .filter((targetId) => cardCount(state, targetId) > 0)
    for (const cardId of allCards()) {
      for (const targetId of opponents) {
        const result = validateAction(
          state,
          commandFor(state, playerId, {
            type: 'REQUEST_CARD',
            cardId,
            targetId,
          }),
          nowMs,
        )
        if (result.ok) requests.push({ cardId, targetId })
      }
    }
    return {
      kind: 'question',
      requests,
      canStartDeclaration: eligibleDeclarationSets(state, playerId).length > 0,
    }
  }
  if (phase.kind === 'set_selection' && phase.declarerId === playerId) {
    return {
      kind: 'set_selection',
      eligibleSetIds: eligibleDeclarationSets(state, playerId),
    }
  }
  if (phase.kind === 'assignment' && phase.declarerId === playerId) {
    const team = teamOf(state, playerId) as TeamId
    const ownerOptions = playersOnTeam(state, team).filter(
      (teammateId) =>
        teammateId !== playerId && cardCount(state, teammateId) > 0,
    )
    const fixedSelfCards = cardsInSet(phase.setId).filter((cardId) =>
      holdsCard(state, playerId, cardId),
    )
    const choices = cardsInSet(phase.setId)
      .filter((cardId) => !holdsCard(state, playerId, cardId))
      .map((cardId) => ({ cardId, ownerOptions: ownerOptions.slice() }))
    return {
      kind: 'assignment',
      setId: phase.setId,
      fixedSelfCards,
      choices,
    }
  }
  if (
    phase.kind === 'teammate_selection' &&
    phase.outgoingPlayerId === playerId
  ) {
    const team = teamOf(state, playerId) as TeamId
    return {
      kind: 'teammate_selection',
      eligibleTeammateIds: playersOnTeam(state, team).filter(
        (teammateId) =>
          teammateId !== playerId && cardCount(state, teammateId) > 0,
      ),
    }
  }
  if (
    phase.kind === 'endgame_idle' &&
    teamOf(state, playerId) === phase.remainingTeamId
  ) {
    return {
      kind: 'endgame_idle',
      eligibleSetIds: eligibleDeclarationSets(state, playerId),
    }
  }
  if (
    (phase.kind === 'turn_vote' &&
      teamOf(state, playerId) === phase.votingTeamId) ||
    (phase.kind === 'endgame_vote' &&
      teamOf(state, playerId) === phase.remainingTeamId)
  ) {
    const candidateIds =
      phase.kind === 'turn_vote'
        ? playersOnTeam(state, phase.votingTeamId).filter(
            (id) => cardCount(state, id) > 0,
          )
        : phase.volunteers.slice()
    const own = phase.vote.ballots.find((ballot) => ballot.voterId === playerId)
    return {
      kind: 'voting',
      round: phase.vote.round,
      canVote: own === undefined && candidateIds.length > 0,
      candidateIds,
      ownBallot: own?.candidateId ?? null,
      canVolunteer:
        phase.kind === 'endgame_vote' &&
        !phase.volunteers.includes(playerId) &&
        eligibleDeclarationSets(state, playerId).includes(phase.setId),
    }
  }
  return { kind: 'none' }
}

function allCards(): CardId[] {
  const cards: CardId[] = []
  for (const setId of [1, 2, 3, 4, 5, 6, 7, 8, 9] as const) {
    cards.push(...cardsInSet(setId))
  }
  return cards
}

export function getPlayerObservation(
  state: GameState,
  playerId: PlayerId,
  nowMs: Millis,
): PlayerObservation {
  if (!seatOf(state, playerId)) {
    throw new Error('Unknown player')
  }
  return {
    playerId,
    public: getPublicState(state),
    ownHand: cardsOf(state, playerId).slice(),
    legalActions: getLegalActions(state, playerId, nowMs),
  }
}
