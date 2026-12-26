import {
  getCurrentDeadline,
  getLegalActions,
  getPlayerObservation,
  getPublicState,
  isGameFinished,
  validateInvariants,
  type GameState,
} from '@literature/game-engine'
import type { Assertion } from '../types.ts'
import { NOW } from './seats.ts'

function ownerOf(state: GameState, cardId: string): string | null {
  for (const hand of state.hands) {
    if (hand.cards.includes(cardId as never)) return hand.playerId
  }
  return null
}

function scores(state: GameState): { A: number; B: number } {
  return {
    A: state.awards.filter((award) => award.winningTeamId === 'A').length,
    B: state.awards.filter((award) => award.winningTeamId === 'B').length,
  }
}

export function evaluateAssertions(
  state: GameState,
  previous: GameState,
  assertions: readonly Assertion[],
  nowMs: number,
): string[] {
  const errors: string[] = []
  for (const assertion of assertions) {
    switch (assertion.type) {
      case 'phaseKind':
        if (state.phase.kind !== assertion.kind) {
          errors.push(`phase ${state.phase.kind} != ${assertion.kind}`)
        }
        break
      case 'activePlayer':
        if (
          state.phase.kind !== 'question' ||
          state.phase.activePlayerId !== assertion.playerId
        ) {
          errors.push(`active player mismatch`)
        }
        break
      case 'declarer':
        if (
          (state.phase.kind !== 'set_selection' &&
            state.phase.kind !== 'assignment') ||
          state.phase.declarerId !== assertion.playerId
        ) {
          errors.push('declarer mismatch')
        }
        break
      case 'cardOwner':
        if (ownerOf(state, assertion.cardId) !== assertion.ownerId) {
          errors.push(`owner of ${assertion.cardId} mismatch`)
        }
        break
      case 'cardCount': {
        const hand = state.hands.find(
          (entry) => entry.playerId === assertion.playerId,
        )
        if ((hand?.cards.length ?? -1) !== assertion.count) {
          errors.push(`card count mismatch for ${assertion.playerId}`)
        }
        break
      }
      case 'score': {
        const current = scores(state)
        if (current.A !== assertion.teamA || current.B !== assertion.teamB) {
          errors.push(`score ${current.A}-${current.B} mismatch`)
        }
        break
      }
      case 'deadlineExpiresAt': {
        const deadline = getCurrentDeadline(state)
        if (!deadline || deadline.expiresAtMs !== assertion.expiresAtMs) {
          errors.push('deadline mismatch')
        }
        break
      }
      case 'savedQuestionRemainingMs':
        if (
          state.phase.kind !== 'set_selection' ||
          state.phase.savedQuestionRemainingMs !== assertion.remainingMs
        ) {
          errors.push('saved question time mismatch')
        }
        break
      case 'publicEventKind':
        if (state.currentPublicEvent?.kind !== assertion.kind) {
          errors.push('public event mismatch')
        }
        break
      case 'latestRequest':
        if (
          !state.latestRequest ||
          state.latestRequest.requesterId !== assertion.requesterId ||
          state.latestRequest.targetId !== assertion.targetId ||
          state.latestRequest.cardId !== assertion.cardId ||
          state.latestRequest.outcome !== assertion.outcome
        ) {
          errors.push('latestRequest mismatch')
        }
        break
      case 'revision':
        if (state.revision !== assertion.revision) {
          errors.push('revision mismatch')
        }
        break
      case 'phaseIdChanged':
        if (state.phase.phaseId === previous.phase.phaseId) {
          errors.push('phaseId did not change')
        }
        break
      case 'phaseIdUnchanged':
        if (state.phase.phaseId !== previous.phase.phaseId) {
          errors.push('phaseId changed')
        }
        break
      case 'winner':
        if (
          state.phase.kind !== 'finished' ||
          state.phase.winningTeamId !== assertion.teamId
        ) {
          errors.push('winner mismatch')
        }
        break
      case 'notFinished':
        if (isGameFinished(state)) errors.push('game finished unexpectedly')
        break
      case 'finished':
        if (!isGameFinished(state)) errors.push('game is not finished')
        break
      case 'invariantsHold':
        if (validateInvariants(state).length > 0) {
          errors.push('invariants failed')
        }
        break
      case 'randomWordsConsumed':
        break
      case 'legalRequest': {
        const legal = getLegalActions(
          state,
          assertion.targetId === 'A1'
            ? 'A1'
            : state.phase.kind === 'question'
              ? state.phase.activePlayerId
              : 'A1',
          nowMs,
        )
        void legal
        const actor =
          state.phase.kind === 'question' ? state.phase.activePlayerId : 'A1'
        const view = getLegalActions(state, actor, nowMs)
        const present =
          view.kind === 'question' &&
          view.requests.some(
            (request) =>
              request.cardId === assertion.cardId &&
              request.targetId === assertion.targetId,
          )
        if (present !== assertion.present) {
          errors.push('legal request presence mismatch')
        }
        break
      }
      case 'ownHandContains': {
        const observation = getPlayerObservation(
          state,
          assertion.playerId,
          nowMs,
        )
        if (!observation.ownHand.includes(assertion.cardId)) {
          errors.push('own hand missing card')
        }
        break
      }
      case 'publicHidesCard': {
        const view = JSON.stringify(getPublicState(state))
        if (
          state.phase.kind !== 'finished' &&
          view.includes(assertion.cardId)
        ) {
          errors.push(`public view leaked ${assertion.cardId}`)
        }
        break
      }
      case 'awardedSet':
        if (
          !state.awards.some(
            (award) =>
              award.setId === assertion.setId &&
              award.winningTeamId === assertion.teamId,
          )
        ) {
          errors.push('award mismatch')
        }
        break
      case 'setUnresolved':
        if (state.awards.some((award) => award.setId === assertion.setId)) {
          errors.push('set already awarded')
        }
        break
      case 'voteRound':
        if (
          (state.phase.kind !== 'turn_vote' &&
            state.phase.kind !== 'endgame_vote') ||
          state.phase.vote.round !== assertion.round
        ) {
          errors.push('vote round mismatch')
        }
        break
      case 'finalHandsRevealed': {
        const view = getPublicState(state)
        if (!view.finalHands || view.finalHands.length !== 6) {
          errors.push('final hands not revealed')
        }
        break
      }
      case 'stateUnchanged':
        if (JSON.stringify(state) !== JSON.stringify(previous)) {
          errors.push('state changed')
        }
        break
    }
  }
  void NOW
  return errors
}
