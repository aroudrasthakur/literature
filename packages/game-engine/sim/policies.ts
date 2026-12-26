import type { PlayerObservation } from '../src/client-types.ts'
import type { PlayerAction } from '../src/types.ts'

export type PolicyName =
  'random' | 'request-heavy' | 'declaration-heavy' | 'timeout-heavy'

export function chooseFromObservation(
  observation: PlayerObservation,
  pick: number,
  policy: PolicyName = 'random',
): PlayerAction | null {
  const legal = observation.legalActions
  const playerId = observation.playerId
  switch (legal.kind) {
    case 'question': {
      if (legal.requests.length === 0) {
        return legal.canStartDeclaration ? { type: 'START_DECLARATION' } : null
      }
      const declareChance =
        policy === 'declaration-heavy' ? 2 : policy === 'request-heavy' ? 11 : 5
      if (
        policy !== 'timeout-heavy' &&
        legal.canStartDeclaration &&
        pick % declareChance === 0
      ) {
        return { type: 'START_DECLARATION' }
      }
      if (policy === 'timeout-heavy') return null
      const request = legal.requests[pick % legal.requests.length]
      return {
        type: 'REQUEST_CARD',
        cardId: request.cardId,
        targetId: request.targetId,
      }
    }
    case 'set_selection': {
      if (legal.eligibleSetIds.length === 0) return null
      return {
        type: 'SELECT_SET',
        setId: legal.eligibleSetIds[pick % legal.eligibleSetIds.length],
      }
    }
    case 'assignment': {
      if (legal.choices.some((choice) => choice.ownerOptions.length === 0)) {
        return null
      }
      return {
        type: 'SUBMIT_DECLARATION',
        assignments: [
          ...legal.fixedSelfCards.map((cardId) => ({
            cardId,
            ownerId: playerId,
          })),
          ...legal.choices.map((choice) => ({
            cardId: choice.cardId,
            ownerId:
              choice.ownerOptions[pick % choice.ownerOptions.length] ??
              playerId,
          })),
        ],
      }
    }
    case 'teammate_selection': {
      if (legal.eligibleTeammateIds.length === 0) return null
      return {
        type: 'SELECT_TEAMMATE',
        teammateId:
          legal.eligibleTeammateIds[pick % legal.eligibleTeammateIds.length],
      }
    }
    case 'endgame_idle': {
      if (legal.eligibleSetIds.length === 0) return null
      return {
        type: 'INITIATE_ENDGAME_VOTE',
        setId: legal.eligibleSetIds[pick % legal.eligibleSetIds.length],
      }
    }
    case 'voting': {
      if (legal.canVolunteer && pick % 2 === 0) return { type: 'VOLUNTEER' }
      if (!legal.canVote || legal.candidateIds.length === 0) return null
      return {
        type: 'CAST_VOTE',
        candidateId: legal.candidateIds[pick % legal.candidateIds.length],
      }
    }
    case 'none':
      return null
  }
}
