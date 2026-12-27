import {
  cardDefinition,
  type CardId,
  type PlayerAction,
  type PlayerObservation,
  type SetId,
} from '@literature/game-engine'

function setsHeldByPlayer(ownHand: readonly CardId[]): Set<SetId> {
  return new Set(ownHand.map((cardId) => cardDefinition(cardId).setId))
}

// Fixed-strength temporary controller. botDifficulty is stored for the future
// neural policy and is not interpreted by this heuristic.
export function chooseHeuristicAction(
  observation: PlayerObservation,
): PlayerAction | null {
  const legal = observation.legalActions
  const playerId = observation.playerId

  switch (legal.kind) {
    case 'question': {
      if (legal.canStartDeclaration) {
        return { type: 'START_DECLARATION' }
      }
      if (legal.requests.length === 0) {
        return null
      }
      const heldSets = setsHeldByPlayer(observation.ownHand)
      const preferred = legal.requests.find((request) =>
        heldSets.has(cardDefinition(request.cardId).setId),
      )
      const request = preferred ?? legal.requests[0]
      if (request === undefined) {
        return null
      }
      return {
        type: 'REQUEST_CARD',
        cardId: request.cardId,
        targetId: request.targetId,
      }
    }
    case 'set_selection': {
      const setId = legal.eligibleSetIds[0]
      return setId === undefined ? null : { type: 'SELECT_SET', setId }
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
            ownerId: choice.ownerOptions[0] ?? playerId,
          })),
        ],
      }
    }
    case 'teammate_selection': {
      const teammateId = legal.eligibleTeammateIds[0]
      return teammateId === undefined
        ? null
        : { type: 'SELECT_TEAMMATE', teammateId }
    }
    case 'endgame_idle': {
      const setId = legal.eligibleSetIds[0]
      return setId === undefined
        ? null
        : { type: 'INITIATE_ENDGAME_VOTE', setId }
    }
    case 'voting': {
      if (legal.canVolunteer) {
        return { type: 'VOLUNTEER' }
      }
      if (!legal.canVote || legal.candidateIds.length === 0) {
        return null
      }
      const candidateId = legal.candidateIds.includes(playerId)
        ? playerId
        : legal.candidateIds[0]
      return candidateId === undefined
        ? null
        : { type: 'CAST_VOTE', candidateId }
    }
    case 'none':
      return null
  }
}
