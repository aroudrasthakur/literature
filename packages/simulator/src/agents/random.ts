/** Uniform choice among the actions the engine reports as legal. */
import type { LegalActionsView } from '@literature/game-engine/client'
import type { AgentAction, Policy } from './types.ts'

type AssignmentView = Extract<LegalActionsView, { kind: 'assignment' }>

/** Legal actions other than declarations, in the engine's own order. */
export function listActions(
  legal: Exclude<LegalActionsView, AssignmentView>,
): AgentAction[] {
  switch (legal.kind) {
    case 'none':
      return []
    case 'question': {
      const requests: AgentAction[] = legal.requests.map(
        ({ cardId, targetId }) => ({ type: 'REQUEST_CARD', cardId, targetId }),
      )
      return legal.canStartDeclaration
        ? [{ type: 'START_DECLARATION' }, ...requests]
        : requests
    }
    case 'set_selection':
      return legal.eligibleSetIds.map((setId) => ({
        type: 'SELECT_SET',
        setId,
      }))
    case 'teammate_selection':
      return legal.eligibleTeammateIds.map((teammateId) => ({
        type: 'SELECT_TEAMMATE',
        teammateId,
      }))
    case 'endgame_idle':
      return legal.eligibleSetIds.map((setId) => ({
        type: 'INITIATE_ENDGAME_VOTE',
        setId,
      }))
    case 'voting': {
      const ballots: AgentAction[] = legal.canVote
        ? legal.candidateIds.map((candidateId) => ({
            type: 'CAST_VOTE',
            candidateId,
          }))
        : []
      return legal.canVolunteer ? [{ type: 'VOLUNTEER' }, ...ballots] : ballots
    }
  }
}

/** False when a card to assign has no possible owner, or nothing is offered. */
export function hasLegalAction(legal: LegalActionsView): boolean {
  if (legal.kind === 'assignment') {
    return legal.choices.every((choice) => choice.ownerOptions.length > 0)
  }
  return listActions(legal).length > 0
}

export const randomPolicy: Policy = Object.freeze({
  id: 'random-legal/1',
  decide: ({ observation, random }) => {
    const legal = observation.legalActions
    if (!hasLegalAction(legal)) return null
    if (legal.kind === 'assignment') {
      return {
        action: {
          type: 'SUBMIT_DECLARATION',
          assignments: [
            ...legal.fixedSelfCards.map((cardId) => ({
              cardId,
              ownerId: observation.playerId,
            })),
            ...legal.choices.map(({ cardId, ownerOptions }) => ({
              cardId,
              ownerId: ownerOptions[random.int(ownerOptions.length)],
            })),
          ],
        },
        probability:
          1 /
          legal.choices.reduce(
            (total, choice) => total * choice.ownerOptions.length,
            1,
          ),
      }
    }
    const actions = listActions(legal)
    return {
      action: actions[random.int(actions.length)],
      probability: 1 / actions.length,
    }
  },
} satisfies Policy)
