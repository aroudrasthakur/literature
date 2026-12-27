/** Uniform choice among the actions the engine reports as legal. */
import { hasLegalAction, listActions } from './legal.ts'
import type { Policy } from './types.ts'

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
