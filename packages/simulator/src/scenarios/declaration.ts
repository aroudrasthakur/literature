/**
 * Authorized declaration plans. The set and assignment come from the actor
 * observation and memory only. Sampled hidden ownership is never consulted.
 */
import { cardsInSet } from '@literature/game-engine/client'
import type {
  CardId,
  PlayerId,
  PlayerObservation,
  SetId,
} from '@literature/game-engine/client'
import { bestAssignment, cardIndex, deduce } from '../agents/beliefs.ts'
import type { PolicyMemory } from '../agents/types.ts'

export interface DeclarationPlan {
  readonly setId: SetId
  readonly assignments: readonly {
    readonly cardId: CardId
    readonly ownerId: PlayerId
  }[]
}

export function chooseDeclarationSet(
  observation: PlayerObservation,
  memory: PolicyMemory,
  preferredSet?: SetId,
): SetId | null {
  if (observation.legalActions.kind !== 'set_selection') return null
  const eligible = observation.legalActions.eligibleSetIds
  if (preferredSet !== undefined && eligible.includes(preferredSet)) {
    return preferredSet
  }
  const beliefs = deduce(observation, memory, 'full', 100)
  let best: SetId | null = null
  let bestScore = -1
  for (const setId of eligible) {
    const score = cardsInSet(setId).reduce((sum, cardId) => {
      const index = cardIndex(cardId)
      return (
        sum +
        beliefs.players.reduce((team, player, seat) => {
          return player.playerId[0] === observation.playerId[0]
            ? team + beliefs.chance[index][seat]
            : team
        }, 0)
      )
    }, 0)
    if (score > bestScore) {
      bestScore = score
      best = setId
    }
  }
  return best
}

export function planDeclarationAssignment(
  observation: PlayerObservation,
  memory: PolicyMemory,
): DeclarationPlan | null {
  if (observation.legalActions.kind !== 'assignment') return null
  const legal = observation.legalActions
  const beliefs = deduce(observation, memory, 'full', 100)
  const { best } = bestAssignment(
    beliefs,
    legal.choices.map(({ cardId }) => cardIndex(cardId)),
    legal.choices.map(({ ownerOptions }) => ownerOptions.map(beliefs.seatOf)),
  )
  const seats = best[0] ?? legal.choices.map(() => beliefs.self)
  return {
    setId: legal.setId,
    assignments: [
      ...legal.fixedSelfCards.map((cardId) => ({
        cardId,
        ownerId: observation.playerId,
      })),
      ...legal.choices.map(({ cardId }, index) => ({
        cardId,
        ownerId: beliefs.players[seats[index] ?? beliefs.self].playerId,
      })),
    ],
  }
}
