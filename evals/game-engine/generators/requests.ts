import { evalShouldStop, recordGenerated } from '../helpers/runtime.ts'
import {
  applyAction,
  canonicalCardIds,
  cardsInSet,
  validateAction,
  type CardId,
} from '@literature/game-engine'
import { setIdOf } from '@literature/game-engine/client'
import { playerCommand } from '../helpers/commands.ts'
import { QUESTION_HANDS, resolveFixture } from '../helpers/states.ts'
import type { CaseOutcome } from '../types.ts'

function ownerOf(cardId: CardId): string {
  for (const [playerId, cards] of Object.entries(QUESTION_HANDS)) {
    if (cards.includes(cardId)) return playerId
  }
  throw new Error(`missing owner for ${cardId}`)
}

function holdsSet(playerId: string, setId: number): boolean {
  return QUESTION_HANDS[playerId].some((cardId) => setIdOf(cardId) === setId)
}

export function runRequestCombinations(): CaseOutcome[] {
  const state = resolveFixture('question-standard')
  const outcomes: CaseOutcome[] = []
  const opponents = ['B1', 'B2', 'B3']
  for (const cardId of canonicalCardIds()) {
    for (const targetId of ['A1', 'A2', 'A3', ...opponents]) {
      if (evalShouldStop()) return outcomes
      const started = Date.now()
      const requesterHolds = QUESTION_HANDS.A1.includes(cardId)
      const sameSet = holdsSet('A1', setIdOf(cardId))
      const legal =
        !requesterHolds &&
        sameSet &&
        opponents.includes(targetId) &&
        QUESTION_HANDS[targetId].length > 0
      const command = playerCommand(state, 'A1', {
        type: 'REQUEST_CARD',
        cardId,
        targetId,
      })
      const validation = validateAction(state, command, 5_001)
      const result = applyAction(state, command, {
        nowMs: 5_001,
        randomWords: [],
      })
      let ok = validation.ok === legal && result.ok === legal
      if (legal && result.ok) {
        const success = ownerOf(cardId) === targetId
        const ownerAfter = result.state.hands.find((hand) =>
          hand.cards.includes(cardId),
        )?.playerId
        if (success) {
          ok =
            ok &&
            ownerAfter === 'A1' &&
            result.state.phase.kind === 'question' &&
            result.state.phase.activePlayerId === 'A1'
        } else {
          ok =
            ok &&
            ownerAfter === ownerOf(cardId) &&
            result.state.phase.kind === 'question' &&
            result.state.phase.activePlayerId === targetId
        }
      }
      if (!legal && result.ok) ok = false
      recordGenerated(outcomes, {
        id: `REQ-COMBO-${cardId}-${targetId}`,
        category: 'requests',
        status: ok ? 'passed' : 'failed',
        durationMs: Date.now() - started,
        expected: { legal },
        actual: { validation: validation.ok, accepted: result.ok },
      })
    }
  }
  void cardsInSet
  return outcomes
}
