import {
  getLegalActions,
  getPlayerObservation,
  getPublicState,
  validateInvariants,
  type GameState,
} from '@literature/game-engine'
import { sortCardIds } from '@literature/game-engine/client'
import { resolveFixture } from '../helpers/states.ts'
import type { CaseOutcome } from '../types.ts'

const FORBIDDEN = [
  'randomWords',
  'savedQuestionRemainingMs',
  'voterId',
  'hands',
]

function leakScan(value: unknown, ownHand: readonly string[]): string[] {
  const text = JSON.stringify(value)
  const leaks: string[] = []
  for (const field of FORBIDDEN) {
    if (text.includes(`"${field}"`)) leaks.push(field)
  }
  void ownHand
  return leaks
}

export function runPrivacyEvaluations(): CaseOutcome[] {
  const fixtures = [
    'question-standard',
    'selection-standard',
    'assignment-set1',
    'turn-vote-round-1',
    'endgame-idle-a',
    'endgame-vote-set1',
    'endgame-assignment-set1',
    'teammate-a1-empty',
  ]
  const outcomes: CaseOutcome[] = []
  for (const fixture of fixtures) {
    const state = resolveFixture(fixture)
    const started = Date.now()
    const view = getPublicState(state)
    const leaks = leakScan(view, [])
    const hidden = state.hands
      .filter((hand) => hand.playerId !== 'A1')
      .flatMap((hand) => hand.cards)
    const serialized = JSON.stringify(view)
    const leakedCards = hidden.filter((cardId) =>
      serialized.includes(`"${cardId}"`),
    )
    outcomes.push({
      id: `PRIV-PUBLIC-${fixture}`,
      category: 'privacy',
      status:
        leaks.length === 0 && leakedCards.length === 0 ? 'passed' : 'failed',
      durationMs: Date.now() - started,
      actual: { leaks, leakedCards },
    })

    const observation = getPlayerObservation(state, 'A1', 5_001)
    const own = new Set(
      state.hands.find((hand) => hand.playerId === 'A1')?.cards ?? [],
    )
    const leakedOwnHand = observation.ownHand.filter(
      (cardId) => !own.has(cardId),
    )
    const publicLeak = hidden.filter((cardId) =>
      JSON.stringify(observation.public).includes(`"${cardId}"`),
    )
    outcomes.push({
      id: `PRIV-OBS-${fixture}`,
      category: 'privacy',
      status:
        leakedOwnHand.length === 0 && publicLeak.length === 0
          ? 'passed'
          : 'failed',
      durationMs: 0,
      actual: { leakedOwnHand, publicLeak },
    })

    const legal = getLegalActions(state, 'A1', 5_001)
    outcomes.push({
      id: `PRIV-LEGAL-${fixture}`,
      category: 'privacy',
      status:
        leakScan(legal, observation.ownHand).length === 0 ? 'passed' : 'failed',
      durationMs: 0,
    })

    const frozen = JSON.stringify(state)
    const mutableView = getPublicState(state)
    if (mutableView.players[0]) {
      ;(mutableView.players[0] as { cardCount: number }).cardCount = -1
    }
    outcomes.push({
      id: `PRIV-MUTATE-${fixture}`,
      category: 'privacy',
      status: JSON.stringify(state) === frozen ? 'passed' : 'failed',
      durationMs: 0,
    })

    const swapped = swapHiddenCards(state)
    if (
      swapped !== state &&
      validateInvariants(swapped).length === 0 &&
      state.phase.kind !== 'finished'
    ) {
      const leftPublic = JSON.stringify(getPublicState(state))
      const rightPublic = JSON.stringify(getPublicState(swapped))
      const leftObs = JSON.stringify(getPlayerObservation(state, 'A1', 5_001))
      const rightObs = JSON.stringify(
        getPlayerObservation(swapped, 'A1', 5_001),
      )
      const leftLegal = JSON.stringify(getLegalActions(state, 'A1', 5_001))
      const rightLegal = JSON.stringify(getLegalActions(swapped, 'A1', 5_001))
      outcomes.push({
        id: `PRIV-PAIR-${fixture}`,
        category: 'privacy',
        status:
          leftPublic === rightPublic &&
          leftObs === rightObs &&
          leftLegal === rightLegal
            ? 'passed'
            : 'failed',
        durationMs: 0,
        expected: 'identical authorized views',
        actual: {
          publicEqual: leftPublic === rightPublic,
          observationEqual: leftObs === rightObs,
          legalEqual: leftLegal === rightLegal,
        },
      })
    }
  }
  return outcomes
}

export function swapHiddenCards(state: GameState): GameState {
  const hands = state.hands.map((hand) => ({
    playerId: hand.playerId,
    cards: hand.cards.slice(),
  }))
  const left = hands.find((hand) => hand.playerId === 'B1')
  const right = hands.find((hand) => hand.playerId === 'B2')
  if (!left || !right || left.cards.length === 0 || right.cards.length === 0) {
    return state
  }
  const a = left.cards[0]
  const b = right.cards[0]
  left.cards[0] = b
  right.cards[0] = a
  left.cards = sortCardIds(left.cards)
  right.cards = sortCardIds(right.cards)
  return { ...state, hands }
}
