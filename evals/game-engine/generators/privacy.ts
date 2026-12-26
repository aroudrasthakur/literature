import { evalShouldStop, recordGenerated } from '../helpers/runtime.ts'
import {
  getLegalActions,
  getPlayerObservation,
  getPublicState,
  validateInvariants,
  type GameState,
} from '@literature/game-engine'
import { resolveFixture } from '../helpers/states.ts'
import { PLAYERS } from '../helpers/seats.ts'
import type { CaseOutcome } from '../types.ts'

const FORBIDDEN = [
  'randomWords',
  'savedQuestionRemainingMs',
  'voterId',
  'hands',
]

const FIXTURES = [
  'question-standard',
  'selection-standard',
  'assignment-set1',
  'turn-vote-round-1',
  'endgame-idle-a',
  'endgame-vote-set1',
  'endgame-assignment-set1',
  'teammate-a1-empty',
] as const

function leakScan(value: unknown): string[] {
  const text = JSON.stringify(value)
  return FORBIDDEN.filter((field) => text.includes(`"${field}"`))
}

function swapHidden(
  state: GameState,
  observer: string,
  limit: number,
): GameState[] {
  const swaps: GameState[] = []
  const others = state.hands.filter(
    (hand) => hand.playerId !== observer && hand.cards.length > 0,
  )
  for (let leftIndex = 0; leftIndex < others.length; leftIndex += 1) {
    for (
      let rightIndex = leftIndex + 1;
      rightIndex < others.length;
      rightIndex += 1
    ) {
      const left = others[leftIndex]
      const right = others[rightIndex]
      for (const leftCard of left.cards) {
        for (const rightCard of right.cards) {
          const hands = state.hands.map((hand) => {
            if (hand.playerId === left.playerId) {
              return {
                playerId: hand.playerId,
                cards: hand.cards.map((card) =>
                  card === leftCard ? rightCard : card,
                ),
              }
            }
            if (hand.playerId === right.playerId) {
              return {
                playerId: hand.playerId,
                cards: hand.cards.map((card) =>
                  card === rightCard ? leftCard : card,
                ),
              }
            }
            return { playerId: hand.playerId, cards: hand.cards.slice() }
          })
          const swapped = { ...state, hands }
          if (validateInvariants(swapped).length === 0) {
            swaps.push(swapped)
            if (swaps.length >= limit) return swaps
          }
        }
      }
    }
  }
  return swaps
}

export function runPrivacyEvaluations(): CaseOutcome[] {
  const outcomes: CaseOutcome[] = []
  for (const fixture of FIXTURES) {
    if (evalShouldStop()) break
    const state = resolveFixture(fixture)
    const started = Date.now()
    const view = getPublicState(state)
    recordGenerated(outcomes, {
      id: `PRIV-PUBLIC-${fixture}`,
      category: 'privacy',
      status: leakScan(view).length === 0 ? 'passed' : 'failed',
      durationMs: Date.now() - started,
      actual: leakScan(view),
    })

    for (const observer of PLAYERS) {
      const observation = getPlayerObservation(state, observer, 5_001)
      const own = new Set(
        state.hands.find((hand) => hand.playerId === observer)?.cards ?? [],
      )
      const leakedOwnHand = observation.ownHand.filter(
        (cardId) => !own.has(cardId),
      )
      recordGenerated(outcomes, {
        id: `PRIV-OBS-${fixture}-${observer}`,
        category: 'privacy',
        status: leakedOwnHand.length === 0 ? 'passed' : 'failed',
        durationMs: 0,
        actual: { leakedOwnHand },
      })

      const legal = getLegalActions(state, observer, 5_001)
      recordGenerated(outcomes, {
        id: `PRIV-LEGAL-${fixture}-${observer}`,
        category: 'privacy',
        status: leakScan(legal).length === 0 ? 'passed' : 'failed',
        durationMs: 0,
      })

      const swaps = swapHidden(state, observer, 3)
      swaps.forEach((swapped, index) => {
        const samePublic =
          JSON.stringify(getPublicState(state)) ===
          JSON.stringify(getPublicState(swapped))
        const sameObs =
          JSON.stringify(getPlayerObservation(state, observer, 5_001)) ===
          JSON.stringify(getPlayerObservation(swapped, observer, 5_001))
        const sameLegal =
          JSON.stringify(getLegalActions(state, observer, 5_001)) ===
          JSON.stringify(getLegalActions(swapped, observer, 5_001))
        recordGenerated(outcomes, {
          id: `PRIV-PAIR-${fixture}-${observer}-${index}`,
          category: 'privacy',
          status: samePublic && sameObs && sameLegal ? 'passed' : 'failed',
          durationMs: 0,
          expected: 'identical authorized views',
          actual: { samePublic, sameObs, sameLegal },
        })
      })
    }

    const frozen = JSON.stringify(state)
    const mutableView = getPublicState(state)
    if (mutableView.players[0]) {
      ;(mutableView.players[0] as { cardCount: number }).cardCount = -1
    }
    recordGenerated(outcomes, {
      id: `PRIV-MUTATE-${fixture}`,
      category: 'privacy',
      status: JSON.stringify(state) === frozen ? 'passed' : 'failed',
      durationMs: 0,
    })
  }
  return outcomes
}

export function swapHiddenCards(state: GameState): GameState {
  return swapHidden(state, 'A1', 1)[0] ?? state
}
