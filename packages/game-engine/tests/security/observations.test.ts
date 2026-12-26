import { describe, expect, it } from 'vitest'
import { getPlayerObservation, getPublicState } from '../../src/index.ts'
import { startGame } from '../support/harness.ts'

describe('R13 hidden information', () => {
  it('R13.1 R13.2 public view omits hands and the private deal', () => {
    const state = startGame()
    const view = getPublicState(state)
    const serialized = JSON.stringify(view)
    expect(view.finalHands).toBeNull()
    expect(serialized.includes('savedQuestionRemainingMs')).toBe(false)
    for (const hand of state.hands) {
      const observation = getPlayerObservation(
        state,
        hand.playerId,
        state.lastAcceptedAtMs,
      )
      expect(observation.ownHand).toEqual(hand.cards)
      const others = state.hands.filter(
        (other) => other.playerId !== hand.playerId,
      )
      for (const other of others) {
        for (const card of other.cards) {
          if (!hand.cards.includes(card)) {
            expect(observation.ownHand.includes(card)).toBe(false)
          }
        }
      }
    }
  })

  it('R13.2 throws for a player outside the roster', () => {
    const state = startGame()
    expect(() =>
      getPlayerObservation(state, 'nobody', state.lastAcceptedAtMs),
    ).toThrow()
  })
})
