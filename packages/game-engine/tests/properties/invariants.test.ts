import { describe, expect, it } from 'vitest'
import { validateInvariants } from '../../src/index.ts'
import {
  activePlayer,
  legalRequest,
  mustApply,
  playerCommand,
  startGame,
} from '../support/harness.ts'

describe('R16 invariants', () => {
  it('holds after initialization and an accepted request', () => {
    let state = startGame()
    expect(validateInvariants(state)).toEqual([])
    const actor = activePlayer(state)
    const request = legalRequest(state)
    state = mustApply(
      state,
      playerCommand(state, actor, {
        type: 'REQUEST_CARD',
        cardId: request.cardId,
        targetId: request.targetId,
      }),
      state.lastAcceptedAtMs + 1,
    )
    expect(validateInvariants(state)).toEqual([])
    expect(state.revision).toBe(1)
  })
})
