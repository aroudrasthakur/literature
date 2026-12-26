import { describe, expect, it } from 'vitest'
import { applyAction, getPublicState } from '../../src/index.ts'
import { deepFreeze, playerCommand } from '../support/harness.ts'
import { NOW, questionState } from '../support/fixtures.ts'

describe('R15 immutability and revisions', () => {
  it('does not mutate frozen inputs and raises revision by one', () => {
    const state = deepFreeze(questionState())
    const before = JSON.stringify(state)
    const result = applyAction(
      state,
      playerCommand(state, 'A1', {
        type: 'REQUEST_CARD',
        cardId: 'S:3',
        targetId: 'B1',
      }),
      { nowMs: NOW + 1, randomWords: [] },
    )
    expect(JSON.stringify(state)).toBe(before)
    expect(result.ok).toBe(true)
    if (!result.ok) return
    expect(result.state.revision).toBe(state.revision + 1)
    expect(result.state.phase.phaseId).toBe(result.state.revision)
    const view = getPublicState(result.state)
    expect(view.revision).toBe(result.state.revision)
  })
})
