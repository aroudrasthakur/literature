import { describe, expect, it } from 'vitest'
import * as fc from 'fast-check'
import { applyAction } from '../../src/index.ts'
import { startGame } from '../support/harness.ts'

describe('R6.4 malformed input', () => {
  it('returns an error for arbitrary commands and never throws', () => {
    const state = startGame()
    fc.assert(
      fc.property(fc.anything(), (command) => {
        const result = applyAction(state, command, {
          nowMs: state.lastAcceptedAtMs,
          randomWords: [],
        })
        expect(result.ok).toBe(false)
      }),
      { numRuns: 50 },
    )
  })
})
