import { describe, expect, it } from 'vitest'
import { validateInvariants } from '../../src/index.ts'
import { phaseStates } from '../support/fixtures.ts'

describe('fixture builders', () => {
  it('builds invariant-valid states for every phase', () => {
    for (const [name, state] of Object.entries(phaseStates())) {
      expect(validateInvariants(state), name).toEqual([])
    }
  })
})
