import { describe, expect, it } from 'vitest'
import { applyAction } from '../../src/index.ts'
import { NOW, questionState } from '../support/fixtures.ts'

describe('R6.4 malformed runtime values', () => {
  it('rejects null, arrays, extra fields, prototype keys, and non-finite times', () => {
    const state = questionState()
    const ctx = { nowMs: NOW + 1, randomWords: [] }
    for (const command of [
      null,
      undefined,
      [],
      {
        actionId: 'a',
        expectedPhaseId: 4,
        actor: { kind: 'player', playerId: 'A1' },
        action: { type: 'START_DECLARATION' },
        extra: 1,
      },
      {
        actionId: 'a',
        expectedPhaseId: 4,
        actor: { kind: 'player', playerId: '__proto__' },
        action: { type: 'START_DECLARATION' },
      },
      {
        actionId: 'a',
        expectedPhaseId: 4.5,
        actor: { kind: 'player', playerId: 'A1' },
        action: { type: 'START_DECLARATION' },
      },
    ]) {
      const result = applyAction(state, command, ctx)
      expect(result.ok).toBe(false)
    }
    expect(
      applyAction(
        state,
        {
          actionId: 'a',
          expectedPhaseId: 4,
          actor: { kind: 'player', playerId: 'A1' },
          action: { type: 'START_DECLARATION' },
        },
        { nowMs: Number.NaN, randomWords: [] },
      ),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_TIME' } })
  })
})
