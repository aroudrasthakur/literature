import { describe, expect, it } from 'vitest'
import { decodeCommand } from '../../src/actions.ts'
import { applyAction } from '../../src/index.ts'
import { NOW, questionState } from '../support/fixtures.ts'

const valid = {
  actionId: 'a',
  expectedPhaseId: 4,
  actor: { kind: 'player', playerId: 'A1' },
  action: { type: 'START_DECLARATION' },
}

describe('command decode boundaries', () => {
  it('accepts identifier lengths 1 and 128 and rejects empty or 129-character ids', () => {
    expect(decodeCommand({ ...valid, actionId: 'x' }).ok).toBe(true)
    expect(decodeCommand({ ...valid, actionId: 'x'.repeat(128) }).ok).toBe(true)
    expect(decodeCommand({ ...valid, actionId: '' })).toMatchObject({
      ok: false,
      error: { code: 'INVALID_INPUT' },
    })
    expect(
      decodeCommand({ ...valid, actionId: 'x'.repeat(129) }),
    ).toMatchObject({
      ok: false,
      error: { code: 'INVALID_INPUT' },
    })
  })

  it('rejects an empty requested card id and a non-record actor', () => {
    expect(
      decodeCommand({
        ...valid,
        action: { type: 'REQUEST_CARD', cardId: '', targetId: 'B1' },
      }),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_INPUT' } })
    expect(decodeCommand({ ...valid, actor: 'A1' })).toMatchObject({
      ok: false,
      error: { code: 'INVALID_INPUT' },
    })
  })

  it('rejects invalid actors, unknown actions, and non-integer set ids', () => {
    expect(
      decodeCommand({
        ...valid,
        actor: { kind: 'spectator', playerId: 'A1' },
      }),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_INPUT' } })
    expect(
      decodeCommand({
        ...valid,
        actor: { kind: 'system', extra: true },
      }),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_INPUT' } })
    expect(
      decodeCommand({
        ...valid,
        actor: { kind: 'player', playerId: '' },
      }),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_INPUT' } })
    expect(
      decodeCommand({
        ...valid,
        action: { type: 'NOT_A_REAL_ACTION' },
      }),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_INPUT' } })
    expect(
      decodeCommand({
        ...valid,
        action: { type: 'SELECT_SET', setId: 1.5 },
      }),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_INPUT' } })
    expect(
      decodeCommand({
        ...valid,
        action: { type: 'INITIATE_ENDGAME_VOTE', setId: '1' },
      }),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_INPUT' } })
  })

  it('rejects commands with missing or extra keys and invalid phase ids', () => {
    expect(decodeCommand(null)).toMatchObject({
      ok: false,
      error: { code: 'INVALID_INPUT' },
    })
    expect(decodeCommand({ ...valid, extra: true })).toMatchObject({
      ok: false,
      error: { code: 'INVALID_INPUT' },
    })
    expect(
      decodeCommand({
        actionId: 'a',
        expectedPhaseId: 4,
        actor: valid.actor,
      }),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_INPUT' } })
    expect(decodeCommand({ ...valid, expectedPhaseId: -1 })).toMatchObject({
      ok: false,
      error: { code: 'INVALID_INPUT' },
    })
    expect(decodeCommand({ ...valid, expectedPhaseId: 1.5 })).toMatchObject({
      ok: false,
      error: { code: 'INVALID_INPUT' },
    })
  })

  it('rejects malformed payloads for every player action type', () => {
    const invalidActions = [
      { type: 'REQUEST_CARD', cardId: 'S:3' },
      { type: 'REQUEST_CARD', cardId: 'S:3', targetId: '' },
      { type: 'START_DECLARATION', extra: true },
      { type: 'SELECT_SET', setId: '1' },
      { type: 'SUBMIT_DECLARATION' },
      {
        type: 'SUBMIT_DECLARATION',
        assignments: [{ cardId: 'NOT_A_CARD', ownerId: 'A1' }],
      },
      {
        type: 'SUBMIT_DECLARATION',
        assignments: [{ cardId: 'S:2', ownerId: '' }],
      },
      { type: 'SELECT_TEAMMATE', teammateId: '' },
      { type: 'INITIATE_ENDGAME_VOTE', setId: 1.2 },
      { type: 'VOLUNTEER', extra: true },
      { type: 'CAST_VOTE', candidateId: '' },
      { type: 'TIMER_EXPIRED', extra: true },
    ]
    for (const action of invalidActions) {
      expect(decodeCommand({ ...valid, action })).toMatchObject({
        ok: false,
        error: { code: 'INVALID_INPUT' },
      })
    }
  })

  it('accepts a well-formed system timeout command', () => {
    expect(
      decodeCommand({
        actionId: 't',
        expectedPhaseId: 4,
        actor: { kind: 'system' },
        action: { type: 'TIMER_EXPIRED' },
      }).ok,
    ).toBe(true)
  })

  it('rejects assignment payloads with extra keys or more than six cards', () => {
    expect(
      decodeCommand({
        ...valid,
        action: {
          type: 'SUBMIT_DECLARATION',
          assignments: [{ cardId: 'S:2', ownerId: 'A1', extra: true }],
        },
      }),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_INPUT' } })
    expect(
      decodeCommand({
        ...valid,
        action: {
          type: 'SUBMIT_DECLARATION',
          assignments: Array.from({ length: 7 }, (_, index) => ({
            cardId: 'S:2',
            ownerId: 'A1',
            index,
          })),
        },
      }),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_INPUT' } })
  })

  it('rejects a player TIMER_EXPIRED command and a system player action', () => {
    const state = questionState()
    expect(
      applyAction(
        state,
        {
          actionId: 't',
          expectedPhaseId: state.phase.phaseId,
          actor: { kind: 'player', playerId: 'A1' },
          action: { type: 'TIMER_EXPIRED' },
        },
        { nowMs: NOW + 1, randomWords: [] },
      ),
    ).toMatchObject({ ok: false, error: { code: 'UNAUTHORIZED_ACTOR' } })
    expect(
      applyAction(
        state,
        {
          actionId: 's',
          expectedPhaseId: state.phase.phaseId,
          actor: { kind: 'system' },
          action: { type: 'START_DECLARATION' },
        },
        { nowMs: NOW + 1, randomWords: [] },
      ),
    ).toMatchObject({ ok: false, error: { code: 'UNAUTHORIZED_ACTOR' } })
  })
})
