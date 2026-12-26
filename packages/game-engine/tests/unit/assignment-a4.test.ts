import { describe, expect, it } from 'vitest'
import { cardsInSet } from '../../src/catalog.ts'
import { applyAction, getLegalActions } from '../../src/index.ts'
import type { CardId, PlayerId } from '../../src/types.ts'
import { playerCommand } from '../support/harness.ts'
import { buildState, partition } from '../support/states.ts'

describe('R7.3 A4 empty teammate', () => {
  it('rejects naming an empty-handed teammate and omits that teammate from options', () => {
    const owners = {} as Record<CardId, PlayerId>
    const set = cardsInSet(1)
    owners[set[0]] = 'A1'
    owners[set[1]] = 'A2'
    for (const card of set.slice(2)) owners[card] = 'B1'
    let toggle = 0
    for (const setId of [2, 3, 4, 5, 6, 7, 8, 9] as const) {
      for (const card of cardsInSet(setId)) {
        owners[card] = toggle % 2 === 0 ? 'B2' : 'B3'
        toggle += 1
      }
    }
    const state = buildState({
      hands: partition(owners),
      phase: {
        kind: 'assignment',
        phaseId: 4,
        mode: 'normal',
        declarerId: 'A1',
        setId: 1,
        deadline: { startsAtMs: 5_000, expiresAtMs: 65_000 },
      },
    })
    const legal = getLegalActions(state, 'A1', 5_001)
    expect(legal.kind).toBe('assignment')
    if (legal.kind !== 'assignment') return
    for (const choice of legal.choices) {
      expect(choice.ownerOptions).not.toContain('A3')
    }
    const assignments = set.map((cardId) => ({
      cardId,
      ownerId: cardId === set[0] ? 'A1' : 'A3',
    }))
    const result = applyAction(
      state,
      playerCommand(state, 'A1', { type: 'SUBMIT_DECLARATION', assignments }),
      { nowMs: 5_001, randomWords: [] },
    )
    expect(result).toMatchObject({
      ok: false,
      error: { code: 'INVALID_ASSIGNMENT' },
    })
  })

  it('rejects an empty-handed teammate owner during an endgame declaration', () => {
    const owners = {} as Record<CardId, PlayerId>
    const set = cardsInSet(1)
    owners[set[0]] = 'A1'
    for (const card of set.slice(1)) owners[card] = 'A2'
    for (const setId of [2, 3, 4, 5, 6, 7, 8, 9] as const) {
      for (const card of cardsInSet(setId)) owners[card] = 'A2'
    }
    const state = buildState({
      hands: partition(owners),
      phase: {
        kind: 'assignment',
        phaseId: 4,
        mode: 'endgame',
        remainingTeamId: 'A',
        declarerId: 'A1',
        setId: 1,
        deadline: { startsAtMs: 5_000, expiresAtMs: 65_000 },
      },
    })
    const legal = getLegalActions(state, 'A1', 5_001)
    expect(legal.kind).toBe('assignment')
    if (legal.kind !== 'assignment') return
    for (const choice of legal.choices) {
      expect(choice.ownerOptions).toEqual(['A2'])
      expect(choice.ownerOptions).not.toContain('A3')
    }
    const assignments = set.map((cardId) => ({
      cardId,
      ownerId: cardId === set[0] ? 'A1' : 'A3',
    }))
    const result = applyAction(
      state,
      playerCommand(state, 'A1', { type: 'SUBMIT_DECLARATION', assignments }),
      { nowMs: 5_001, randomWords: [] },
    )
    expect(result).toMatchObject({
      ok: false,
      error: { code: 'INVALID_ASSIGNMENT' },
    })
  })
})
