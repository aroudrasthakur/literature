import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { applyAction } from '@literature/game-engine'
import {
  immutabilityFailure,
  sharedMutablePaths,
  snapshotState,
} from '../../helpers/immutability.ts'
import { resolveFixture } from '../../helpers/states.ts'
import { playerCommand } from '../../helpers/commands.ts'

describe('immutability assertions', () => {
  it('detects mutation of nested input state', () => {
    const state = resolveFixture('question-standard')
    const before = snapshotState(state)
    const mutable = state as unknown as {
      revision: number
      hands: { cards: string[] }[]
    }
    mutable.revision += 1
    mutable.hands[0]?.cards.push('S:3')
    assert.equal(immutabilityFailure(state, before), 'input state mutated')
  })

  it('detects shared mutable references between previous and next states', () => {
    const previous = resolveFixture('question-standard')
    const next = structuredClone(previous) as unknown as {
      hands: typeof previous.hands
    }
    next.hands = previous.hands
    const shared = sharedMutablePaths(
      previous,
      next as unknown as typeof previous,
    )
    assert.ok(shared.some((path) => path.includes('hands')))
    const before = snapshotState(previous)
    assert.match(
      immutabilityFailure(
        previous,
        before,
        next as unknown as typeof previous,
      ) ?? '',
      /shares mutable references/,
    )
  })

  it('accepts an engine transition that clones nested objects', () => {
    const state = resolveFixture('question-standard')
    const before = snapshotState(state)
    const result = applyAction(
      state,
      playerCommand(state, 'A1', {
        type: 'REQUEST_CARD',
        cardId: 'S:3',
        targetId: 'B1',
      }),
      { nowMs: 5_001, randomWords: [] },
    )
    assert.equal(result.ok, true)
    if (!result.ok) return
    assert.equal(immutabilityFailure(state, before, result.state), null)
  })
})
