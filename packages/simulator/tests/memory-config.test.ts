import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  capacityFor,
  DEFAULT_MEMORY,
  resolveMemory,
} from '../src/memory/config.ts'
import { resolveConfig } from '../src/index.ts'

describe('memory configuration', () => {
  it('resolves every rating and the documented capacities', () => {
    const expected = new Map([
      [0, 8],
      [20, 14],
      [25, 16],
      [40, 24],
      [50, 32],
      [60, 42],
      [75, 64],
      [80, 85],
      [99, 256],
      [100, null],
    ])
    for (let rating = 0; rating <= 100; rating += 1) {
      const capacity = capacityFor(rating)
      if (rating === 100) assert.equal(capacity, null)
      else assert.ok(capacity !== null && capacity >= 8)
    }
    for (const [rating, capacity] of expected) {
      assert.equal(capacityFor(rating), capacity, `rating ${rating}`)
    }
  })

  it('rejects ratings outside 0 to 100', () => {
    for (const rating of [-1, 101, Number.NaN, Infinity, 50.5]) {
      assert.throws(() => capacityFor(rating))
    }
  })

  it('rejects unknown and invalid coefficients', () => {
    assert.throws(() => resolveMemory({ lambdaBase: -1 }))
    assert.throws(() => resolveMemory({ confidenceCap: 1 }))
    assert.throws(() =>
      resolveMemory({ relevanceWeight: 0.5, claimWeight: 0.5 }),
    )
    assert.throws(() =>
      resolveMemory({ unknown: 1 } as Partial<typeof DEFAULT_MEMORY>),
    )
  })

  it('keeps the default generation rating at 100', () => {
    const config = resolveConfig()
    assert.deepEqual(config.difficulty, { kind: 'fixed', rating: 100 })
    assert.equal(config.memoryConfigId.startsWith('symbolic-v1/'), true)
  })
})
