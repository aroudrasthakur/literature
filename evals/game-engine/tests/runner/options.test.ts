import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { validateEvalOptions } from '../../helpers/options.ts'
import { mapPool } from '../../helpers/pool.ts'
import { optionsFromFailureFile } from '../../helpers/replay-failure.ts'
import { writeJsonAtomic } from '../../helpers/json.ts'
import { mkdtempSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

describe('evaluation option validation', () => {
  it('rejects unknown profiles, categories, and invalid budgets', () => {
    assert.deepEqual(validateEvalOptions({ profile: 'smoke' }), [])
    assert.ok(
      validateEvalOptions({ profile: 'nightly' as 'smoke' }).some((error) =>
        error.includes('unknown profile'),
      ),
    )
    assert.ok(
      validateEvalOptions({ category: 'weather' as 'catalog' }).some((error) =>
        error.includes('unknown category'),
      ),
    )
    assert.deepEqual(validateEvalOptions({ category: 'simulations' }), [])
    assert.deepEqual(validateEvalOptions({ category: 'properties' }), [])
    assert.ok(
      validateEvalOptions({ games: -1 }).some((error) =>
        error.includes('games'),
      ),
    )
    assert.ok(
      validateEvalOptions({ concurrency: 0 }).some((error) =>
        error.includes('concurrency'),
      ),
    )
    assert.ok(
      validateEvalOptions({ maxDurationMs: 0 }).some((error) =>
        error.includes('maxDurationMs'),
      ),
    )
  })
})

describe('evaluation pool', () => {
  it('honors concurrency and stop requests', async () => {
    const seen: number[] = []
    const results = await mapPool([1, 2, 3, 4], 2, async (item) => {
      seen.push(item)
      return item * 2
    })
    assert.deepEqual(results, [2, 4, 6, 8])
    assert.equal(seen.length, 4)

    let stop = false
    const stopped = await mapPool(
      [1, 2, 3],
      1,
      (item) => {
        stop = true
        return item
      },
      () => stop,
    )
    assert.deepEqual(stopped, [1])
  })
})

describe('failure replay options', () => {
  it('restores scenario and simulation seeds from a failure record', () => {
    const dir = mkdtempSync(join(tmpdir(), 'eval-failure-'))
    const scenarioPath = join(dir, 'scenario-failure.json')
    writeJsonAtomic(scenarioPath, {
      scenarioId: 'REQ-SUCCESS-001',
      seed: 17,
    })
    assert.deepEqual(optionsFromFailureFile(scenarioPath), {
      scenarioId: 'REQ-SUCCESS-001',
      seed: 17,
    })

    const simPath = join(dir, 'sim-failure.json')
    writeJsonAtomic(simPath, {
      scenarioId: 'SIM-42',
      seed: 42,
    })
    assert.deepEqual(optionsFromFailureFile(simPath), {
      seed: 42,
      games: 1,
      scenarioId: 'SIM-42',
    })

    const extendedPath = join(dir, 'extended-sim-failure.json')
    writeJsonAtomic(extendedPath, {
      scenarioId: 'SIM-4001',
      seed: 4001,
      profile: 'extended',
    })
    assert.deepEqual(optionsFromFailureFile(extendedPath), {
      profile: 'extended',
      seed: 4001,
      games: 1,
      scenarioId: 'SIM-4001',
    })
  })
})
