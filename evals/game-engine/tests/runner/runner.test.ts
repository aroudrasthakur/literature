import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { runGameEngineEvals } from '../../runner.ts'

describe('evaluation runner', () => {
  it('rejects invalid configuration before executing cases', async () => {
    const result = await runGameEngineEvals({
      profile: 'smoke',
      games: -4,
      persistResults: false,
    })
    assert.equal(result.status, 'infrastructure-error')
    assert.equal(result.summary.executed, 0)
    assert.match(result.failures[0]?.message ?? '', /games/)
  })

  it('detects an unknown scenario id', async () => {
    const result = await runGameEngineEvals({
      profile: 'smoke',
      scenarioId: 'DOES-NOT-EXIST',
      persistResults: false,
    })
    assert.equal(result.status, 'infrastructure-error')
    assert.match(result.failures[0]?.message ?? '', /not found/)
  })

  it('selects a generated case by id', async () => {
    const result = await runGameEngineEvals({
      profile: 'smoke',
      scenarioId: 'LEG-COMPLETE-REQUESTS',
      persistResults: false,
    })
    assert.equal(result.status, 'completed')
    assert.equal(result.summary.executed, 1)
    assert.equal(result.summary.passed, 1)
    assert.deepEqual(
      (result.coverage as Array<{ executed: Array<{ id: string }> }>).some(
        (entry) =>
          entry.executed.some((row) => row.id === 'LEG-COMPLETE-REQUESTS'),
      ),
      true,
    )
  })

  it('selects a handcrafted scenario and records planned execution', async () => {
    const result = await runGameEngineEvals({
      profile: 'smoke',
      scenarioId: 'REQ-SUCCESS-001',
      persistResults: false,
      failFast: true,
      concurrency: 2,
    })
    assert.equal(result.status, 'completed')
    assert.equal(result.summary.planned, 1)
    assert.equal(result.summary.executed, 1)
    assert.equal(result.summary.unexecuted, 0)
  })

  it('honors a short execution budget', async () => {
    const result = await runGameEngineEvals({
      profile: 'smoke',
      persistResults: false,
      maxDurationMs: 1,
      games: 1,
      propertyCases: 1,
    })
    assert.equal(result.status, 'interrupted')
    assert.ok(result.summary.unexecuted >= 0)
  })
})
