import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { injectEvalFailureForTests, runGameEngineEvals } from '../../runner.ts'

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

  it('stops scheduling after an injected failure when fail-fast is enabled', async () => {
    injectEvalFailureForTests('REQ-SUCCESS-001')
    try {
      const result = await runGameEngineEvals({
        profile: 'smoke',
        persistResults: false,
        failFast: true,
        games: 4,
        propertyCases: 1,
      })
      assert.equal(result.status, 'failed')
      assert.ok(result.summary.failed >= 1)
      assert.ok(result.summary.unexecuted > 0)
      assert.equal(result.simulations.completed, 0)
    } finally {
      injectEvalFailureForTests(null)
    }
  })

  it('reports truncated simulations separately and does not treat them as completed', async () => {
    const result = await runGameEngineEvals({
      profile: 'smoke',
      persistResults: false,
      games: 1,
      propertyCases: 1,
      maxTransitionsPerGame: 1,
      scenarioId: 'SIM-1',
    })
    assert.equal(result.simulations.truncated, 1)
    assert.equal(result.simulations.completed, 0)
    assert.equal(result.simulations.completionRate, 0)
    assert.equal(result.status, 'failed')
  })

  it('reproduces a selected property evaluation', async () => {
    const result = await runGameEngineEvals({
      profile: 'smoke',
      persistResults: false,
      scenarioId: 'PROP-MULTI-STEP',
      propertyCases: 2,
      games: 0,
    })
    assert.equal(result.summary.executed, 1)
    assert.equal(result.failures.length, 0)
  })

  it('keeps concurrent simulation results aligned with sequential execution', async () => {
    const sequential = await runGameEngineEvals({
      profile: 'smoke',
      persistResults: false,
      scenarioId: 'SIM-7',
      games: 1,
      concurrency: 1,
    })
    const concurrent = await runGameEngineEvals({
      profile: 'smoke',
      persistResults: false,
      scenarioId: 'SIM-7',
      games: 1,
      concurrency: 2,
    })
    assert.equal(
      sequential.simulations.completed,
      concurrent.simulations.completed,
    )
    assert.equal(sequential.status, concurrent.status)
  })

  it('does not report complete rule coverage for the reduced smoke profile', async () => {
    const result = await runGameEngineEvals({
      profile: 'smoke',
      persistResults: false,
      games: 1,
      propertyCases: 1,
    })
    const coverage = result.coverage as Array<{
      id: string
      scope: string
      complete: boolean
      unexecuted: string[]
      intentionallyExcluded: string[]
      missing: string[]
      stale: string[]
    }>
    assert.equal(
      coverage.every((entry) => entry.scope !== 'in-scope' || !entry.complete),
      true,
    )
    const requests = coverage.find((entry) => entry.id === 'RULES-6-requests')
    assert.ok(requests)
    assert.equal(
      requests?.intentionallyExcluded.includes('REQ-JOKER-001'),
      true,
    )
    assert.equal(requests?.unexecuted.includes('REQ-JOKER-001'), false)
    assert.equal(requests?.missing.includes('REQ-JOKER-001'), false)
    assert.equal(requests?.stale.includes('REQ-JOKER-001'), false)
  })

  it('runs simulations independently from property evaluations', async () => {
    const simulations = await runGameEngineEvals({
      profile: 'smoke',
      persistResults: false,
      category: 'simulations',
      games: 1,
    })
    assert.equal(simulations.simulations.attempted, 1)
    assert.equal(
      simulations.categories.every((entry) => entry.name === 'simulations'),
      true,
    )

    const properties = await runGameEngineEvals({
      profile: 'smoke',
      persistResults: false,
      category: 'properties',
      propertyCases: 1,
      games: 1,
    })
    assert.equal(properties.simulations.attempted, 0)
    assert.equal(
      properties.categories.every((entry) => entry.name === 'properties'),
      true,
    )
  })

  it('returns consistent results across repeated programmatic invocations', async () => {
    const first = await runGameEngineEvals({
      profile: 'smoke',
      persistResults: false,
      scenarioId: 'REQ-SUCCESS-001',
    })
    const second = await runGameEngineEvals({
      profile: 'smoke',
      persistResults: false,
      scenarioId: 'REQ-SUCCESS-001',
    })
    assert.equal(first.summary.passed, second.summary.passed)
    assert.equal(first.status, second.status)
  })

  it('treats an unknown category as an infrastructure error', async () => {
    const result = await runGameEngineEvals({
      profile: 'smoke',
      category: 'weather' as 'catalog',
      persistResults: false,
    })
    assert.equal(result.status, 'infrastructure-error')
  })
})
