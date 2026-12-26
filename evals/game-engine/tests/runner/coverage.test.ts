import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  findDuplicateIds,
  patternMatches,
  resolveCoverage,
} from '../../helpers/coverage.ts'
import type { CaseOutcome } from '../../types.ts'

describe('coverage matching', () => {
  it('matches exact ids, prefixes, interior wildcards, and multiple wildcards', () => {
    assert.equal(patternMatches('REQ-SUCCESS-001', 'REQ-SUCCESS-001'), true)
    assert.equal(patternMatches('REQ-SUCCESS-001', 'REQ-SUCCESS-002'), false)
    assert.equal(patternMatches('INIT-GEN-VALID', 'INIT-GEN-*'), true)
    assert.equal(patternMatches('DEC-3-TIMEOUT', 'DEC-*-TIMEOUT'), true)
    assert.equal(
      patternMatches('DEC-3-all-declarer', 'DEC-*-all-declarer'),
      true,
    )
    assert.equal(
      patternMatches('PROP-PHASE-endgame_idle', 'PROP-PHASE-endgame_*'),
      true,
    )
    assert.equal(
      patternMatches('VOTE-DIST-B1B1B1-B1B2B3', 'VOTE-DIST-*-*'),
      true,
    )
  })

  it('reports unmatched references, missing evaluations, failures, filters, and interruptions', () => {
    const outcomes: CaseOutcome[] = [
      {
        id: 'REQ-SUCCESS-001',
        category: 'requests',
        status: 'passed',
        durationMs: 0,
      },
      {
        id: 'REQ-FAIL-001',
        category: 'requests',
        status: 'failed',
        durationMs: 0,
      },
    ]
    const coverage = resolveCoverage(
      outcomes,
      ['REQ-SUCCESS-001', 'REQ-FAIL-001'],
      ['LEG-COMPLETE-REQUESTS'],
    )
    const requests = coverage.find((entry) => entry.id === 'RULES-6-requests')
    assert.ok(requests)
    assert.equal(requests?.failed.includes('REQ-FAIL-001'), true)
    assert.equal(requests?.complete, false)

    const filtered = resolveCoverage(outcomes, ['REQ-SUCCESS-001'], [], {
      filtered: true,
    })
    assert.equal(
      filtered.every((entry) => entry.scope !== 'in-scope' || !entry.complete),
      true,
    )

    const interrupted = resolveCoverage(outcomes, ['REQ-SUCCESS-001'], [], {
      interrupted: true,
    })
    assert.equal(
      interrupted.every(
        (entry) => entry.scope !== 'in-scope' || !entry.complete,
      ),
      true,
    )

    const backend = coverage.find(
      (entry) => entry.id === 'RULES-15-backend-contract',
    )
    assert.equal(backend?.scope, 'out-of-scope')
    const recovery = coverage.find(
      (entry) => entry.id === 'RULES-18-untimed-recovery',
    )
    assert.equal(recovery?.scope, 'in-scope')
  })

  it('treats documented but unselected fixtures as unexecuted rather than stale', () => {
    const outcomes: CaseOutcome[] = [
      {
        id: 'REQ-SUCCESS-001',
        category: 'requests',
        status: 'passed',
        durationMs: 0,
      },
    ]
    const coverage = resolveCoverage(
      outcomes,
      ['REQ-SUCCESS-001', 'REQ-JOKER-001'],
      ['LEG-COMPLETE-REQUESTS'],
      { filtered: true },
    )
    const requests = coverage.find((entry) => entry.id === 'RULES-6-requests')
    assert.ok(requests)
    assert.equal(requests?.unexecuted.includes('REQ-JOKER-001'), true)
    assert.equal(requests?.missing.includes('REQ-JOKER-001'), false)
    assert.equal(requests?.stale.includes('REQ-JOKER-001'), false)
    assert.equal(requests?.complete, false)
  })

  it('separates intentionally excluded fixtures from missing coverage', () => {
    const outcomes: CaseOutcome[] = [
      {
        id: 'REQ-SUCCESS-001',
        category: 'requests',
        status: 'passed',
        durationMs: 0,
      },
    ]
    const coverage = resolveCoverage(
      outcomes,
      ['REQ-SUCCESS-001', 'REQ-JOKER-001'],
      ['LEG-COMPLETE-REQUESTS'],
      { filtered: true, excludedIds: ['REQ-JOKER-001'] },
    )
    const requests = coverage.find((entry) => entry.id === 'RULES-6-requests')
    assert.ok(requests)
    assert.equal(
      requests?.intentionallyExcluded.includes('REQ-JOKER-001'),
      true,
    )
    assert.equal(requests?.unexecuted.includes('REQ-JOKER-001'), false)
    assert.equal(requests?.missing.includes('REQ-JOKER-001'), false)
  })

  it('detects duplicate evaluation ids', () => {
    assert.deepEqual(findDuplicateIds(['A', 'B', 'A', 'C', 'B']), ['A', 'B'])
  })
})
