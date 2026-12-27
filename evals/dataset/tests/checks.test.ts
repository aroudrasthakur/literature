/** The checks must pass on good input and fail on a planted fault. */
import assert from 'node:assert/strict'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { after, describe, it } from 'node:test'
import { collectVersions, resolveConfig } from '@literature/simulator'
import { coverageGaps, directoryDifferences } from '../checks/generation.ts'
import { auditGames, sampleGames } from '../checks/isolation.ts'
import { missedLeaks, PLANTED_LEAKS } from '../checks/leaks.ts'
import { schemaFailures, splitFailures } from '../checks/tables.ts'
import {
  dealStreamTape,
  independenceFailures,
  shuffleFailures,
  shuffleStatistics,
  TEST_SEED,
  vectorFailures,
} from '../checks/randomness.ts'

const work = mkdtempSync(join(tmpdir(), 'literature-checks-'))
after(() => rmSync(work, { recursive: true, force: true }))

describe('randomness checks', () => {
  it('matches the Python test vectors', () => {
    assert.deepEqual(vectorFailures(), [])
  })

  it('passes the deal stream', () => {
    assert.deepEqual(shuffleFailures(shuffleStatistics(dealStreamTape)), [])
  })

  it('fails a generator with weak low bits', () => {
    // A power-of-two congruential generator: its low bits have short periods.
    const weak = (deal: number) => {
      let value = deal >>> 0
      return Array.from({ length: 96 }, () => {
        value = (Math.imul(value, 1664525) + 1013904223) >>> 0
        return value
      })
    }
    const failures = shuffleFailures(shuffleStatistics(weak))
    assert.ok(failures.some((line) => line.includes('not uniform')))
    assert.ok(failures.some((line) => line.includes('low-bit')))
  })

  it('refuses to pass a sample of the wrong size', () => {
    assert.notDeepEqual(
      shuffleFailures(shuffleStatistics(dealStreamTape, 100)),
      [],
    )
  })

  it('finds the streams unrelated', () => {
    assert.deepEqual(independenceFailures().failures, [])
  })
})

describe('generation checks', () => {
  it('reports a missing phase, expiry and event', () => {
    const gaps = coverageGaps([])
    for (const gap of [
      'phase turn_vote',
      'deadline in endgame_idle',
      'event VOTE_RESOLVED:random',
    ]) {
      assert.ok(gaps.includes(gap), gap)
    }
  })

  it('notices differing and missing files', () => {
    const left = mkdtempSync(join(work, 'left-'))
    const right = mkdtempSync(join(work, 'right-'))
    assert.notDeepEqual(directoryDifferences(left, right), [])
    writeFileSync(join(left, 'a'), '1')
    assert.deepEqual(directoryDifferences(left, right), ['file lists differ'])
    writeFileSync(join(right, 'a'), '2')
    assert.deepEqual(directoryDifferences(left, right), ['a'])
    writeFileSync(join(right, 'a'), '1')
    assert.deepEqual(directoryDifferences(left, right), [])
  })
})

describe('dataset checks', () => {
  const games = sampleGames(
    TEST_SEED,
    resolveConfig({
      corpus: 'eval',
      games: 6,
      idlePerMille: 100,
      transitionLimit: 300,
    }),
    collectVersions(),
  )

  it('finds no leak, and compares real alternative deals', () => {
    const report = auditGames(games, TEST_SEED, 5)
    assert.deepEqual(report.failures, [])
    assert.ok(report.swapsAccepted >= 10, `${report.swapsAccepted} swaps`)
  })

  it('catches every planted leak', () => {
    assert.ok(Object.keys(PLANTED_LEAKS).length >= 10)
    assert.deepEqual(missedLeaks(games, TEST_SEED), [])
  })

  it('rejects unknown and missing fields and versions', () => {
    const { failures, detail } = schemaFailures(games[0])
    assert.deepEqual(failures, [])
    assert.ok(detail.faults > 200)
  })

  it('keeps splits apart and in proportion', () => {
    assert.deepEqual(splitFailures(games).failures, [])
  })
})
