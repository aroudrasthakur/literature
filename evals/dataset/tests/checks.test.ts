/** The checks must pass on good input and fail on a planted fault. */
import assert from 'node:assert/strict'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { after, describe, it } from 'node:test'
import {
  collectVersions,
  everyPhase,
  POLICIES,
  resolveConfig,
} from '@literature/simulator'
import {
  coverageGaps,
  directoryDifferences,
  isolationCheck,
  turnGaps,
} from '../checks/generation.ts'
import { auditGames, sampleGames } from '../checks/isolation.ts'
import { missedLeaks, PLANTED_LEAKS } from '../checks/leaks.ts'
import { playDeals, reportOf, wilson } from '../checks/strength.ts'
import { schemaFailures, splitFailures } from '../checks/tables.ts'
import { permutationZ, timingReport } from '../checks/timing.ts'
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
    for (const gap of [
      'disposition OVERRUN',
      'cause mixed',
      'result endgame_set_locked',
    ]) {
      assert.ok(turnGaps([]).includes(gap), gap)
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
  const config = resolveConfig({
    corpus: 'eval',
    games: 6,
    rosterMix: [
      { weight: 1, seats: ['random-legal'] },
      { weight: 1, seats: Object.keys(POLICIES) },
    ],
    waitPerMille: everyPhase(100),
    transitionLimit: 300,
  })
  const games = sampleGames(TEST_SEED, config, collectVersions())

  it('finds no leak, and compares real alternative deals', () => {
    const report = auditGames(games, TEST_SEED, 5)
    assert.deepEqual(report.failures, [])
    assert.ok(report.swapsAccepted >= 50, `${report.swapsAccepted} swaps`)
    for (const phase of ['question', 'set_selection', 'assignment']) {
      assert.ok(report.acceptedByPhase[phase] > 0, phase)
    }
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

  it('finds every decision explained by its authorized input', () => {
    const { decisions, failures } = isolationCheck(
      TEST_SEED,
      resolveConfig({ corpus: 'eval', games: 5 }),
    )
    assert.deepEqual(failures, [])
    assert.ok(decisions > 300)
  })

  it('accepts honest thinking times and catches dependent ones', () => {
    const honest = timingReport(games, TEST_SEED, config)
    assert.deepEqual(honest.failures, [])
    assert.ok(honest.recomputed > 500 && honest.tests > 5)
    // Slower with more sets in hand, and quicker before a winning result.
    const planted = {
      'the sets held': (sets: number) => sets * 1500,
      'the final result': (won: number) => won * -3000,
    }
    for (const [name, extra] of Object.entries(planted)) {
      const { failures } = timingReport(
        games,
        TEST_SEED,
        config,
        (delay, traits) => delay + extra(traits[name]),
      )
      assert.ok(
        failures.some((failure) => failure.includes(name)),
        name,
      )
    }
    // Times drawn from another stream do not follow from the public facts.
    const other = timingReport(games, 'f'.repeat(64), config)
    assert.ok(other.failures.some((line) => line.includes('public facts')))
  })
})

describe('policy strength', () => {
  it('gives the interval of a known example', () => {
    // 50 of 100: the Wilson interval is 0.4038 to 0.5962.
    const { low, high } = wilson(0.5, 100)
    assert.ok(Math.abs(low - 0.4038) < 1e-3 && Math.abs(high - 0.5962) < 1e-3)
    assert.ok(wilson(1, 20).low > 0.8 && wilson(1, 20).high <= 1.000001)
    assert.ok(Math.abs(permutationZ([1, 2, 3, 4], [1, 2, 3, 4]) - 1.732) < 1e-3)
  })

  it('gives identical policies exactly half of every deal', () => {
    const results = playDeals({
      masterSeed: TEST_SEED,
      config: resolveConfig({ corpus: 'eval' }),
      policies: ['heuristic-balanced', 'heuristic-balanced'],
      deals: 4,
      dealIndices: [0, 1, 2, 3],
    })
    // The same game is played twice, and each side wins it once.
    assert.ok(results.every(({ wins }) => wins === 1))
    const report = reportOf(['a', 'a'], results)
    assert.equal(report.winRate, 0.5)
    assert.equal(report.meanSetDifference, 0)
    assert.ok(report.low < 0.5 && report.high > 0.5)
  })
})
