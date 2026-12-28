import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  censoringBounds,
  estimateClusteredComparison,
  isPolicyTarget,
  PRACTICAL_MARGIN,
  studentTCritical,
  zeroVarianceFloor,
} from '../src/scenarios/stats.ts'
import type { PairedReplicate } from '../src/scenarios/stats.ts'

function pairs(
  worlds: readonly (readonly (number | null)[])[],
): PairedReplicate[] {
  return worlds.flatMap((replicates, worldIndex) =>
    replicates.map((difference, replicate) => ({
      worldIndex,
      replicate,
      difference,
    })),
  )
}

describe('clustered paired estimator', () => {
  it('matches an independent Student-t critical value', () => {
    assert.ok(Math.abs(studentTCritical(10, 0.05) - 2.228) < 0.01)
    assert.ok(Math.abs(studentTCritical(30, 0.05) - 2.042) < 0.01)
  })

  it('weights worlds equally and does not treat replicates as extra worlds', () => {
    const estimate = estimateClusteredComparison({
      worlds: 2,
      replicates: 4,
      candidateCount: 1,
      pairs: pairs([
        [1, 1, 1, 1],
        [-1, -1, 0, 0],
      ]),
    })
    assert.equal(estimate.meanDifference, 0.25)
    assert.equal(estimate.pairedFinished, 8)
    const worldMeans = [1, -0.5]
    assert.equal((worldMeans[0] + worldMeans[1]) / 2, estimate.meanDifference)
  })

  it('does not treat identical replicates as certainty', () => {
    const estimate = estimateClusteredComparison({
      worlds: 4,
      replicates: 4,
      candidateCount: 1,
      pairs: pairs([
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
      ]),
    })
    assert.equal(estimate.meanDifference, 0)
    assert.ok(estimate.interval)
    assert.ok(estimate.interval[0] < 0)
    assert.ok(estimate.interval[1] > 0)
    assert.ok((estimate.standardError ?? 0) > 0)
    assert.equal(estimate.classification, 'ambiguous')
    assert.equal(zeroVarianceFloor(4), 0.2)
  })

  it('uses Bonferroni when several candidates are compared', () => {
    const sample = pairs([
      [1, 1, 1, 1],
      [1, 1, 1, 1],
      [1, 0, 1, 1],
      [1, 1, 1, 0],
    ])
    const one = estimateClusteredComparison({
      worlds: 4,
      replicates: 4,
      candidateCount: 1,
      pairs: sample,
    })
    const many = estimateClusteredComparison({
      worlds: 4,
      replicates: 4,
      candidateCount: 4,
      pairs: sample,
    })
    assert.ok(one.interval && many.interval)
    assert.ok(
      many.interval[1] - many.interval[0] > one.interval[1] - one.interval[0],
    )
  })

  it('keeps unsupported classifications out of policy targets', () => {
    assert.equal(isPolicyTarget('supported', 'information_set'), true)
    assert.equal(isPolicyTarget('harmful', 'information_set'), true)
    assert.equal(isPolicyTarget('ambiguous', 'information_set'), false)
    assert.equal(isPolicyTarget('inconclusive', 'information_set'), false)
    assert.equal(isPolicyTarget('supported', 'actual_state'), false)
  })
})

describe('censoring bounds known answers', () => {
  it('matches independently constructed world-equal bounds', () => {
    const sample = pairs([
      [1, 1, null, null],
      [0, 0, 0, 0],
    ])
    const bounds = censoringBounds(sample, 2)
    // World 0: finished sum 2, two truncated, R=4 => [0, 1]
    // World 1: finished sum 0, none truncated => [0, 0]
    // Equal world weights => [0, 0.5]
    assert.deepEqual(bounds, [0, 0.5])
  })

  it('recovers the finished mean when nothing is truncated', () => {
    const sample = pairs([
      [1, -1],
      [0, 0],
    ])
    assert.deepEqual(censoringBounds(sample, 2), [0, 0])
  })

  it('weights truncated worlds equally rather than by finished pairs', () => {
    const sample = pairs([
      [1, null, null, null],
      [0, 0, 0, 0],
      [-1, -1, null, null],
    ])
    // World 0: finished sum 1, three truncated, R=4 => [-0.5, 1]
    // World 1: finished sum 0 => [0, 0]
    // World 2: finished sum -2, two truncated => [-1, 0]
    // Equal weights: [-0.5, 1/3]
    const bounds = censoringBounds(sample, 3)
    assert.ok(bounds)
    assert.ok(Math.abs(bounds[0] + 0.5) < 1e-12)
    assert.ok(Math.abs(bounds[1] - 1 / 3) < 1e-12)
  })

  it('classifies from conservative bounds when some pairs are truncated', () => {
    const harmful = estimateClusteredComparison({
      worlds: 4,
      replicates: 4,
      candidateCount: 1,
      pairs: pairs([
        [-1, -1, -1, -1],
        [-1, -1, -1, -1],
        [-1, -1, -1, -1],
        [-1, -1, -1, null],
      ]),
    })
    assert.equal(harmful.truncatedPairs, 1)
    assert.ok(harmful.conservativeInterval)
    // Independent censoring: three worlds at -1, one world with 3 losses and
    // one truncated pair => upper ( -3 + 1 ) / 4 = -0.5; world-equal upper
    // (-1-1-1-0.5)/4 = -0.875. Continuation uncertainty then widens that bound.
    const censorOnly = censoringBounds(
      pairs([
        [-1, -1, -1, -1],
        [-1, -1, -1, -1],
        [-1, -1, -1, -1],
        [-1, -1, -1, null],
      ]),
      4,
    )
    assert.deepEqual(censorOnly, [-1, -0.875])
    assert.ok(harmful.conservativeInterval[1] > (censorOnly?.[1] ?? 0))
    assert.ok(harmful.conservativeInterval[1] < -PRACTICAL_MARGIN)
    assert.equal(harmful.classification, 'harmful')

    const wide = estimateClusteredComparison({
      worlds: 4,
      replicates: 4,
      candidateCount: 1,
      pairs: pairs([
        [1, 1, null, null],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [1, 0, null, null],
      ]),
    })
    assert.equal(wide.classification, 'inconclusive')
    assert.equal(wide.reason, 'truncation prevents a reliable comparison')
  })

  it('marks a comparison with too few finished pairs inconclusive', () => {
    const estimate = estimateClusteredComparison({
      worlds: 1,
      replicates: 4,
      candidateCount: 1,
      pairs: pairs([[1, 1, 1, 1]]),
    })
    assert.equal(estimate.classification, 'inconclusive')
    assert.equal(estimate.reason, 'too few finished paired continuations')
  })
})
