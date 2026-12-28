/**
 * Clustered paired estimator for restricted counterfactual evaluation.
 *
 * Worlds are equally weighted. Continuation replicates on the same world are
 * not extra ownership samples. Exhaustive enumeration removes deal-sampling
 * uncertainty; remaining uncertainty is continuation noise and censoring.
 *
 * Identical replicate outcomes do not identify a zero continuation variance.
 *
 * Win-probability differences lie in [-1, 1]. The Student-t interval is
 * computed first. Reported bounds are then intersected with that support.
 * Invalid inputs are rejected; they are not repaired by clipping.
 *
 * Zero observed replicate variance uses the floor 1/(R+1). That floor is a
 * conservative stand-in for unidentified continuation noise. It is not a
 * calibrated coverage guarantee.
 */
export const ESTIMATOR_VERSION = 'clustered-paired/1'
export const PRACTICAL_MARGIN = 0.02
export const MIN_FINISHED_PAIRS = 8
export const TRUNCATION_LIMIT = 0.2
export const OUTCOME_SUPPORT = [-1, 1] as const

export type ComparisonClass =
  'supported' | 'harmful' | 'ambiguous' | 'inconclusive'

export interface PairedReplicate {
  readonly worldIndex: number
  readonly replicate: number
  readonly difference: number | null
}

export interface ClusteredEstimate {
  readonly estimatorVersion: typeof ESTIMATOR_VERSION
  readonly worlds: number
  readonly replicates: number
  readonly pairedFinished: number
  readonly truncatedPairs: number
  readonly meanDifference: number | null
  readonly interval: readonly [number, number] | null
  readonly conservativeInterval: readonly [number, number] | null
  readonly statisticalInterval: readonly [number, number] | null
  readonly statisticalConservativeInterval: readonly [number, number] | null
  readonly standardError: number | null
  readonly degreesOfFreedom: number | null
  readonly classification: ComparisonClass
  readonly reason: string | null
}

function mean(values: readonly number[]): number {
  return values.reduce((sum, value) => sum + value, 0) / values.length
}

function sampleVariance(values: readonly number[]): number {
  if (values.length < 2) return 1
  const average = mean(values)
  return (
    values.reduce((sum, value) => sum + (value - average) ** 2, 0) /
    (values.length - 1)
  )
}

/** Floor used when every finished replicate on a world agrees. */
export function zeroVarianceFloor(replicates: number): number {
  return 1 / (Math.max(1, replicates) + 1)
}

function logGamma(value: number): number {
  const coefficients = [
    76.180091729471, -86.505320329417, 24.014098240831, -1.23173957245,
    0.00120865097387, -0.000005395239385,
  ]
  const x = value
  let y = value
  let tmp = x + 5.5
  tmp -= (x + 0.5) * Math.log(tmp)
  let series = 1.000000000190015
  for (const coefficient of coefficients) {
    y += 1
    series += coefficient / y
  }
  return -tmp + Math.log((2.506628274631 * series) / x)
}

function continuedBeta(a: number, b: number, x: number): number {
  const max = 200
  const epsilon = 3e-12
  const qab = a + b
  const qap = a + 1
  const qam = a - 1
  let c = 1
  let d = 1 - (qab * x) / qap
  if (Math.abs(d) < 1e-30) d = 1e-30
  d = 1 / d
  let h = d
  for (let m = 1; m <= max; m += 1) {
    const m2 = 2 * m
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2))
    d = 1 + aa * d
    if (Math.abs(d) < 1e-30) d = 1e-30
    c = 1 + aa / c
    if (Math.abs(c) < 1e-30) c = 1e-30
    d = 1 / d
    h *= d * c
    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2))
    d = 1 + aa * d
    if (Math.abs(d) < 1e-30) d = 1e-30
    c = 1 + aa / c
    if (Math.abs(c) < 1e-30) c = 1e-30
    d = 1 / d
    const delta = d * c
    h *= delta
    if (Math.abs(delta - 1) < epsilon) break
  }
  return h
}

function regularizedBeta(x: number, a: number, b: number): number {
  if (x <= 0) return 0
  if (x >= 1) return 1
  const logTerm =
    logGamma(a + b) -
    logGamma(a) -
    logGamma(b) +
    a * Math.log(x) +
    b * Math.log(1 - x)
  const term = Math.exp(logTerm)
  if (x < (a + 1) / (a + b + 2)) {
    return (term * continuedBeta(a, b, x)) / a
  }
  return 1 - (term * continuedBeta(b, a, 1 - x)) / b
}

function studentTCdf(t: number, df: number): number {
  const x = df / (df + t * t)
  const tail = 0.5 * regularizedBeta(x, df / 2, 0.5)
  return t >= 0 ? 1 - tail : tail
}

/** Two-sided Student-t critical value. */
export function studentTCritical(df: number, alpha: number): number {
  if (!(df > 0) || !(alpha > 0) || alpha >= 1) {
    throw new Error('Student-t critical value needs df > 0 and 0 < alpha < 1')
  }
  const target = 1 - alpha / 2
  let low = 0
  let high = 1
  while (studentTCdf(high, df) < target && high < 1e6) high *= 2
  for (let step = 0; step < 80; step += 1) {
    const mid = (low + high) / 2
    if (studentTCdf(mid, df) < target) low = mid
    else high = mid
  }
  return (low + high) / 2
}

function worldsOf(
  pairs: readonly PairedReplicate[],
  worlds: number,
): PairedReplicate[][] {
  const grouped = Array.from({ length: worlds }, () => [] as PairedReplicate[])
  for (const pair of pairs) {
    if (pair.worldIndex < 0 || pair.worldIndex >= worlds) {
      throw new Error('paired replicate refers to an unknown world')
    }
    grouped[pair.worldIndex].push(pair)
  }
  return grouped
}

export function censoringBounds(
  pairs: readonly PairedReplicate[],
  worlds: number,
): readonly [number, number] | null {
  if (worlds <= 0) return null
  const grouped = worldsOf(pairs, worlds)
  let lower = 0
  let upper = 0
  for (const world of grouped) {
    if (world.length === 0) return null
    const finished = world.flatMap((pair) =>
      pair.difference === null ? [] : [pair.difference],
    )
    const truncated = world.length - finished.length
    const sum = finished.reduce((total, value) => total + value, 0)
    lower += (sum - truncated) / world.length
    upper += (sum + truncated) / world.length
  }
  return [lower / worlds, upper / worlds]
}

function rejectEstimate(detail: string): never {
  throw new Error(`clustered-paired/1: ${detail}`)
}

function finiteNumber(value: number, label: string): number {
  if (!Number.isFinite(value)) rejectEstimate(`${label} is not finite`)
  return value
}

function validateEstimateInput(input: {
  readonly worlds: number
  readonly replicates: number
  readonly pairs: readonly PairedReplicate[]
  readonly candidateCount: number
  readonly margin?: number
}): void {
  if (!Number.isInteger(input.worlds) || input.worlds < 0) {
    rejectEstimate('worlds must be a nonnegative integer')
  }
  if (!Number.isInteger(input.replicates) || input.replicates < 0) {
    rejectEstimate('replicates must be a nonnegative integer')
  }
  if (!Number.isInteger(input.candidateCount) || input.candidateCount < 1) {
    rejectEstimate('candidateCount must be a positive integer')
  }
  if (input.margin !== undefined) {
    finiteNumber(input.margin, 'margin')
    if (input.margin < 0 || input.margin > 1) {
      rejectEstimate('margin must lie in [0, 1]')
    }
  }
  for (const pair of input.pairs) {
    if (
      !Number.isInteger(pair.worldIndex) ||
      !Number.isInteger(pair.replicate)
    ) {
      rejectEstimate('paired replicate indices must be integers')
    }
    if (pair.difference === null) continue
    finiteNumber(pair.difference, 'paired difference')
    if (pair.difference < -1 || pair.difference > 1) {
      rejectEstimate('paired difference is outside [-1, 1]')
    }
  }
}

/** Intersect a validated interval with the outcome support. */
export function supportInterval(
  interval: readonly [number, number],
): readonly [number, number] {
  const low = finiteNumber(interval[0], 'interval lower bound')
  const high = finiteNumber(interval[1], 'interval upper bound')
  if (low > high) rejectEstimate('interval bounds are reversed')
  return [Math.max(OUTCOME_SUPPORT[0], low), Math.min(OUTCOME_SUPPORT[1], high)]
}

function checkedMean(value: number | null): number | null {
  if (value === null) return null
  finiteNumber(value, 'mean difference')
  if (value < -1 - 1e-12 || value > 1 + 1e-12) {
    rejectEstimate('mean difference is outside [-1, 1]')
  }
  return Math.min(1, Math.max(-1, value))
}

export function estimateClusteredComparison(input: {
  readonly worlds: number
  readonly replicates: number
  readonly pairs: readonly PairedReplicate[]
  readonly candidateCount: number
  readonly margin?: number
}): ClusteredEstimate {
  validateEstimateInput(input)
  const margin = input.margin ?? PRACTICAL_MARGIN
  const empty = (
    classification: ComparisonClass,
    reason: string,
    extras: Partial<ClusteredEstimate> = {},
  ): ClusteredEstimate => ({
    estimatorVersion: ESTIMATOR_VERSION,
    worlds: input.worlds,
    replicates: input.replicates,
    pairedFinished: extras.pairedFinished ?? 0,
    truncatedPairs: extras.truncatedPairs ?? 0,
    meanDifference: extras.meanDifference ?? null,
    interval: extras.interval ?? null,
    conservativeInterval: extras.conservativeInterval ?? null,
    statisticalInterval: extras.statisticalInterval ?? null,
    statisticalConservativeInterval:
      extras.statisticalConservativeInterval ?? null,
    standardError: extras.standardError ?? null,
    degreesOfFreedom: extras.degreesOfFreedom ?? null,
    classification,
    reason,
  })

  if (input.worlds <= 0 || input.pairs.length === 0) {
    return empty('inconclusive', 'no paired continuations')
  }

  const grouped = worldsOf(input.pairs, input.worlds)
  const worldMeans: number[] = []
  let pairedFinished = 0
  let truncatedPairs = 0
  let varianceSum = 0
  let degrees = 0
  for (const world of grouped) {
    const finished = world.flatMap((pair) =>
      pair.difference === null ? [] : [pair.difference],
    )
    truncatedPairs += world.length - finished.length
    pairedFinished += finished.length
    if (finished.length === 0) continue
    const worldMean = mean(finished)
    worldMeans.push(worldMean)
    const observed = sampleVariance(finished)
    const variance =
      finished.length < 2
        ? 1
        : observed === 0
          ? zeroVarianceFloor(finished.length)
          : observed
    varianceSum += variance / finished.length
    degrees += Math.max(0, finished.length - 1)
  }

  const truncationRate = truncatedPairs / Math.max(1, input.pairs.length)
  const rawBounds = censoringBounds(input.pairs, input.worlds)
  const bounds = rawBounds ? supportInterval(rawBounds) : null
  const meanDifference = checkedMean(
    worldMeans.length === 0 ? null : mean(worldMeans),
  )

  if (pairedFinished < MIN_FINISHED_PAIRS) {
    return empty('inconclusive', 'too few finished paired continuations', {
      pairedFinished,
      truncatedPairs,
      meanDifference,
      conservativeInterval: bounds,
    })
  }
  if (truncationRate > TRUNCATION_LIMIT || !bounds) {
    return empty('inconclusive', 'truncation prevents a reliable comparison', {
      pairedFinished,
      truncatedPairs,
      meanDifference,
      conservativeInterval: bounds,
    })
  }

  if (truncatedPairs > 0) {
    if (worldMeans.length !== input.worlds || degrees < 1 || !bounds) {
      return empty('inconclusive', 'too few finished paired continuations', {
        pairedFinished,
        truncatedPairs,
        meanDifference,
        conservativeInterval: bounds,
      })
    }
    const standardError = Math.sqrt(varianceSum) / input.worlds
    const alpha = 0.05 / Math.max(1, input.candidateCount)
    const critical = studentTCritical(degrees, alpha)
    const half = critical * standardError
    const statisticalConservativeInterval: readonly [number, number] = [
      bounds[0] - half,
      bounds[1] + half,
    ]
    const conservativeInterval = supportInterval(
      statisticalConservativeInterval,
    )
    let classification: ComparisonClass = 'ambiguous'
    if (conservativeInterval[0] > margin) classification = 'supported'
    else if (conservativeInterval[1] < -margin) classification = 'harmful'
    return {
      estimatorVersion: ESTIMATOR_VERSION,
      worlds: input.worlds,
      replicates: input.replicates,
      pairedFinished,
      truncatedPairs,
      meanDifference,
      interval: null,
      conservativeInterval,
      statisticalInterval: null,
      statisticalConservativeInterval,
      standardError,
      degreesOfFreedom: degrees,
      classification,
      reason: null,
    }
  }

  if (worldMeans.length !== input.worlds || degrees < 1) {
    return empty('inconclusive', 'too few finished paired continuations', {
      pairedFinished,
      truncatedPairs,
      meanDifference,
      conservativeInterval: bounds,
    })
  }

  const standardError = Math.sqrt(varianceSum) / input.worlds
  const alpha = 0.05 / Math.max(1, input.candidateCount)
  const critical = studentTCritical(degrees, alpha)
  const half = critical * standardError
  const statisticalInterval: readonly [number, number] = [
    (meanDifference ?? 0) - half,
    (meanDifference ?? 0) + half,
  ]
  const interval = supportInterval(statisticalInterval)
  let classification: ComparisonClass = 'ambiguous'
  if (interval[0] > margin) classification = 'supported'
  else if (interval[1] < -margin) classification = 'harmful'
  return {
    estimatorVersion: ESTIMATOR_VERSION,
    worlds: input.worlds,
    replicates: input.replicates,
    pairedFinished,
    truncatedPairs,
    meanDifference,
    interval,
    conservativeInterval: bounds,
    statisticalInterval,
    statisticalConservativeInterval: bounds,
    standardError,
    degreesOfFreedom: degrees,
    classification,
    reason: null,
  }
}

/** Policy targets may use only supported or harmful information-set labels. */
export function isPolicyTarget(
  classification: ComparisonClass,
  conditioning: 'information_set' | 'actual_state',
): boolean {
  return (
    conditioning === 'information_set' &&
    (classification === 'supported' || classification === 'harmful')
  )
}
