import { existsSync, readFileSync } from 'node:fs'
import type { EvalOptions, FailureRecord } from '../types.ts'

export function optionsFromFailureFile(
  path: string,
  base: EvalOptions = {},
): EvalOptions {
  if (!existsSync(path)) {
    throw new Error(`replay failure file not found: ${path}`)
  }
  const recorded = JSON.parse(readFileSync(path, 'utf8')) as
    FailureRecord | FailureRecord[] | { failures?: FailureRecord[] }
  const failure = Array.isArray(recorded)
    ? recorded[0]
    : 'failures' in recorded && Array.isArray(recorded.failures)
      ? recorded.failures[0]
      : (recorded as FailureRecord)
  if (!failure?.scenarioId) {
    throw new Error('replay failure file does not contain a scenarioId')
  }
  const next: {
    -readonly [K in keyof EvalOptions]: EvalOptions[K]
  } = { ...base }
  if (failure.profile) {
    next.profile = failure.profile as EvalOptions['profile']
  }
  if (failure.scenarioId.startsWith('SIM-')) {
    const seed = Number(failure.scenarioId.slice(4))
    next.seed = Number.isInteger(seed) ? seed : (failure.seed ?? base.seed)
    next.games = 1
    next.scenarioId = failure.scenarioId
  } else {
    next.scenarioId = failure.scenarioId
    if (failure.seed !== null && failure.seed !== undefined) {
      next.seed = failure.seed
    }
  }
  if (failure.propertySeed !== undefined) {
    next.seed = failure.seed ?? next.seed
  }
  if (
    failure.actual &&
    typeof failure.actual === 'object' &&
    failure.actual !== null &&
    'propertyCases' in failure.actual &&
    typeof (failure.actual as { propertyCases: unknown }).propertyCases ===
      'number'
  ) {
    next.propertyCases = (
      failure.actual as { propertyCases: number }
    ).propertyCases
  }
  return next
}
