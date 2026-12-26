import { readJson } from './json.ts'
import { evalPath } from './paths.ts'
import type { CaseOutcome } from '../types.ts'

export type CoverageEntry = {
  readonly id: string
  readonly fixtures: readonly string[]
  readonly generated: readonly string[]
  readonly match: readonly string[]
  readonly scope?: 'in-scope' | 'out-of-scope' | 'unspecified'
}

export type CoverageMatrix = {
  readonly schemaVersion: 1
  readonly rulesetVersion: string
  readonly entries: readonly CoverageEntry[]
}

export type CoverageResult = {
  readonly id: string
  readonly scope: 'in-scope' | 'out-of-scope' | 'unspecified'
  readonly fixtures: readonly string[]
  readonly generated: readonly string[]
  readonly documented: readonly string[]
  readonly planned: readonly string[]
  readonly executed: readonly {
    readonly id: string
    readonly status: CaseOutcome['status']
  }[]
  readonly passed: readonly string[]
  readonly failed: readonly string[]
  readonly unexecuted: readonly string[]
  readonly intentionallyExcluded: readonly string[]
  readonly missing: readonly string[]
  readonly stale: readonly string[]
  readonly complete: boolean
}

export function patternMatches(id: string, pattern: string): boolean {
  if (!pattern.includes('*')) return id === pattern
  const escaped = pattern
    .replace(/[.+?^${}()|[\]\\]/g, '\\$&')
    .replace(/\*/g, '.*')
  return new RegExp(`^${escaped}$`).test(id)
}

function matches(id: string, patterns: readonly string[]): boolean {
  return patterns.some((pattern) => patternMatches(id, pattern))
}

export function loadCoverageMatrix(): CoverageMatrix {
  return readJson(evalPath('coverage-matrix.json')) as CoverageMatrix
}

export function findDuplicateIds(ids: readonly string[]): string[] {
  const seen = new Set<string>()
  const duplicates: string[] = []
  for (const id of ids) {
    if (seen.has(id)) duplicates.push(id)
    seen.add(id)
  }
  return duplicates
}

export function resolveCoverage(
  outcomes: readonly CaseOutcome[],
  fixtureIds: readonly string[],
  generatedIds: readonly string[],
  options: {
    readonly filtered?: boolean
    readonly interrupted?: boolean
    readonly excludedIds?: readonly string[]
  } = {},
): CoverageResult[] {
  const excluded = new Set(options.excludedIds ?? [])
  const matrix = loadCoverageMatrix()
  const executed = new Map(outcomes.map((outcome) => [outcome.id, outcome]))
  const known = new Set([...fixtureIds, ...generatedIds, ...executed.keys()])
  return matrix.entries.map((entry) => {
    const scope = entry.scope ?? 'in-scope'
    const declared = [...entry.fixtures, ...entry.generated]
    const matched = [
      ...fixtureIds.filter((id) => matches(id, entry.match)),
      ...generatedIds.filter((id) => matches(id, entry.match)),
      ...outcomes
        .map((outcome) => outcome.id)
        .filter((id) => matches(id, entry.match)),
    ]
    const planned = [...new Set([...declared, ...matched])]
    const executedRows = planned
      .filter((id) => executed.has(id))
      .map((id) => ({
        id,
        status: executed.get(id)?.status ?? 'unexecuted',
      }))
    const passed = executedRows
      .filter((row) => row.status === 'passed')
      .map((row) => row.id)
    const failed = executedRows
      .filter((row) => row.status === 'failed')
      .map((row) => row.id)
    const pending = planned.filter((id) => !executed.has(id))
    const intentionallyExcluded = pending.filter((id) => excluded.has(id))
    const unexecuted = pending.filter((id) => !excluded.has(id))
    const staleDeclared = declared.filter(
      (id) => !known.has(id) && !id.includes('*'),
    )
    const stalePatterns =
      options.filtered || options.interrupted
        ? []
        : entry.match.filter(
            (pattern) =>
              ![...known].some((id) => patternMatches(id, pattern)) &&
              !declared.includes(pattern),
          )
    const stale = [...staleDeclared, ...stalePatterns]
    const missing = declared.filter((id) => !id.includes('*') && !known.has(id))
    const complete =
      scope !== 'in-scope'
        ? true
        : !options.filtered &&
          !options.interrupted &&
          unexecuted.length === 0 &&
          failed.length === 0 &&
          stale.length === 0 &&
          planned.length > 0
    return {
      id: entry.id,
      scope,
      fixtures: entry.fixtures,
      generated: entry.generated,
      documented: declared,
      planned,
      executed: executedRows,
      passed,
      failed,
      unexecuted,
      intentionallyExcluded,
      missing,
      stale,
      complete,
    }
  })
}
