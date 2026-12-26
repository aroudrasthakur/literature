import { readJson } from './json.ts'
import { evalPath } from './paths.ts'
import type { CaseOutcome } from '../types.ts'

export type CoverageEntry = {
  readonly id: string
  readonly fixtures: readonly string[]
  readonly generated: readonly string[]
  readonly match: readonly string[]
}

export type CoverageMatrix = {
  readonly schemaVersion: 1
  readonly rulesetVersion: string
  readonly entries: readonly CoverageEntry[]
}

export type CoverageResult = {
  readonly id: string
  readonly fixtures: readonly string[]
  readonly generated: readonly string[]
  readonly executed: readonly {
    readonly id: string
    readonly status: CaseOutcome['status']
  }[]
  readonly missing: readonly string[]
}

function matches(id: string, patterns: readonly string[]): boolean {
  return patterns.some((pattern) =>
    pattern.endsWith('*')
      ? id.startsWith(pattern.slice(0, -1))
      : id === pattern,
  )
}

export function loadCoverageMatrix(): CoverageMatrix {
  return readJson(evalPath('coverage-matrix.json')) as CoverageMatrix
}

export function resolveCoverage(
  outcomes: readonly CaseOutcome[],
  fixtureIds: readonly string[],
  generatedIds: readonly string[],
): CoverageResult[] {
  const matrix = loadCoverageMatrix()
  const executed = new Map(outcomes.map((outcome) => [outcome.id, outcome]))
  return matrix.entries.map((entry) => {
    const declared = [...entry.fixtures, ...entry.generated]
    const matched = [
      ...fixtureIds.filter((id) => matches(id, entry.match)),
      ...generatedIds.filter((id) => matches(id, entry.match)),
      ...outcomes
        .map((outcome) => outcome.id)
        .filter((id) => matches(id, entry.match)),
    ]
    const ids = [...new Set([...declared, ...matched])]
    const executedRows = ids
      .filter((id) => executed.has(id))
      .map((id) => ({
        id,
        status: executed.get(id)?.status ?? 'unexecuted',
      }))
    const missing = ids.filter(
      (id) =>
        !executed.has(id) &&
        (fixtureIds.includes(id) || generatedIds.includes(id)),
    )
    return {
      id: entry.id,
      fixtures: entry.fixtures,
      generated: entry.generated,
      executed: executedRows,
      missing,
    }
  })
}
