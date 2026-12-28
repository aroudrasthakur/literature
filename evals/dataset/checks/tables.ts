/** Schema strictness and split isolation. */
import {
  dealFingerprint,
  relatedDealKey,
  sha256Hex,
  splitConflicts,
  splitOf,
  TABLE_NAMES,
  TABLES,
} from '@literature/simulator'
import type { Game } from './isolation.ts'

type Path = readonly (string | number)[]

/** Every object inside a row, by path. */
function objectPaths(value: unknown, path: Path = []): Path[] {
  if (typeof value !== 'object' || value === null) return []
  const inner = Object.entries(value).flatMap(([key, content]) =>
    objectPaths(content, [...path, Array.isArray(value) ? Number(key) : key]),
  )
  return Array.isArray(value) ? inner : [path, ...inner]
}

function changedAt(
  row: unknown,
  path: Path,
  change: (target: Record<string, unknown>) => void,
): unknown {
  const copy = structuredClone(row)
  let target = copy as Record<string | number, unknown>
  for (const key of path) target = target[key] as typeof target
  change(target)
  return copy
}

/** Adds and removes fields at every level of one row of each kind. */
export function schemaFailures({ replay, tables }: Game) {
  const failures: string[] = []
  const all = { replays: [replay], ...tables }
  let faults = 0
  for (const table of TABLE_NAMES) {
    const { check } = TABLES[table]
    // One row of each kind is enough: rows of a kind share their shape.
    const kinds = new Map<string, unknown>()
    for (const row of all[table]) {
      const { event, action, legalActions } = row as unknown as Record<
        string,
        { kind?: string; type?: string } | undefined
      >
      kinds.set(`${event?.kind}/${action?.type}/${legalActions?.kind}`, row)
    }
    for (const row of kinds.values()) {
      const accepts = (candidate: unknown): boolean => {
        try {
          check(candidate, table)
          return true
        } catch {
          return false
        }
      }
      if (!accepts(row)) failures.push(`${table}: a valid row is rejected`)
      const reject = (name: string, candidate: unknown) => {
        faults += 1
        if (accepts(candidate)) failures.push(`${table}: accepts ${name}`)
      }
      for (const version of ['literature-dataset/1', 1, undefined]) {
        reject(
          `version ${version}`,
          changedAt(row, [], (target) => (target.schemaVersion = version)),
        )
      }
      // Long lists repeat the same shape, so only their start is used.
      const paths = objectPaths(row).filter((path) =>
        path.every((key) => typeof key === 'string' || key < 3),
      )
      for (const path of paths) {
        const name = path.join('.') || 'the row'
        reject(
          `an unknown field in ${name}`,
          changedAt(row, path, (target) => (target.unexpected = 0)),
        )
        reject(
          `a missing field in ${name}`,
          changedAt(row, path, (target) => {
            const fields = Object.keys(target)
            delete target[fields[fields.length - 1]]
          }),
        )
      }
    }
  }
  return { failures: [...new Set(failures)], detail: { faults } }
}

const GROUPS = 100_000

export function splitFailures(games: readonly Game[]) {
  const failures: string[] = []
  const counts = { train: 0, validation: 0, test: 0 }
  for (let index = 0; index < GROUPS; index += 1) {
    counts[splitOf(sha256Hex(`group ${index}`).slice(0, 32), 'salt')] += 1
  }
  for (const [split, share] of [
    ['train', 0.8],
    ['validation', 0.1],
    ['test', 0.1],
  ] as const) {
    // Five standard deviations.
    const allowed = 5 * Math.sqrt(GROUPS * share * (1 - share))
    if (Math.abs(counts[split] - GROUPS * share) > allowed) {
      failures.push(`${split} holds ${counts[split]} of ${GROUPS} groups`)
    }
  }

  const deals = games.map(({ replay, tables }) => {
    const { dealGroupId, split } = tables.games[0]
    return {
      gameId: replay.gameId,
      dealGroupId,
      split,
      owners: tables.labels[0].owners,
    }
  })
  const entries = deals.map(({ gameId, dealGroupId, split, owners }) => {
    const numbers = owners.map(Number)
    return {
      gameId,
      dealGroupId,
      split,
      fingerprint: dealFingerprint(numbers),
      relatedDealKey: relatedDealKey(numbers),
    }
  })
  failures.push(...splitConflicts(entries))
  if (new Set(entries.map((entry) => entry.fingerprint)).size !== games.length)
    failures.push('different deals share a fingerprint')

  // A rotated copy of a deal placed in another split must be noticed.
  const [first] = entries
  const other = first.split === 'test' ? 'train' : 'test'
  const turned = deals[0].owners.map((owner) => (Number(owner) + 1) % 6)
  const copies = [
    {
      ...first,
      gameId: '1'.repeat(32),
      split: other,
      dealGroupId: '0'.repeat(32),
    },
    { ...first, gameId: '2'.repeat(32), split: other, fingerprint: '' },
    {
      ...first,
      gameId: '3'.repeat(32),
      split: other,
      dealGroupId: 'f'.repeat(32),
      fingerprint: 'e'.repeat(64),
    },
  ]
  if (dealFingerprint(turned) !== first.fingerprint) {
    failures.push('a rotated deal has another fingerprint')
  }
  if (copies.some((copy) => splitConflicts([first, copy]).length === 0)) {
    failures.push('a planted conflict was not caught')
  }
  return { failures, detail: { groups: GROUPS, ...counts } }
}
