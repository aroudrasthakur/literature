import { readdirSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { readJson } from './json.ts'
import { evalPath } from './paths.ts'
import { validateSchema } from './schema.ts'
import type { ReplayFixture, Scenario } from '../types.ts'

function walk(dir: string): string[] {
  const found: string[] = []
  for (const name of readdirSync(dir)) {
    const path = join(dir, name)
    if (statSync(path).isDirectory()) found.push(...walk(path))
    else if (name.endsWith('.json')) found.push(path)
  }
  return found
}

export function discoverScenarios(): {
  scenarios: Scenario[]
  errors: string[]
} {
  const schema = readJson(
    evalPath('schemas', 'scenario.schema.json'),
  ) as Record<string, unknown>
  const scenarios: Scenario[] = []
  const errors: string[] = []
  const ids = new Set<string>()
  for (const path of walk(evalPath('tests'))) {
    if (
      path.includes(`${join('tests', 'replay')}`) ||
      path.includes(`${join('tests', 'states')}`)
    ) {
      continue
    }
    if (path.endsWith('config.json')) continue
    const value = readJson(path)
    const schemaErrors = validateSchema(value, schema)
    if (schemaErrors.length > 0) {
      errors.push(`${path}: ${schemaErrors.join('; ')}`)
      continue
    }
    const scenario = value as Scenario
    if (ids.has(scenario.id))
      errors.push(`duplicate scenario id ${scenario.id}`)
    ids.add(scenario.id)
    scenarios.push(scenario)
  }
  return { scenarios, errors }
}

export function discoverReplays(): {
  replays: ReplayFixture[]
  errors: string[]
} {
  const schema = readJson(evalPath('schemas', 'replay.schema.json')) as Record<
    string,
    unknown
  >
  const replays: ReplayFixture[] = []
  const errors: string[] = []
  const dir = evalPath('tests', 'replay')
  try {
    for (const path of walk(dir)) {
      const value = readJson(path)
      const schemaErrors = validateSchema(value, schema)
      if (schemaErrors.length > 0) {
        errors.push(`${path}: ${schemaErrors.join('; ')}`)
        continue
      }
      replays.push(value as ReplayFixture)
    }
  } catch {
    return { replays, errors }
  }
  return { replays, errors }
}
