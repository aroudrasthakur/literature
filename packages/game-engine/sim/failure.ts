import { mkdirSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import type { SimulationResult } from './runner.ts'

export function writeFailureFixture(result: SimulationResult): string {
  const dir = join(
    dirname(fileURLToPath(import.meta.url)),
    '..',
    'tests',
    'regression',
    'fixtures',
  )
  mkdirSync(dir, { recursive: true })
  const path = join(dir, `seed-${result.seed}-${result.strategy}.json`)
  writeFileSync(path, `${JSON.stringify(result, null, 2)}\n`)
  return path
}

export function captureIfFailed(result: SimulationResult): SimulationResult {
  if (
    result.violations > 0 ||
    (result.status === 'truncated' && result.winner !== null)
  ) {
    writeFailureFixture(result)
  }
  return result
}
