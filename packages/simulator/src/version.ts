import { execFileSync } from 'node:child_process'
import { readdirSync, readFileSync } from 'node:fs'
import { join, relative, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import { RULESET } from '@literature/game-engine'
import { sha256Hex } from './record/canonical.ts'
import type { Versions } from './record/replay.ts'
import { STREAM_VERSION } from './rng/streams.ts'

export const GENERATOR_VERSION = '0.5.0'
export const MEMORY_VERSION = 'symbolic-v1.1'
export const BELIEF_PROVIDER = 'symbolic/1.1'

/** Hash of the TypeScript sources, independent of checkout line endings. */
function sourceHash(directory: string): string {
  const files = readdirSync(directory, { recursive: true, encoding: 'utf8' })
    .filter((name) => name.endsWith('.ts'))
    .map((name) => join(directory, name))
    .sort()
  return sha256Hex(
    files
      .map((file) => {
        const name = relative(directory, file).split(sep).join('/')
        const text = readFileSync(file, 'utf8').replaceAll('\r\n', '\n')
        return `${name}\n${sha256Hex(text)}\n`
      })
      .join(''),
  )
}

function lastCommit(directory: string): string | null {
  try {
    const output = execFileSync(
      'git',
      ['log', '-1', '--format=%H', '--', '.'],
      { cwd: directory, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] },
    )
    return output.trim() || null
  } catch {
    return null
  }
}

export function collectVersions(): Versions {
  const engine = fileURLToPath(
    new URL('.', import.meta.resolve('@literature/game-engine')),
  )
  const generator = fileURLToPath(new URL('.', import.meta.url))
  return {
    engineCommit: lastCommit(engine),
    engineSourceHash: sourceHash(engine),
    rulesetId: RULESET.id,
    rulesetVersion: RULESET.version,
    generatorVersion: GENERATOR_VERSION,
    generatorSourceHash: sourceHash(generator),
    streamVersion: STREAM_VERSION,
    nodeVersion: process.versions.node,
    memoryVersion: MEMORY_VERSION,
    beliefProvider: BELIEF_PROVIDER,
  }
}
