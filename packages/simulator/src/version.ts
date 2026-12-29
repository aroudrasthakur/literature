import { execFileSync } from 'node:child_process'
import { readdirSync, readFileSync } from 'node:fs'
import { join, relative, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import { RULESET } from '@literature/game-engine'
import { sha256Hex } from './record/canonical.ts'
import type { Versions } from './record/replay.ts'
import { STREAM_VERSION } from './rng/streams.ts'

export const GENERATOR_VERSION = '0.6.0'
export const MEMORY_VERSION = 'symbolic-v1.1'
export const BELIEF_PROVIDER = 'symbolic/1.1'

/**
 * Generator source hash of commit ac44fa3 / 9f61bab, the identity recorded by
 * corpora generated before the merge-only tooling fixes. Resume still requires
 * an exact match with the installed generator. Verify, merge and export may
 * accept this recorded hash when every other semantic version field agrees.
 */
export const COMPATIBLE_GENERATOR_SOURCE_HASHES = [
  '1ce49104933d4c7889f7bf1781d1ba003dda826f588efffe481a04d23372ee9c',
] as const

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

export function sameSemanticVersions(left: Versions, right: Versions): boolean {
  return (
    left.engineSourceHash === right.engineSourceHash &&
    left.generatorVersion === right.generatorVersion &&
    left.memoryVersion === right.memoryVersion &&
    left.beliefProvider === right.beliefProvider &&
    left.streamVersion === right.streamVersion &&
    left.rulesetId === right.rulesetId &&
    left.rulesetVersion === right.rulesetVersion
  )
}

/** Resume requires the installed generator identity, including source hash. */
export function resumeVersionsMatch(recorded: Versions): boolean {
  const current = collectVersions()
  return (
    sameSemanticVersions(recorded, current) &&
    recorded.generatorSourceHash === current.generatorSourceHash
  )
}

/**
 * Verify, merge and export may read a corpus produced by the documented
 * pre-merge generator hash. Arbitrary historical hashes stay rejected.
 */
export function recordedVersionsCompatible(recorded: Versions): boolean {
  const current = collectVersions()
  if (!sameSemanticVersions(recorded, current)) return false
  return (
    recorded.generatorSourceHash === current.generatorSourceHash ||
    (COMPATIBLE_GENERATOR_SOURCE_HASHES as readonly string[]).includes(
      recorded.generatorSourceHash,
    )
  )
}
