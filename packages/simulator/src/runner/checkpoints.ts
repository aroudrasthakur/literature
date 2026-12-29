/**
 * Persistent block checkpoints for verification and export.
 *
 * A checkpoint is reused only when its key matches the actual bytes of the
 * block, the corpus manifests and the installed validator. A missing, stale or
 * damaged checkpoint is ignored and the block is processed again.
 */
import { createHash, randomBytes } from 'node:crypto'
import {
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  renameSync,
  rmSync,
  statSync,
  writeFileSync,
} from 'node:fs'
import { basename, dirname, join, resolve } from 'node:path'
import { canonicalJson, sha256Hex } from '../record/canonical.ts'
import type { VerifyReport } from '../record/verify.ts'
import { collectVersions } from '../version.ts'

const VERIFY_SCHEMA = 'literature-verify-checkpoint/1'
const EXPORT_SCHEMA = 'literature-export-checkpoint/1'

let root: string | null = null
let validator: string | null = null
const counts = { verified: 0, reused: 0, exported: 0, exportReused: 0 }

export function enableCheckpoints(directory: string | null): void {
  root = directory === null ? null : resolve(directory)
  validator = null
  counts.verified = 0
  counts.reused = 0
  counts.exported = 0
  counts.exportReused = 0
  if (root) {
    mkdirSync(join(root, 'verify'), { recursive: true })
    mkdirSync(join(root, 'export'), { recursive: true })
  }
}

export function checkpointRoot(): string | null {
  return root
}

export function checkpointCounts(): Readonly<typeof counts> {
  return { ...counts }
}

export function noteCheckpoint(kind: keyof typeof counts): void {
  counts[kind] += 1
}

function fileSha256(path: string): string {
  return createHash('sha256').update(readFileSync(path)).digest('hex')
}

/** Hash of every file under a directory, by relative path and content. */
export function directorySha256(directory: string): string {
  const entries: string[] = []
  const visit = (current: string, prefix: string) => {
    for (const name of readdirSync(current).sort()) {
      const path = join(current, name)
      const relative = prefix ? `${prefix}/${name}` : name
      if (statSync(path).isDirectory()) visit(path, relative)
      else entries.push(`${relative}:${fileSha256(path)}`)
    }
  }
  visit(directory, '')
  return sha256Hex(entries.join('\n'))
}

function validatorIdentity(): string {
  if (validator) return validator
  const versions = { ...collectVersions(), engineCommit: null }
  validator = sha256Hex(canonicalJson(versions))
  return validator
}

/** Key binding a block to its corpus, its content and the installed code. */
export function blockKey(directory: string): string | null {
  if (!root) return null
  const blocks = dirname(resolve(directory))
  if (basename(blocks) !== 'blocks') return null
  const corpus = dirname(blocks)
  const manifest = join(corpus, 'manifest.json')
  const restricted = join(corpus, 'restricted-corpus.json')
  if (!existsSync(manifest) || !existsSync(restricted)) return null
  return sha256Hex(
    canonicalJson({
      validator: validatorIdentity(),
      corpusManifest: fileSha256(manifest),
      corpusRestricted: fileSha256(restricted),
      block: basename(directory),
      content: directorySha256(directory),
    }),
  )
}

function seal(path: string, payload: Record<string, unknown>): void {
  const sealed = {
    ...payload,
    integritySha256: sha256Hex(canonicalJson(payload)),
  }
  const temporary = `${path}.${randomBytes(6).toString('hex')}.tmp`
  writeFileSync(temporary, `${JSON.stringify(sealed)}\n`)
  renameSync(temporary, path)
}

function unseal(path: string): Record<string, unknown> | null {
  if (!existsSync(path)) return null
  try {
    const { integritySha256, ...payload } = JSON.parse(
      readFileSync(path, 'utf8'),
    ) as Record<string, unknown>
    return sha256Hex(canonicalJson(payload)) === integritySha256
      ? payload
      : null
  } catch {
    return null
  }
}

export function readVerifyCheckpoint(key: string): VerifyReport | null {
  if (!root) return null
  const payload = unseal(join(root, 'verify', `${key}.json`))
  if (
    !payload ||
    payload.schemaVersion !== VERIFY_SCHEMA ||
    payload.key !== key
  ) {
    return null
  }
  const report = payload.report as VerifyReport | undefined
  if (
    !report ||
    !Array.isArray(report.failures) ||
    report.failures.length > 0 ||
    report.engineMatches !== true ||
    !Array.isArray(report.deals) ||
    report.deals.length !== report.games ||
    report.verified !== report.games
  ) {
    return null
  }
  return report
}

export function writeVerifyCheckpoint(key: string, report: VerifyReport): void {
  if (!root || report.failures.length > 0 || !report.engineMatches) return
  seal(join(root, 'verify', `${key}.json`), {
    schemaVersion: VERIFY_SCHEMA,
    key,
    report: JSON.parse(JSON.stringify(report)) as VerifyReport,
  })
}

export interface ExportCheckpoint {
  readonly key: string
  readonly directory: string
  readonly views: number
}

export function exportKey(directory: string, split: string): string | null {
  const key = blockKey(directory)
  return key ? sha256Hex(`${EXPORT_SCHEMA}\n${key}\n${split}`) : null
}

export function exportCheckpointPath(key: string): string {
  if (!root) throw new Error('checkpoints are not enabled')
  return join(root, 'export', key)
}

export function readExportCheckpoint(key: string): ExportCheckpoint | null {
  const base = exportCheckpointPath(key)
  const payload = unseal(join(base, 'checkpoint.json'))
  const directory = join(base, 'views')
  if (
    !payload ||
    payload.schemaVersion !== EXPORT_SCHEMA ||
    payload.key !== key ||
    !existsSync(directory) ||
    directorySha256(directory) !== payload.contentSha256
  ) {
    return null
  }
  return { key, directory, views: Number(payload.views) }
}

export function writeExportCheckpoint(key: string, views: number): void {
  const base = exportCheckpointPath(key)
  seal(join(base, 'checkpoint.json'), {
    schemaVersion: EXPORT_SCHEMA,
    key,
    views,
    contentSha256: directorySha256(join(base, 'views')),
  })
}

export function resetExportCheckpoint(key: string): string {
  const base = exportCheckpointPath(key)
  rmSync(base, { recursive: true, force: true })
  mkdirSync(base, { recursive: true })
  return join(base, 'views')
}
