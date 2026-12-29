/**
 * Validates exported literature-training-view/3 directories, including nested
 * manifests, checksums, eligibility and restricted deal provenance.
 */
import { createHash } from 'node:crypto'
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { gunzipSync } from 'node:zlib'
import { approvedImitationPolicy, countLegalActions } from './training.ts'
import {
  bundleRootFor,
  normalizeManifestPath,
  resolveManifestPath,
} from '../runner/paths.ts'

export const VIEW_PROVENANCE_SCHEMA = 'literature-view-provenance/1'
const SHA256_HEX = /^[0-9a-f]{64}$/

export interface ViewDealProvenance {
  readonly gameId: string
  readonly dealGroupId: string
  readonly split: string
  readonly fingerprint: string
  readonly relatedDealKey: string
}

export interface ViewProvenance {
  readonly schemaVersion: typeof VIEW_PROVENANCE_SCHEMA
  readonly datasetSchema: 'literature-dataset/2'
  readonly trainingViewSchema: 'literature-training-view/3'
  readonly eligibilityContract: 'literature-imitation-eligibility/1'
  readonly split: string
  readonly views: number
  readonly sourceManifestSha256: string
  readonly versions: Record<string, unknown>
  readonly deals: readonly ViewDealProvenance[]
}

export interface ViewValidationReport {
  readonly records: number
  readonly games: number
  readonly decisions: number
  readonly provenanceDeals: readonly ViewDealProvenance[]
  readonly failures: string[]
}

function fail(failures: string[], detail: string): void {
  failures.push(detail)
}

function readJson(path: string): unknown {
  return JSON.parse(readFileSync(path, 'utf8'))
}

export function readViewProvenance(directory: string): ViewProvenance | null {
  const path = join(directory, 'restricted-provenance.json')
  if (!existsSync(path)) return null
  return readJson(path) as ViewProvenance
}

function expectedImitation(record: {
  metadata?: {
    policyId?: string
    decisionSource?: string
    disposition?: string
    informationRegime?: string
    eligibility?: { imitation?: boolean }
  }
  provenance?: string
  targets?: { action?: unknown }
  input?: { legalActions?: Record<string, unknown> }
}): boolean {
  const metadata = record.metadata ?? {}
  const legal = record.input?.legalActions ?? {}
  const forced = countLegalActions(legal) <= 1
  return (
    metadata.disposition === 'ACT' &&
    record.targets?.action != null &&
    metadata.informationRegime === 'authorized' &&
    metadata.decisionSource === 'policy' &&
    approvedImitationPolicy(String(metadata.policyId ?? '')) &&
    !forced &&
    record.provenance === 'natural'
  )
}

export async function validateViewDirectory(
  directory: string,
  options: { requireProvenance?: boolean; bundleRoot?: string } = {},
): Promise<ViewValidationReport> {
  const failures: string[] = []
  const decisions = new Set<string>()
  const games = new Map<string, { split: string; source: string }>()
  const dealSplits = new Map<string, string>()
  const visiting = new Set<string>()
  let records = 0

  const visit = (current: string, origin: string, bundleRoot?: string) => {
    if (visiting.has(current)) {
      fail(failures, `cyclic manifest reference: ${current}`)
      return
    }
    visiting.add(current)
    const manifestPath = join(current, 'manifest.json')
    if (!existsSync(manifestPath)) {
      fail(failures, `${current}: view manifest is missing`)
      visiting.delete(current)
      return
    }
    let manifest: {
      schemaVersion?: string
      datasetSchema?: string
      split?: string
      views?: number
      files?: { path: string; rows?: number; contentSha256?: string }[]
      blocks?: { name?: string; path?: string; views?: number }[]
      sources?: { name?: string; path?: string; views?: number }[]
    }
    try {
      manifest = readJson(manifestPath) as typeof manifest
    } catch {
      fail(failures, `${current}: view manifest is unreadable`)
      visiting.delete(current)
      return
    }
    if (manifest.schemaVersion !== 'literature-training-view/3') {
      fail(failures, `${current}: source is not literature-training-view/3`)
    }
    if (
      manifest.datasetSchema !== undefined &&
      manifest.datasetSchema !== 'literature-dataset/2'
    ) {
      fail(failures, `${current}: source is not literature-dataset/2`)
    }
    if (!Number.isInteger(manifest.views) || (manifest.views ?? -1) < 0) {
      fail(failures, `${current}: declared view count is missing`)
    }
    const nested = manifest.blocks ?? manifest.sources
    const references = (nested ?? []).map((entry) =>
      String(entry.name ?? entry.path ?? ''),
    )
    const allowedRoot =
      bundleRoot ??
      options.bundleRoot ??
      bundleRootFor(current, references.filter(Boolean))
    if (nested && !manifest.files) {
      if (nested.length === 0) {
        fail(failures, `${current}: view manifest lists no blocks`)
        visiting.delete(current)
        return
      }
      const seen = new Set<string>()
      let written = 0
      for (const block of nested) {
        const name = block.name ?? block.path
        try {
          const normalized = normalizeManifestPath(name, 'block')
          if (seen.has(normalized)) {
            fail(failures, `${current}: duplicate block ${normalized}`)
            continue
          }
          seen.add(normalized)
          const child = resolveManifestPath(current, name, 'block', allowedRoot)
          if (!existsSync(child)) {
            fail(failures, `${current}: missing nested views ${normalized}`)
            continue
          }
          const before = records
          visit(child, child, allowedRoot)
          const count = records - before
          written += count
          if (block.views !== undefined && block.views !== count) {
            fail(failures, `${normalized}: record count differs`)
          }
        } catch (error) {
          fail(failures, (error as Error).message)
        }
      }
      if (manifest.views !== undefined && written !== manifest.views) {
        fail(failures, `${current}: aggregate record count differs`)
      }
      visiting.delete(current)
      return
    }
    if (!manifest.files) {
      fail(failures, `${current}: view manifest lists neither files nor blocks`)
      visiting.delete(current)
      return
    }
    const seenFiles = new Set<string>()
    let written = 0
    for (const entry of manifest.files) {
      try {
        const normalized = normalizeManifestPath(entry.path, 'file')
        if (seenFiles.has(normalized)) {
          fail(failures, `${current}: duplicate file ${normalized}`)
          continue
        }
        seenFiles.add(normalized)
        if (
          !Number.isInteger(entry.rows) ||
          (entry.rows ?? -1) < 0 ||
          typeof entry.contentSha256 !== 'string' ||
          !SHA256_HEX.test(entry.contentSha256)
        ) {
          fail(failures, `${normalized}: missing or invalid checksum`)
          continue
        }
        const filePath = resolveManifestPath(
          current,
          entry.path,
          'file',
          allowedRoot,
        )
        if (!existsSync(filePath)) {
          fail(failures, `${normalized}: missing shard`)
          continue
        }
        let text: string
        try {
          const bytes = readFileSync(filePath)
          text = filePath.endsWith('.gz')
            ? gunzipSync(bytes).toString('utf8')
            : bytes.toString('utf8')
        } catch {
          fail(failures, `${normalized}: compressed shard is unreadable`)
          continue
        }
        const digest = createHash('sha256').update(text).digest('hex')
        if (digest !== entry.contentSha256) {
          fail(failures, `${normalized}: checksum differs`)
        }
        const lines = text.split('\n').filter((line) => line.trim())
        if (lines.length !== entry.rows) {
          fail(failures, `${normalized}: row count differs`)
        }
        for (const line of lines) {
          let record: {
            schemaVersion?: string
            datasetSchema?: string
            gameId?: string
            dealGroupId?: string
            split?: string
            provenance?: string
            decisionId?: string
            metadata?: {
              policyId?: string
              decisionSource?: string
              disposition?: string
              informationRegime?: string
              eligibility?: {
                imitation?: boolean
                ownership?: boolean
                value?: boolean
              }
            }
            targets?: { action?: unknown; outcome?: string }
            input?: { legalActions?: Record<string, unknown> }
          }
          try {
            record = JSON.parse(line) as typeof record
          } catch {
            fail(failures, `${normalized}: invalid JSONL record`)
            continue
          }
          if (record.schemaVersion !== 'literature-training-view/3') {
            fail(failures, `${normalized}: unsupported training schema`)
          }
          if (record.datasetSchema !== 'literature-dataset/2') {
            fail(failures, `${normalized}: unsupported dataset schema`)
          }
          if (record.split === 'tactical_holdout') {
            fail(failures, 'tactical_holdout is never a training example')
          }
          if (
            record.split !== 'train' &&
            record.split !== 'validation' &&
            record.split !== 'test'
          ) {
            fail(failures, `${normalized}: invalid split`)
          }
          if (
            manifest.split &&
            manifest.split !== 'all' &&
            record.split !== manifest.split
          ) {
            fail(
              failures,
              `${normalized}: record split differs from the manifest`,
            )
          }
          if (
            record.provenance !== 'natural' &&
            record.provenance !== 'authored_deal' &&
            record.provenance !== 'branch' &&
            record.provenance !== 'scripted'
          ) {
            fail(failures, `${normalized}: unsupported provenance`)
          }
          if (!record.decisionId || !record.gameId || !record.dealGroupId) {
            fail(failures, `${normalized}: missing identity fields`)
            continue
          }
          if (decisions.has(record.decisionId)) {
            fail(failures, `duplicate decision ${record.decisionId}`)
          }
          decisions.add(record.decisionId)
          const previous = games.get(record.gameId)
          if (previous) {
            if (previous.split !== record.split) {
              fail(failures, `game ${record.gameId} crosses splits`)
            }
            if (previous.source !== origin) {
              fail(failures, `duplicate game ${record.gameId} across blocks`)
            }
          }
          games.set(record.gameId, {
            split: String(record.split),
            source: origin,
          })
          const previousDeal = dealSplits.get(record.dealGroupId)
          if (previousDeal && previousDeal !== record.split) {
            fail(failures, `deal group ${record.dealGroupId} crosses splits`)
          }
          dealSplits.set(record.dealGroupId, String(record.split))
          if (
            record.metadata?.eligibility?.imitation !==
            expectedImitation(record)
          ) {
            fail(
              failures,
              'eligibility metadata conflicts with the decision; re-export literature-training-view/3 from the canonical literature-dataset/2 tables',
            )
          }
          records += 1
          written += 1
        }
      } catch (error) {
        fail(failures, (error as Error).message)
      }
    }
    if (manifest.views !== undefined && written !== manifest.views) {
      fail(failures, `${current}: record count differs`)
    }
    visiting.delete(current)
  }

  visit(directory, directory, options.bundleRoot)
  const provenance = readViewProvenance(directory)
  if (options.requireProvenance && !provenance) {
    fail(failures, `${directory}: restricted view provenance is missing`)
  }
  if (provenance) {
    if (provenance.schemaVersion !== VIEW_PROVENANCE_SCHEMA) {
      fail(failures, 'view provenance schema differs')
    }
    if (provenance.views !== records) {
      fail(failures, 'view provenance count differs')
    }
  }
  return {
    records,
    games: games.size,
    decisions: decisions.size,
    provenanceDeals: provenance?.deals ?? [],
    failures,
  }
}
