/**
 * Validates exported literature-training-view/3 directories, including nested
 * manifests, checksums, eligibility and restricted deal provenance.
 *
 * Provenance integrity binds the sidecar to the export manifest, shard
 * identities and declared checksums, source-manifest hashes, and the dataset
 * and eligibility-contract versions. The binding does not include the
 * provenance file itself, so the checksum is not circular. Matching checksums
 * detect accidental or inconsistent edits. They do not establish authenticity
 * against an adversary who can replace both content and checksums.
 */
import { createHash } from 'node:crypto'
import { existsSync, readFileSync } from 'node:fs'
import { join, sep } from 'node:path'
import { gunzipSync } from 'node:zlib'
import { canonicalJson, sha256Hex } from '../record/canonical.ts'
import { ELIGIBILITY_CONTRACT } from './training.ts'
import { approvedImitationPolicy, countLegalActions } from './training.ts'
import {
  bundleRootFor,
  normalizeManifestPath,
  resolveManifestPath,
} from '../runner/paths.ts'
import { compatibleGeneratorSourceHashes } from '../version.ts'

export const VIEW_PROVENANCE_SCHEMA = 'literature-view-provenance/1'
const SHA256_HEX = /^[0-9a-f]{64}$/
const VERSION_FIELDS = [
  'engineSourceHash',
  'rulesetId',
  'rulesetVersion',
  'generatorVersion',
  'generatorSourceHash',
  'streamVersion',
  'memoryVersion',
  'beliefProvider',
] as const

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
  readonly integritySha256: string
}

export interface RepresentedGame {
  readonly split: string
  readonly dealGroupId: string
  readonly source: string
}

export interface ViewValidationReport {
  readonly records: number
  readonly games: number
  readonly decisions: number
  readonly provenanceDeals: readonly ViewDealProvenance[]
  readonly representedGames: ReadonlyMap<string, RepresentedGame>
  readonly eligibility: {
    readonly ownership: number
    readonly imitation: number
    readonly value: number
  }
  readonly failures: string[]
}

interface ShardIdentity {
  readonly path: string
  readonly rows: number
  readonly contentSha256: string
}

function fail(failures: string[], detail: string): void {
  failures.push(detail)
}

/** Byte ranges of the non-blank lines in a shard. */
export function shardLines(content: Buffer): [number, number][] {
  const ranges: [number, number][] = []
  let start = 0
  while (start < content.length) {
    const newline = content.indexOf(10, start)
    const end = newline === -1 ? content.length : newline
    let index = start
    while (
      index < end &&
      (content[index] === 32 || (content[index] >= 9 && content[index] <= 13))
    ) {
      index += 1
    }
    if (index < end) {
      if (content[index] < 128 || content.toString('utf8', start, end).trim()) {
        ranges.push([start, end])
      }
    }
    start = end + 1
  }
  return ranges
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

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function collectShardIdentities(
  directory: string,
  failures: string[],
  bundleRoot?: string,
  prefix = '',
): ShardIdentity[] {
  const manifestPath = join(directory, 'manifest.json')
  if (!existsSync(manifestPath)) {
    fail(failures, `${directory}: view manifest is missing`)
    return []
  }
  let manifest: {
    files?: { path: string; rows?: number; contentSha256?: string }[]
    blocks?: { name?: string; path?: string }[]
    sources?: { name?: string; path?: string }[]
  }
  try {
    manifest = readJson(manifestPath) as typeof manifest
  } catch {
    fail(failures, `${directory}: view manifest is unreadable`)
    return []
  }
  const nested = manifest.blocks ?? manifest.sources
  const references = (nested ?? []).map((entry) =>
    String(entry.name ?? entry.path ?? ''),
  )
  const allowedRoot =
    bundleRoot ?? bundleRootFor(directory, references.filter(Boolean))
  if (nested && !manifest.files) {
    const shards: ShardIdentity[] = []
    for (const block of nested) {
      const name = block.name ?? block.path
      try {
        const normalized = normalizeManifestPath(name, 'block')
        const child = resolveManifestPath(directory, name, 'block', allowedRoot)
        shards.push(
          ...collectShardIdentities(
            child,
            failures,
            allowedRoot,
            prefix ? `${prefix}/${normalized}` : normalized,
          ),
        )
      } catch (error) {
        fail(failures, (error as Error).message)
      }
    }
    return shards
  }
  const shards: ShardIdentity[] = []
  for (const entry of manifest.files ?? []) {
    try {
      const normalized = normalizeManifestPath(entry.path, 'file')
      shards.push({
        path: prefix ? `${prefix}/${normalized}` : normalized,
        rows: Number(entry.rows ?? -1),
        contentSha256: String(entry.contentSha256 ?? ''),
      })
    } catch (error) {
      fail(failures, (error as Error).message)
    }
  }
  return shards.sort((left, right) => left.path.localeCompare(right.path))
}

function semanticVersions(
  versions: Record<string, unknown>,
): Record<string, unknown> {
  const selected: Record<string, unknown> = {}
  for (const field of VERSION_FIELDS) selected[field] = versions[field]
  return selected
}

export function provenanceIntegrityPayload(
  directory: string,
  provenance: Omit<ViewProvenance, 'integritySha256'>,
  failures: string[] = [],
): Record<string, unknown> {
  const manifestPath = join(directory, 'manifest.json')
  const exportManifestSha256 = existsSync(manifestPath)
    ? sha256Hex(readFileSync(manifestPath, 'utf8'))
    : ''
  return {
    datasetSchema: provenance.datasetSchema,
    deals: [...provenance.deals].sort((left, right) =>
      left.gameId.localeCompare(right.gameId),
    ),
    eligibilityContract: provenance.eligibilityContract,
    exportManifestSha256,
    schemaVersion: provenance.schemaVersion,
    shards: collectShardIdentities(directory, failures),
    sourceManifestSha256: provenance.sourceManifestSha256,
    split: provenance.split,
    trainingViewSchema: provenance.trainingViewSchema,
    versions: semanticVersions(provenance.versions),
    views: provenance.views,
  }
}

export function bindProvenanceIntegrity(
  directory: string,
  provenance: Omit<ViewProvenance, 'integritySha256'>,
): ViewProvenance {
  return {
    ...provenance,
    integritySha256: sha256Hex(
      canonicalJson(provenanceIntegrityPayload(directory, provenance)),
    ),
  }
}

function validateDealEntry(
  deal: unknown,
  failures: string[],
  seenGames: Set<string>,
): ViewDealProvenance | null {
  if (!isRecord(deal)) {
    fail(failures, 'provenance deal entry is malformed')
    return null
  }
  const gameId = deal.gameId
  const dealGroupId = deal.dealGroupId
  const split = deal.split
  const fingerprint = deal.fingerprint
  const relatedDealKey = deal.relatedDealKey
  if (typeof gameId !== 'string' || !gameId) {
    fail(failures, 'provenance game ID is missing')
    return null
  }
  if (seenGames.has(gameId)) {
    fail(failures, `duplicate provenance game ${gameId}`)
    return null
  }
  seenGames.add(gameId)
  if (typeof dealGroupId !== 'string' || !dealGroupId) {
    fail(failures, `provenance deal-group ID is missing for ${gameId}`)
  }
  if (split !== 'train' && split !== 'validation' && split !== 'test') {
    fail(failures, `provenance split is invalid for ${gameId}`)
  }
  if (typeof fingerprint !== 'string' || !SHA256_HEX.test(fingerprint)) {
    fail(failures, `malformed fingerprint for ${gameId}`)
  }
  if (typeof relatedDealKey !== 'string' || !SHA256_HEX.test(relatedDealKey)) {
    fail(failures, `malformed related-deal key for ${gameId}`)
  }
  return {
    gameId,
    dealGroupId: String(dealGroupId ?? ''),
    split: String(split ?? ''),
    fingerprint: String(fingerprint ?? ''),
    relatedDealKey: String(relatedDealKey ?? ''),
  }
}

function validateProvenanceContract(
  directory: string,
  provenance: ViewProvenance,
  records: number,
  represented: ReadonlyMap<string, RepresentedGame>,
  failures: string[],
  manifestSplit: string | undefined,
): ViewDealProvenance[] {
  if (provenance.schemaVersion !== VIEW_PROVENANCE_SCHEMA) {
    fail(failures, 'unsupported provenance version')
  }
  if (provenance.datasetSchema !== 'literature-dataset/2') {
    fail(failures, 'provenance dataset schema differs')
  }
  if (provenance.trainingViewSchema !== 'literature-training-view/3') {
    fail(failures, 'provenance training-view schema differs')
  }
  if (provenance.eligibilityContract !== ELIGIBILITY_CONTRACT) {
    fail(failures, 'incorrect eligibility-contract version')
  }
  if (
    provenance.split !== 'all' &&
    provenance.split !== 'train' &&
    provenance.split !== 'validation' &&
    provenance.split !== 'test'
  ) {
    fail(failures, 'provenance split designation is invalid')
  }
  if (manifestSplit && provenance.split !== manifestSplit) {
    fail(failures, 'provenance split differs from the export manifest')
  }
  if (!Number.isInteger(provenance.views) || provenance.views !== records) {
    fail(failures, 'incorrect record count')
  }
  if (
    typeof provenance.sourceManifestSha256 !== 'string' ||
    !SHA256_HEX.test(provenance.sourceManifestSha256)
  ) {
    fail(failures, 'source-manifest hash is missing')
  }
  if (!isRecord(provenance.versions)) {
    fail(failures, 'provenance versions are missing')
  } else {
    for (const field of VERSION_FIELDS) {
      const value = provenance.versions[field]
      if (typeof value !== 'string' || !value) {
        fail(failures, `provenance ${field} is missing`)
      }
    }
    for (const field of ['engineSourceHash', 'generatorSourceHash'] as const) {
      const value = provenance.versions[field]
      if (typeof value === 'string' && !SHA256_HEX.test(value)) {
        fail(failures, `provenance ${field} is malformed`)
      }
    }
  }
  if (!Array.isArray(provenance.deals)) {
    fail(failures, 'provenance game entries are missing')
    return []
  }
  const seenGames = new Set<string>()
  const deals: ViewDealProvenance[] = []
  for (const entry of provenance.deals) {
    const deal = validateDealEntry(entry, failures, seenGames)
    if (deal) deals.push(deal)
  }
  const provenanceGames = new Map(deals.map((deal) => [deal.gameId, deal]))
  for (const [gameId, game] of represented) {
    const entry = provenanceGames.get(gameId)
    if (!entry) {
      fail(failures, `actual game missing from provenance: ${gameId}`)
      continue
    }
    if (entry.dealGroupId !== game.dealGroupId) {
      fail(failures, `incorrect deal-group assignment for ${gameId}`)
    }
    if (entry.split !== game.split) {
      fail(failures, `incorrect split assignment for ${gameId}`)
    }
  }
  for (const deal of deals) {
    if (!represented.has(deal.gameId)) {
      fail(failures, `unexpected provenance game ${deal.gameId}`)
    }
  }
  if (records === 0 && deals.length !== 0) {
    fail(failures, 'empty split provenance must not list games')
  }
  const { integritySha256, ...unsigned } = provenance
  if (
    typeof integritySha256 !== 'string' ||
    !SHA256_HEX.test(integritySha256)
  ) {
    fail(failures, 'provenance integrity binding is missing')
  } else if (
    unsigned.datasetSchema &&
    unsigned.trainingViewSchema &&
    unsigned.eligibilityContract &&
    unsigned.split &&
    unsigned.sourceManifestSha256 &&
    unsigned.versions &&
    Array.isArray(unsigned.deals)
  ) {
    try {
      const expected = sha256Hex(
        canonicalJson(
          provenanceIntegrityPayload(directory, unsigned, failures),
        ),
      )
      if (expected !== integritySha256) {
        fail(failures, 'provenance integrity binding differs')
      }
    } catch {
      fail(failures, 'provenance integrity binding differs')
    }
  }
  return deals
}

function nestedProvenanceDirectories(
  directory: string,
  bundleRoot?: string,
): string[] {
  const manifestPath = join(directory, 'manifest.json')
  if (!existsSync(manifestPath)) return []
  let manifest: {
    files?: unknown
    blocks?: { name?: string; path?: string }[]
    sources?: { name?: string; path?: string }[]
  }
  try {
    manifest = readJson(manifestPath) as typeof manifest
  } catch {
    return []
  }
  const nested = manifest.blocks ?? manifest.sources
  if (!nested || manifest.files) return []
  const references = nested.map((entry) =>
    String(entry.name ?? entry.path ?? ''),
  )
  const allowedRoot =
    bundleRoot ?? bundleRootFor(directory, references.filter(Boolean))
  const children: string[] = []
  for (const block of nested) {
    const name = block.name ?? block.path
    try {
      children.push(resolveManifestPath(directory, name, 'block', allowedRoot))
    } catch {
      // Path failures are reported by the main visitor.
    }
  }
  return children
}

export async function validateViewDirectory(
  directory: string,
  options: {
    requireProvenance?: boolean
    bundleRoot?: string
    nestedProvenance?: boolean
  } = {},
): Promise<ViewValidationReport> {
  const nestedCounts = new Map<string, number>()
  const failures: string[] = []
  const decisions = new Set<string>()
  const games = new Map<string, RepresentedGame>()
  const dealSplits = new Map<string, string>()
  const visiting = new Set<string>()
  let records = 0
  let ownership = 0
  let imitation = 0
  let value = 0
  let manifestSplit: string | undefined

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
    if (current === directory && typeof manifest.split === 'string') {
      manifestSplit = manifest.split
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
          nestedCounts.set(child, count)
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
        let content: Buffer
        try {
          const bytes = readFileSync(filePath)
          content = filePath.endsWith('.gz') ? gunzipSync(bytes) : bytes
        } catch {
          fail(failures, `${normalized}: compressed shard is unreadable`)
          continue
        }
        const digest = createHash('sha256').update(content).digest('hex')
        if (digest !== entry.contentSha256) {
          fail(failures, `${normalized}: checksum differs`)
        }
        const lines = shardLines(content)
        if (lines.length !== entry.rows) {
          fail(failures, `${normalized}: row count differs`)
        }
        for (const [start, end] of lines) {
          const line = content.toString('utf8', start, end)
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
            if (previous.dealGroupId !== record.dealGroupId) {
              fail(
                failures,
                `game ${record.gameId} has conflicting deal groups`,
              )
            }
            if (previous.source !== origin) {
              fail(failures, `duplicate game ${record.gameId} across blocks`)
            }
          }
          games.set(record.gameId, {
            split: String(record.split),
            dealGroupId: String(record.dealGroupId),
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
          if (record.metadata?.eligibility?.ownership) ownership += 1
          if (record.metadata?.eligibility?.imitation) imitation += 1
          if (record.metadata?.eligibility?.value) value += 1
          if (
            record.targets?.outcome === 'censored' &&
            record.metadata?.eligibility?.value
          ) {
            fail(failures, 'censored outcome marked value-eligible')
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
  let provenanceDeals: ViewDealProvenance[] = []
  if (provenance) {
    provenanceDeals = validateProvenanceContract(
      directory,
      provenance,
      records,
      games,
      failures,
      manifestSplit,
    )
  }
  for (const child of nestedProvenanceDirectories(
    directory,
    options.bundleRoot,
  )) {
    const nested = readViewProvenance(child)
    if (!nested) continue
    if (options.nestedProvenance) {
      const nestedGames = new Map<string, RepresentedGame>()
      for (const [gameId, game] of games) {
        if (game.source === child || game.source.startsWith(child + sep)) {
          nestedGames.set(gameId, game)
        }
      }
      const nestedManifest = readJson(join(child, 'manifest.json')) as {
        split?: string
      }
      validateProvenanceContract(
        child,
        nested,
        nestedCounts.get(child) ?? -1,
        nestedGames,
        failures,
        nestedManifest.split,
      )
    }
    if (
      provenance &&
      isRecord(provenance.versions) &&
      isRecord(nested.versions)
    ) {
      for (const field of VERSION_FIELDS) {
        const parent = provenance.versions[field]
        const child = nested.versions[field]
        const compatible =
          field === 'generatorSourceHash' &&
          typeof parent === 'string' &&
          typeof child === 'string'
            ? compatibleGeneratorSourceHashes(parent, child)
            : parent === child
        if (!compatible) {
          fail(failures, `conflicting nested provenance ${field}`)
        }
      }
    }
    if (provenance) {
      const parentGames = new Set(provenanceDeals.map((deal) => deal.gameId))
      for (const deal of nested.deals ?? []) {
        if (!parentGames.has(deal.gameId)) {
          fail(
            failures,
            `conflicting nested provenance: ${deal.gameId} is missing from the parent`,
          )
        }
      }
    }
  }
  return {
    records,
    games: games.size,
    decisions: decisions.size,
    provenanceDeals,
    representedGames: games,
    eligibility: { ownership, imitation, value },
    failures,
  }
}
