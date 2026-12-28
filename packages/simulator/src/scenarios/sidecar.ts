/**
 * Restricted literature-tactical/1 sidecar. Estimates stay out of actor
 * inputs and out of literature-dataset/2 rows. Unsupported and inconclusive
 * results are not policy targets.
 */
import { canonicalJson, sha256Hex } from '../record/canonical.ts'
import { SchemaError } from '../record/schema.ts'
import type { AgentAction } from '../agents/types.ts'
import type { ComparisonClass } from './stats.ts'
import { ESTIMATOR_VERSION, isPolicyTarget } from './stats.ts'
import type { EvaluationScope } from './counterfactual.ts'

export const TACTICAL_SCHEMA = 'literature-tactical/1'

export interface TacticalLineageRow {
  readonly schemaVersion: typeof TACTICAL_SCHEMA
  readonly gameId: string
  readonly dealGroupId: string
  readonly parentGameId: string | null
  readonly provenance: 'natural' | 'authored_deal' | 'branch' | 'scripted'
  readonly split: 'train' | 'validation' | 'test' | 'tactical_holdout'
}

export interface TacticalEstimateRow {
  readonly schemaVersion: typeof TACTICAL_SCHEMA
  readonly estimateId: string
  readonly gameId: string
  readonly decisionId: string
  readonly stepIndex: number
  readonly actorId: string
  readonly concept: string
  readonly baseline: AgentAction
  readonly candidate: AgentAction
  readonly evaluationScope: EvaluationScope
  readonly conditioning: 'information_set' | 'actual_state'
  readonly worlds: number
  readonly worldWeight: number | null
  readonly continuationPolicyId: string
  readonly replicates: number
  readonly meanDifference: number | null
  readonly interval: readonly [number, number] | null
  readonly conservativeInterval: readonly [number, number] | null
  readonly truncatedPairs: number
  readonly pairedFinished: number
  readonly classification: ComparisonClass
  readonly estimatorVersion: typeof ESTIMATOR_VERSION
  readonly experimental: boolean
  readonly policyTarget: boolean
  readonly provenance: TacticalLineageRow['provenance']
  readonly dealGroupId: string
}

function reject(detail: string): never {
  throw new SchemaError(`tactical sidecar: ${detail}`)
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

export function checkEstimateRow(value: unknown): TacticalEstimateRow {
  if (!isRecord(value)) reject('expected an object')
  if (value.schemaVersion !== TACTICAL_SCHEMA) reject('unknown schema')
  const required = [
    'estimateId',
    'gameId',
    'decisionId',
    'stepIndex',
    'actorId',
    'concept',
    'baseline',
    'candidate',
    'evaluationScope',
    'conditioning',
    'worlds',
    'worldWeight',
    'continuationPolicyId',
    'replicates',
    'meanDifference',
    'interval',
    'conservativeInterval',
    'truncatedPairs',
    'pairedFinished',
    'classification',
    'estimatorVersion',
    'experimental',
    'policyTarget',
    'provenance',
    'dealGroupId',
  ]
  for (const key of required) {
    if (!Object.hasOwn(value, key)) reject(`missing ${key}`)
  }
  for (const key of Object.keys(value)) {
    if (key !== 'schemaVersion' && !required.includes(key)) {
      reject(`unknown field ${key}`)
    }
  }
  const row = value as unknown as TacticalEstimateRow
  if (row.estimatorVersion !== ESTIMATOR_VERSION) {
    reject('unknown estimator version')
  }
  if (
    row.classification !== 'supported' &&
    row.classification !== 'harmful' &&
    row.classification !== 'ambiguous' &&
    row.classification !== 'inconclusive'
  ) {
    reject('unknown classification')
  }
  const allowedTarget = isPolicyTarget(row.classification, row.conditioning)
  if (row.policyTarget && !allowedTarget) {
    reject(
      'unsupported, inconclusive, ambiguous or actual-state rows are not policy targets',
    )
  }
  if (row.experimental && row.policyTarget) {
    reject('experimental estimates are not approved training targets')
  }
  if (row.policyTarget && row.provenance === 'authored_deal') {
    reject('authored correctness fixtures are not approved training targets')
  }
  if (
    row.meanDifference !== null &&
    (!Number.isFinite(row.meanDifference) ||
      row.meanDifference < -1 ||
      row.meanDifference > 1)
  ) {
    reject('mean difference is outside [-1, 1]')
  }
  for (const interval of [row.interval, row.conservativeInterval]) {
    if (interval === null) continue
    if (
      interval.length !== 2 ||
      !Number.isFinite(interval[0]) ||
      !Number.isFinite(interval[1]) ||
      interval[0] > interval[1] ||
      interval[0] < -1 ||
      interval[1] > 1
    ) {
      reject('reported interval is outside the outcome support')
    }
  }
  return row
}

export function checkLineageRow(value: unknown): TacticalLineageRow {
  if (!isRecord(value)) reject('expected a lineage object')
  if (value.schemaVersion !== TACTICAL_SCHEMA) reject('unknown schema')
  return value as unknown as TacticalLineageRow
}

export function estimateIdOf(input: {
  readonly gameId: string
  readonly decisionId: string
  readonly candidate: AgentAction
  readonly policyId: string
}): string {
  return sha256Hex(
    `literature-tactical/1|${input.gameId}|${input.decisionId}|${canonicalJson(input.candidate)}|${input.policyId}`,
  ).slice(0, 32)
}

export function sidecarBytes(rows: readonly TacticalEstimateRow[]): string {
  return rows.map((row) => `${canonicalJson(row)}\n`).join('')
}
