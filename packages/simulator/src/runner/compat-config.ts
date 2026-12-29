/**
 * Semantic compatibility for independently generated production corpora.
 *
 * Gameplay and dataset semantics must agree. Execution-only settings may
 * differ: corpus namespace, requested game or ACT target, worker count,
 * output path, block size and shard layout.
 */
import { canonicalJson } from '../record/canonical.ts'
import type { GenerationConfig } from './config.ts'
import { POLICIES, policyNames } from './policies.ts'

export interface ProductionCompatibilityConfig {
  readonly schemaVersion: string
  readonly blockSize: number
  readonly target: unknown
  readonly generation: GenerationConfig
}

export const EXECUTION_ONLY_GENERATION_FIELDS = [
  'corpus',
  'games',
  'shards',
] as const

export const EXECUTION_ONLY_PRODUCTION_FIELDS = ['blockSize', 'target'] as const

export type SeedWorkflow = 'shared' | 'independent'

export interface RestrictedCorpusIdentity {
  readonly masterSeed: string
  readonly config: ProductionCompatibilityConfig
}

function semanticGeneration(config: GenerationConfig): Record<string, unknown> {
  const semantic: Record<string, unknown> = {}
  for (const [key, value] of Object.entries(config)) {
    if ((EXECUTION_ONLY_GENERATION_FIELDS as readonly string[]).includes(key)) {
      continue
    }
    semantic[key] = value
  }
  semantic.policyIds = [...new Set(config.rosterMix.flatMap(policyNames))]
    .map((name) => POLICIES[name]?.id ?? name)
    .sort()
  return semantic
}

export function incompatibleConfigFields(
  left: ProductionCompatibilityConfig,
  right: ProductionCompatibilityConfig,
): string[] {
  const fields: string[] = []
  if (left.schemaVersion !== right.schemaVersion) {
    fields.push('schemaVersion')
  }
  const leftSemantic = semanticGeneration(left.generation)
  const rightSemantic = semanticGeneration(right.generation)
  const keys = new Set([
    ...Object.keys(leftSemantic),
    ...Object.keys(rightSemantic),
  ])
  for (const key of [...keys].sort()) {
    if (
      canonicalJson(leftSemantic[key]) !== canonicalJson(rightSemantic[key])
    ) {
      fields.push(
        key === 'policyIds' ? 'policy configuration identifiers' : key,
      )
    }
  }
  return fields
}

export function describeConfigIncompatibility(
  source: string,
  fields: readonly string[],
): string {
  return `${source}: incompatible generation configuration (${fields.join(', ')})`
}

export function seedWorkflowFailure(
  workflow: SeedWorkflow,
  seedsMatch: boolean,
): string | null {
  if (workflow === 'shared' && !seedsMatch) {
    return 'master seeds differ; the designated production workflow requires one shared master seed'
  }
  return null
}
