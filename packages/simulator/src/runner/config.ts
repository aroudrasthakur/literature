/**
 * Settings that change the data. The master seed, worker count and output
 * directory are passed separately and are not part of the configuration hash.
 */
import type { PublicPhaseView } from '@literature/game-engine/client'
import { canonicalJson, sha256Hex } from '../record/canonical.ts'
import { parseCorpus } from '../rng/streams.ts'

export type ActivePhaseKind = Exclude<PublicPhaseView['kind'], 'finished'>

export interface TimeRange {
  readonly minMs: number
  readonly maxMs: number
}

export interface GenerationConfig {
  readonly corpus: string
  readonly games: number
  /** Accepted transitions before a game is marked truncated. */
  readonly transitionLimit: number
  readonly startTimeMs: number
  /**
   * Chance per decision, in thousandths, that a seat submits nothing. It does
   * not look at the hand. It exists to reach deadline transitions.
   */
  readonly idlePerMille: number
  readonly thinkingTimeMs: Readonly<Record<ActivePhaseKind, TimeRange>>
  readonly shards: number
  /** Fixes which split a deal group belongs to. Restricted. */
  readonly splitSalt: string
}

export const DEFAULT_CONFIG: GenerationConfig = {
  corpus: 'dev',
  games: 100,
  transitionLimit: 800,
  startTimeMs: 0,
  idlePerMille: 0,
  thinkingTimeMs: {
    question: { minMs: 500, maxMs: 27_000 },
    set_selection: { minMs: 500, maxMs: 9_000 },
    assignment: { minMs: 1_000, maxMs: 54_000 },
    teammate_selection: { minMs: 500, maxMs: 27_000 },
    turn_vote: { minMs: 500, maxMs: 54_000 },
    endgame_idle: { minMs: 500, maxMs: 27_000 },
    endgame_vote: { minMs: 500, maxMs: 54_000 },
  },
  shards: 1,
  splitSalt: 'literature',
}

function integer(name: string, value: unknown, min: number, max: number) {
  if (!Number.isInteger(value)) {
    throw new Error(`${name} must be an integer`)
  }
  if ((value as number) < min || (value as number) > max) {
    throw new Error(`${name} must be from ${min} to ${max}`)
  }
}

function knownKeys(name: string, value: object, allowed: object): void {
  for (const key of Object.keys(value)) {
    if (!Object.hasOwn(allowed, key)) {
      throw new Error(`Unknown ${name} setting: ${key}`)
    }
  }
}

export function resolveConfig(
  overrides: Partial<GenerationConfig> = {},
): GenerationConfig {
  knownKeys('configuration', overrides, DEFAULT_CONFIG)
  knownKeys(
    'thinking time',
    overrides.thinkingTimeMs ?? {},
    DEFAULT_CONFIG.thinkingTimeMs,
  )
  const config: GenerationConfig = {
    ...DEFAULT_CONFIG,
    ...overrides,
    thinkingTimeMs: {
      ...DEFAULT_CONFIG.thinkingTimeMs,
      ...overrides.thinkingTimeMs,
    },
  }
  parseCorpus(config.corpus)
  integer('games', config.games, 1, 10_000_000)
  integer('transitionLimit', config.transitionLimit, 1, 100_000)
  integer('startTimeMs', config.startTimeMs, 0, 2 ** 40)
  integer('idlePerMille', config.idlePerMille, 0, 1000)
  integer('shards', config.shards, 1, 1024)
  if (typeof config.splitSalt !== 'string' || !config.splitSalt.length) {
    throw new Error('splitSalt must be text')
  }
  for (const [phase, range] of Object.entries(config.thinkingTimeMs)) {
    integer(`${phase}.minMs`, range.minMs, 0, 60_000)
    integer(`${phase}.maxMs`, range.maxMs, range.minMs, 60_000)
  }
  return config
}

export type PublicConfig = Omit<GenerationConfig, 'splitSalt'>

export function publicConfig(config: GenerationConfig): PublicConfig {
  const { splitSalt, ...rest } = config
  void splitSalt
  return rest
}

export function configHash(config: PublicConfig): string {
  return sha256Hex(canonicalJson(config))
}
