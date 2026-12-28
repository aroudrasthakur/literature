/**
 * Settings that change the data. The master seed, worker count and output
 * directory are passed separately and are not part of the configuration hash.
 */
import type { PublicPhaseView } from '@literature/game-engine/client'
import { DEFAULT_MEMORY, resolveMemory } from '../memory/config.ts'
import type { MemoryCoefficients } from '../memory/config.ts'
import { canonicalJson, sha256Hex } from '../record/canonical.ts'
import { parseCorpus } from '../rng/streams.ts'
import { POLICIES, policyNames } from './policies.ts'
import type { RosterRule } from './policies.ts'

export type DifficultyRule =
  | { readonly kind: 'fixed'; readonly rating: number }
  | {
      readonly kind: 'per_game' | 'per_team' | 'per_seat'
      readonly ratings: readonly {
        readonly rating: number
        readonly weight: number
      }[]
    }

export type ActivePhaseKind = Exclude<PublicPhaseView['kind'], 'finished'>

export interface TimeRange {
  readonly minMs: number
  readonly medianMs: number
  readonly maxMs: number
}

export interface GenerationConfig {
  readonly corpus: string
  readonly games: number
  /** Accepted transitions before a game is marked truncated. */
  readonly transitionLimit: number
  readonly startTimeMs: number
  /** Which policies play, and how often. Restricted. */
  readonly rosterMix: readonly RosterRule[]
  /**
   * Chance per decision, in thousandths, that a seat waits instead of acting.
   * It does not look at the hand or at what the policy would do.
   */
  readonly waitPerMille: Readonly<Record<ActivePhaseKind, number>>
  /** Chance per turn, in thousandths, that a seat misses the deadline. */
  readonly overrunPerMille: number
  readonly thinkingTimeMs: Readonly<Record<ActivePhaseKind, TimeRange>>
  readonly shards: number
  /** Fixes which split a deal group belongs to. Restricted. */
  readonly splitSalt: string
  /** Global memory-rating rule. Default is fixed 100. */
  readonly difficulty: DifficultyRule
  /** Every forgetting coefficient. Hashed into memoryConfigId. */
  readonly memory: MemoryCoefficients
  /** `symbolic-v1/<hash>`. Derived; not an independent setting. */
  readonly memoryConfigId: string
}

/** The same value for every phase. */
export function everyPhase<T>(value: T): Record<ActivePhaseKind, T> {
  return {
    question: value,
    set_selection: value,
    assignment: value,
    teammate_selection: value,
    turn_vote: value,
    endgame_idle: value,
    endgame_vote: value,
  }
}

export const DEFAULT_CONFIG: GenerationConfig = {
  corpus: 'dev',
  games: 100,
  transitionLimit: 800,
  startTimeMs: 0,
  rosterMix: [
    { weight: 30, teams: ['heuristic-balanced', 'heuristic-balanced'] },
    { weight: 10, teams: ['heuristic-cautious', 'heuristic-cautious'] },
    { weight: 10, teams: ['heuristic-bold', 'heuristic-bold'] },
    { weight: 10, teams: ['heuristic-basic', 'heuristic-basic'] },
    {
      weight: 30,
      seats: [
        'heuristic-balanced',
        'heuristic-cautious',
        'heuristic-bold',
        'heuristic-basic',
      ],
    },
    { weight: 5, teams: ['heuristic-balanced', 'random-legal'] },
    { weight: 5, teams: ['random-legal', 'random-legal'] },
  ],
  waitPerMille: {
    ...everyPhase(10),
    turn_vote: 50,
    endgame_idle: 50,
    endgame_vote: 50,
  },
  overrunPerMille: 10,
  thinkingTimeMs: {
    question: { minMs: 500, medianMs: 6_000, maxMs: 27_000 },
    set_selection: { minMs: 500, medianMs: 3_000, maxMs: 9_000 },
    assignment: { minMs: 1_000, medianMs: 15_000, maxMs: 54_000 },
    teammate_selection: { minMs: 500, medianMs: 5_000, maxMs: 27_000 },
    turn_vote: { minMs: 500, medianMs: 8_000, maxMs: 54_000 },
    endgame_idle: { minMs: 500, medianMs: 6_000, maxMs: 27_000 },
    endgame_vote: { minMs: 500, medianMs: 8_000, maxMs: 54_000 },
  },
  shards: 1,
  splitSalt: 'literature',
  difficulty: { kind: 'fixed', rating: 100 },
  memory: DEFAULT_MEMORY,
  memoryConfigId: `symbolic-v1/${sha256Hex(canonicalJson(DEFAULT_MEMORY)).slice(0, 16)}`,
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

function checkRosterMix(mix: readonly RosterRule[]): void {
  if (!Array.isArray(mix) || mix.length === 0) {
    throw new Error('rosterMix must be a list')
  }
  for (const rule of mix as readonly RosterRule[]) {
    integer('rosterMix weight', rule.weight, 1, 1_000_000)
    const names = policyNames(rule)
    const keys = Object.keys(rule)
    if (
      !keys.includes('weight') ||
      (!keys.includes('teams') && !keys.includes('seats')) ||
      !Array.isArray(names)
    ) {
      throw new Error('A rosterMix entry needs a weight and teams or seats')
    }
    for (const key of keys) {
      if (
        !['weight', 'teams', 'seats', 'difficulty', 'teamRatings'].includes(key)
      ) {
        throw new Error(`Unknown rosterMix setting: ${key}`)
      }
    }
    if ('teams' in rule ? names.length !== 2 : names.length === 0) {
      throw new Error('teams needs two policies, seats at least one')
    }
    for (const name of names) {
      if (!Object.hasOwn(POLICIES, name)) {
        throw new Error(`Unknown policy: ${name}`)
      }
    }
    if ('difficulty' in rule && rule.difficulty !== undefined) {
      checkDifficulty(rule.difficulty)
    }
    if ('teamRatings' in rule && rule.teamRatings !== undefined) {
      if (!('teams' in rule)) {
        throw new Error('teamRatings needs a teams roster')
      }
      if (rule.difficulty !== undefined) {
        throw new Error(
          'A roster rule cannot set both difficulty and teamRatings',
        )
      }
      if (!Array.isArray(rule.teamRatings) || rule.teamRatings.length !== 2) {
        throw new Error('teamRatings must be two ratings')
      }
      checkRating('teamRatings', rule.teamRatings[0])
      checkRating('teamRatings', rule.teamRatings[1])
    }
  }
}

export type ConfigOverrides = Partial<
  Omit<
    GenerationConfig,
    'waitPerMille' | 'thinkingTimeMs' | 'memory' | 'memoryConfigId'
  >
> & {
  readonly waitPerMille?: Partial<GenerationConfig['waitPerMille']>
  readonly thinkingTimeMs?: Partial<GenerationConfig['thinkingTimeMs']>
  readonly memory?: Partial<MemoryCoefficients>
}

function checkRating(name: string, rating: unknown): void {
  integer(name, rating, 0, 100)
}

function checkDifficulty(rule: DifficultyRule): void {
  if (rule.kind === 'fixed') {
    checkRating('difficulty rating', rule.rating)
    return
  }
  if (
    rule.kind !== 'per_game' &&
    rule.kind !== 'per_team' &&
    rule.kind !== 'per_seat'
  ) {
    throw new Error('Unknown difficulty rule')
  }
  if (!Array.isArray(rule.ratings) || rule.ratings.length === 0) {
    throw new Error('difficulty ratings must be a non-empty list')
  }
  const seen = new Set<number>()
  for (const entry of rule.ratings) {
    checkRating('difficulty rating', entry.rating)
    integer('difficulty weight', entry.weight, 1, 1_000_000)
    if (seen.has(entry.rating)) throw new Error('duplicate difficulty rating')
    seen.add(entry.rating)
  }
}

export function memoryConfigIdOf(memory: MemoryCoefficients): string {
  return `symbolic-v1/${sha256Hex(canonicalJson(memory)).slice(0, 16)}`
}

export function resolveConfig(
  overrides: ConfigOverrides = {},
): GenerationConfig {
  knownKeys('configuration', overrides, DEFAULT_CONFIG)
  knownKeys(
    'thinking time',
    overrides.thinkingTimeMs ?? {},
    DEFAULT_CONFIG.thinkingTimeMs,
  )
  knownKeys('wait', overrides.waitPerMille ?? {}, DEFAULT_CONFIG.waitPerMille)
  const memory = resolveMemory(overrides.memory)
  const config: GenerationConfig = {
    ...DEFAULT_CONFIG,
    ...overrides,
    waitPerMille: {
      ...DEFAULT_CONFIG.waitPerMille,
      ...overrides.waitPerMille,
    },
    thinkingTimeMs: {
      ...DEFAULT_CONFIG.thinkingTimeMs,
      ...overrides.thinkingTimeMs,
    },
    memory,
    memoryConfigId: memoryConfigIdOf(memory),
  }
  parseCorpus(config.corpus)
  integer('games', config.games, 1, 10_000_000)
  integer('transitionLimit', config.transitionLimit, 1, 100_000)
  integer('startTimeMs', config.startTimeMs, 0, 2 ** 40)
  integer('overrunPerMille', config.overrunPerMille, 0, 1000)
  checkRosterMix(config.rosterMix)
  checkDifficulty(config.difficulty)
  integer('shards', config.shards, 1, 1024)
  if (typeof config.splitSalt !== 'string' || !config.splitSalt.length) {
    throw new Error('splitSalt must be text')
  }
  for (const [phase, chance] of Object.entries(config.waitPerMille)) {
    integer(`waitPerMille.${phase}`, chance, 0, 1000)
  }
  for (const [phase, range] of Object.entries(config.thinkingTimeMs)) {
    integer(`${phase}.minMs`, range.minMs, 0, 60_000)
    integer(`${phase}.medianMs`, range.medianMs, range.minMs, 60_000)
    integer(`${phase}.maxMs`, range.maxMs, range.medianMs, 60_000)
  }
  return config
}

export type PublicConfig = Omit<GenerationConfig, 'splitSalt' | 'rosterMix'>

export function publicConfig(config: GenerationConfig): PublicConfig {
  const { splitSalt, rosterMix, ...rest } = config
  void splitSalt
  void rosterMix
  return rest
}

/** Covers the roster too, so different rosters never look alike. */
export function configHash(config: GenerationConfig): string {
  const { splitSalt, ...rest } = config
  void splitSalt
  return sha256Hex(canonicalJson(rest))
}
