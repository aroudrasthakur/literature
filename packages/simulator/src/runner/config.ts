/**
 * Settings that change the data. The master seed, worker count and output
 * directory are passed separately and are not part of the configuration hash.
 */
import type { PublicPhaseView } from '@literature/game-engine/client'
import { canonicalJson, sha256Hex } from '../record/canonical.ts'
import { parseCorpus } from '../rng/streams.ts'
import { POLICIES, policyNames } from './policies.ts'
import type { RosterRule } from './policies.ts'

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
    if (Object.keys(rule).length !== 2 || !Array.isArray(names)) {
      throw new Error('A rosterMix entry needs a weight and teams or seats')
    }
    if ('teams' in rule ? names.length !== 2 : names.length === 0) {
      throw new Error('teams needs two policies, seats at least one')
    }
    for (const name of names) {
      if (!Object.hasOwn(POLICIES, name)) {
        throw new Error(`Unknown policy: ${name}`)
      }
    }
  }
}

export type ConfigOverrides = Partial<
  Omit<GenerationConfig, 'waitPerMille' | 'thinkingTimeMs'>
> & {
  readonly waitPerMille?: Partial<GenerationConfig['waitPerMille']>
  readonly thinkingTimeMs?: Partial<GenerationConfig['thinkingTimeMs']>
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
  }
  parseCorpus(config.corpus)
  integer('games', config.games, 1, 10_000_000)
  integer('transitionLimit', config.transitionLimit, 1, 100_000)
  integer('startTimeMs', config.startTimeMs, 0, 2 ** 40)
  integer('overrunPerMille', config.overrunPerMille, 0, 1000)
  checkRosterMix(config.rosterMix)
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
