/** The policies a configuration can name, and how a game's seats are filled. */
import { HEURISTICS, heuristicPolicy } from '../agents/heuristic.ts'
import { randomPolicy } from '../agents/random.ts'
import type { Policy } from '../agents/types.ts'
import { canonicalJson, sha256Hex } from '../record/canonical.ts'
import type { RandomStream } from '../rng/streams.ts'
import type { DifficultyRule } from './config.ts'

/** Name, version and a hash of the settings: other settings, other policy. */
const heuristics = Object.entries(HEURISTICS).map(([name, settings]) => {
  const hash = sha256Hex(canonicalJson(settings)).slice(0, 8)
  return [name, heuristicPolicy(`${name}/1/${hash}`, settings)] as const
})

export const POLICIES: Readonly<Record<string, Policy>> = Object.freeze(
  Object.fromEntries([['random-legal', randomPolicy], ...heuristics]),
)

/**
 * One kind of table and how often it is used. `teams` gives one policy to each
 * team, with sides drawn. `seats` draws a policy for every seat separately.
 */
export type RosterRule =
  | {
      readonly weight: number
      readonly teams: readonly [string, string]
      readonly difficulty?: DifficultyRule
      readonly teamRatings?: readonly [number, number]
    }
  | {
      readonly weight: number
      readonly seats: readonly string[]
      readonly difficulty?: DifficultyRule
    }

export function policyNames(rule: RosterRule): readonly string[] {
  return 'teams' in rule ? rule.teams : rule.seats
}

export interface DrawnRoster {
  readonly policies: Policy[]
  readonly rule: RosterRule
  /** 0 when team 0 sits in even seats. Seats rules use 0. */
  readonly side: number
}

/** One policy per seat, in seat order. */
export function drawRoster(
  mix: readonly RosterRule[],
  stream: RandomStream,
): DrawnRoster {
  const random = stream.source()
  const total = mix.reduce((sum, rule) => sum + rule.weight, 0)
  let left = random.int(total)
  const rule = mix.find(({ weight }) => {
    left -= weight
    return left < 0
  }) as RosterRule
  const side = 'teams' in rule ? random.int(2) : 0
  const names =
    'teams' in rule
      ? [0, 1, 2, 3, 4, 5].map((seat) => rule.teams[(seat + side) % 2])
      : [0, 1, 2, 3, 4, 5].map(() => rule.seats[random.int(rule.seats.length)])
  return { policies: names.map((name) => POLICIES[name]), rule, side }
}
