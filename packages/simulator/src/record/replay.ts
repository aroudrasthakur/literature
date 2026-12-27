/**
 * The `replays` record and its check. A replay needs only what it records: no
 * seed, no policy and no generator logic.
 */
import {
  applyAction,
  initializeGame,
  isGameFinished,
  RULESET,
  validateInvariants,
} from '@literature/game-engine'
import type { Command, GameState, Seat } from '@literature/game-engine'
import { automaticResultOf, turnProblem } from './actors.ts'
import type { AutomaticResult, ExpiryCause, OtherTurn } from './actors.ts'
import { canonicalJson, sha256Hex } from './canonical.ts'
import { replayRow } from './schema.ts'
import type { GameRow, RosterEntry } from './schema.ts'

export interface Versions {
  readonly engineCommit: string | null
  readonly engineSourceHash: string
  readonly rulesetId: string
  readonly rulesetVersion: string
  readonly generatorVersion: string
  readonly generatorSourceHash: string
  readonly streamVersion: string
  readonly nodeVersion: string
}

export interface ReplayStep {
  readonly command: Command
  readonly nowMs: number
  /** Only the words the engine consumed. */
  readonly randomWords: readonly number[]
  readonly trigger: 'player' | 'deadline'
  /** Chance the policy gave this action. Null for deadlines or if undefined. */
  readonly actionProbability: number | null
  /** The other seats that had a turn: waits by time, then by seat. */
  readonly turns: readonly OtherTurn[]
  /** Why the deadline passed and what the engine then did. Null for players. */
  readonly expiryCause: ExpiryCause | null
  readonly automaticResult: AutomaticResult | null
}

export type Termination = 'finished' | 'truncated'

export interface Truncation {
  readonly reason: 'transition_limit'
  readonly transitions: number
}

export interface ReplayRow {
  readonly schemaVersion: string
  readonly gameId: string
  readonly versions: Versions
  readonly seeds: {
    readonly corpus: string
    readonly dealIndex: number
    readonly gameIndex: number
    readonly streamVersion: string
  }
  readonly dealGroupId: string
  readonly provenance: GameRow['provenance']
  readonly tags: readonly string[]
  readonly roster: readonly RosterEntry[]
  readonly init: {
    readonly seats: readonly Seat[]
    readonly startTimeMs: number
    readonly randomWords: readonly number[]
  }
  readonly steps: readonly ReplayStep[]
  readonly termination: Termination
  readonly truncation: Truncation | null
  readonly finalHash: string
  readonly parent: null
}

export function stateHash(state: GameState): string {
  return sha256Hex(canonicalJson(state))
}

export type ReplayResult =
  | { readonly ok: true; readonly state: GameState }
  | { readonly ok: false; readonly failure: string }

export function verifyReplay(row: ReplayRow): ReplayResult {
  const fail = (failure: string): ReplayResult => ({ ok: false, failure })
  try {
    replayRow(row, 'replays')
  } catch (error) {
    return fail((error as Error).message)
  }
  if (
    row.versions.rulesetId !== RULESET.id ||
    row.versions.rulesetVersion !== RULESET.version
  ) {
    return fail('ruleset differs from the installed engine')
  }
  const started = initializeGame(
    { gameId: row.gameId, seats: row.init.seats },
    { nowMs: row.init.startTimeMs, randomWords: row.init.randomWords },
  )
  if (!started.ok) return fail(`initialization: ${started.error.code}`)
  if (started.randomWordsConsumed !== row.init.randomWords.length) {
    return fail('initialization consumed a different number of words')
  }
  let state = started.state
  for (const [index, step] of row.steps.entries()) {
    const result = applyAction(state, step.command, {
      nowMs: step.nowMs,
      randomWords: step.randomWords,
    })
    if (!result.ok) return fail(`step ${index}: ${result.error.code}`)
    if (result.randomWordsConsumed !== step.randomWords.length) {
      return fail(`step ${index}: consumed a different number of words`)
    }
    const trigger = step.command.actor.kind === 'system' ? 'deadline' : 'player'
    if (step.trigger !== trigger) return fail(`step ${index}: wrong trigger`)
    const problem = turnProblem(state, step)
    if (problem) return fail(`step ${index}: ${problem}`)
    const automatic =
      trigger === 'deadline' ? automaticResultOf(result.events) : null
    if (step.automaticResult !== automatic) {
      return fail(`step ${index}: the automatic result is wrong`)
    }
    const violations = validateInvariants(result.state)
    if (violations.length > 0) {
      return fail(`step ${index}: invariant ${violations[0].code}`)
    }
    state = result.state
  }
  if (stateHash(state) !== row.finalHash) return fail('final hash differs')
  const termination: Termination = isGameFinished(state)
    ? 'finished'
    : 'truncated'
  if (row.termination !== termination) return fail('wrong termination status')
  if ((row.truncation === null) !== (termination === 'finished')) {
    return fail('truncation detail does not match the status')
  }
  return { ok: true, state }
}
