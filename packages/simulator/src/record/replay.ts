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
  readonly memoryVersion: string
  readonly beliefProvider: string
}

export interface ReplayStep {
  readonly command: Command
  readonly nowMs: number
  /** Only the words the engine consumed. */
  readonly randomWords: readonly number[]
  readonly trigger: 'player' | 'deadline'
  /** Chance the policy gave this action. Null for deadlines or if undefined. */
  readonly actionProbability: number | null
  /** Retention used by the acting policy. Null for a deadline. */
  readonly actorMemory: {
    readonly public: 'all' | readonly number[]
    readonly own: 'all' | readonly number[]
  } | null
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

interface SeatRetention {
  public: Set<number>
  own: Set<number>
  gonePublic: Set<number>
  goneOwn: Set<number>
}

function snapshotProblem(
  row: ReplayRow,
  stepIndex: number,
  step: ReplayStep,
  seen: Map<string, SeatRetention>,
  privateCount: ReadonlyMap<string, number>,
): string | null {
  const check = (
    seatId: string,
    snapshot: ReplayStep['actorMemory'],
    asked: boolean,
  ): string | null => {
    const seat = row.roster.find((entry) => entry.seatId === seatId)
    if (!seat)
      return `game ${row.gameId} step ${stepIndex} seat ${seatId}: missing roster`
    if (!asked) {
      return snapshot === null
        ? null
        : `game ${row.gameId} step ${stepIndex} seat ${seatId}: unexpected snapshot`
    }
    if (!snapshot) {
      return `game ${row.gameId} step ${stepIndex} seat ${seatId}: missing snapshot`
    }
    const rating100 = seat.difficulty === 100
    if (
      (snapshot.public === 'all') !== rating100 ||
      (snapshot.own === 'all') !== rating100
    ) {
      return `game ${row.gameId} step ${stepIndex} seat ${seatId}: wrong all marker`
    }
    if (snapshot.public !== 'all') {
      for (const [position, index] of snapshot.public.entries()) {
        if (index > stepIndex) {
          return `game ${row.gameId} step ${stepIndex} seat ${seatId}: future entry p:${index}`
        }
        if (position > 0 && index <= snapshot.public[position - 1]) {
          return `game ${row.gameId} step ${stepIndex} seat ${seatId}: public order`
        }
      }
    }
    if (snapshot.own !== 'all') {
      const delivered = privateCount.get(seatId) ?? 0
      for (const [position, index] of snapshot.own.entries()) {
        if (position > 0 && index <= snapshot.own[position - 1]) {
          return `game ${row.gameId} step ${stepIndex} seat ${seatId}: private order`
        }
        if (index >= delivered) {
          return `game ${row.gameId} step ${stepIndex} seat ${seatId}: private entry s:${index} does not exist`
        }
      }
    }
    if (snapshot.public !== 'all' && snapshot.own !== 'all') {
      const capacity = seat.capacity
      const size = snapshot.public.length + snapshot.own.length
      if (capacity !== null && size > capacity) {
        return `game ${row.gameId} step ${stepIndex} seat ${seatId}: capacity exceeded`
      }
    }
    const previous = seen.get(seatId) ?? {
      public: new Set<number>(),
      own: new Set<number>(),
      gonePublic: new Set<number>(),
      goneOwn: new Set<number>(),
    }
    if (snapshot.public === 'all' || snapshot.own === 'all') {
      seen.set(seatId, previous)
      return null
    }
    const currentPublic = new Set(snapshot.public)
    const currentOwn = new Set(snapshot.own)
    for (const index of currentPublic) {
      if (previous.gonePublic.has(index)) {
        return `game ${row.gameId} step ${stepIndex} seat ${seatId}: returned entry p:${index}`
      }
    }
    for (const index of currentOwn) {
      if (previous.goneOwn.has(index)) {
        return `game ${row.gameId} step ${stepIndex} seat ${seatId}: returned entry s:${index}`
      }
    }
    const gonePublic = new Set(previous.gonePublic)
    const goneOwn = new Set(previous.goneOwn)
    for (const index of previous.public) {
      if (!currentPublic.has(index)) gonePublic.add(index)
    }
    for (const index of previous.own) {
      if (!currentOwn.has(index)) goneOwn.add(index)
    }
    seen.set(seatId, {
      public: currentPublic,
      own: currentOwn,
      gonePublic,
      goneOwn,
    })
    return null
  }

  if (step.command.actor.kind === 'player') {
    const problem = check(step.command.actor.playerId, step.actorMemory, true)
    if (problem) return problem
  } else if (step.actorMemory !== null) {
    return `game ${row.gameId} step ${stepIndex}: deadline stored a snapshot`
  }
  for (const turn of step.turns) {
    const asked = turn.disposition === 'WAIT'
    const problem = check(turn.seatId, turn.memory, asked)
    if (problem) return problem
  }
  return null
}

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
  const retention = new Map<string, SeatRetention>()
  const privateCount = new Map<string, number>()
  for (const seat of row.init.seats) privateCount.set(seat.playerId, 1)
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
    const memoryProblem = snapshotProblem(
      row,
      index,
      step,
      retention,
      privateCount,
    )
    if (memoryProblem) return fail(memoryProblem)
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
    if (step.command.actor.kind === 'player') {
      const action = step.command.action.type
      if (action === 'CAST_VOTE' || action === 'SUBMIT_DECLARATION') {
        const seatId = step.command.actor.playerId
        privateCount.set(seatId, (privateCount.get(seatId) ?? 1) + 1)
      }
    }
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
