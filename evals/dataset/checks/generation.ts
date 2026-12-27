/** Checks on generated games: determinism, coverage and policy isolation. */
import { readdirSync, readFileSync } from 'node:fs'
import { join, relative, sep } from 'node:path'
import {
  applyAction,
  getPlayerObservation,
  initializeGame,
} from '@literature/game-engine'
import {
  canonicalJson,
  collectVersions,
  createStats,
  playGame,
  randomPolicy,
} from '@literature/simulator'
import type {
  GenerationConfig,
  GenerationStats,
  PolicyInput,
} from '@literature/simulator'

function listFiles(directory: string): string[] {
  return readdirSync(directory, { recursive: true, withFileTypes: true })
    .filter((entry) => entry.isFile())
    .map((entry) =>
      relative(directory, join(entry.parentPath, entry.name))
        .split(sep)
        .join('/'),
    )
    .sort()
}

/** Byte-for-byte comparison of two dataset directories. */
export function directoryDifferences(left: string, right: string): string[] {
  const names = listFiles(left)
  if (names.join() !== listFiles(right).join()) return ['file lists differ']
  if (names.length === 0) return ['no files to compare']
  return names.filter(
    (name) =>
      !readFileSync(join(left, name)).equals(readFileSync(join(right, name))),
  )
}

export const ACTIVE_PHASES = [
  'question',
  'set_selection',
  'assignment',
  'teammate_selection',
  'turn_vote',
  'endgame_idle',
  'endgame_vote',
] as const

export const EXPECTED_EVENTS = [
  'ASSIGNMENT_STARTED',
  'CARD_REQUEST_RESOLVED',
  'DECLARATION_RESOLVED:assignment_timeout',
  'DECLARATION_RESOLVED:correct',
  'DECLARATION_RESOLVED:incorrect',
  'ENDGAME_STARTED',
  'GAME_FINISHED',
  'GAME_INITIALIZED',
  'QUESTION_TIMED_OUT',
  'SCORE_UPDATED',
  'SET_AWARDED',
  'SET_LOCKED',
  'SET_SELECTION_CANCELLED',
  'SET_SELECTION_STARTED',
  'TEAMMATE_SELECTED:choice',
  'TEAMMATE_SELECTED:random',
  'TEAMMATE_SELECTION_REQUIRED',
  'TURN_STARTED',
  'VOLUNTEER_REGISTERED',
  'VOTE_CAST',
  'VOTE_RESOLVED:majority',
  'VOTE_RESOLVED:random',
  'VOTE_ROUND_FAILED',
  'VOTE_ROUND_STARTED',
] as const

/** Phases, deadline expiries and events that no batch reached. */
export function coverageGaps(batches: readonly GenerationStats[]): string[] {
  const reached = (
    pick: (stats: GenerationStats) => Readonly<Record<string, number>>,
    key: string,
  ) => batches.some((stats) => (pick(stats)[key] ?? 0) > 0)
  return [
    ...ACTIVE_PHASES.filter(
      (phase) => !reached((s) => s.gamesByPhase, phase),
    ).map((phase) => `phase ${phase}`),
    ...ACTIVE_PHASES.filter(
      (phase) => !reached((s) => s.gamesByExpiry, phase),
    ).map((phase) => `deadline in ${phase}`),
    ...EXPECTED_EVENTS.filter(
      (event) => !reached((s) => s.gamesByEvent, event),
    ).map((event) => `event ${event}`),
  ]
}

/**
 * Random idling almost never silences all three seats at once in an endgame,
 * so this policy stays silent only there, forcing the automatic endgame lock.
 */
export function silentEndgameStats(
  masterSeed: string,
  config: GenerationConfig,
): GenerationStats {
  const versions = collectVersions()
  const { stats, add } = createStats()
  for (let gameIndex = 0; gameIndex < config.games; gameIndex += 1) {
    const { summary } = playGame(
      { masterSeed, config, gameIndex, versions },
      {
        policyFor: () => ({
          id: 'silent-endgame-idle',
          decide: (input) =>
            input.observation.legalActions.kind === 'endgame_idle'
              ? null
              : randomPolicy.decide(input),
        }),
      },
    )
    add(summary)
  }
  return stats
}

const INPUT_KEYS = 'observation,random'
const OBSERVATION_KEYS = 'legalActions,ownHand,playerId,public'
const keys = (value: object) => Object.keys(value).sort().join()

/**
 * Plays games while recording what each policy receives, then replays them and
 * compares every input with what the engine authorizes for that seat.
 */
export function isolationCheck(
  masterSeed: string,
  config: GenerationConfig,
): { readonly decisions: number; readonly failures: string[] } {
  const versions = collectVersions()
  const failures: string[] = []
  let decisions = 0

  for (let gameIndex = 0; gameIndex < config.games; gameIndex += 1) {
    const inputs: PolicyInput[] = []
    const { replay } = playGame(
      { masterSeed, config, gameIndex, versions },
      {
        policyFor: () => ({
          id: 'recording',
          decide: (input) => {
            inputs.push(input)
            return randomPolicy.decide(input)
          },
        }),
      },
    )
    const fail = (detail: string) =>
      failures.push(`game ${gameIndex}: ${detail}`)

    const started = initializeGame(
      { gameId: replay.gameId, seats: replay.init.seats },
      { nowMs: replay.init.startTimeMs, randomWords: replay.init.randomWords },
    )
    if (!started.ok) {
      fail('could not replay')
      continue
    }
    let state = started.state
    let next = 0
    for (const step of replay.steps) {
      if (step.command.actor.kind === 'player') {
        const input = inputs[next]
        next += 1
        decisions += 1
        const authorized = getPlayerObservation(
          state,
          step.command.actor.playerId,
          step.nowMs,
        )
        if (!input) fail('a command has no matching policy input')
        else {
          if (keys(input) !== INPUT_KEYS) fail('unexpected input fields')
          if (keys(input.random) !== 'int') fail('unexpected random fields')
          if (keys(input.observation) !== OBSERVATION_KEYS) {
            fail('unexpected observation fields')
          }
          if (canonicalJson(input.observation) !== canonicalJson(authorized)) {
            fail('observation differs from the engine’s')
          }
          if (input.observation.public.finalHands !== null) {
            fail('final hands were visible')
          }
          if (!Object.isFrozen(input.observation))
            fail('observation is mutable')
          const text = JSON.stringify(input.observation)
          if (text.includes(masterSeed)) fail('the seed is visible')
        }
      }
      const result = applyAction(state, step.command, {
        nowMs: step.nowMs,
        randomWords: step.randomWords,
      })
      if (!result.ok) {
        fail('could not replay')
        break
      }
      state = result.state
    }
    if (next !== inputs.length) fail('a policy input has no matching command')
    if (!/^[0-9a-f]{32}$/.test(replay.gameId)) fail('game ID is not opaque')
  }
  return { decisions, failures }
}
