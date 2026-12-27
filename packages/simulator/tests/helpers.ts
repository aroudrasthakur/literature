import { applyAction, initializeGame } from '@literature/game-engine'
import type { GameState } from '@literature/game-engine'
import {
  collectVersions,
  everyPhase,
  playGame,
  resolveConfig,
} from '../src/index.ts'
import type { ConfigOverrides, ReplayRow, ReplayStep } from '../src/index.ts'

/** Public test value. It must never generate a dataset. */
export const TEST_SEED = `${'0'.repeat(63)}1`

export const VERSIONS = collectVersions()

/** Random play in which every seat acts in time, unless a test says so. */
export const PLAIN: ConfigOverrides = {
  corpus: 'test',
  rosterMix: [{ weight: 1, seats: ['random-legal'] }],
  waitPerMille: everyPhase(0),
  overrunPerMille: 0,
}

export function play(
  gameIndex: number,
  overrides: ConfigOverrides = {},
  options: Parameters<typeof playGame>[1] = {},
  masterSeed = TEST_SEED,
) {
  const config = resolveConfig({ ...PLAIN, ...overrides })
  return playGame(
    { masterSeed, config, gameIndex, versions: VERSIONS },
    options,
  )
}

/** Each recorded step with the engine state it was applied to. */
export function* walk(
  replay: ReplayRow,
): Generator<{ state: GameState; step: ReplayStep }, GameState> {
  const started = initializeGame(
    { gameId: replay.gameId, seats: replay.init.seats },
    { nowMs: replay.init.startTimeMs, randomWords: replay.init.randomWords },
  )
  if (!started.ok) throw new Error(started.error.code)
  let state = started.state
  for (const step of replay.steps) {
    yield { state, step }
    const result = applyAction(state, step.command, {
      nowMs: step.nowMs,
      randomWords: step.randomWords,
    })
    if (!result.ok) throw new Error(result.error.code)
    state = result.state
  }
  return state
}
