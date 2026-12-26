import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { getPlayerObservation, initializeGame } from '@literature/game-engine'
import {
  chooseSimulationAction,
  runSimulationGame,
} from '../../generators/simulations.ts'
import { createSeededRng, pickIndex } from '../../helpers/rng.ts'
import { runSimulationsConcurrent } from '../../helpers/simulation-pool.ts'
import { SEATS } from '../../helpers/seats.ts'
import { sequentialTape } from '../../helpers/tape.ts'
import { resolveFixture } from '../../helpers/states.ts'
import type { SimulationConfig } from '../../types.ts'

const randomLegal: SimulationConfig = {
  schemaVersion: 1,
  name: 'random-legal',
  seedStart: 1,
  numberOfGames: 2,
  maxTransitionsPerGame: 800,
  agents: [
    { seat: 0, strategy: 'random' },
    { seat: 1, strategy: 'random' },
    { seat: 2, strategy: 'random' },
    { seat: 3, strategy: 'random' },
    { seat: 4, strategy: 'random' },
    { seat: 5, strategy: 'random' },
  ],
  assertInvariantsAfterEveryTransition: true,
  saveFailingSeeds: true,
}

const mixed: SimulationConfig = {
  ...randomLegal,
  name: 'mixed',
  agents: [
    { seat: 0, strategy: 'random' },
    { seat: 1, strategy: 'request-heavy' },
    { seat: 2, strategy: 'declaration-heavy' },
    { seat: 3, strategy: 'timeout-heavy' },
    { seat: 4, strategy: 'random' },
    { seat: 5, strategy: 'request-heavy' },
  ],
}

describe('simulation reliability', () => {
  it('is deterministic across repeated runs and concurrency levels', async () => {
    const first = runSimulationGame(11, randomLegal)
    const second = runSimulationGame(11, randomLegal)
    assert.deepEqual(first, second)

    const sequential = await runSimulationsConcurrent(
      [11, 12, 13],
      randomLegal,
      1,
    )
    const concurrent = await runSimulationsConcurrent(
      [11, 12, 13],
      randomLegal,
      2,
    )
    assert.deepEqual(sequential.results, concurrent.results)
    assert.equal(
      sequential.results.every((result) => result !== undefined),
      true,
    )
  })

  it('samples multiple legal ownership combinations from authorized observations', () => {
    const state = resolveFixture('assignment-set1')
    const observation = getPlayerObservation(state, 'A1', 5_001)
    const seen = new Set<string>()
    for (let seed = 1; seed <= 40; seed += 1) {
      const action = chooseSimulationAction(
        observation,
        createSeededRng(seed),
        'random',
      )
      if (action?.type === 'SUBMIT_DECLARATION') {
        seen.add(JSON.stringify(action.assignments))
      }
    }
    assert.ok(seen.size > 1)
    assert.equal('hands' in observation, false)
  })

  it('truncates when the transition budget is exhausted', () => {
    const result = runSimulationGame(5, {
      ...randomLegal,
      maxTransitionsPerGame: 1,
    })
    assert.equal(result.status, 'truncated')
    assert.equal(result.reason, 'max-transitions')
    assert.equal(result.diagnostics?.prolonged, true)
    assert.ok((result.trace?.length ?? 0) > 0)
  })

  it('does not let LCG low bits lock declaration-heavy agents out of declaring', () => {
    const rng = createSeededRng(3756)
    const declareRolls = Array.from({ length: 20 }, () => pickIndex(rng, 2))
    assert.equal(declareRolls.includes(0), true)
    assert.equal(declareRolls.includes(1), true)
  })

  it('completes the previously truncated mixed-strategy seeds within 800 transitions', () => {
    for (const seed of [3756, 4557]) {
      const result = runSimulationGame(seed, mixed)
      assert.equal(result.status, 'completed')
      assert.equal(result.reason, 'finished')
      assert.ok(result.transitions <= 800)
      assert.equal(result.violations, 0)
    }
  })

  it('uses the supplied strategy configuration rather than a default', () => {
    const differences = [21, 22, 23, 24, 25].filter((seed) => {
      const random = runSimulationGame(seed, randomLegal)
      const mixedResult = runSimulationGame(seed, mixed)
      return JSON.stringify(random) !== JSON.stringify(mixedResult)
    })
    assert.ok(differences.length > 0)
  })

  it('cancels before execution, during execution, and near completion', async () => {
    const before = await runSimulationsConcurrent([1, 2, 3], randomLegal, 1, {
      shouldStop: () => true,
    })
    assert.equal(before.results.length, 0)
    assert.equal(before.cancelled, 3)

    let completed = 0
    const during = await runSimulationsConcurrent(
      [1, 2, 3, 4],
      randomLegal,
      1,
      {
        shouldStop: () => completed >= 1,
        onResult: () => {
          completed += 1
        },
      },
    )
    assert.equal(during.results.length, 1)
    assert.equal(during.cancelled, 3)

    let near = 0
    const ending = await runSimulationsConcurrent([1, 2, 3], randomLegal, 1, {
      shouldStop: () => near >= 2,
      onResult: () => {
        near += 1
      },
    })
    assert.equal(ending.results.length, 2)
    assert.equal(ending.cancelled, 1)
  })

  it('falls back after worker crashes without rerunning completed seeds', async () => {
    const crashUrl = new URL('./workers/crash-worker.ts', import.meta.url)
    const pool = await runSimulationsConcurrent([31, 32], randomLegal, 2, {
      workerUrl: crashUrl,
    })
    assert.equal(pool.results.length, 2)
    assert.equal(
      pool.results.every(
        (result) =>
          result.status === 'completed' ||
          result.status === 'truncated' ||
          result.status === 'failed',
      ),
      true,
    )
    assert.ok(pool.workerFailures > 0)
    const sequential = [
      runSimulationGame(31, randomLegal),
      runSimulationGame(32, randomLegal),
    ]
    assert.deepEqual(pool.results, sequential)
  })

  it('falls back when worker initialization fails', async () => {
    const missing = new URL('./workers/missing-worker.ts', import.meta.url)
    const pool = await runSimulationsConcurrent([41, 42], randomLegal, 2, {
      workerUrl: missing,
    })
    assert.equal(pool.results.length, 2)
    assert.deepEqual(pool.results, [
      runSimulationGame(41, randomLegal),
      runSimulationGame(42, randomLegal),
    ])
  })

  it('does not give simulation agents hidden opponent cards', () => {
    const init = initializeGame(
      { gameId: 'obs', seats: SEATS },
      { nowMs: 0, randomWords: sequentialTape(80, 3) },
    )
    assert.equal(init.ok, true)
    if (!init.ok) return
    const observation = getPlayerObservation(init.state, 'A1', 1)
    const own =
      init.state.hands.find((hand) => hand.playerId === 'A1')?.cards ?? []
    assert.deepEqual([...observation.ownHand].sort(), [...own].sort())
    assert.equal('hands' in observation, false)
  })
})
