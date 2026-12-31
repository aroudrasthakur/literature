/** Run with `node --experimental-strip-types --test ml/bridge/scripted.test.ts`. */
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { createHash } from 'node:crypto'
import { createInterface } from 'node:readline'
import { after, describe, it } from 'node:test'
import { fileURLToPath } from 'node:url'
import {
  applyAction,
  getPublicState,
  initializeGame,
} from '../../packages/game-engine/src/index.ts'
import { createStream } from '../../packages/simulator/src/rng/streams.ts'
import {
  everyPhase,
  resolveConfig,
} from '../../packages/simulator/src/runner/config.ts'
import { playGame } from '../../packages/simulator/src/runner/game.ts'
import { POLICIES } from '../../packages/simulator/src/runner/policies.ts'
import { collectVersions } from '../../packages/simulator/src/version.ts'

const server = spawn(
  process.execPath,
  [
    '--experimental-strip-types',
    fileURLToPath(new URL('engine_server.ts', import.meta.url)),
  ],
  { stdio: ['pipe', 'pipe', 'ignore'] },
)
const lines = createInterface({ input: server.stdout })[Symbol.asyncIterator]()

after(() => server.kill())

async function ask(message: object) {
  server.stdin.write(`${JSON.stringify(message)}\n`)
  return JSON.parse((await lines.next()).value as string)
}

function simulated(seed: number, names: string[], rating: number) {
  const masterSeed = createHash('sha256')
    .update(`literature-bridge/v1|${seed}`)
    .digest('hex')
  const stream = {
    masterSeed,
    corpus: 'live',
    scope: 'game',
    index: 0,
    stream: 'deal',
  } as const
  const { replay } = playGame(
    {
      masterSeed,
      gameIndex: 0,
      versions: collectVersions(),
      config: resolveConfig({
        corpus: 'live',
        waitPerMille: everyPhase(0),
        overrunPerMille: 0,
        difficulty: { kind: 'fixed', rating },
      }),
    },
    {
      policyFor: (playerId) =>
        POLICIES[names[['A1', 'B1', 'A2', 'B2', 'A3', 'B3'].indexOf(playerId)]],
      authored: {
        randomWords: createStream(stream).words(96),
        provenance: 'authored_deal',
        dealGroupId: 'test',
        gameId: 'test',
      },
    },
  )
  const started = initializeGame(
    { gameId: 'test', seats: replay.init.seats },
    { nowMs: 0, randomWords: replay.init.randomWords },
  )
  assert.ok(started.ok)
  let state = started.state
  return replay.steps.map(({ command, nowMs, randomWords }) => {
    const result = applyAction(state, command, { nowMs, randomWords })
    assert.ok(result.ok)
    state = result.state
    const view = getPublicState(state)
    return {
      phase: view.phase.kind,
      request: view.latestRequest,
      event: view.currentPublicEvent,
      scores: view.scores,
    }
  })
}

describe('scripted seats', () => {
  const [bold, cautious] = ['heuristic-bold', 'heuristic-cautious']
  const mixed = [
    'heuristic-balanced',
    'random-legal',
    'heuristic-basic',
    bold,
    cautious,
    'random-legal',
  ]
  const cases: [number, string[], number][] = [
    [1, Array(6).fill('heuristic-balanced'), 100],
    [2, [bold, cautious, bold, cautious, bold, cautious], 60],
    [3, mixed, 100],
    [4, mixed, 30],
  ]
  for (const [seed, names, rating] of cases) {
    it(`play the generator's game (seed ${seed}, rating ${rating})`, async () => {
      const answer = await ask({
        op: 'open',
        env: seed,
        seed,
        gameId: 'test',
        scripts: names,
        ratings: Array(6).fill(rating),
        limit: 800,
      })
      assert.ok(answer.ok, JSON.stringify(answer.error))
      assert.equal(answer.next, null)
      const played = answer.transitions.map((row: Record<string, unknown>) => ({
        phase: row.phaseKind,
        request: row.latestRequest,
        event: row.currentPublicEvent,
        scores: row.scores,
      }))
      assert.deepEqual(played, simulated(seed, names, rating))
      assert.ok(played.length > 20)
    })
  }

  it('are refused when the policy is unknown', async () => {
    const answer = await ask({ op: 'open', seed: 1, scripts: ['perfect'] })
    assert.equal(answer.ok, false)
    assert.match(answer.error.message, /unknown policy/)
  })
})
