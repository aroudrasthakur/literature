import assert from 'node:assert/strict'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { after, describe, it } from 'node:test'
import { applyAction, initializeGame } from '@literature/game-engine'
import {
  generateDataset,
  LiveActorSession,
  loadTrainingExamples,
  resolveConfig,
  SEATS,
} from '../src/index.ts'
import type { ReplayRow, TrainingExample } from '../src/index.ts'
import { gameReader } from '../src/loader/read.ts'
import { PLAIN, TEST_SEED } from './helpers.ts'

const work = mkdtempSync(join(tmpdir(), 'literature-live-'))

after(() => rmSync(work, { recursive: true, force: true }))

describe('live actor input', () => {
  it('matches stored actor inputs when a rating-100 game is replayed', async () => {
    const dataset = join(work, 'one')
    await generateDataset({
      masterSeed: TEST_SEED,
      config: resolveConfig({
        ...PLAIN,
        corpus: 'live-parity',
        games: 1,
        shards: 1,
        rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }],
      }),
      outDir: dataset,
      workers: 1,
    })
    const stored: TrainingExample[] = []
    for (const split of ['train', 'validation', 'test'] as const) {
      for await (const example of loadTrainingExamples(dataset, { split })) {
        stored.push(example)
      }
    }
    assert.ok(stored.length >= 8)

    const replays = gameReader(dataset, 'replays', 0)
    const gameId = await replays.nextGameId()
    assert.ok(gameId)
    const [raw] = await replays.take(gameId)
    await replays.close()
    const replay = raw as ReplayRow
    const started = initializeGame(
      { gameId: replay.gameId, seats: SEATS },
      { nowMs: replay.init.startTimeMs, randomWords: replay.init.randomWords },
    )
    assert.equal(started.ok, true)
    if (!started.ok) return
    const live = new LiveActorSession({
      gameId: replay.gameId,
      state: started.state,
      nowMs: replay.init.startTimeMs,
      masterSeed: TEST_SEED,
      corpus: 'live-parity',
      gameIndex: 0,
    })
    let state = started.state
    let compared = 0
    for (const step of replay.steps) {
      if (step.command.actor.kind === 'player') {
        const seat = step.command.actor.playerId
        const input = live.observe(seat, step.nowMs)
        const expected = stored[compared]!
        assert.ok(expected, `missing stored decision ${compared}`)
        assert.deepEqual(input.ownHand, expected.input.ownHand)
        assert.deepEqual(input.table, expected.input.table)
        assert.deepEqual(input.legalActions, expected.input.legalActions)
        assert.deepEqual(input.history, expected.input.history)
        assert.deepEqual(input.privateHistory, expected.input.privateHistory)
        assert.deepEqual(input.pacing, expected.input.pacing)
        assert.equal(input.remainingMs, expected.input.remainingMs)
        assert.equal(expected.metadata.disposition, 'ACT')
        compared += 1
      }
      const before = state
      const result = applyAction(state, step.command, {
        nowMs: step.nowMs,
        randomWords: step.randomWords,
      })
      assert.equal(result.ok, true)
      if (!result.ok) return
      state = result.state
      live.record(before, state, step.command, step.nowMs)
    }
    assert.equal(compared, stored.length)
  })
})
