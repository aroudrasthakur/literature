import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { getPlayerObservation } from '@literature/game-engine'
import {
  cheapAuthorizedFilter,
  InformationSetCache,
} from '../src/scenarios/cache.ts'
import { decisionMemory, mineReplay } from '../src/scenarios/mining.ts'
import { play, TEST_SEED, walk } from './helpers.ts'

describe('information-set reuse', () => {
  it('skips lower ratings before enumeration and reuses a validated set', () => {
    const { replay } = play(4, {
      rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }],
    })
    const mined = mineReplay(replay)
    const decision = mined[mined.length - 1]
    const memory = decisionMemory(replay, decision.stepIndex, decision.actorId)
    const walked = [...walk(replay)][decision.stepIndex]
    const observation = getPlayerObservation(
      walked.state,
      decision.actorId,
      replay.steps[decision.stepIndex].nowMs,
    )
    const low = cheapAuthorizedFilter({
      rating: 50,
      actorId: decision.actorId,
      memory,
      observation,
    })
    assert.equal(low.enumerate, false)
    const high = cheapAuthorizedFilter({
      rating: 100,
      actorId: decision.actorId,
      memory,
      observation,
    })
    assert.equal(typeof high.enumerate, 'boolean')
    assert.ok((high.unknownCards ?? 0) >= 0)
    const cache = new InformationSetCache()
    const budget = {
      samples: 4,
      masterSeed: TEST_SEED,
      corpus: 'cache-test',
      maxMs: 8_000,
    }
    const first = cache.sample({
      rating: 100,
      actorId: decision.actorId,
      memory,
      observation,
      gameId: replay.gameId,
      startTimeMs: replay.init.startTimeMs,
      budget,
    })
    const second = cache.sample({
      rating: 100,
      actorId: decision.actorId,
      memory,
      observation,
      gameId: replay.gameId,
      startTimeMs: replay.init.startTimeMs,
      budget,
    })
    assert.equal(cache.misses, 1)
    if (first.status === 'ok' && first.enumerationComplete) {
      assert.equal(cache.hits, 1)
      assert.equal(second.authorizedKey, first.authorizedKey)
      assert.equal(second.worlds.length, first.worlds.length)
    }
  })
})
