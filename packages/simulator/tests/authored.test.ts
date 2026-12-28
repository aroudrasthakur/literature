import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { canonicalCardIds, initializeGame } from '@literature/game-engine'
import { sortCardIds } from '@literature/game-engine/client'
import {
  completePartialDeal,
  handsFromState,
  initializeAuthoredDeal,
  wordsForHands,
} from '../src/scenarios/deal.ts'
import { applyScript, firstLegalRequest } from '../src/scenarios/script.ts'
import { SEATS } from '../src/runner/game.ts'
import { play, TEST_SEED } from './helpers.ts'

describe('authored deals', () => {
  it('reproduces natural deals through initializeGame', () => {
    for (const gameIndex of [0, 1, 2, 7]) {
      const { replay } = play(gameIndex)
      const started = initializeGame(
        { gameId: replay.gameId, seats: replay.init.seats },
        {
          nowMs: replay.init.startTimeMs,
          randomWords: replay.init.randomWords,
        },
      )
      if (!started.ok) throw new Error(started.error.code)
      const starter =
        started.state.phase.kind === 'question'
          ? started.state.phase.activePlayerId
          : 'A1'
      const authored = initializeAuthoredDeal({
        gameId: replay.gameId,
        deal: { hands: handsFromState(started.state), starter },
        nowMs: replay.init.startTimeMs,
      })
      assert.deepEqual(
        authored.state.hands.map((hand) => hand.cards),
        started.state.hands.map((hand) => hand.cards),
      )
      assert.equal(
        authored.state.phase.kind === 'question' &&
          authored.state.phase.activePlayerId,
        starter,
      )
    }
  })

  it('completes a partial deal reproducibly and rejects illegal cards', () => {
    const specified = { A1: ['S:2', 'S:3', 'S:4'] as const }
    const first = completePartialDeal({
      specified,
      masterSeed: TEST_SEED,
      corpus: 'authored',
      index: 0,
      starter: 'B1',
    })
    const second = completePartialDeal({
      specified,
      masterSeed: TEST_SEED,
      corpus: 'authored',
      index: 0,
      starter: 'B1',
    })
    assert.deepEqual(first, second)
    assert.equal(first.hands.A1.length, 9)
    assert.ok(first.hands.A1.includes('S:2'))
    const dealt = initializeAuthoredDeal({
      gameId: 'authored-0',
      deal: first,
      nowMs: 0,
    })
    assert.equal(dealt.state.hands[0].cards.length, 9)
    assert.throws(() =>
      completePartialDeal({
        specified: { A1: ['S:2'], B1: ['S:2'] },
        masterSeed: TEST_SEED,
        corpus: 'authored',
        index: 1,
      }),
    )
    const tooMany = canonicalCardIds().slice(0, 10)
    assert.throws(() =>
      wordsForHands(
        [
          tooMany,
          ...SEATS.slice(1).map(() => canonicalCardIds().slice(10, 19)),
        ],
        0,
      ),
    )
  })

  it('does not treat a hand-built state as a deal', () => {
    const { replay } = play(0)
    const started = initializeGame(
      { gameId: replay.gameId, seats: replay.init.seats },
      { nowMs: replay.init.startTimeMs, randomWords: replay.init.randomWords },
    )
    if (!started.ok) throw new Error(started.error.code)
    const hands = handsFromState(started.state)
    const rebuilt = initializeAuthoredDeal({
      gameId: 'copy',
      deal: {
        hands,
        starter:
          started.state.phase.kind === 'question'
            ? started.state.phase.activePlayerId
            : 'A1',
      },
      nowMs: 0,
    })
    assert.equal(rebuilt.state.gameId, 'copy')
    assert.deepEqual(
      sortCardIds(rebuilt.state.hands[0].cards),
      sortCardIds(started.state.hands[0].cards),
    )
  })
})

describe('scripted prefixes', () => {
  it('applies a legal opening request through the engine', () => {
    const { replay } = play(1)
    const started = initializeGame(
      { gameId: replay.gameId, seats: replay.init.seats },
      { nowMs: replay.init.startTimeMs, randomWords: replay.init.randomWords },
    )
    if (!started.ok) throw new Error(started.error.code)
    if (started.state.phase.kind !== 'question') {
      throw new Error('expected a question')
    }
    const actor = started.state.phase.activePlayerId
    const result = applyScript(started.state, [
      firstLegalRequest(started.state, actor, replay.init.startTimeMs + 1_000),
    ])
    assert.equal(result.commands.length, 1)
    assert.equal(result.state.revision, 1)
  })

  it('rejects an illegal scripted action', () => {
    const { replay } = play(1)
    const started = initializeGame(
      { gameId: replay.gameId, seats: replay.init.seats },
      { nowMs: replay.init.startTimeMs, randomWords: replay.init.randomWords },
    )
    if (!started.ok) throw new Error(started.error.code)
    if (started.state.phase.kind !== 'question') {
      throw new Error('expected a question')
    }
    const actor = started.state.phase.activePlayerId
    const other =
      SEATS.find((seat) => seat.playerId !== actor)?.playerId ?? 'B1'
    assert.throws(() =>
      applyScript(started.state, [
        {
          playerId: other,
          action: {
            type: 'REQUEST_CARD',
            cardId: 'S:2',
            targetId: actor,
          },
          nowMs: replay.init.startTimeMs + 1_000,
        },
      ]),
    )
  })
})
