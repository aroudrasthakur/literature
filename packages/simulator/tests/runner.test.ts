import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  getLegalActions,
  getPublicState,
  isGameFinished,
  validateAction,
  validateInvariants,
} from '@literature/game-engine'
import type { GameState, PlayerAction } from '@literature/game-engine'
import type { LegalActionsView } from '@literature/game-engine/client'
import { hasLegalAction, listActions } from '../src/agents/legal.ts'
import { createStream, everyPhase, resolveConfig } from '../src/index.ts'
import { candidateSeats } from '../src/record/actors.ts'
import { thinkingTimeMs } from '../src/runner/clock.ts'
import { play, TEST_SEED, walk } from './helpers.ts'

/** Every action a policy could choose, including every declaration. */
function everyAction(
  playerId: string,
  legal: LegalActionsView,
): PlayerAction[] {
  if (legal.kind !== 'assignment') return listActions(legal)
  let partial = [
    legal.fixedSelfCards.map((cardId) => ({ cardId, ownerId: playerId })),
  ]
  for (const { cardId, ownerOptions } of legal.choices) {
    partial = partial.flatMap((assignments) =>
      ownerOptions.map((ownerId) => [...assignments, { cardId, ownerId }]),
    )
  }
  return partial.map((assignments) => ({
    type: 'SUBMIT_DECLARATION',
    assignments,
  }))
}

function seatsWithActions(state: GameState, nowMs: number): string[] {
  return state.seats
    .map((seat) => seat.playerId)
    .filter((playerId) =>
      hasLegalAction(getLegalActions(state, playerId, nowMs)),
    )
}

describe('agreement with the engine', () => {
  it('offers only legal actions and misses no seat that could act', () => {
    let checked = 0
    for (const wait of [0, 30, 700]) {
      for (let gameIndex = 0; gameIndex < 3; gameIndex += 1) {
        const { replay } = play(gameIndex, { waitPerMille: everyPhase(wait) })
        for (const { state, step } of walk(replay)) {
          const candidates = candidateSeats(getPublicState(state))
          const nowMs = state.lastAcceptedAtMs
          for (const playerId of seatsWithActions(state, nowMs)) {
            assert.ok(candidates.includes(playerId), state.phase.kind)
          }
          if (step.command.actor.kind !== 'player') continue
          const { playerId } = step.command.actor
          const legal = getLegalActions(state, playerId, step.nowMs)
          const actions = everyAction(playerId, legal)
          for (const action of actions) {
            const command = { ...step.command, action }
            assert.ok(validateAction(state, command, step.nowMs).ok)
            checked += 1
          }
          assert.ok(
            actions.some(
              (action) =>
                JSON.stringify(action) === JSON.stringify(step.command.action),
            ),
            `chosen ${step.command.action.type} was not offered`,
          )
        }
      }
    }
    assert.ok(checked > 1000, `only ${checked} actions checked`)
  })

  it('keeps invariants after every transition of complete games', () => {
    for (let gameIndex = 0; gameIndex < 5; gameIndex += 1) {
      const { replay, summary } = play(gameIndex)
      const steps = walk(replay)
      let entry = steps.next()
      while (!entry.done) {
        assert.deepEqual(validateInvariants(entry.value.state), [])
        entry = steps.next()
      }
      assert.ok(isGameFinished(entry.value))
      assert.equal(summary.termination, 'finished')
      assert.equal(replay.truncation, null)
      assert.ok(summary.winner === 'A' || summary.winner === 'B')
    }
  })
})

describe('logical clock and deadlines', () => {
  it('acts before the deadline and expires exactly at it', () => {
    let deadlines = 0
    let actions = 0
    for (let gameIndex = 0; gameIndex < 5; gameIndex += 1) {
      const { replay, summary } = play(gameIndex, {
        waitPerMille: everyPhase(200),
      })
      let timeouts = 0
      for (const { state, step } of walk(replay)) {
        const phase = state.phase
        assert.notEqual(phase.kind, 'finished')
        const deadline =
          phase.kind === 'turn_vote' || phase.kind === 'endgame_vote'
            ? phase.vote.deadline
            : phase.kind === 'finished'
              ? null
              : phase.deadline
        assert.ok(deadline)
        assert.ok(step.nowMs >= state.lastAcceptedAtMs)
        if (step.trigger === 'deadline') {
          assert.equal(step.nowMs, deadline.expiresAtMs)
          timeouts += 1
          deadlines += 1
        } else {
          assert.ok(step.nowMs < deadline.expiresAtMs)
          actions += 1
        }
      }
      assert.equal(timeouts, summary.timeouts)
    }
    assert.ok(deadlines > 50 && actions > 50)
  })

  it('always beats the deadline, however little time is left', () => {
    const range = { minMs: 500, medianMs: 6_000, maxMs: 27_000 }
    const source = createStream({
      masterSeed: TEST_SEED,
      corpus: 'test',
      scope: 'game',
      index: 0,
      stream: 'timing',
      seat: 0,
    }).source(0)
    for (const remaining of [1, 2, 499, 500, 27_000, 27_001, 60_000]) {
      for (let i = 0; i < 50; i += 1) {
        const delay = thinkingTimeMs(range, remaining, source)
        assert.ok(Number.isInteger(delay) && delay >= 0 && delay < remaining)
      }
    }
  })
})

describe('truncation', () => {
  it('marks a game cut at the transition limit and gives no winner', () => {
    const { replay, summary } = play(0, { transitionLimit: 20 })
    assert.equal(summary.termination, 'truncated')
    assert.equal(summary.winner, null)
    assert.equal(replay.steps.length, 20)
    assert.deepEqual(replay.truncation, {
      reason: 'transition_limit',
      transitions: 20,
    })
  })

  it('ends a game in which nobody ever acts', () => {
    const { replay, summary } = play(0, { waitPerMille: everyPhase(1000) })
    assert.equal(summary.termination, 'truncated')
    assert.equal(summary.timeouts, replay.steps.length)
    assert.ok(replay.steps.every((step) => step.trigger === 'deadline'))
  })
})

describe('independence between streams', () => {
  it('keeps the deal when seats think, wait or choose differently', () => {
    const base = play(4)
    const changed = play(
      4,
      {
        waitPerMille: everyPhase(300),
        thinkingTimeMs: {
          ...resolveConfig().thinkingTimeMs,
          question: { minMs: 1, medianMs: 1, maxMs: 2 },
        },
      },
      { policyFor: () => ({ id: 'silent', decide: () => null }) },
    )
    assert.deepEqual(changed.replay.init, base.replay.init)
    assert.equal(changed.replay.gameId, base.replay.gameId)
  })

  it('gives one seat’s choices no influence on another’s first draws', () => {
    const draws = (extra: number) => {
      const seen: number[] = []
      play(
        2,
        { transitionLimit: 1 },
        {
          policyFor: () => ({
            id: 'probe',
            decide: ({ random }) => {
              for (let i = 0; i < extra; i += 1) random.int(54)
              seen.push(random.int(1_000_000))
              return null
            },
          }),
        },
      )
      return seen
    }
    assert.equal(draws(0).length, 1)
    assert.notDeepEqual(draws(0), draws(3))
  })

  it('rejects unknown and out-of-range configuration', () => {
    assert.throws(() => resolveConfig({ waitPerMille: everyPhase(1001) }))
    assert.throws(() => resolveConfig({ waitPerMille: { x: 1 } as never }))
    assert.throws(() => resolveConfig({ overrunPerMille: -1 }))
    assert.throws(() => resolveConfig({ rosterMix: [] }))
    assert.throws(() =>
      resolveConfig({ rosterMix: [{ weight: 1, seats: ['nobody'] }] }),
    )
    assert.throws(() => resolveConfig({ games: 0 }))
    assert.throws(() => resolveConfig({ corpus: 'Bad Name' }))
    assert.throws(() => resolveConfig({ workers: 2 } as never))
  })
})
