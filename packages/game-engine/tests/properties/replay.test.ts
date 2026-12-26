import { describe, expect, it } from 'vitest'
import * as fc from 'fast-check'
import {
  applyAction,
  initializeGame,
  validateInvariants,
} from '../../src/index.ts'
import { replayGame, runGame } from '../../sim/runner.ts'
import { SEATS, words } from '../support/harness.ts'
import { applyOk, NOW, questionState } from '../support/fixtures.ts'
import { playerCommand } from '../support/harness.ts'

describe('R4 R16 determinism, replay, and properties', () => {
  it('replays a recorded request twice with identical state', () => {
    const play = () => {
      let state = questionState()
      state = applyOk(
        state,
        playerCommand(state, 'A1', {
          type: 'REQUEST_CARD',
          cardId: 'S:3',
          targetId: 'B1',
        }),
        NOW + 1,
      )
      return state
    }
    expect(play()).toEqual(play())
  })

  it('resumes from a JSON checkpoint and reaches the same state', () => {
    const state = questionState()
    const next = applyOk(
      state,
      playerCommand(state, 'A1', {
        type: 'REQUEST_CARD',
        cardId: 'S:3',
        targetId: 'B2',
      }),
      NOW + 1,
    )
    const restored = JSON.parse(JSON.stringify(next)) as typeof next
    expect(restored).toEqual(next)
  })

  it('replays a seeded runner game from recorded commands', () => {
    const recorded = runGame(7, 80)
    const replayed = replayGame(recorded)
    expect(replayed).not.toBeNull()
    if (!replayed) return
    expect(replayed.revision).toBe(recorded.transitions)
  })

  it('resumes from every tenth checkpoint after a JSON round trip and reaches the same end', () => {
    const recorded = runGame(11, 120)
    expect(recorded.steps.length).toBeGreaterThan(10)
    const init = initializeGame(
      { gameId: `sim-${recorded.seed}`, seats: SEATS },
      { nowMs: 0, randomWords: recorded.tape },
    )
    expect(init.ok).toBe(true)
    if (!init.ok) return
    let state = init.state
    const checkpoints: { index: number; state: typeof state }[] = [
      { index: 0, state: JSON.parse(JSON.stringify(state)) as typeof state },
    ]
    for (let index = 0; index < recorded.steps.length; index += 1) {
      const step = recorded.steps[index]
      const next = applyAction(state, step.command, {
        nowMs: step.nowMs,
        randomWords: step.randomWords,
      })
      expect(next.ok).toBe(true)
      if (!next.ok) return
      state = next.state
      if ((index + 1) % 10 === 0) {
        checkpoints.push({
          index: index + 1,
          state: JSON.parse(JSON.stringify(state)) as typeof state,
        })
      }
    }
    const end = JSON.stringify(state)
    for (const checkpoint of checkpoints) {
      let resumed = checkpoint.state
      for (
        let index = checkpoint.index;
        index < recorded.steps.length;
        index += 1
      ) {
        const step = recorded.steps[index]
        const next = applyAction(resumed, step.command, {
          nowMs: step.nowMs,
          randomWords: step.randomWords,
        })
        expect(next.ok).toBe(true)
        if (!next.ok) return
        resumed = next.state
      }
      expect(JSON.stringify(resumed)).toBe(end)
    }
  })

  it('illegal commands leave generated games unchanged', () => {
    fc.assert(
      fc.property(fc.integer({ min: 1, max: 20 }), (seed) => {
        const init = initializeGame(
          { gameId: `p-${seed}`, seats: SEATS },
          { nowMs: 0, randomWords: words(80, seed) },
        )
        expect(init.ok).toBe(true)
        if (!init.ok) return
        const before = JSON.stringify(init.state)
        const result = applyAction(
          init.state,
          { nope: true },
          { nowMs: 1, randomWords: [] },
        )
        expect(result.ok).toBe(false)
        expect(JSON.stringify(init.state)).toBe(before)
        expect(validateInvariants(init.state)).toEqual([])
      }),
      { numRuns: 20 },
    )
  })

  it('seeded runner games keep invariants and report truncation without a winner', () => {
    const result = runGame(3, 5)
    expect(result.violations).toBe(0)
    if (result.status === 'truncated') expect(result.winner).toBeNull()
  })
})
