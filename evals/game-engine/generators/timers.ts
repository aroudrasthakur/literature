import { evalShouldStop, recordGenerated } from '../helpers/runtime.ts'
import { applyAction } from '@literature/game-engine'
import { resolveFixture } from '../helpers/states.ts'
import type { CaseOutcome } from '../types.ts'

const CASES = [
  ['question-standard', 35_000, 'question'],
  ['selection-standard', 15_000, 'set_selection'],
  ['assignment-set1', 65_000, 'assignment'],
  ['endgame-assignment-set1', 65_000, 'endgame_assignment'],
  ['turn-vote-round-1', 65_000, 'turn_vote'],
  ['endgame-vote-set1', 65_000, 'endgame_vote'],
] as const

const CANCELLATION = [
  ['selection-30s', 30_000, 'question', 35_000],
  ['selection-standard', 22_000, 'question', 27_000],
  ['selection-11s', 11_000, 'question', 16_000],
  ['selection-10s', 10_000, 'turn_vote', null],
  ['selection-9s', 9_000, 'turn_vote', null],
  ['selection-6s', 6_000, 'turn_vote', null],
  ['selection-1ms', 1, 'turn_vote', null],
] as const

export function runTimerBoundaries(): CaseOutcome[] {
  const outcomes: CaseOutcome[] = []
  for (const [fixture, expiresAtMs, phase] of CASES) {
    if (evalShouldStop()) return outcomes
    const state = resolveFixture(fixture)
    for (const [label, nowMs, shouldExpire] of [
      ['minus-1', expiresAtMs - 1, false],
      ['exact', expiresAtMs, true],
      ['plus-1', expiresAtMs + 1, true],
      ['delayed', expiresAtMs + 5_000, true],
    ] as const) {
      const started = Date.now()
      const result = applyAction(
        state,
        {
          actionId: 'timer',
          expectedPhaseId: state.phase.phaseId,
          actor: { kind: 'system' },
          action: { type: 'TIMER_EXPIRED' },
        },
        { nowMs, randomWords: [11, 22, 33, 44] },
      )
      const ok = shouldExpire ? result.ok : !result.ok
      recordGenerated(outcomes, {
        id: `TIM-${phase}-${label}`,
        category: 'timers',
        status: ok ? 'passed' : 'failed',
        durationMs: Date.now() - started,
        expected: { shouldExpire },
        actual: result.ok
          ? { accepted: true }
          : { accepted: false, error: result.error.code },
      })
    }
  }

  for (const [fixture, savedMs, nextPhase, expiresAtMs] of CANCELLATION) {
    const state = resolveFixture(fixture)
    const started = Date.now()
    const result = applyAction(
      state,
      {
        actionId: 'cancel',
        expectedPhaseId: state.phase.phaseId,
        actor: { kind: 'system' },
        action: { type: 'TIMER_EXPIRED' },
      },
      { nowMs: 15_000, randomWords: [11, 22, 33, 44] },
    )
    const remaining = Math.max(0, savedMs - 10_000)
    const ok =
      result.ok &&
      result.state.phase.kind === nextPhase &&
      (expiresAtMs === null ||
        (result.state.phase.kind === 'question' &&
          result.state.phase.deadline.expiresAtMs === expiresAtMs)) &&
      remaining === (nextPhase === 'question' ? savedMs - 10_000 : 0)
    recordGenerated(outcomes, {
      id: `TIM-CANCEL-${savedMs}`,
      category: 'timers',
      status: ok ? 'passed' : 'failed',
      durationMs: Date.now() - started,
      expected: { nextPhase, remaining, expiresAtMs },
      actual: result.ok
        ? {
            phase: result.state.phase.kind,
            deadline:
              result.state.phase.kind === 'question'
                ? result.state.phase.deadline.expiresAtMs
                : null,
          }
        : result.error.code,
    })
  }
  return outcomes
}
