import { applyAction } from '@literature/game-engine'
import { evalShouldStop, recordGenerated } from '../helpers/runtime.ts'
import { resolveFixture } from '../helpers/states.ts'
import type { CaseOutcome } from '../types.ts'

const CASES: Array<{ id: string; command: unknown; nowMs?: unknown }> = [
  { id: 'INV-GEN-NULL', command: null },
  { id: 'INV-GEN-UNDEFINED', command: undefined },
  {
    id: 'INV-GEN-MISSING-ACTION',
    command: {
      actionId: 'x',
      expectedPhaseId: 4,
      actor: { kind: 'player', playerId: 'A1' },
    },
  },
  {
    id: 'INV-GEN-UNKNOWN-TYPE',
    command: {
      actionId: 'x',
      expectedPhaseId: 4,
      actor: { kind: 'player', playerId: 'A1' },
      action: { type: 'PASS_TURN' },
    },
  },
  {
    id: 'INV-GEN-EXTRA-FIELD',
    command: {
      actionId: 'x',
      expectedPhaseId: 4,
      actor: { kind: 'player', playerId: 'A1' },
      action: { type: 'START_DECLARATION', extra: true },
    },
  },
  {
    id: 'INV-GEN-LONG-ID',
    command: {
      actionId: 'x'.repeat(200),
      expectedPhaseId: 4,
      actor: { kind: 'player', playerId: 'A1' },
      action: { type: 'START_DECLARATION' },
    },
  },
  {
    id: 'INV-GEN-NAN-TIME',
    command: {
      actionId: 'x',
      expectedPhaseId: 4,
      actor: { kind: 'player', playerId: 'A1' },
      action: { type: 'START_DECLARATION' },
    },
    nowMs: Number.NaN,
  },
  {
    id: 'INV-GEN-NEG-TIME',
    command: {
      actionId: 'x',
      expectedPhaseId: 4,
      actor: { kind: 'player', playerId: 'A1' },
      action: { type: 'START_DECLARATION' },
    },
    nowMs: -1,
  },
]

export function runInvalidInputEvaluations(): CaseOutcome[] {
  const state = resolveFixture('question-standard')
  const before = JSON.stringify(state)
  const outcomes: CaseOutcome[] = []
  for (const testCase of CASES) {
    if (evalShouldStop()) break
    const started = Date.now()
    const result = applyAction(state, testCase.command, {
      nowMs: (testCase.nowMs ?? 5_001) as number,
      randomWords: [],
    })
    const ok = !result.ok && JSON.stringify(state) === before
    recordGenerated(outcomes, {
      id: testCase.id,
      category: 'invalid-inputs',
      status: ok ? 'passed' : 'failed',
      durationMs: Date.now() - started,
      expected: { accepted: false },
      actual: result.ok ? 'accepted' : result.error.code,
    })
  }
  return outcomes
}
