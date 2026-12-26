import { evalShouldStop, recordGenerated } from '../helpers/runtime.ts'
import { applyAction } from '@literature/game-engine'
import { pairwise } from '../helpers/combinatorics.ts'
import { playerCommand } from '../helpers/commands.ts'
import { resolveFixture } from '../helpers/states.ts'
import type { CaseOutcome } from '../types.ts'

const PHASES = [
  {
    phase: 'question',
    fixture: 'question-standard',
    actor: 'A1',
    unauthorized: 'B1',
    expiresAtMs: 35_000,
    legal: { type: 'REQUEST_CARD', cardId: 'S:3', targetId: 'B1' },
    illegal: { type: 'CAST_VOTE', candidateId: 'B1' },
  },
  {
    phase: 'set_selection',
    fixture: 'selection-standard',
    actor: 'A1',
    unauthorized: 'A2',
    expiresAtMs: 15_000,
    legal: { type: 'SELECT_SET', setId: 1 },
    illegal: { type: 'REQUEST_CARD', cardId: 'S:3', targetId: 'B1' },
  },
  {
    phase: 'assignment',
    fixture: 'assignment-set1-team-a',
    actor: 'A1',
    unauthorized: 'A2',
    expiresAtMs: 65_000,
    legal: {
      type: 'SUBMIT_DECLARATION',
      assignments: [
        { cardId: 'S:2', ownerId: 'A1' },
        { cardId: 'S:3', ownerId: 'A1' },
        { cardId: 'S:4', ownerId: 'A1' },
        { cardId: 'S:5', ownerId: 'A1' },
        { cardId: 'S:6', ownerId: 'A2' },
        { cardId: 'S:7', ownerId: 'A2' },
      ],
    },
    illegal: { type: 'SELECT_SET', setId: 1 },
  },
  {
    phase: 'turn_vote',
    fixture: 'turn-vote-round-1',
    actor: 'B1',
    unauthorized: 'A1',
    expiresAtMs: 65_000,
    legal: { type: 'CAST_VOTE', candidateId: 'B2' },
    illegal: { type: 'REQUEST_CARD', cardId: 'S:3', targetId: 'B1' },
  },
  {
    phase: 'endgame_idle',
    fixture: 'endgame-idle-a',
    actor: 'A1',
    unauthorized: 'B1',
    expiresAtMs: 35_000,
    legal: { type: 'INITIATE_ENDGAME_VOTE', setId: 1 },
    illegal: { type: 'REQUEST_CARD', cardId: 'S:3', targetId: 'B1' },
  },
  {
    phase: 'finished',
    fixture: 'finished-5-0',
    actor: 'A1',
    unauthorized: 'B1',
    expiresAtMs: null,
    legal: { type: 'START_DECLARATION' },
    illegal: { type: 'REQUEST_CARD', cardId: 'S:3', targetId: 'B1' },
  },
] as const

export function runPairwiseEvaluations(): CaseOutcome[] {
  const outcomes: CaseOutcome[] = []
  const rows = pairwise({
    phase: PHASES.map((entry) => entry.phase),
    actor: ['authorized', 'unauthorized'] as const,
    timer: ['before', 'exact', 'after'] as const,
    action: ['legal', 'illegal'] as const,
  })

  for (const row of rows) {
    if (evalShouldStop()) return outcomes
    const phase = PHASES.find((entry) => entry.phase === row.phase)
    if (!phase) continue
    const started = Date.now()
    const state = resolveFixture(phase.fixture)
    const actor = row.actor === 'authorized' ? phase.actor : phase.unauthorized
    const action = row.action === 'legal' ? phase.legal : phase.illegal
    const nowMs =
      phase.expiresAtMs === null
        ? 5_001
        : row.timer === 'before'
          ? phase.expiresAtMs - 1
          : row.timer === 'exact'
            ? phase.expiresAtMs
            : phase.expiresAtMs + 1
    const result = applyAction(
      state,
      playerCommand(state, actor, action as never),
      { nowMs, randomWords: [] },
    )
    const timedOut =
      phase.expiresAtMs !== null &&
      (row.timer === 'exact' || row.timer === 'after')
    const shouldAccept =
      phase.phase !== 'finished' &&
      row.actor === 'authorized' &&
      row.action === 'legal' &&
      !timedOut
    const ok = result.ok === shouldAccept
    recordGenerated(outcomes, {
      id: `PAIR-${phase.phase}-${row.actor}-${row.timer}-${row.action}`,
      category: 'transitions',
      status: ok ? 'passed' : 'failed',
      durationMs: Date.now() - started,
      expected: { accepted: shouldAccept },
      actual: result.ok ? 'accepted' : result.error.code,
    })
  }

  const targeted: Array<{
    id: string
    run: () => boolean
  }> = [
    {
      id: 'PAIR-FOUR-POINT-INCORRECT',
      run: () => {
        const state = resolveFixture('assignment-four-b')
        const awarded = applyAction(
          state,
          playerCommand(state, 'A1', {
            type: 'SUBMIT_DECLARATION',
            assignments: [
              { cardId: 'S:9', ownerId: 'A1' },
              { cardId: 'S:10', ownerId: 'A1' },
              { cardId: 'S:J', ownerId: 'A1' },
              { cardId: 'S:Q', ownerId: 'A3' },
              { cardId: 'S:K', ownerId: 'A3' },
              { cardId: 'S:A', ownerId: 'A3' },
            ],
          }),
          { nowMs: 5_001, randomWords: [] },
        )
        return Boolean(
          awarded.ok &&
          awarded.state.phase.kind === 'finished' &&
          awarded.state.phase.winningTeamId === 'B',
        )
      },
    },
    {
      id: 'PAIR-REQUEST-BEFORE-EXPIRY',
      run: () => {
        const state = resolveFixture('question-standard')
        const result = applyAction(
          state,
          playerCommand(state, 'A1', {
            type: 'REQUEST_CARD',
            cardId: 'S:3',
            targetId: 'B1',
          }),
          { nowMs: 34_999, randomWords: [] },
        )
        return result.ok
      },
    },
    {
      id: 'PAIR-REQUEST-AT-EXPIRY',
      run: () => {
        const state = resolveFixture('question-standard')
        const result = applyAction(
          state,
          playerCommand(state, 'A1', {
            type: 'REQUEST_CARD',
            cardId: 'S:3',
            targetId: 'B1',
          }),
          { nowMs: 35_000, randomWords: [] },
        )
        return !result.ok && result.error.code === 'DEADLINE_EXPIRED'
      },
    },
  ]

  for (const testCase of targeted) {
    const started = Date.now()
    let passed: boolean
    try {
      passed = testCase.run()
    } catch {
      passed = false
    }
    recordGenerated(outcomes, {
      id: testCase.id,
      category: testCase.id.includes('REQUEST') ? 'requests' : 'scoring',
      status: passed ? 'passed' : 'failed',
      durationMs: Date.now() - started,
    })
  }
  return outcomes
}
