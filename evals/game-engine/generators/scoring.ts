import { applyAction, getPublicState } from '@literature/game-engine'
import { evalShouldStop, recordGenerated } from '../helpers/runtime.ts'
import { resolveFixture } from '../helpers/states.ts'
import type { CaseOutcome } from '../types.ts'

const SCORES = [
  [5, 0],
  [5, 1],
  [5, 2],
  [5, 3],
  [5, 4],
  [0, 5],
  [1, 5],
  [2, 5],
  [3, 5],
  [4, 5],
] as const

export function runScoringEvaluations(): CaseOutcome[] {
  const outcomes: CaseOutcome[] = []
  for (const [teamA, teamB] of SCORES) {
    if (evalShouldStop()) break
    const ref = `finished-${teamA}-${teamB}`
    const state = resolveFixture(ref)
    const view = getPublicState(state)
    const rejected = applyAction(
      state,
      {
        actionId: 'late',
        expectedPhaseId: state.phase.phaseId,
        actor: { kind: 'player', playerId: 'A1' },
        action: { type: 'START_DECLARATION' },
      },
      { nowMs: 5_001, randomWords: [] },
    )
    const ok =
      view.scores.A === teamA &&
      view.scores.B === teamB &&
      view.finalHands?.length === 6 &&
      !rejected.ok &&
      rejected.error.code === 'GAME_FINISHED'
    recordGenerated(outcomes, {
      id: `SCORE-${teamA}-${teamB}`,
      category: 'scoring',
      status: ok ? 'passed' : 'failed',
      durationMs: 0,
      expected: { teamA, teamB, error: 'GAME_FINISHED' },
      actual: {
        scores: view.scores,
        error: rejected.ok ? 'accepted' : rejected.error.code,
      },
    })
  }
  return outcomes
}
