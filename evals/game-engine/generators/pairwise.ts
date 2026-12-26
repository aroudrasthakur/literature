import { applyAction } from '@literature/game-engine'
import { resolveFixture } from '../helpers/states.ts'
import type { CaseOutcome } from '../types.ts'

export function runPairwiseEvaluations(): CaseOutcome[] {
  const outcomes: CaseOutcome[] = []
  const question = resolveFixture('question-standard')
  const started = Date.now()
  const lateHit = applyAction(
    question,
    {
      actionId: 'pair-1',
      expectedPhaseId: question.phase.phaseId,
      actor: { kind: 'player', playerId: 'A1' },
      action: { type: 'REQUEST_CARD', cardId: 'S:3', targetId: 'B1' },
    },
    { nowMs: 34_999, randomWords: [] },
  )
  outcomes.push({
    id: 'PAIR-REQUEST-BEFORE-EXPIRY',
    category: 'requests',
    status:
      lateHit.ok &&
      lateHit.state.phase.kind === 'question' &&
      lateHit.state.phase.activePlayerId === 'A1'
        ? 'passed'
        : 'failed',
    durationMs: Date.now() - started,
  })

  const expired = applyAction(
    question,
    {
      actionId: 'pair-2',
      expectedPhaseId: question.phase.phaseId,
      actor: { kind: 'player', playerId: 'A1' },
      action: { type: 'REQUEST_CARD', cardId: 'S:3', targetId: 'B1' },
    },
    { nowMs: 35_000, randomWords: [] },
  )
  outcomes.push({
    id: 'PAIR-REQUEST-AT-EXPIRY',
    category: 'timers',
    status:
      !expired.ok && expired.error.code === 'DEADLINE_EXPIRED'
        ? 'passed'
        : 'failed',
    durationMs: 0,
    actual: expired.ok ? 'accepted' : expired.error.code,
  })
  return outcomes
}
