import * as fc from 'fast-check'
import {
  applyAction,
  getLegalActions,
  initializeGame,
  validateInvariants,
} from '@literature/game-engine'
import { SEATS } from '../helpers/seats.ts'
import { sequentialTape } from '../helpers/tape.ts'
import type { CaseOutcome } from '../types.ts'

export function runPropertyEvaluations(
  seed: number,
  cases: number,
): CaseOutcome[] {
  const outcomes: CaseOutcome[] = []
  const started = Date.now()
  try {
    fc.assert(
      fc.property(fc.integer({ min: 1, max: 10_000 }), (value) => {
        const init = initializeGame(
          { gameId: `prop-${value}`, seats: SEATS },
          { nowMs: 1_000, randomWords: sequentialTape(80, value) },
        )
        if (!init.ok) return false
        if (validateInvariants(init.state).length > 0) return false
        const before = JSON.stringify(init.state)
        const rejected = applyAction(
          init.state,
          { nope: true },
          { nowMs: 1_001, randomWords: [] },
        )
        if (
          rejected.ok ||
          JSON.stringify(init.state) !== before ||
          validateInvariants(init.state).length !== 0
        ) {
          return false
        }
        if (init.state.phase.kind !== 'question') return false
        const actor = init.state.phase.activePlayerId
        const legal = getLegalActions(init.state, actor, 1_001)
        if (legal.kind !== 'question' || legal.requests.length === 0) {
          return legal.kind === 'question'
        }
        const request = legal.requests[value % legal.requests.length]
        const accepted = applyAction(
          init.state,
          {
            actionId: `legal-${value}`,
            expectedPhaseId: init.state.phase.phaseId,
            actor: { kind: 'player', playerId: actor },
            action: {
              type: 'REQUEST_CARD',
              cardId: request.cardId,
              targetId: request.targetId,
            },
          },
          { nowMs: 1_001, randomWords: [] },
        )
        return (
          accepted.ok &&
          validateInvariants(accepted.state).length === 0 &&
          accepted.state.revision === init.state.revision + 1
        )
      }),
      { seed, numRuns: cases },
    )
    outcomes.push({
      id: 'PROP-ILLEGAL-IMMUTABLE',
      category: 'properties',
      status: 'passed',
      durationMs: Date.now() - started,
    })
  } catch (error) {
    outcomes.push({
      id: 'PROP-ILLEGAL-IMMUTABLE',
      category: 'properties',
      status: 'failed',
      durationMs: Date.now() - started,
      message: error instanceof Error ? error.message : String(error),
    })
  }
  return outcomes
}
