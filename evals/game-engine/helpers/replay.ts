import {
  applyAction,
  initializeGame,
  validateInvariants,
} from '@literature/game-engine'
import type { CaseOutcome, ReplayFixture } from '../types.ts'

export function executeReplay(replay: ReplayFixture): CaseOutcome {
  const started = Date.now()
  const init = initializeGame(
    { gameId: replay.gameId, seats: replay.seats },
    { nowMs: replay.initialNowMs, randomWords: replay.initialTape },
  )
  if (!init.ok) {
    return {
      id: replay.id,
      category: 'replay',
      status: 'failed',
      durationMs: Date.now() - started,
      message: init.error.code,
    }
  }
  let state = init.state
  for (const [index, step] of replay.steps.entries()) {
    const result = applyAction(state, step.command, {
      nowMs: step.nowMs,
      randomWords: step.randomWords,
    })
    if (!result.ok) {
      return {
        id: replay.id,
        category: 'replay',
        status: 'failed',
        durationMs: Date.now() - started,
        message: `replay step ${index} rejected: ${result.error.code}`,
      }
    }
    if (result.randomWordsConsumed !== step.randomWordsConsumed) {
      return {
        id: replay.id,
        category: 'replay',
        status: 'failed',
        durationMs: Date.now() - started,
        message: `replay step ${index} randomness mismatch`,
      }
    }
    if (validateInvariants(result.state).length > 0) {
      return {
        id: replay.id,
        category: 'replay',
        status: 'failed',
        durationMs: Date.now() - started,
        message: `replay step ${index} invariant failure`,
      }
    }
    state = result.state
  }
  const winner =
    state.phase.kind === 'finished' ? state.phase.winningTeamId : null
  const ok =
    state.revision === replay.expectedRevision &&
    winner === replay.expectedWinner
  return {
    id: replay.id,
    category: 'replay',
    status: ok ? 'passed' : 'failed',
    durationMs: Date.now() - started,
    expected: {
      revision: replay.expectedRevision,
      winner: replay.expectedWinner,
    },
    actual: { revision: state.revision, winner },
    classification: 'regression-baseline',
  }
}
