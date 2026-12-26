import { evalShouldStop, recordGenerated } from '../helpers/runtime.ts'
import { initializeGame, validateInvariants } from '@literature/game-engine'
import { SEATS } from '../helpers/seats.ts'
import { sequentialTape } from '../helpers/tape.ts'
import type { CaseOutcome } from '../types.ts'

function seatsWith(overrides: Partial<(typeof SEATS)[number]>[]): typeof SEATS {
  return SEATS.map((seat, index) => ({ ...seat, ...overrides[index] }))
}

export function runInitializationEvaluations(): CaseOutcome[] {
  const outcomes: CaseOutcome[] = []
  const tape = sequentialTape(80, 1)
  const started = Date.now()
  const first = initializeGame(
    { gameId: 'init-gen', seats: SEATS },
    { nowMs: 1_000, randomWords: tape },
  )
  const second = initializeGame(
    { gameId: 'init-gen', seats: SEATS },
    { nowMs: 1_000, randomWords: tape },
  )
  const dealt =
    first.ok &&
    first.state.hands.every((hand) => hand.cards.length === 9) &&
    first.state.hands.flatMap((hand) => hand.cards).length === 54 &&
    validateInvariants(first.state).length === 0
  recordGenerated(outcomes, {
    id: 'INIT-GEN-VALID',
    category: 'initialization',
    status: dealt ? 'passed' : 'failed',
    durationMs: Date.now() - started,
  })
  recordGenerated(outcomes, {
    id: 'INIT-GEN-DETERMINISTIC',
    category: 'initialization',
    status:
      first.ok &&
      second.ok &&
      JSON.stringify(first.state) === JSON.stringify(second.state)
        ? 'passed'
        : 'failed',
    durationMs: 0,
  })

  const invalidCases: Array<{
    id: string
    seats: unknown
    nowMs: number
    tape: readonly number[]
    error: string
  }> = [
    {
      id: 'INIT-GEN-MISSING',
      seats: SEATS.slice(0, 5),
      nowMs: 1_000,
      tape,
      error: 'INVALID_INITIALIZATION',
    },
    {
      id: 'INIT-GEN-EXTRA',
      seats: [...SEATS, { playerId: 'X1', teamId: 'A', seatIndex: 0 }],
      nowMs: 1_000,
      tape,
      error: 'INVALID_INITIALIZATION',
    },
    {
      id: 'INIT-GEN-TEAMS',
      seats: seatsWith([{ teamId: 'A' }, { teamId: 'A' }]),
      nowMs: 1_000,
      tape,
      error: 'INVALID_INITIALIZATION',
    },
    {
      id: 'INIT-GEN-SEATING',
      seats: seatsWith([{}, { teamId: 'A' }, { teamId: 'B' }]),
      nowMs: 1_000,
      tape,
      error: 'INVALID_INITIALIZATION',
    },
    {
      id: 'INIT-GEN-TIME',
      seats: SEATS,
      nowMs: -1,
      tape,
      error: 'INVALID_TIME',
    },
  ]

  for (const testCase of invalidCases) {
    if (evalShouldStop()) return outcomes
    const result = initializeGame(
      { gameId: testCase.id, seats: testCase.seats as typeof SEATS },
      { nowMs: testCase.nowMs, randomWords: testCase.tape },
    )
    recordGenerated(outcomes, {
      id: testCase.id,
      category: 'initialization',
      status:
        !result.ok && result.error.code === testCase.error
          ? 'passed'
          : 'failed',
      durationMs: 0,
      expected: testCase.error,
      actual: result.ok ? 'accepted' : result.error.code,
    })
  }

  const starters = new Set<string>()
  for (let seed = 1; seed <= 200; seed += 1) {
    const init = initializeGame(
      { gameId: `start-${seed}`, seats: SEATS },
      { nowMs: 1_000, randomWords: sequentialTape(80, seed) },
    )
    if (init.ok && init.state.phase.kind === 'question') {
      starters.add(init.state.phase.activePlayerId)
    }
  }
  recordGenerated(outcomes, {
    id: 'INIT-GEN-STARTERS',
    category: 'initialization',
    status: starters.size === 6 ? 'passed' : 'failed',
    durationMs: 0,
    expected: 6,
    actual: [...starters],
  })
  return outcomes
}
