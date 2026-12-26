import { evalShouldStop, recordGenerated } from '../helpers/runtime.ts'
import { applyAction, type GameState } from '@literature/game-engine'
import { cartesian, permutations } from '../helpers/combinatorics.ts'
import { playerCommand } from '../helpers/commands.ts'
import { resolveFixture } from '../helpers/states.ts'
import type { CaseOutcome } from '../types.ts'

const VOTERS = ['B1', 'B2', 'B3'] as const
const CANDIDATES = ['B1', 'B2', 'B3'] as const

function applyVotes(
  state: GameState,
  order: readonly string[],
  ballots: Readonly<Record<string, string>>,
  nowMs: number,
  tape: readonly number[],
): { state: GameState; ok: boolean; code?: string } {
  let current = state
  const cast: Record<string, string> = {}
  for (const [index, voter] of order.entries()) {
    const result = applyAction(
      current,
      playerCommand(current, voter, {
        type: 'CAST_VOTE',
        candidateId: ballots[voter],
      }),
      { nowMs: nowMs + index, randomWords: tape },
    )
    if (!result.ok)
      return { state: current, ok: false, code: result.error.code }
    current = result.state
    cast[voter] = ballots[voter] ?? ''
    if (majorityWinner(cast) || current.phase.kind !== 'turn_vote') {
      return { state: current, ok: true }
    }
  }
  return { state: current, ok: true }
}

function majorityWinner(
  ballots: Readonly<Record<string, string>>,
): string | null {
  const counts = new Map<string, number>()
  for (const candidate of Object.values(ballots)) {
    counts.set(candidate, (counts.get(candidate) ?? 0) + 1)
  }
  for (const [candidate, count] of counts) {
    if (count >= 2) return candidate
  }
  return null
}

export function runVotingEvaluations(): CaseOutcome[] {
  const outcomes: CaseOutcome[] = []
  const distributions = cartesian([CANDIDATES, CANDIDATES, CANDIDATES])
  const orders = permutations(VOTERS)

  for (const combo of distributions) {
    const ballots = {
      B1: combo[0],
      B2: combo[1],
      B3: combo[2],
    }
    const winner = majorityWinner(ballots)
    for (const order of orders) {
      if (evalShouldStop()) return outcomes
      const started = Date.now()
      const initial = resolveFixture('turn-vote-round-1')
      const result = applyVotes(initial, order, ballots, 5_001, [1, 2, 3, 4])
      let ok = result.ok
      if (ok && winner) {
        ok =
          result.state.phase.kind === 'question' &&
          result.state.phase.activePlayerId === winner
      } else if (ok) {
        ok =
          result.state.phase.kind === 'turn_vote' &&
          result.state.phase.vote.round === 2
      }
      recordGenerated(outcomes, {
        id: `VOTE-DIST-${combo.join('')}-${order.join('')}`,
        category: 'voting',
        status: ok ? 'passed' : 'failed',
        durationMs: Date.now() - started,
        expected: winner ?? 'round-2',
        actual: result.ok ? result.state.phase.kind : result.code,
      })
    }
  }

  const fallbackSeen = new Set<string>()
  for (let word = 1; word <= 64; word += 1) {
    const state = resolveFixture('turn-vote-round-3')
    const result = applyAction(
      state,
      {
        actionId: `fallback-${word}`,
        expectedPhaseId: state.phase.phaseId,
        actor: { kind: 'system' },
        action: { type: 'TIMER_EXPIRED' },
      },
      { nowMs: 65_000, randomWords: [word, word + 1, word + 2, word + 3] },
    )
    if (
      result.ok &&
      result.state.phase.kind === 'question' &&
      CANDIDATES.includes(
        result.state.phase.activePlayerId as (typeof CANDIDATES)[number],
      )
    ) {
      fallbackSeen.add(result.state.phase.activePlayerId)
    }
  }
  recordGenerated(outcomes, {
    id: 'VOTE-FALLBACK-ALL-CANDIDATES',
    category: 'voting',
    status: fallbackSeen.size === CANDIDATES.length ? 'passed' : 'failed',
    durationMs: 0,
    expected: [...CANDIDATES],
    actual: [...fallbackSeen],
  })

  const splitRound3 = resolveFixture('turn-vote-round-3')
  const split = applyVotes(
    splitRound3,
    VOTERS,
    { B1: 'B1', B2: 'B2', B3: 'B3' },
    5_001,
    [9, 8, 7, 6],
  )
  recordGenerated(outcomes, {
    id: 'VOTE-ROUND3-SPLIT-FALLBACK',
    category: 'voting',
    status:
      split.ok && split.state.phase.kind === 'question' ? 'passed' : 'failed',
    durationMs: 0,
    actual: split.ok ? split.state.phase : split.code,
  })
  return outcomes
}
