/**
 * Compares policies on the same deals from both sides of the table.
 *
 * Each deal is played twice, with the teams' policies exchanged, so both face
 * the same cards, seats and starting player. With one policy per team these two
 * games are every distinct rotation. The deal, not the game, is the sample.
 */
import { once } from 'node:events'
import { Worker } from 'node:worker_threads'
import { collectVersions, playGame, POLICIES } from '@literature/simulator'
import type { GenerationConfig } from '@literature/simulator'

export interface MatchRequest {
  readonly masterSeed: string
  readonly config: GenerationConfig
  /** Names of the two policies. Results are for the first. */
  readonly policies: readonly [string, string]
  readonly deals: number
}

export interface MatchPart extends MatchRequest {
  readonly dealIndices: readonly number[]
}

export interface DealResult {
  /** Games won by the first policy, of two. */
  readonly wins: number
  readonly truncated: number
  /** Sets won minus sets lost by the first policy, over both games. */
  readonly setDifference: number
  readonly transitions: number
}

export function playDeals(part: MatchPart): DealResult[] {
  const { masterSeed, config, policies, dealIndices } = part
  const versions = collectVersions()
  return dealIndices.map((gameIndex) => {
    const result = { wins: 0, truncated: 0, setDifference: 0, transitions: 0 }
    for (const team of ['A', 'B'] as const) {
      const { summary } = playGame(
        { masterSeed, config, gameIndex, versions },
        {
          policyFor: (seatId) =>
            POLICIES[seatId[0] === team ? policies[0] : policies[1]],
        },
      )
      // A truncated game counts as not won, which can only lower the result.
      if (summary.winner === team) result.wins += 1
      if (summary.winner === null) result.truncated += 1
      const { A, B } = summary.scores
      result.setDifference += team === 'A' ? A - B : B - A
      result.transitions += summary.transitions
    }
    return result
  })
}

/**
 * Wilson interval at 95% with one observation per deal. A deal's share of wins
 * (0, a half or 1) varies no more than a single game does, so treating it as a
 * plain win or loss makes the interval at least as wide as it should be.
 */
export function wilson(
  share: number,
  n: number,
): { readonly low: number; readonly high: number } {
  const z = 1.96
  const centre = (share + (z * z) / (2 * n)) / (1 + (z * z) / n)
  const half =
    (z / (1 + (z * z) / n)) *
    Math.sqrt((share * (1 - share)) / n + (z * z) / (4 * n * n))
  return { low: centre - half, high: centre + half }
}

export interface MatchReport {
  readonly policies: readonly [string, string]
  readonly deals: number
  readonly games: number
  readonly winRate: number
  readonly low: number
  readonly high: number
  readonly meanSetDifference: number
  readonly truncated: number
  readonly meanTransitions: number
}

export function reportOf(
  policies: readonly [string, string],
  results: readonly DealResult[],
): MatchReport {
  const deals = results.length
  const sum = (pick: (result: DealResult) => number) =>
    results.reduce((total, result) => total + pick(result), 0)
  const winRate = sum((result) => result.wins) / (2 * deals)
  const { low, high } = wilson(winRate, deals)
  const round = (value: number) => Number(value.toFixed(4))
  return {
    policies,
    deals,
    games: 2 * deals,
    winRate: round(winRate),
    low: round(low),
    high: round(high),
    meanSetDifference: round(sum((r) => r.setDifference) / (2 * deals)),
    truncated: sum((result) => result.truncated),
    meanTransitions: Math.round(sum((r) => r.transitions) / (2 * deals)),
  }
}

export async function playMatch(
  request: MatchRequest,
  workers: number,
): Promise<MatchReport> {
  const indices = Array.from({ length: request.deals }, (_, index) => index)
  const parts = await Promise.all(
    Array.from(
      { length: Math.min(workers, request.deals) },
      async (_, part) => {
        const workerData: MatchPart = {
          ...request,
          dealIndices: indices.filter((index) => index % workers === part),
        }
        const thread = new Worker(
          new URL('./strength-worker.ts', import.meta.url),
          { workerData },
        )
        const [results] = await once(thread, 'message')
        await thread.terminate()
        return results as DealResult[]
      },
    ),
  )
  return reportOf(request.policies, parts.flat())
}
