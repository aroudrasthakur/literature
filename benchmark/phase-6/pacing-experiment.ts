/**
 * Bounded J3 pacing comparison. Production policies keep unknownPacing=hold.
 * The actor never receives forgotten settlement history.
 */
import {
  collectVersions,
  HEURISTICS,
  heuristicPolicy,
  playGame,
  resolveConfig,
} from '../../packages/simulator/src/index.ts'

const SEED = '19bcd0897213e58ce517fe24b8fd1758787baf26e9288be6d82663b83df3a1ed'
const MODES = ['hold', 'floor', 'lower-bound'] as const
const RATINGS = [0, 25, 50, 100] as const
const GAMES = 16

function wilson(successes: number, n: number): { low: number; high: number } {
  if (n === 0) return { low: 0, high: 1 }
  const z = 1.96
  const p = successes / n
  const denom = 1 + (z * z) / n
  const centre = p + (z * z) / (2 * n)
  const margin = z * Math.sqrt((p * (1 - p) + (z * z) / (4 * n)) / n)
  return {
    low: Math.max(0, (centre - margin) / denom),
    high: Math.min(1, (centre + margin) / denom),
  }
}

const versions = collectVersions()
const rows = []
for (const rating of RATINGS) {
  for (const mode of MODES) {
    const policy = heuristicPolicy(`heuristic-balanced/experiment/${mode}`, {
      ...HEURISTICS['heuristic-balanced'],
      unknownPacing: mode,
    })
    const config = resolveConfig({
      corpus: `phase6-pacing-${rating}-${mode}`,
      games: GAMES,
      difficulty: { kind: 'fixed', rating },
      rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }],
    })
    let finished = 0
    let truncated = 0
    let transitions = 0
    for (let gameIndex = 0; gameIndex < GAMES; gameIndex += 1) {
      const { summary } = playGame(
        {
          masterSeed: SEED,
          config,
          gameIndex,
          versions,
        },
        { policyFor: () => policy },
      )
      if (summary.termination === 'finished') finished += 1
      else truncated += 1
      transitions += summary.transitions
    }
    rows.push({
      rating,
      mode,
      games: GAMES,
      finished,
      truncated,
      truncationRate: truncated / GAMES,
      truncationInterval: wilson(truncated, GAMES),
      meanTransitions: transitions / GAMES,
    })
  }
}

console.log(JSON.stringify({ seed: SEED, gamesPerCell: GAMES, rows }, null, 2))
