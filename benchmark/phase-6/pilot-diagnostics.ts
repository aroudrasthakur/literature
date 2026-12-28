import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { gameReader } from '../../packages/simulator/src/loader/read.ts'
import { datasetStatistics } from '../../packages/simulator/src/record/statistics.ts'
import { mineReplay } from '../../packages/simulator/src/scenarios/mining.ts'
import { summarizeMining } from '../../packages/simulator/src/scenarios/mining.ts'
import type { ReplayRow } from '../../packages/simulator/src/record/replay.ts'

const root = 'C:/Users/aroud/literature-phase6-data/pilot-1000'
const manifest = JSON.parse(
  readFileSync(join(root, 'manifest.json'), 'utf8'),
) as {
  blocks: { name: string }[]
}

const lengths: number[] = []
const games = new Map<
  string,
  { split: string; dealGroupId: string; provenance: string }
>()
const deals = new Map<string, { split: string; games: string[] }>()
const dealIndexes = new Map<number, string[]>()
const gameIndexes = new Set<number>()
let duplicateGames = 0
let duplicateDealGroupsAcrossSplits = 0
let parentRows = 0
const provenance: Record<string, number> = {}
const blockStats = []

for (const block of manifest.blocks) {
  const dir = join(root, 'blocks', block.name)
  const stats = await datasetStatistics(dir)
  blockStats.push({ block: block.name, ...stats, byPolicy: undefined })
  const gameRows = gameReader(dir, 'games', 0)
  const replays = gameReader(dir, 'replays', 0)
  try {
    for (;;) {
      const gameId = await gameRows.nextGameId()
      if (gameId === null) break
      const [game] = await gameRows.take(gameId)
      const [replay] = (await replays.take(gameId)) as [ReplayRow]
      lengths.push(replay.steps.length)
      if (games.has(game.gameId)) duplicateGames += 1
      games.set(game.gameId, {
        split: game.split,
        dealGroupId: game.dealGroupId,
        provenance: game.provenance,
      })
      provenance[game.provenance] = (provenance[game.provenance] ?? 0) + 1
      if (replay.parent !== null) parentRows += 1
      if (gameIndexes.has(replay.seeds.gameIndex)) {
        throw new Error(`duplicate game index ${replay.seeds.gameIndex}`)
      }
      gameIndexes.add(replay.seeds.gameIndex)
      const previous = deals.get(game.dealGroupId)
      if (previous === undefined) {
        deals.set(game.dealGroupId, { split: game.split, games: [game.gameId] })
      } else {
        previous.games.push(game.gameId)
        if (previous.split !== game.split) duplicateDealGroupsAcrossSplits += 1
      }
      const sameDeal = dealIndexes.get(replay.seeds.dealIndex) ?? []
      sameDeal.push(game.gameId)
      dealIndexes.set(replay.seeds.dealIndex, sameDeal)
    }
  } finally {
    await gameRows.close()
    await replays.close()
  }
}

const relatedDealGroups = [...deals.values()].filter(
  (entry) => entry.games.length > 1,
)
const relatedDealIndexes = [...dealIndexes.values()].filter(
  (entry) => entry.length > 1,
)
const sortedLengths = [...lengths].sort((a, b) => a - b)
const minedGames = []
const detectorStarted = Date.now()
for (const block of manifest.blocks) {
  const dir = join(root, 'blocks', block.name)
  const replays = gameReader(dir, 'replays', 0)
  try {
    for (;;) {
      const gameId = await replays.nextGameId()
      if (gameId === null) break
      const [replay] = (await replays.take(gameId)) as [ReplayRow]
      minedGames.push(mineReplay(replay))
    }
  } finally {
    await replays.close()
  }
}
const mining = summarizeMining(minedGames)

const report = {
  games: games.size,
  duplicateGames,
  dealGroups: deals.size,
  relatedDealGroups: relatedDealGroups.length,
  relatedDealIndexes: relatedDealIndexes.length,
  duplicateDealGroupsAcrossSplits,
  parentRows,
  provenance,
  gameIndexMin: Math.min(...gameIndexes),
  gameIndexMax: Math.max(...gameIndexes),
  gameIndexes: gameIndexes.size,
  lengths: {
    min: sortedLengths[0],
    median: sortedLengths[Math.floor(sortedLengths.length / 2)],
    max: sortedLengths[sortedLengths.length - 1],
    mean: Number(
      (lengths.reduce((sum, value) => sum + value, 0) / lengths.length).toFixed(
        2,
      ),
    ),
  },
  blockStats: blockStats.map((stats) => ({
    block: stats.block,
    games: stats.games,
    finished: stats.finished,
    truncated: stats.truncated,
    transitions: stats.transitions,
    minTransitions: stats.minTransitions,
    medianTransitions: stats.medianTransitions,
    maxTransitions: stats.maxTransitions,
    medianMinutes: stats.medianMinutes,
  })),
  detectorSample: {
    games: minedGames.length,
    decisions: mining.decisions,
    counts: mining.counts,
    seconds: Number(((Date.now() - detectorStarted) / 1000).toFixed(2)),
    note: 'Observable detector frequencies on every pilot game. Extended counterfactual annotation remains deferred.',
  },
}

writeFileSync(
  'C:/Users/aroud/OneDrive/Documents/GitHub/Website/literature/benchmark/phase-6/pilot-diagnostics.json',
  `${JSON.stringify(report, null, 2)}\n`,
)
console.log(JSON.stringify(report, null, 2))
