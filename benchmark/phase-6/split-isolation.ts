import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { gameReader } from '../../packages/simulator/src/loader/read.ts'

const root = 'C:/Users/aroud/literature-phase6-data/pilot-1000'
const manifest = JSON.parse(
  readFileSync(join(root, 'manifest.json'), 'utf8'),
) as {
  blocks: { name: string }[]
}
const games = new Map<string, string>()
const deals = new Map<string, string>()
let count = 0
for (const block of manifest.blocks) {
  const reader = gameReader(join(root, 'blocks', block.name), 'games', 0)
  for (;;) {
    const gameId = await reader.nextGameId()
    if (gameId === null) break
    const [game] = await reader.take(gameId)
    count += 1
    if (games.has(game.gameId)) throw new Error(`duplicate game ${game.gameId}`)
    games.set(game.gameId, game.split)
    const previous = deals.get(game.dealGroupId)
    if (previous !== undefined && previous !== game.split) {
      throw new Error(`deal group ${game.dealGroupId} crosses splits`)
    }
    deals.set(game.dealGroupId, game.split)
  }
  await reader.close()
}
const splits = { train: 0, validation: 0, test: 0, tactical_holdout: 0 }
for (const split of games.values()) {
  splits[split as keyof typeof splits] += 1
}
console.log(
  JSON.stringify({ games: count, dealGroups: deals.size, splits }, null, 2),
)
