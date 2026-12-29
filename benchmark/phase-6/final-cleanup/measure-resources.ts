/**
 * Bounded generation, export, verification and memory sample.
 * Writes only under the given output directory.
 */
import { mkdirSync, rmSync, statSync, readdirSync } from 'node:fs'
import { join } from 'node:path'
import { freemem, totalmem } from 'node:os'
import {
  exportCorpusViews,
  resolveProductionConfig,
  runCorpus,
  verifyCorpus,
} from '../../../packages/simulator/src/index.ts'
import { PLAIN, TEST_SEED } from '../../../packages/simulator/tests/helpers.ts'

const outRoot = process.argv[2]
if (!outRoot) throw new Error('usage: measure-resources.ts <outDir>')

function memory() {
  const usage = process.memoryUsage()
  return {
    rss: usage.rss,
    heapUsed: usage.heapUsed,
    freePhysical: freemem(),
    totalPhysical: totalmem(),
  }
}

function diskBytes(directory: string): number {
  let total = 0
  for (const name of readdirSync(directory, { recursive: true })) {
    const path = join(directory, String(name))
    try {
      const stats = statSync(path)
      if (stats.isFile()) total += stats.size
    } catch {
      // Skip entries that disappear during the walk.
    }
  }
  return total
}

async function sample(workers: number) {
  const outDir = join(outRoot, `workers-${workers}`)
  rmSync(outDir, { recursive: true, force: true })
  mkdirSync(outDir, { recursive: true })
  const before = memory()
  const started = performance.now()
  const manifest = await runCorpus({
    masterSeed: TEST_SEED,
    config: resolveProductionConfig({
      ...PLAIN,
      corpus: 'measure-target',
      playerActions: 400,
      blockSize: 2,
      shards: 1,
    }),
    outDir: join(outDir, 'corpus'),
    workers,
  })
  const generated = performance.now()
  const verified = await verifyCorpus(join(outDir, 'corpus'), workers)
  const verifiedAt = performance.now()
  const exported = await exportCorpusViews(
    join(outDir, 'corpus'),
    join(outDir, 'views'),
    'all',
  )
  const exportedAt = performance.now()
  return {
    workers,
    games: manifest.games,
    playerActions: manifest.playerActions,
    overshoot: manifest.overshoot,
    generateSeconds: Number(((generated - started) / 1000).toFixed(2)),
    verifySeconds: Number(((verifiedAt - generated) / 1000).toFixed(2)),
    exportSeconds: Number(((exportedAt - verifiedAt) / 1000).toFixed(2)),
    views: exported.views,
    verifyFailures: verified.failures,
    diskBytes: diskBytes(outDir),
    memoryBefore: before,
    memoryAfter: memory(),
  }
}

const results = []
for (const workers of [1, 2]) {
  results.push(await sample(workers))
}
console.log(JSON.stringify({ samples: results }, null, 2))
