import { readFileSync } from 'node:fs'
import { availableParallelism } from 'node:os'
import { resolve } from 'node:path'
import { parseArgs } from 'node:util'
import { verifyDataset } from './record/verify.ts'
import { newMasterSeed } from './rng/streams.ts'
import { resolveConfig } from './runner/config.ts'
import type { GenerationConfig } from './runner/config.ts'
import { generateDataset } from './runner/generate.ts'

const HELP = `Literature synthetic game generator

  generate --out <dir> [--games N] [--workers N] [--corpus name]
           [--seed <64 hex>] [--config <file.json>] [--idle-per-mille N]
           [--transition-limit N] [--shards N]
  replay   --in <dir> [--game <gameId>] [--workers N]

replay checks the whole dataset: every game is replayed, every table is rebuilt
and compared, every row is validated, and every actor input is loaded. It uses
one thread per shard at most.

Without --seed a new 256-bit master seed is drawn. The seed is written only to
<dir>/restricted/manifest.json and is never printed.
`

/** npm runs workspace scripts in the package folder; paths are the caller's. */
function fromCaller(path: string): string {
  return resolve(process.env.INIT_CWD ?? process.cwd(), path)
}

function number(value: string | undefined): number | undefined {
  if (value === undefined) return undefined
  if (!/^\d+$/.test(value)) throw new Error(`Not a whole number: ${value}`)
  return Number(value)
}

async function main(): Promise<number> {
  const { positionals, values } = parseArgs({
    allowPositionals: true,
    options: {
      out: { type: 'string' },
      in: { type: 'string' },
      game: { type: 'string' },
      games: { type: 'string' },
      workers: { type: 'string' },
      corpus: { type: 'string' },
      seed: { type: 'string' },
      config: { type: 'string' },
      'idle-per-mille': { type: 'string' },
      'transition-limit': { type: 'string' },
      shards: { type: 'string' },
      help: { type: 'boolean' },
    },
  })
  const command = positionals[0]
  const workers = number(values.workers) ?? Math.min(8, availableParallelism())

  if (command === 'generate' && values.out) {
    const fromFile: Partial<GenerationConfig> = values.config
      ? JSON.parse(readFileSync(fromCaller(values.config), 'utf8'))
      : {}
    const flags = {
      corpus: values.corpus,
      games: number(values.games),
      idlePerMille: number(values['idle-per-mille']),
      transitionLimit: number(values['transition-limit']),
      shards: number(values.shards),
    }
    const config = resolveConfig({
      ...fromFile,
      ...Object.fromEntries(
        Object.entries(flags).filter(([, value]) => value !== undefined),
      ),
    })
    const started = performance.now()
    const manifest = await generateDataset({
      masterSeed: values.seed ?? newMasterSeed(),
      config,
      outDir: fromCaller(values.out),
      workers,
    })
    const seconds = (performance.now() - started) / 1000
    console.log(
      JSON.stringify(
        {
          stats: manifest.stats,
          workers,
          seconds: Number(seconds.toFixed(2)),
          gamesPerSecond: Number((config.games / seconds).toFixed(1)),
        },
        null,
        2,
      ),
    )
    return 0
  }

  if (command === 'replay' && values.in) {
    const report = await verifyDataset(fromCaller(values.in), {
      gameId: values.game,
      workers,
    })
    console.log(JSON.stringify(report, null, 2))
    if (!report.engineMatches) {
      console.warn('Warning: the installed engine differs from the generator’s')
    }
    return report.failures.length === 0 ? 0 : 1
  }

  console.log(HELP)
  return values.help ? 0 : 2
}

process.exitCode = await main().catch((error: Error) => {
  console.error(error.message)
  return 1
})
