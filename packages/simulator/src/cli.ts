import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { availableParallelism } from 'node:os'
import { resolve } from 'node:path'
import { parseArgs } from 'node:util'
import {
  writeTrainingViewDirectory,
  writeTrainingViews,
} from './loader/compat.ts'
import { datasetStatistics } from './record/statistics.ts'
import { verifyDataset } from './record/verify.ts'
import { newMasterSeed } from './rng/streams.ts'
import { everyPhase, resolveConfig } from './runner/config.ts'
import type { ConfigOverrides } from './runner/config.ts'
import {
  corpusStatistics,
  corpusStatus,
  exportCorpusViews,
  mergeCorpora,
  mergeViews,
  resolveProductionConfig,
  runCorpus,
  verifyCorpus,
} from './runner/corpus.ts'
import { checkpointCounts, enableCheckpoints } from './runner/checkpoints.ts'
import { generateDataset } from './runner/generate.ts'
import { pathsOverlap } from './runner/paths.ts'
import { POLICIES } from './runner/policies.ts'

const HELP = `Literature synthetic game generator

  generate --out <dir> [--games N] [--workers N] [--corpus name]
           [--seed <64 hex>] [--config <file.json>] [--transition-limit N]
           [--policy name] [--wait-per-mille N] [--shards N]
           [--difficulty N]
  replay   --in <dir> [--game <gameId>] [--workers N]
  stats    --in <dir>
  export-views --in <dir> --out <file.jsonl|dir> [--split train|validation|test|all]
  corpus --out <dir> [--games N | --player-actions N] [--block-size N]
         [--workers N] [--seed <64 hex>] [--config <file.json>] [--resume]
  corpus-verify --in <dir> [--workers N]
  corpus-status --in <dir>
  corpus-stats --in <dir>
  corpus-merge --out <dir> [--workers N] [--independent-seeds] <corpus> <corpus> [...]
  merge-views --out <dir> <views> <views> [...]

corpus-merge, corpus-verify and export-views accept --checkpoints <dir>.
Finished blocks are kept there and reused only while the block content, the
corpus manifests and the installed code still match. With --checkpoints,
--workers also spreads blocks across threads, and export-views honors it.

Without --policy the configured mix of policies plays. --policy seats one
everywhere: ${Object.keys(POLICIES).join(', ')}.
--wait-per-mille sets the waiting rate of every phase.

replay checks the whole dataset: every game is replayed, every table is rebuilt
and compared, every row is validated, and every actor input is loaded. It uses
one thread per shard at most.

stats reports how games went, overall and for each policy.

export-views writes literature-training-view/3 from a /2 dataset. A .jsonl path
writes one streamed file. Any other path writes gzip parts and a manifest.
Python training consumes those records. The tactical holdout is never exported.
Decision metadata stays outside the actor input.

corpus writes independent verified blocks and can resume an interrupted run.
--games stops after that many complete games. --player-actions stops after the
first complete block that reaches the ACT count. WAIT rows are not counted.
The last block is kept whole, so the corpus may overshoot.

corpus-merge combines independently generated corpora by manifest. It verifies
each source, rejects duplicate or equivalent deals, and leaves the originals
unchanged. merge-views combines exported literature-training-view/3 directories
the same way. Python training consumes the merged view manifest.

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
      policy: { type: 'string' },
      'wait-per-mille': { type: 'string' },
      'transition-limit': { type: 'string' },
      shards: { type: 'string' },
      difficulty: { type: 'string' },
      split: { type: 'string' },
      resume: { type: 'boolean' },
      'block-size': { type: 'string' },
      'player-actions': { type: 'string' },
      'independent-seeds': { type: 'boolean' },
      checkpoints: { type: 'string' },
      help: { type: 'boolean' },
    },
  })
  const command = positionals[0]
  const workers = number(values.workers) ?? Math.min(8, availableParallelism())
  if (values.checkpoints) {
    if (!['corpus-merge', 'corpus-verify', 'export-views'].includes(command)) {
      throw new Error(`--checkpoints is not supported by ${command}`)
    }
    const checkpoints = fromCaller(values.checkpoints)
    const used = [values.in, values.out, ...positionals.slice(1)]
      .filter((path): path is string => path !== undefined)
      .map(fromCaller)
    if (values.in && existsSync(join(fromCaller(values.in), 'manifest.json'))) {
      const manifest = JSON.parse(
        readFileSync(join(fromCaller(values.in), 'manifest.json'), 'utf8'),
      ) as { sources?: { path?: string }[] }
      for (const source of manifest.sources ?? []) {
        if (source.path) used.push(resolve(fromCaller(values.in), source.path))
      }
    }
    if (used.some((path) => pathsOverlap(checkpoints, path))) {
      throw new Error('--checkpoints must be outside the inputs and output')
    }
    enableCheckpoints(checkpoints)
  }
  const reportCheckpoints = () => {
    if (values.checkpoints) {
      console.error(`checkpoints ${JSON.stringify(checkpointCounts())}`)
    }
  }

  if (command === 'generate' && values.out) {
    const fromFile: ConfigOverrides = values.config
      ? JSON.parse(readFileSync(fromCaller(values.config), 'utf8'))
      : {}
    const waiting = number(values['wait-per-mille'])
    const flags = {
      corpus: values.corpus,
      games: number(values.games),
      waitPerMille: waiting === undefined ? undefined : everyPhase(waiting),
      rosterMix: values.policy && [{ weight: 1, seats: [values.policy] }],
      transitionLimit: number(values['transition-limit']),
      shards: number(values.shards),
      difficulty:
        values.difficulty === undefined
          ? undefined
          : { kind: 'fixed', rating: number(values.difficulty) },
    }
    const config = resolveConfig({
      ...fromFile,
      ...Object.fromEntries(
        Object.entries(flags).filter(([, value]) => value !== undefined),
      ),
    })
    if (
      values.difficulty !== undefined &&
      config.rosterMix.some(
        (rule) =>
          rule.difficulty !== undefined ||
          ('teamRatings' in rule && rule.teamRatings !== undefined),
      )
    ) {
      throw new Error('--difficulty cannot be combined with a roster rating')
    }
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

  if (command === 'stats' && values.in) {
    const report = await datasetStatistics(fromCaller(values.in))
    console.log(JSON.stringify(report, null, 2))
    return 0
  }

  if (command === 'corpus' && values.out) {
    const fromFile: Record<string, unknown> = values.config
      ? JSON.parse(readFileSync(fromCaller(values.config), 'utf8'))
      : {}
    const gamesFlag = number(values.games)
    const playerActionsFlag = number(values['player-actions'])
    const fileGames = fromFile.games as number | undefined
    const filePlayerActions = fromFile.playerActions as number | undefined
    if (
      (gamesFlag !== undefined || fileGames !== undefined) &&
      (playerActionsFlag !== undefined || filePlayerActions !== undefined)
    ) {
      throw new Error('specify either --games or --player-actions, not both')
    }
    const config = resolveProductionConfig({
      ...fromFile,
      games: gamesFlag ?? fileGames,
      playerActions: playerActionsFlag ?? filePlayerActions,
      blockSize:
        number(values['block-size']) ??
        (fromFile.blockSize as number | undefined),
      corpus: values.corpus ?? (fromFile.corpus as string | undefined),
    })
    const started = performance.now()
    const manifest = await runCorpus({
      masterSeed: values.seed ?? newMasterSeed(),
      config,
      outDir: fromCaller(values.out),
      workers,
      resume: values.resume === true,
    })
    console.log(
      JSON.stringify(
        {
          games: manifest.games,
          playerActions: manifest.playerActions,
          overshoot: manifest.overshoot,
          blocks: manifest.blocks.length,
          seconds: Number(((performance.now() - started) / 1000).toFixed(2)),
        },
        null,
        2,
      ),
    )
    return 0
  }

  if (command === 'corpus-verify' && values.in) {
    const report = await verifyCorpus(
      fromCaller(values.in),
      workers,
      (message) => console.error(message),
    )
    console.log(
      JSON.stringify(
        {
          games: report.games,
          playerActions: report.playerActions,
          waitActions: report.waitActions,
          truncated: report.truncated,
          failures: report.failures,
        },
        null,
        2,
      ),
    )
    reportCheckpoints()
    return report.failures.length === 0 ? 0 : 1
  }

  if (command === 'corpus-status' && values.in) {
    console.log(JSON.stringify(corpusStatus(fromCaller(values.in)), null, 2))
    return 0
  }

  if (command === 'corpus-stats' && values.in) {
    console.log(
      JSON.stringify(await corpusStatistics(fromCaller(values.in)), null, 2),
    )
    return 0
  }

  if (command === 'corpus-merge' && values.out) {
    const sources = positionals.slice(1).map(fromCaller)
    const manifest = await mergeCorpora(
      sources,
      fromCaller(values.out),
      workers,
      {
        seedWorkflow: values['independent-seeds'] ? 'independent' : 'shared',
        hooks: { progress: (message) => console.error(message) },
      },
    )
    console.log(
      JSON.stringify(
        {
          games: manifest.games,
          playerActions: manifest.playerActions,
          sources: manifest.sources.length,
        },
        null,
        2,
      ),
    )
    reportCheckpoints()
    return 0
  }

  if (command === 'merge-views' && values.out) {
    const sources = positionals.slice(1).map(fromCaller)
    const manifest = await mergeViews(sources, fromCaller(values.out), {
      progress: (message) => console.error(message),
    })
    console.log(JSON.stringify(manifest, null, 2))
    return 0
  }

  if (command === 'export-views' && values.in && values.out) {
    const split = values.split ?? 'all'
    if (
      split !== 'all' &&
      split !== 'train' &&
      split !== 'validation' &&
      split !== 'test'
    ) {
      throw new Error(`Unsupported export split: ${split}`)
    }
    const input = fromCaller(values.in)
    const output = fromCaller(values.out)
    if (existsSync(join(input, 'manifest.json'))) {
      const schema = (
        JSON.parse(readFileSync(join(input, 'manifest.json'), 'utf8')) as {
          schemaVersion?: string
        }
      ).schemaVersion
      if (
        schema === 'literature-production/1' ||
        schema === 'literature-corpus-merge/1'
      ) {
        const exported = await exportCorpusViews(
          input,
          output,
          split,
          { progress: (message) => console.error(message) },
          values.checkpoints ? workers : 1,
        )
        console.log(
          JSON.stringify(
            values.checkpoints
              ? {
                  views: exported.views,
                  split,
                  eligibility: exported.eligibility,
                }
              : { views: exported.views, split },
            null,
            2,
          ),
        )
        reportCheckpoints()
        return 0
      }
    }
    if (output.endsWith('.jsonl')) {
      const count = await writeTrainingViews(input, output, split)
      console.log(JSON.stringify({ views: count, split }, null, 2))
      return 0
    }
    const manifest = await writeTrainingViewDirectory(input, output, split)
    console.log(JSON.stringify({ views: manifest.views, split }, null, 2))
    return 0
  }

  console.log(HELP)
  return values.help ? 0 : 2
}

process.exitCode = await main().catch((error: Error) => {
  console.error(error.message)
  return 1
})
