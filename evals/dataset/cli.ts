/**
 * The single entry point for dataset evaluations. It exits non-zero when a
 * mandatory check fails or could not run.
 */
import { mkdirSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'
import {
  collectVersions,
  generateDataset,
  resolveConfig,
  verifyDataset,
} from '@literature/simulator'
import type { GenerationStats } from '@literature/simulator'
import {
  coverageGaps,
  directoryDifferences,
  isolationCheck,
  silentEndgameStats,
} from './checks/generation.ts'
import {
  dealStreamTape,
  independenceFailures,
  shuffleFailures,
  shuffleStatistics,
  TEST_SEED,
  vectorFailures,
} from './checks/randomness.ts'

interface Profile {
  readonly batches: readonly {
    readonly idlePerMille: number
    readonly games: number
  }[]
  readonly determinismGames: number
  readonly coverageGames: number
  readonly isolationGames: number
  readonly workers: number
}

interface CheckResult {
  readonly name: string
  readonly status: 'passed' | 'failed' | 'not_run'
  readonly mandatory: boolean
  readonly detail: unknown
}

/** Checks that belong to later phases. Listed so they never look passed. */
const LATER = [
  ['Schema validation and unknown fields', 2],
  ['Actor loader isolation and planted leaks', 2],
  ['Split isolation', 2],
  ['Timing independence', 3],
  ['Dispositions and expiry causes', 3],
  ['Memory behaviour', 4],
  ['Scenario reachability and estimates', 5],
] as const

async function main(): Promise<number> {
  const { values } = parseArgs({
    options: { profile: { type: 'string', default: 'smoke' } },
  })
  const name = values.profile
  if (name !== 'smoke' && name !== 'standard') {
    throw new Error('--profile must be smoke or standard')
  }
  const profile = JSON.parse(
    readFileSync(
      new URL(`./configurations/${name}.json`, import.meta.url),
      'utf8',
    ),
  ) as Profile

  const checks: CheckResult[] = []
  const started = performance.now()
  const work = mkdtempSync(join(tmpdir(), 'literature-eval-'))

  async function check(
    title: string,
    run: () => Promise<{ failures: readonly string[]; detail: unknown }>,
  ): Promise<void> {
    try {
      const { failures, detail } = await run()
      checks.push({
        name: title,
        status: failures.length === 0 ? 'passed' : 'failed',
        mandatory: true,
        detail: failures.length === 0 ? detail : { failures, detail },
      })
    } catch (error) {
      checks.push({
        name: title,
        status: 'not_run',
        mandatory: true,
        detail: (error as Error).message,
      })
    }
  }

  try {
    await check('Stream test vectors', async () => ({
      failures: vectorFailures(),
      detail: 'match the Python implementation',
    }))
    await check('Shuffle uniformity', async () => {
      const statistics = shuffleStatistics(dealStreamTape)
      return { failures: shuffleFailures(statistics), detail: statistics }
    })
    await check('Stream independence', async () => {
      const { failures, pairs, largestZ } = independenceFailures()
      return { failures, detail: { pairs, largestZ } }
    })

    const batches: GenerationStats[] = []
    await check('Generation and exact replay', async () => {
      const failures: string[] = []
      for (const { idlePerMille, games } of profile.batches) {
        const outDir = join(work, `idle-${idlePerMille}`)
        const manifest = await generateDataset({
          masterSeed: TEST_SEED,
          config: resolveConfig({
            corpus: 'eval',
            games,
            idlePerMille,
          }),
          outDir,
          workers: profile.workers,
        })
        batches.push(manifest.stats)
        const report = await verifyDataset(outDir)
        failures.push(...report.failures)
        if (report.verified !== games) {
          failures.push(`idle ${idlePerMille}: not every game was verified`)
        }
      }
      return {
        failures,
        detail: batches.map((stats, index) => ({
          idlePerMille: profile.batches[index].idlePerMille,
          games: stats.games,
          finished: stats.finished,
          truncated: stats.truncated,
          transitions: stats.transitions,
          maxTransitions: stats.maxTransitions,
          timeouts: stats.timeouts,
        })),
      }
    })
    await check('Phase and transition coverage', async () => {
      const targeted = silentEndgameStats(
        TEST_SEED,
        resolveConfig({ corpus: 'eval', games: profile.coverageGames }),
      )
      return {
        failures: coverageGaps([...batches, targeted]),
        detail: 'every phase, deadline expiry and event type was reached',
      }
    })
    await check('Same bytes with 1 and many workers', async () => {
      const config = resolveConfig({
        corpus: 'eval',
        games: profile.determinismGames,
        idlePerMille: 30,
        shards: 3,
      })
      const one = join(work, 'workers-1')
      const many = join(work, 'workers-many')
      for (const [outDir, workers] of [
        [one, 1],
        [many, profile.workers],
      ] as const) {
        await generateDataset({
          masterSeed: TEST_SEED,
          config,
          outDir,
          workers,
        })
      }
      return {
        failures: directoryDifferences(one, many),
        detail: {
          workers: [1, profile.workers],
          games: profile.determinismGames,
        },
      }
    })
    await check('Policy input isolation', async () => {
      const { decisions, failures } = isolationCheck(
        TEST_SEED,
        resolveConfig({ corpus: 'eval', games: profile.isolationGames }),
      )
      if (decisions === 0) failures.push('no decisions were checked')
      return {
        failures: failures.slice(0, 20),
        detail: { games: profile.isolationGames, decisions },
      }
    })
  } finally {
    rmSync(work, { recursive: true, force: true })
  }

  for (const [title, phase] of LATER) {
    checks.push({
      name: title,
      status: 'not_run',
      mandatory: false,
      detail: `arrives in phase ${phase}`,
    })
  }

  const failed = checks.filter(
    (result) => result.mandatory && result.status !== 'passed',
  )
  const report = {
    profile: name,
    ok: failed.length === 0,
    versions: collectVersions(),
    configuration: profile,
    seconds: Number(((performance.now() - started) / 1000).toFixed(1)),
    checks,
  }
  const results = fileURLToPath(new URL('./results/', import.meta.url))
  mkdirSync(results, { recursive: true })
  writeFileSync(
    join(results, `${name}.json`),
    `${JSON.stringify(report, null, 2)}\n`,
  )
  const lines = checks.map(
    (result) =>
      `| ${result.name} | ${result.status} | ${result.mandatory ? 'yes' : 'later phase'} |`,
  )
  writeFileSync(
    join(results, `${name}.md`),
    [
      `# Dataset evaluation: ${name}`,
      '',
      `Result: ${report.ok ? 'passed' : 'FAILED'} in ${report.seconds} s`,
      '',
      '| Check | Status | Mandatory |',
      '| --- | --- | --- |',
      ...lines,
      '',
    ].join('\n'),
  )

  for (const result of checks) {
    console.log(`${result.status.padEnd(8)} ${result.name}`)
    if (result.status === 'failed' || (result.mandatory && !report.ok)) {
      console.log(JSON.stringify(result.detail))
    }
  }
  console.log(`dataset eval ${name}: ${report.ok ? 'passed' : 'FAILED'}`)
  return report.ok ? 0 : 1
}

process.exitCode = await main().catch((error: Error) => {
  console.error(error.message)
  return 1
})
