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
  datasetStatistics,
  everyPhase,
  generateDataset,
  resolveConfig,
  POLICIES,
  verifyDataset,
} from '@literature/simulator'
import type {
  ConfigOverrides,
  DatasetStatistics,
  GenerationStats,
  VerifyReport,
} from '@literature/simulator'
import {
  coverageGaps,
  directoryDifferences,
  isolationCheck,
  silentEndgameStats,
  turnGaps,
} from './checks/generation.ts'
import { auditInParallel } from './checks/audit.ts'
import { sampleGames } from './checks/isolation.ts'
import { missedLeaks, PLANTED_LEAKS } from './checks/leaks.ts'
import { memoryFailures } from './checks/memory.ts'
import { playMatch } from './checks/strength.ts'
import type { MatchReport } from './checks/strength.ts'
import { schemaFailures, splitFailures } from './checks/tables.ts'
import { timingReport } from './checks/timing.ts'
import { runTacticalProfile } from './checks/tactical.ts'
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
    readonly name: string
    readonly games: number
    readonly config: ConfigOverrides
    /** Whether the truncation limit applies. */
    readonly natural: boolean
  }[]
  readonly determinismGames: number
  readonly coverageGames: number
  readonly isolationGames: number
  readonly loaderGames: number
  readonly probesPerGame: number
  readonly timingGames: number
  readonly strengthDeals: number
  /** Each named policy must beat random play. */
  readonly mustBeatRandom: readonly string[]
  /** Reported, without a requirement. */
  readonly comparisons: readonly (readonly [string, string])[]
  readonly workers: number
}

interface CheckResult {
  readonly name: string
  readonly status: 'passed' | 'failed' | 'not_run'
  readonly mandatory: boolean
  readonly seconds?: number
  readonly detail: unknown
}

/** Provisional limit on truncated games, for each policy: 1%. */
const TRUNCATION_LIMIT = 0.01

/** Checks that belong to later phases. Listed so they never look passed. */
const LATER = [['Extended tactical release workload', 6]] as const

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
  const statistics: DatasetStatistics[] = []
  const work = mkdtempSync(join(tmpdir(), 'literature-eval-'))

  async function check(
    title: string,
    run: () => Promise<{ failures: readonly string[]; detail: unknown }>,
  ): Promise<void> {
    const begun = performance.now()
    const seconds = () =>
      Number(((performance.now() - begun) / 1000).toFixed(1))
    try {
      const { failures, detail } = await run()
      checks.push({
        name: title,
        status: failures.length === 0 ? 'passed' : 'failed',
        mandatory: true,
        seconds: seconds(),
        detail: failures.length === 0 ? detail : { failures, detail },
      })
    } catch (error) {
      checks.push({
        name: title,
        status: 'not_run',
        mandatory: true,
        seconds: seconds(),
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
    const reports: VerifyReport[] = []
    await check('Generation, replay and table rebuild', async () => {
      const failures: string[] = []
      for (const { name: batch, games, config } of profile.batches) {
        const outDir = join(work, batch)
        const manifest = await generateDataset({
          masterSeed: TEST_SEED,
          config: resolveConfig({
            corpus: `eval-${batch}`,
            ...config,
            games,
            shards: profile.workers,
          }),
          outDir,
          workers: profile.workers,
        })
        batches.push(manifest.stats)
        const report = await verifyDataset(outDir, {
          workers: profile.workers,
        })
        reports.push(report)
        statistics.push(await datasetStatistics(outDir))
        failures.push(...report.failures)
        if (report.verified !== games) {
          failures.push(`${batch}: not every game was verified`)
        }
      }
      return {
        failures,
        detail: batches.map((stats, index) => ({
          batch: profile.batches[index].name,
          games: stats.games,
          finished: stats.finished,
          truncated: stats.truncated,
          transitions: stats.transitions,
          maxTransitions: stats.maxTransitions,
          timeouts: stats.timeouts,
          decisions: reports[index].decisionsLoaded,
          gamesBySplit: reports[index].gamesBySplit,
          tables: reports[index].tables,
        })),
      }
    })
    await check('Truncation by policy', async () => {
      const failures: string[] = []
      const natural = profile.batches.flatMap((batch, index) =>
        batch.natural ? [{ batch: batch.name, index }] : [],
      )
      if (natural.length === 0) failures.push('no natural games were made')
      const detail = natural.map(({ batch, index }) => ({
        batch,
        limit: TRUNCATION_LIMIT,
        policies: Object.entries(statistics[index].byPolicy).map(
          ([policyId, { games, truncatedGames }]) => {
            if (truncatedGames / games > TRUNCATION_LIMIT) {
              failures.push(
                `${batch}: ${policyId} was cut short in ${truncatedGames} of ${games} games`,
              )
            }
            return { policyId, games, truncatedGames }
          },
        ),
      }))
      return { failures, detail }
    })
    // Three seats are almost never silent at once by chance, so one more pass
    // forces the automatic endgame lock. Both coverage checks include it.
    const silent: GenerationStats[] = []
    await check('Phase and transition coverage', async () => {
      silent.push(
        silentEndgameStats(
          TEST_SEED,
          resolveConfig({ corpus: 'eval', games: profile.coverageGames }),
        ),
      )
      return {
        failures: coverageGaps([...batches, ...silent]),
        detail: 'every phase, deadline expiry and event type was reached',
      }
    })
    await check('Dispositions and expiry causes', async () => ({
      failures: turnGaps([...batches, ...silent]),
      detail: [...batches, ...silent].map((stats, index) => ({
        batch: profile.batches[index]?.name ?? 'silent endgame',
        dispositions: stats.dispositions,
        expiryCauses: stats.expiryCauses,
        automaticResults: stats.automaticResults,
        gamesByExpiry: stats.gamesByExpiry,
      })),
    }))
    await check('Same bytes with 1 and many workers', async () => {
      // The default roster, so every policy is covered.
      const config = resolveConfig({
        corpus: 'eval',
        games: profile.determinismGames,
        shards: 3,
      })
      const one = join(work, 'workers-1')
      const many = join(work, 'workers-many')
      await Promise.all(
        [
          { outDir: one, workers: 1 },
          { outDir: many, workers: profile.workers },
        ].map((run) =>
          generateDataset({ masterSeed: TEST_SEED, config, ...run }),
        ),
      )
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

    const auditConfig = resolveConfig({
      corpus: 'eval',
      games: profile.loaderGames,
      // Every policy, with votes, timeouts and truncated games.
      rosterMix: [
        { weight: 1, seats: ['random-legal'] },
        { weight: 1, seats: Object.keys(POLICIES) },
        { weight: 1, seats: ['heuristic-balanced'] },
      ],
      waitPerMille: everyPhase(100),
      transitionLimit: 300,
    })
    const games = sampleGames(
      TEST_SEED,
      { ...auditConfig, games: 20 },
      collectVersions(),
    )
    await check('Schema validation and unknown fields', async () =>
      schemaFailures(games[0]),
    )
    await check('Actor loader isolation', async () => {
      const { failures, ...detail } = await auditInParallel(
        {
          masterSeed: TEST_SEED,
          config: auditConfig,
          versions: collectVersions(),
          probesPerGame: profile.probesPerGame,
        },
        profile.workers,
      )
      return { failures, detail }
    })
    await check('Planted leaks', async () => ({
      failures: missedLeaks(games.slice(0, 6), TEST_SEED),
      detail: Object.keys(PLANTED_LEAKS),
    }))
    await check('Split isolation', async () => splitFailures(games))
    await check('Timing independence', async () => {
      const config = resolveConfig({
        corpus: 'eval-timing',
        games: profile.timingGames,
        rosterMix: [
          { weight: 1, seats: Object.keys(POLICIES) },
          { weight: 1, seats: ['random-legal'] },
        ],
        // Enough waits and overruns to compare them with actions.
        waitPerMille: everyPhase(100),
        overrunPerMille: 50,
      })
      const { failures, ...detail } = timingReport(
        sampleGames(TEST_SEED, config, collectVersions()),
        TEST_SEED,
        config,
      )
      return { failures, detail }
    })
    await check('Policy strength', async () => {
      const failures: string[] = []
      const detail: MatchReport[] = []
      const match = (first: string, second: string) =>
        playMatch(
          {
            masterSeed: TEST_SEED,
            // Never used for tuning.
            config: resolveConfig({ corpus: 'eval-strength' }),
            policies: [first, second],
            deals: profile.strengthDeals,
          },
          profile.workers,
        )
      if (profile.mustBeatRandom.length === 0) failures.push('nothing to test')
      for (const policy of profile.mustBeatRandom) {
        const report = await match(policy, 'random-legal')
        detail.push(report)
        if (report.low <= 0.5) failures.push(`${policy} does not beat random`)
      }
      for (const [first, second] of profile.comparisons) {
        detail.push(await match(first, second))
      }
      return { failures, detail }
    })
    await check('Memory behaviour', async () => memoryFailures(TEST_SEED))
    await check('Scenario reachability and estimates', async () =>
      runTacticalProfile(name as 'smoke' | 'standard', TEST_SEED),
    )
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
    statistics: statistics.map((entry, index) => ({
      batch: profile.batches[index].name,
      ...entry,
    })),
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
    const time = result.seconds === undefined ? '' : ` (${result.seconds} s)`
    console.log(`${result.status.padEnd(8)} ${result.name}${time}`)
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
