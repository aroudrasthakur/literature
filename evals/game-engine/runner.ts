import { spawnSync } from 'node:child_process'
import { cpus, freemem, totalmem } from 'node:os'
import { join } from 'node:path'
import { resolveCoverage } from './helpers/coverage.ts'
import { discoverReplays, discoverScenarios } from './helpers/discover.ts'
import { executeScenario } from './helpers/execute-scenario.ts'
import { writeJsonAtomic, writeTextAtomic, readJson } from './helpers/json.ts'
import { validateEvalOptions } from './helpers/options.ts'
import { evalPath } from './helpers/paths.ts'
import { mapPool } from './helpers/pool.ts'
import { executeReplay } from './helpers/replay.ts'
import { validateSchema } from './helpers/schema.ts'
import { runSimulationsConcurrent } from './helpers/simulation-pool.ts'
import { listFixtureRefs, resolveFixture } from './helpers/states.ts'
import { runCatalogEvaluations } from './generators/catalog.ts'
import { runDeclarationEvaluations } from './generators/declarations.ts'
import { runInitializationEvaluations } from './generators/initialization.ts'
import { runInvalidInputEvaluations } from './generators/invalid-inputs.ts'
import { runLegalityEvaluations } from './generators/legality.ts'
import { runStateActionMatrix } from './generators/matrix.ts'
import { runPairwiseEvaluations } from './generators/pairwise.ts'
import { runPrivacyEvaluations } from './generators/privacy.ts'
import { runPropertyEvaluations } from './generators/properties.ts'
import { runRequestCombinations } from './generators/requests.ts'
import { runScoringEvaluations } from './generators/scoring.ts'
import { runTimerBoundaries } from './generators/timers.ts'
import { runVotingEvaluations } from './generators/voting.ts'
import { renderMarkdown } from './reporter.ts'
import {
  DATASET_VERSION,
  RULESET_VERSION,
  type CaseOutcome,
  type EvalConfig,
  type EvalOptions,
  type EvalProfileName,
  type EvalResult,
  type FailureRecord,
  type ScenarioCategory,
  type SimulationConfig,
} from './types.ts'
import { validateInvariants } from '@literature/game-engine'

let interrupted = false
let stopRequested = false

export function requestEvalInterrupt(): void {
  interrupted = true
  stopRequested = true
}

function gitValue(args: string[]): string {
  const result = spawnSync('git', args, { encoding: 'utf8' })
  return result.status === 0 ? result.stdout.trim() : 'unknown'
}

function loadProfile(name: EvalProfileName): EvalConfig {
  const path = evalPath('configs', `${name}.json`)
  const value = readJson(path)
  const schema = readJson(
    evalPath('schemas', 'eval-config.schema.json'),
  ) as Record<string, unknown>
  const errors = validateSchema(value, schema)
  if (errors.length > 0) {
    throw new Error(`invalid profile ${name}: ${errors.join('; ')}`)
  }
  return value as EvalConfig
}

function loadSimulationConfig(name: string): SimulationConfig {
  const path = evalPath('configs', 'simulations', `${name}.json`)
  const value = readJson(path)
  const schema = readJson(
    evalPath('schemas', 'simulation-config.schema.json'),
  ) as Record<string, unknown>
  const errors = validateSchema(value, schema)
  if (errors.length > 0) {
    throw new Error(`invalid simulation config ${name}: ${errors.join('; ')}`)
  }
  return value as SimulationConfig
}

function budgetExceeded(started: number, maxDuration: number): boolean {
  return interrupted || Date.now() - started > maxDuration
}

function selected(
  category: ScenarioCategory,
  options: EvalOptions,
  config: EvalConfig,
): boolean {
  if (options.category && options.category !== category) return false
  if (config.categories === 'all') return true
  return config.categories.includes(category)
}

function toFailure(outcome: CaseOutcome, seed: number): FailureRecord {
  return {
    scenarioId: outcome.id,
    seed,
    category: outcome.category,
    classification: outcome.classification ?? 'evaluation',
    expected: outcome.expected ?? null,
    actual: outcome.actual ?? null,
    revision: null,
    phase: null,
    reproduction:
      outcome.reproduction ??
      `npm run eval:game-engine -- --scenario ${outcome.id} --seed ${seed}`,
    message: outcome.message ?? 'evaluation failed',
  }
}

function emptyResult(
  profile: EvalProfileName,
  seed: number,
  message: string,
): EvalResult {
  const now = new Date().toISOString()
  return {
    schemaVersion: 1,
    runId: `${profile}-invalid`,
    profile,
    rulesetVersion: RULESET_VERSION,
    datasetVersion: DATASET_VERSION,
    engineCommit: gitValue(['rev-parse', 'HEAD']),
    workingTreeDirty: gitValue(['status', '--porcelain']).length > 0,
    startedAt: now,
    completedAt: now,
    durationMs: 0,
    status: 'infrastructure-error',
    summary: {
      planned: 0,
      executed: 0,
      passed: 0,
      failed: 0,
      skipped: 0,
      unexecuted: 0,
      passRate: 0,
    },
    simulations: {
      attempted: 0,
      completed: 0,
      truncated: 0,
      failed: 0,
      acceptedTransitions: 0,
      invariantViolations: 0,
      gamesPerSecond: 0,
      transitionsPerSecond: 0,
    },
    categories: [],
    failures: [
      {
        scenarioId: 'CONFIG',
        seed,
        category: 'invalid-inputs',
        classification: 'infrastructure',
        expected: 'valid evaluation options',
        actual: message,
        revision: null,
        phase: null,
        reproduction: 'npm run eval:game-engine -- --help',
        message,
      },
    ],
    coverage: {},
    performance: {},
    configuration: {},
  }
}

function recordOutcome(
  outcomes: CaseOutcome[],
  failures: FailureRecord[],
  outcome: CaseOutcome,
  seed: number,
  failFast: boolean,
): void {
  outcomes.push(outcome)
  if (outcome.status === 'failed') {
    failures.push(toFailure(outcome, seed))
    if (failFast) stopRequested = true
  }
}

export async function runGameEngineEvals(
  options: EvalOptions = {},
): Promise<EvalResult> {
  interrupted = false
  stopRequested = false
  const optionErrors = validateEvalOptions(options)
  const profile = options.profile ?? 'standard'
  if (optionErrors.length > 0) {
    return emptyResult(profile, options.seed ?? 1, optionErrors.join('; '))
  }

  const startedAt = new Date()
  const started = Date.now()
  const config = loadProfile(profile)
  const seed = options.seed ?? config.seed
  const games = options.games ?? config.simulationGames
  const propertyCases = options.propertyCases ?? config.propertyCases
  const maxTransitions =
    options.maxTransitionsPerGame ?? config.maxTransitionsPerGame
  const failFast = options.failFast ?? config.failFast
  const persist = options.persistResults ?? config.persistResults
  const maxDuration = options.maxDurationMs ?? config.maxDurationMs
  const concurrency = options.concurrency ?? config.concurrency
  const runId = `${profile}-${startedAt.toISOString().replace(/[:.]/g, '-')}`

  const outcomes: CaseOutcome[] = []
  const failures: FailureRecord[] = []
  let status: EvalResult['status'] = 'completed'

  const discoveryStarted = Date.now()
  const discovered = discoverScenarios()
  const replays = discoverReplays()
  const discoveryMs = Date.now() - discoveryStarted
  if (discovered.errors.length > 0 || replays.errors.length > 0) {
    status = 'infrastructure-error'
    for (const error of [...discovered.errors, ...replays.errors]) {
      failures.push({
        scenarioId: 'SCHEMA',
        seed,
        category: 'invalid-inputs',
        classification: 'infrastructure',
        expected: 'valid schema',
        actual: error,
        revision: null,
        phase: null,
        reproduction: 'npm run eval:game-engine -- --profile smoke',
        message: error,
      })
    }
  }

  for (const ref of listFixtureRefs()) {
    const state = resolveFixture(ref)
    if (validateInvariants(state).length > 0) {
      failures.push({
        scenarioId: `FIXTURE-${ref}`,
        seed,
        category: 'ownership',
        classification: 'infrastructure',
        expected: 'invariants hold',
        actual: validateInvariants(state),
        revision: state.revision,
        phase: state.phase.kind,
        reproduction: `fixture ${ref}`,
        message: `fixture ${ref} failed invariants`,
      })
    }
  }

  const generated: CaseOutcome[] = []
  if (config.runGenerated && !budgetExceeded(started, maxDuration)) {
    const suites: Array<() => CaseOutcome[]> = []
    if (selected('catalog', options, config)) suites.push(runCatalogEvaluations)
    if (selected('initialization', options, config))
      suites.push(runInitializationEvaluations)
    if (selected('requests', options, config))
      suites.push(runRequestCombinations)
    if (selected('declarations', options, config))
      suites.push(runDeclarationEvaluations)
    if (selected('voting', options, config)) suites.push(runVotingEvaluations)
    if (selected('transitions', options, config)) {
      suites.push(runStateActionMatrix)
      suites.push(runPairwiseEvaluations)
    } else {
      suites.push(() =>
        runPairwiseEvaluations().filter((outcome) =>
          selected(outcome.category, options, config),
        ),
      )
    }
    if (selected('timers', options, config)) suites.push(runTimerBoundaries)
    if (selected('privacy', options, config)) suites.push(runPrivacyEvaluations)
    if (selected('legality', options, config))
      suites.push(runLegalityEvaluations)
    if (selected('scoring', options, config)) suites.push(runScoringEvaluations)
    if (selected('invalid-inputs', options, config))
      suites.push(runInvalidInputEvaluations)

    const suiteResults = await mapPool(
      suites,
      concurrency,
      (suite) => suite(),
      () => stopRequested || budgetExceeded(started, maxDuration),
    )
    for (const suite of suiteResults) generated.push(...suite)
  }

  const scenarios = discovered.scenarios.filter((scenario) => {
    if (options.scenarioId && scenario.id !== options.scenarioId) return false
    if (!selected(scenario.category, options, config)) return false
    if (
      config.fixtureSelection === 'critical' &&
      scenario.priority !== 'critical' &&
      !options.scenarioId
    ) {
      return false
    }
    return true
  })

  const selectedGenerated = generated.filter((outcome) => {
    if (options.scenarioId && outcome.id !== options.scenarioId) return false
    return selected(outcome.category, options, config)
  })

  const selectedReplays = replays.replays.filter((replay) => {
    if (!config.runReplay || !selected('replay', options, config)) return false
    if (options.scenarioId && replay.id !== options.scenarioId) return false
    return true
  })

  const runProperties =
    config.runProperties &&
    !options.scenarioId &&
    selected('properties', options, config)
  const propertyOutcomes = runProperties
    ? runPropertyEvaluations(seed, propertyCases)
    : []
  const runSimulations =
    config.runSimulations &&
    !options.scenarioId &&
    (!options.category || options.category === 'properties')
  const plannedSimulations = runSimulations ? games : 0
  const runMutation =
    config.runMutation && !options.scenarioId && !options.category

  if (
    options.scenarioId &&
    scenarios.length === 0 &&
    selectedGenerated.length === 0 &&
    selectedReplays.length === 0
  ) {
    status = 'infrastructure-error'
    failures.push({
      scenarioId: options.scenarioId,
      seed,
      category: 'regression',
      classification: 'infrastructure',
      expected: 'known scenario, generated case, or replay id',
      actual: 'not found',
      revision: null,
      phase: null,
      reproduction: `npm run eval:game-engine -- --scenario ${options.scenarioId}`,
      message: `scenario ${options.scenarioId} was not found`,
    })
  }

  const planned =
    scenarios.length +
    selectedGenerated.length +
    selectedReplays.length +
    propertyOutcomes.length +
    plannedSimulations +
    (runMutation ? 1 : 0)

  const scenarioStarted = Date.now()
  for (const scenario of scenarios) {
    if (budgetExceeded(started, maxDuration) || stopRequested) {
      interrupted = interrupted || !failFast
      break
    }
    recordOutcome(outcomes, failures, executeScenario(scenario), seed, failFast)
  }
  const scenarioMs = Date.now() - scenarioStarted

  for (const outcome of selectedGenerated) {
    if (budgetExceeded(started, maxDuration) || stopRequested) {
      if (!failFast) interrupted = true
      break
    }
    recordOutcome(outcomes, failures, outcome, seed, failFast)
  }

  for (const replay of selectedReplays) {
    if (budgetExceeded(started, maxDuration) || stopRequested) {
      if (!failFast) interrupted = true
      break
    }
    recordOutcome(outcomes, failures, executeReplay(replay), seed, failFast)
  }

  if (!stopRequested) {
    for (const outcome of propertyOutcomes) {
      if (budgetExceeded(started, maxDuration) || stopRequested) {
        if (!failFast) interrupted = true
        break
      }
      recordOutcome(outcomes, failures, outcome, seed, failFast)
    }
  }

  const simulations = {
    attempted: 0,
    completed: 0,
    truncated: 0,
    failed: 0,
    acceptedTransitions: 0,
    invariantViolations: 0,
    gamesPerSecond: 0,
    transitionsPerSecond: 0,
  }
  const simStarted = Date.now()
  if (runSimulations && !stopRequested) {
    if (budgetExceeded(started, maxDuration)) interrupted = true
    else {
      const loaded = loadSimulationConfig(
        profile === 'smoke' || profile === 'standard'
          ? 'random-legal'
          : 'mixed',
      )
      const simConfig: SimulationConfig = {
        ...loaded,
        seedStart: seed,
        numberOfGames: games,
        maxTransitionsPerGame: maxTransitions,
      }
      const seeds = Array.from({ length: games }, (_, index) => seed + index)
      const results = await runSimulationsConcurrent(
        seeds,
        simConfig,
        concurrency,
        () => stopRequested || budgetExceeded(started, maxDuration),
      )
      for (const result of results) {
        simulations.attempted += 1
        simulations.acceptedTransitions += result.transitions
        simulations.invariantViolations += result.violations
        const outcome: CaseOutcome = {
          id: `SIM-${result.seed}`,
          category: 'properties',
          status: result.status === 'failed' ? 'failed' : 'passed',
          durationMs: 0,
          classification: result.reason,
          expected:
            result.status === 'truncated'
              ? 'legitimately truncated at max transitions'
              : 'completed game',
          actual: result,
          message:
            result.status === 'failed'
              ? `simulation failed: ${result.reason}`
              : undefined,
          reproduction: `npm run eval:game-engine -- --seed ${result.seed} --games 1`,
        }
        if (result.status === 'completed') simulations.completed += 1
        else if (result.status === 'truncated') simulations.truncated += 1
        else simulations.failed += 1
        recordOutcome(outcomes, failures, outcome, result.seed, failFast)
        if (stopRequested) break
      }
      if (budgetExceeded(started, maxDuration)) interrupted = true
    }
  }
  const simMs = Date.now() - simStarted
  simulations.gamesPerSecond =
    simMs === 0
      ? 0
      : Number(((simulations.attempted / simMs) * 1000).toFixed(2))
  simulations.transitionsPerSecond =
    simMs === 0
      ? 0
      : Number(((simulations.acceptedTransitions / simMs) * 1000).toFixed(2))

  if (runMutation && !stopRequested) {
    if (budgetExceeded(started, maxDuration)) interrupted = true
    else {
      const mutation = spawnSync(
        'npm',
        ['run', 'test:mutation', '-w', '@literature/game-engine'],
        { encoding: 'utf8', shell: true },
      )
      recordOutcome(
        outcomes,
        failures,
        {
          id: 'MUTATION-SUITE',
          category: 'regression',
          status: mutation.status === 0 ? 'passed' : 'failed',
          durationMs: 0,
          message: mutation.status === 0 ? undefined : 'mutation suite failed',
        },
        seed,
        failFast,
      )
    }
  }

  const executed = outcomes.length
  if (interrupted && status !== 'infrastructure-error') status = 'interrupted'
  else if (executed === 0 && status !== 'infrastructure-error') {
    status = 'infrastructure-error'
    failures.push({
      scenarioId: 'EMPTY',
      seed,
      category: 'regression',
      classification: 'infrastructure',
      expected: 'at least one executed evaluation',
      actual: 0,
      revision: null,
      phase: null,
      reproduction: 'npm run eval:game-engine -- --profile smoke',
      message: 'evaluation executed no cases',
    })
  } else if (failures.length > 0 && status !== 'infrastructure-error')
    status = 'failed'

  const passed = outcomes.filter(
    (outcome) => outcome.status === 'passed',
  ).length
  const failed = outcomes.filter(
    (outcome) => outcome.status === 'failed',
  ).length
  const skipped = outcomes.filter(
    (outcome) => outcome.status === 'skipped',
  ).length
  const categories = [
    ...new Set(outcomes.map((outcome) => outcome.category)),
  ].map((name) => {
    const group = outcomes.filter((outcome) => outcome.category === name)
    return {
      name,
      planned: group.length,
      passed: group.filter((outcome) => outcome.status === 'passed').length,
      failed: group.filter((outcome) => outcome.status === 'failed').length,
      skipped: group.filter((outcome) => outcome.status === 'skipped').length,
      durationMs: group.reduce((sum, outcome) => sum + outcome.durationMs, 0),
    }
  })

  const coverage = resolveCoverage(
    outcomes,
    scenarios.map((scenario) => scenario.id),
    [
      ...selectedGenerated.map((outcome) => outcome.id),
      ...selectedReplays.map((replay) => replay.id),
      ...propertyOutcomes.map((outcome) => outcome.id),
    ],
  )

  const completedAt = new Date()
  const result: EvalResult = {
    schemaVersion: 1,
    runId,
    profile,
    rulesetVersion: RULESET_VERSION,
    datasetVersion: DATASET_VERSION,
    engineCommit: gitValue(['rev-parse', 'HEAD']),
    workingTreeDirty: gitValue(['status', '--porcelain']).length > 0,
    startedAt: startedAt.toISOString(),
    completedAt: completedAt.toISOString(),
    durationMs: Date.now() - started,
    status,
    summary: {
      planned,
      executed,
      passed,
      failed,
      skipped,
      unexecuted: Math.max(0, planned - executed),
      passRate: executed === 0 ? 0 : Number((passed / executed).toFixed(4)),
    },
    simulations,
    categories,
    failures,
    coverage,
    performance: {
      discoveryMs,
      scenarioMs,
      simulationMs: simMs,
      heapUsed: process.memoryUsage().heapUsed,
      cpuCount: cpus().length,
      totalmem: totalmem(),
      freemem: freemem(),
      node: process.version,
    },
    configuration: {
      ...config,
      seed,
      games,
      propertyCases,
      maxTransitions,
      failFast,
      concurrency,
      maxDurationMs: maxDuration,
    },
  }

  if (persist) {
    const dir = evalPath('results', runId)
    writeJsonAtomic(join(dir, 'summary.json'), result)
    writeJsonAtomic(join(dir, 'failures.json'), failures)
    writeJsonAtomic(join(dir, 'performance.json'), result.performance)
    writeJsonAtomic(join(dir, 'configuration.json'), result.configuration)
    writeJsonAtomic(join(dir, 'coverage.json'), result.coverage)
    writeTextAtomic(join(dir, 'report.md'), renderMarkdown(result))
  }

  return result
}
