import { spawnSync } from 'node:child_process'
import { cpus, freemem, totalmem } from 'node:os'
import { join } from 'node:path'
import { discoverReplays, discoverScenarios } from './helpers/discover.ts'
import { executeScenario } from './helpers/execute-scenario.ts'
import { writeJsonAtomic, writeTextAtomic, readJson } from './helpers/json.ts'
import { evalPath } from './helpers/paths.ts'
import { executeReplay } from './helpers/replay.ts'
import { validateSchema } from './helpers/schema.ts'
import { listFixtureRefs, resolveFixture } from './helpers/states.ts'
import { runCatalogEvaluations } from './generators/catalog.ts'
import { runInitializationEvaluations } from './generators/initialization.ts'
import { runInvalidInputEvaluations } from './generators/invalid-inputs.ts'
import { runLegalityEvaluations } from './generators/legality.ts'
import { runStateActionMatrix } from './generators/matrix.ts'
import { runPairwiseEvaluations } from './generators/pairwise.ts'
import { runPrivacyEvaluations } from './generators/privacy.ts'
import { runPropertyEvaluations } from './generators/properties.ts'
import { runRequestCombinations } from './generators/requests.ts'
import { runScoringEvaluations } from './generators/scoring.ts'
import { runSimulationGame } from './generators/simulations.ts'
import { runTimerBoundaries } from './generators/timers.ts'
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

export function requestEvalInterrupt(): void {
  interrupted = true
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
    reproduction: `npm run eval:game-engine -- --scenario ${outcome.id}`,
    message: outcome.message ?? 'evaluation failed',
  }
}

export async function runGameEngineEvals(
  options: EvalOptions = {},
): Promise<EvalResult> {
  interrupted = false
  const startedAt = new Date()
  const started = Date.now()
  const profile = options.profile ?? 'standard'
  const config = loadProfile(profile)
  const seed = options.seed ?? config.seed
  const games = options.games ?? config.simulationGames
  const propertyCases = options.propertyCases ?? config.propertyCases
  const maxTransitions =
    options.maxTransitionsPerGame ?? config.maxTransitionsPerGame
  const failFast = options.failFast ?? config.failFast
  const persist = options.persistResults ?? config.persistResults
  const maxDuration = options.maxDurationMs ?? config.maxDurationMs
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

  const scenarios = discovered.scenarios.filter((scenario) => {
    if (options.scenarioId && scenario.id !== options.scenarioId) return false
    if (!selected(scenario.category, options, config)) return false
    if (
      config.fixtureSelection === 'critical' &&
      scenario.priority !== 'critical'
    ) {
      return false
    }
    return true
  })

  const generated: CaseOutcome[] = []
  if (!options.scenarioId && config.runGenerated) {
    if (selected('catalog', options, config))
      generated.push(...runCatalogEvaluations())
    if (selected('initialization', options, config))
      generated.push(...runInitializationEvaluations())
    if (selected('requests', options, config))
      generated.push(...runRequestCombinations())
    if (selected('transitions', options, config))
      generated.push(...runStateActionMatrix())
    if (selected('timers', options, config))
      generated.push(...runTimerBoundaries())
    if (selected('privacy', options, config))
      generated.push(...runPrivacyEvaluations())
    if (selected('legality', options, config))
      generated.push(...runLegalityEvaluations())
    if (selected('scoring', options, config))
      generated.push(...runScoringEvaluations())
    if (selected('invalid-inputs', options, config))
      generated.push(...runInvalidInputEvaluations())
    generated.push(
      ...runPairwiseEvaluations().filter((outcome) =>
        selected(outcome.category, options, config),
      ),
    )
  }

  if (
    options.scenarioId &&
    scenarios.length === 0 &&
    !replays.replays.some((replay) => replay.id === options.scenarioId)
  ) {
    status = 'infrastructure-error'
    failures.push({
      scenarioId: options.scenarioId,
      seed,
      category: 'regression',
      classification: 'infrastructure',
      expected: 'known scenario or replay id',
      actual: 'not found',
      revision: null,
      phase: null,
      reproduction: `npm run eval:game-engine -- --scenario ${options.scenarioId}`,
      message: `scenario ${options.scenarioId} was not found`,
    })
  }

  const planned =
    scenarios.length +
    generated.length +
    (config.runReplay && selected('replay', options, config)
      ? options.scenarioId
        ? replays.replays.filter((replay) => replay.id === options.scenarioId)
            .length
        : replays.replays.length
      : 0) +
    (config.runProperties &&
    !options.scenarioId &&
    selected('properties', options, config)
      ? 1
      : 0) +
    (config.runSimulations && !options.scenarioId && !options.category
      ? games
      : 0)

  const scenarioStarted = Date.now()
  for (const scenario of scenarios) {
    if (budgetExceeded(started, maxDuration)) {
      interrupted = true
      break
    }
    const outcome = executeScenario(scenario)
    outcomes.push(outcome)
    if (outcome.status === 'failed') {
      failures.push(toFailure(outcome, seed))
      if (failFast) break
    }
  }
  const scenarioMs = Date.now() - scenarioStarted

  for (const outcome of generated) {
    if (budgetExceeded(started, maxDuration)) {
      interrupted = true
      break
    }
    outcomes.push(outcome)
    if (outcome.status === 'failed') {
      failures.push(toFailure(outcome, seed))
      if (failFast) break
    }
  }

  if (config.runReplay && selected('replay', options, config)) {
    for (const replay of replays.replays) {
      if (budgetExceeded(started, maxDuration)) {
        interrupted = true
        break
      }
      if (options.scenarioId && replay.id !== options.scenarioId) continue
      const outcome = executeReplay(replay)
      outcomes.push(outcome)
      if (outcome.status === 'failed') failures.push(toFailure(outcome, seed))
    }
  }

  if (
    config.runProperties &&
    !options.scenarioId &&
    selected('properties', options, config)
  ) {
    if (budgetExceeded(started, maxDuration)) interrupted = true
    for (const outcome of interrupted
      ? []
      : runPropertyEvaluations(seed, propertyCases)) {
      outcomes.push(outcome)
      if (outcome.status === 'failed') failures.push(toFailure(outcome, seed))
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
  if (config.runSimulations && !options.scenarioId && !options.category) {
    const loaded = loadSimulationConfig(
      profile === 'smoke' || profile === 'standard' ? 'random-legal' : 'mixed',
    )
    const simConfig: SimulationConfig = {
      ...loaded,
      seedStart: seed,
      numberOfGames: games,
      maxTransitionsPerGame: maxTransitions,
    }
    for (let index = 0; index < games; index += 1) {
      if (budgetExceeded(started, maxDuration)) {
        interrupted = true
        break
      }
      const result = runSimulationGame(seed + index, simConfig)
      simulations.attempted += 1
      simulations.acceptedTransitions += result.transitions
      simulations.invariantViolations += result.violations
      if (result.status === 'completed') simulations.completed += 1
      else if (result.status === 'truncated') simulations.truncated += 1
      else {
        simulations.failed += 1
        failures.push({
          scenarioId: `SIM-${result.seed}`,
          seed: result.seed,
          category: 'properties',
          classification: 'simulation',
          expected: 'no invariant violations',
          actual: result,
          revision: null,
          phase: null,
          reproduction: `npm run eval:game-engine -- --seed ${result.seed} --games 1`,
          message: 'simulation failed',
        })
      }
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

  if (config.runMutation && !options.scenarioId) {
    const mutation = spawnSync(
      'npm',
      ['run', 'test:mutation', '-w', '@literature/game-engine'],
      { encoding: 'utf8', shell: true },
    )
    outcomes.push({
      id: 'MUTATION-SUITE',
      category: 'regression',
      status: mutation.status === 0 ? 'passed' : 'failed',
      durationMs: 0,
      message: mutation.status === 0 ? undefined : 'mutation suite failed',
    })
    if (mutation.status !== 0) {
      failures.push(
        toFailure(
          {
            id: 'MUTATION-SUITE',
            category: 'regression',
            status: 'failed',
            durationMs: 0,
            message: 'mutation suite failed',
          },
          seed,
        ),
      )
    }
  }

  if (interrupted) status = 'interrupted'
  else if (failures.length > 0 && status !== 'infrastructure-error')
    status = 'failed'

  const executed = outcomes.length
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
      planned:
        planned -
        (config.runSimulations && !options.scenarioId && !options.category
          ? games
          : 0),
      executed,
      passed,
      failed,
      skipped,
      unexecuted: Math.max(
        0,
        planned -
          (config.runSimulations && !options.scenarioId && !options.category
            ? games
            : 0) -
          executed,
      ),
      passRate: executed === 0 ? 0 : Number((passed / executed).toFixed(4)),
    },
    simulations,
    categories,
    failures,
    coverage: {
      fixtures: listFixtureRefs(),
      scenarioCount: discovered.scenarios.length,
      generatedCount: generated.length,
    },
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
