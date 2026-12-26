import { spawnSync } from 'node:child_process'
import { cpus, freemem, totalmem } from 'node:os'
import { join } from 'node:path'
import { findDuplicateIds, resolveCoverage } from './helpers/coverage.ts'
import { discoverReplays, discoverScenarios } from './helpers/discover.ts'
import { executeScenario } from './helpers/execute-scenario.ts'
import { writeJsonAtomic, writeTextAtomic, readJson } from './helpers/json.ts'
import { validateEvalOptions } from './helpers/options.ts'
import { evalPath } from './helpers/paths.ts'
import { executeReplay } from './helpers/replay.ts'
import { resetEvalRuntime, setEvalRuntime } from './helpers/runtime.ts'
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
import type { SimulationGameResult } from './generators/simulations.ts'
import { validateInvariants } from '@literature/game-engine'

let interrupted = false
let stopRequested = false
let plannedGenerated = 0
let injectedFailureId: string | null = null

export function injectEvalFailureForTests(scenarioId: string | null): void {
  injectedFailureId = scenarioId
}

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

function toFailure(
  outcome: CaseOutcome,
  seed: number,
  extras: Partial<FailureRecord> = {},
): FailureRecord {
  return {
    scenarioId: outcome.id,
    seed,
    category: outcome.category,
    classification: outcome.classification ?? 'evaluation',
    expected: outcome.expected ?? null,
    actual: outcome.actual ?? null,
    revision: extras.revision ?? null,
    phase: extras.phase ?? null,
    reproduction:
      outcome.reproduction ??
      extras.reproduction ??
      `npm run eval:game-engine -- --scenario ${outcome.id} --seed ${seed}`,
    message: outcome.message ?? 'evaluation failed',
    commandSequence: extras.commandSequence,
    randomTape: extras.randomTape,
    profile: extras.profile,
    propertySeed: extras.propertySeed,
    shrinkPath: extras.shrinkPath,
    simulationConfig: extras.simulationConfig,
    fixture: extras.fixture,
    timers: extras.timers,
    engineCommit: extras.engineCommit,
    datasetVersion: extras.datasetVersion,
    rulesetVersion: extras.rulesetVersion,
  }
}

type MutableSimulations = {
  -readonly [K in keyof EvalResult['simulations']]: EvalResult['simulations'][K]
}

function emptySimulations(): MutableSimulations {
  return {
    attempted: 0,
    completed: 0,
    truncated: 0,
    failed: 0,
    cancelled: 0,
    unexecuted: 0,
    acceptedTransitions: 0,
    invariantViolations: 0,
    completionRate: 0,
    gamesPerSecond: 0,
    transitionsPerSecond: 0,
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
    simulations: emptySimulations(),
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
    profileCoverage: {},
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
  extras: Partial<FailureRecord> = {},
): void {
  outcomes.push(outcome)
  if (outcome.status === 'failed') {
    failures.push(toFailure(outcome, seed, extras))
    if (failFast) stopRequested = true
  }
}

function generatedSuites(
  options: EvalOptions,
  config: EvalConfig,
): Array<() => CaseOutcome[]> {
  const suites: Array<() => CaseOutcome[]> = []
  if (selected('catalog', options, config)) suites.push(runCatalogEvaluations)
  if (selected('initialization', options, config))
    suites.push(runInitializationEvaluations)
  if (selected('requests', options, config)) suites.push(runRequestCombinations)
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
  if (selected('legality', options, config)) suites.push(runLegalityEvaluations)
  if (selected('scoring', options, config)) suites.push(runScoringEvaluations)
  if (selected('invalid-inputs', options, config))
    suites.push(runInvalidInputEvaluations)
  return suites
}

export async function runGameEngineEvals(
  options: EvalOptions = {},
): Promise<EvalResult> {
  interrupted = false
  stopRequested = false
  plannedGenerated = 0
  const injectedId = injectedFailureId
  const optionErrors = validateEvalOptions(options)
  const profile = options.profile ?? 'standard'
  if (optionErrors.length > 0) {
    return emptyResult(profile, options.seed ?? 1, optionErrors.join('; '))
  }

  const startedAt = new Date()
  const started = Date.now()
  let config: EvalConfig
  try {
    config = loadProfile(profile)
  } catch (error) {
    return emptyResult(
      profile,
      options.seed ?? 1,
      error instanceof Error ? error.message : String(error),
    )
  }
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
  const engineCommit = gitValue(['rev-parse', 'HEAD'])

  const outcomes: CaseOutcome[] = []
  const failures: FailureRecord[] = []
  const generated: CaseOutcome[] = []
  let status: EvalResult['status'] = 'completed'
  const failureExtras = {
    profile,
    engineCommit,
    datasetVersion: DATASET_VERSION,
    rulesetVersion: RULESET_VERSION,
  }

  const recordedGenerated = new Set<string>()
  const duplicateGeneratedIds: string[] = []
  setEvalRuntime({
    shouldStop: () =>
      stopRequested || budgetExceeded(started, maxDuration) || interrupted,
    notePlanned: (count = 1) => {
      plannedGenerated += count
    },
    onOutcome: (outcome) => {
      if (options.scenarioId && outcome.id !== options.scenarioId) return
      if (!selected(outcome.category, options, config)) return
      if (recordedGenerated.has(outcome.id)) {
        duplicateGeneratedIds.push(outcome.id)
        return
      }
      recordedGenerated.add(outcome.id)
      const recorded =
        injectedId === outcome.id
          ? {
              ...outcome,
              status: 'failed' as const,
              message: 'injected evaluation failure',
            }
          : outcome
      if (!recorded.id.startsWith('PROP-')) generated.push(recorded)
      recordOutcome(outcomes, failures, recorded, seed, failFast, failureExtras)
    },
  })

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
        ...failureExtras,
      })
    }
  }

  const duplicateScenarioIds = findDuplicateIds(
    discovered.scenarios.map((scenario) => scenario.id),
  )
  const duplicateReplayIds = findDuplicateIds(
    replays.replays.map((replay) => replay.id),
  )
  if (duplicateScenarioIds.length > 0 || duplicateReplayIds.length > 0) {
    status = 'infrastructure-error'
    failures.push({
      scenarioId: 'DUPLICATE',
      seed,
      category: 'regression',
      classification: 'infrastructure',
      expected: 'unique evaluation ids',
      actual: { duplicateScenarioIds, duplicateReplayIds },
      revision: null,
      phase: null,
      reproduction: 'npm run eval:game-engine -- --profile smoke',
      message: 'duplicate evaluation ids detected',
      ...failureExtras,
    })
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
        ...failureExtras,
      })
    }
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

  const selectedReplays = replays.replays.filter((replay) => {
    if (!config.runReplay || !selected('replay', options, config)) return false
    if (options.scenarioId && replay.id !== options.scenarioId) return false
    return true
  })

  const runProperties =
    config.runProperties &&
    (!options.scenarioId || options.scenarioId.startsWith('PROP-')) &&
    selected('properties', options, config)
  const runSimulations =
    config.runSimulations &&
    (!options.scenarioId || options.scenarioId.startsWith('SIM-')) &&
    (!options.category || options.category === 'simulations')
  const plannedSimulations = runSimulations
    ? options.scenarioId?.startsWith('SIM-')
      ? 1
      : games
    : 0
  const runMutation =
    config.runMutation && !options.scenarioId && !options.category

  const scenarioStarted = Date.now()
  for (const scenario of scenarios) {
    if (budgetExceeded(started, maxDuration) || stopRequested) {
      interrupted = interrupted || !failFast
      break
    }
    const executed = executeScenario(scenario)
    recordOutcome(
      outcomes,
      failures,
      injectedId === executed.id
        ? {
            ...executed,
            status: 'failed',
            message: 'injected evaluation failure',
          }
        : executed,
      seed,
      failFast,
      failureExtras,
    )
  }
  const scenarioMs = Date.now() - scenarioStarted

  const skipGeneratedForScenario =
    Boolean(options.scenarioId?.startsWith('SIM-')) ||
    Boolean(options.scenarioId?.startsWith('PROP-')) ||
    Boolean(options.scenarioId && scenarios.length > 0) ||
    Boolean(options.scenarioId && selectedReplays.length > 0)
  if (
    config.runGenerated &&
    !skipGeneratedForScenario &&
    !budgetExceeded(started, maxDuration)
  ) {
    for (const suite of generatedSuites(options, config)) {
      if (stopRequested || budgetExceeded(started, maxDuration)) {
        if (!failFast) interrupted = true
        break
      }
      const suiteOutcomes = suite()
      for (const outcome of suiteOutcomes) {
        if (recordedGenerated.has(outcome.id)) continue
        if (options.scenarioId && outcome.id !== options.scenarioId) continue
        if (!selected(outcome.category, options, config)) continue
        generated.push(outcome)
        recordedGenerated.add(outcome.id)
        recordOutcome(
          outcomes,
          failures,
          outcome,
          seed,
          failFast,
          failureExtras,
        )
        if (stopRequested || budgetExceeded(started, maxDuration)) break
      }
    }
  }

  for (const replay of selectedReplays) {
    if (budgetExceeded(started, maxDuration) || stopRequested) {
      if (!failFast) interrupted = true
      break
    }
    recordOutcome(
      outcomes,
      failures,
      executeReplay(replay),
      seed,
      failFast,
      failureExtras,
    )
  }

  let propertyOutcomes: CaseOutcome[] = []
  if (runProperties && !stopRequested) {
    if (budgetExceeded(started, maxDuration)) interrupted = true
    else {
      propertyOutcomes = (
        await runPropertyEvaluations(seed, propertyCases)
      ).filter(
        (outcome) => !options.scenarioId || outcome.id === options.scenarioId,
      )
      for (const outcome of propertyOutcomes) {
        if (budgetExceeded(started, maxDuration) || stopRequested) {
          if (!failFast) interrupted = true
          break
        }
        if (recordedGenerated.has(outcome.id)) continue
        recordedGenerated.add(outcome.id)
        recordOutcome(outcomes, failures, outcome, seed, failFast, {
          ...failureExtras,
          propertySeed:
            outcome.actual &&
            typeof outcome.actual === 'object' &&
            'seed' in outcome.actual
              ? Number((outcome.actual as { seed: number }).seed)
              : seed,
          shrinkPath:
            outcome.actual &&
            typeof outcome.actual === 'object' &&
            'counterexamplePath' in outcome.actual
              ? String(
                  (outcome.actual as { counterexamplePath: string })
                    .counterexamplePath,
                )
              : undefined,
        })
      }
    }
  }

  if (
    options.scenarioId &&
    scenarios.length === 0 &&
    generated.length === 0 &&
    selectedReplays.length === 0 &&
    propertyOutcomes.length === 0 &&
    !options.scenarioId.startsWith('SIM-')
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
      ...failureExtras,
    })
  }

  const simulations = emptySimulations()
  const simStarted = Date.now()
  let simConfig: SimulationConfig | undefined
  if (runSimulations && !stopRequested) {
    if (budgetExceeded(started, maxDuration)) interrupted = true
    else {
      const loaded = loadSimulationConfig(
        profile === 'smoke' || profile === 'standard'
          ? 'random-legal'
          : 'mixed',
      )
      simConfig = {
        ...loaded,
        seedStart: seed,
        numberOfGames: plannedSimulations,
        maxTransitionsPerGame: maxTransitions,
      }
      const seeds = options.scenarioId?.startsWith('SIM-')
        ? [Number(options.scenarioId.slice(4))]
        : Array.from({ length: games }, (_, index) => seed + index)
      const recordSimulation = (result: SimulationGameResult) => {
        simulations.attempted += 1
        simulations.acceptedTransitions += result.transitions
        simulations.invariantViolations += result.violations
        const truncatedFails =
          result.status === 'truncated' &&
          config.truncatedSimulationPolicy === 'fail'
        const outcome: CaseOutcome = {
          id: `SIM-${result.seed}`,
          category: 'simulations',
          status:
            result.status === 'failed' || truncatedFails
              ? 'failed'
              : result.status === 'truncated'
                ? 'truncated'
                : result.status === 'cancelled'
                  ? 'unexecuted'
                  : 'passed',
          durationMs: 0,
          classification: result.reason,
          expected:
            result.status === 'truncated'
              ? 'completed game; truncation is reported separately and does not count as completion'
              : 'completed game',
          actual: result,
          message:
            result.status === 'failed' || truncatedFails
              ? `simulation ${result.status}: ${result.reason}`
              : undefined,
          reproduction: `npm run eval:game-engine -- --profile ${profile} --category simulations --scenario SIM-${result.seed} --games 1 --max-transitions ${maxTransitions}`,
        }
        if (result.status === 'completed') simulations.completed += 1
        else if (result.status === 'truncated') simulations.truncated += 1
        else if (result.status === 'cancelled') simulations.cancelled += 1
        else simulations.failed += 1
        recordOutcome(outcomes, failures, outcome, result.seed, failFast, {
          ...failureExtras,
          simulationConfig: simConfig,
        })
      }
      const pool = await runSimulationsConcurrent(
        seeds,
        simConfig,
        concurrency,
        {
          shouldStop: () =>
            stopRequested || budgetExceeded(started, maxDuration),
          stopKind: () =>
            failFast && stopRequested && !interrupted
              ? 'unexecuted'
              : 'cancelled',
          failFast,
          onResult: recordSimulation,
        },
      )
      simulations.cancelled += pool.cancelled
      simulations.unexecuted += pool.unexecuted
      if (budgetExceeded(started, maxDuration)) interrupted = true
    }
  } else if (runSimulations) {
    simulations.unexecuted = plannedSimulations
    simulations.cancelled = plannedSimulations
  }
  const simMs = Date.now() - simStarted
  simulations.completionRate =
    simulations.attempted === 0
      ? 0
      : Number((simulations.completed / simulations.attempted).toFixed(4))
  simulations.gamesPerSecond =
    simMs === 0
      ? 0
      : Number(((simulations.attempted / simMs) * 1000).toFixed(2))
  simulations.transitionsPerSecond =
    simMs === 0
      ? 0
      : Number(((simulations.acceptedTransitions / simMs) * 1000).toFixed(2))

  if (duplicateGeneratedIds.length > 0) {
    status = 'infrastructure-error'
    failures.push({
      scenarioId: 'DUPLICATE',
      seed,
      category: 'regression',
      classification: 'infrastructure',
      expected: 'unique evaluation ids',
      actual: { duplicateGeneratedIds },
      revision: null,
      phase: null,
      reproduction: 'npm run eval:game-engine -- --profile smoke',
      message: 'duplicate generated evaluation ids detected',
      ...failureExtras,
    })
  }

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
        failureExtras,
      )
    }
  }

  const planned =
    scenarios.length +
    Math.max(plannedGenerated, generated.length) +
    selectedReplays.length +
    propertyOutcomes.length +
    plannedSimulations +
    (runMutation ? 1 : 0)

  const executed = outcomes.filter(
    (outcome) => outcome.status !== 'unexecuted',
  ).length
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
      ...failureExtras,
    })
  } else if (
    (failures.length > 0 ||
      (simulations.truncated > 0 &&
        config.truncatedSimulationPolicy === 'fail') ||
      simulations.cancelled > 0) &&
    status !== 'infrastructure-error'
  ) {
    status = interrupted ? 'interrupted' : 'failed'
  }

  const passed = outcomes.filter(
    (outcome) => outcome.status === 'passed',
  ).length
  const failed = outcomes.filter(
    (outcome) => outcome.status === 'failed',
  ).length
  const skipped = outcomes.filter(
    (outcome) => outcome.status === 'skipped' || outcome.status === 'truncated',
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
      skipped: group.filter(
        (outcome) =>
          outcome.status === 'skipped' || outcome.status === 'truncated',
      ).length,
      durationMs: group.reduce((sum, outcome) => sum + outcome.durationMs, 0),
    }
  })

  const filtered = Boolean(
    options.category ||
    options.scenarioId ||
    options.games !== undefined ||
    options.propertyCases !== undefined ||
    config.fixtureSelection !== 'all',
  )
  const coverage = resolveCoverage(
    outcomes,
    discovered.scenarios.map((scenario) => scenario.id),
    [
      ...generated.map((outcome) => outcome.id),
      ...replays.replays.map((replay) => replay.id),
      ...propertyOutcomes.map((outcome) => outcome.id),
    ],
    {
      filtered,
      interrupted,
      excludedIds:
        config.fixtureSelection === 'critical' && !options.scenarioId
          ? discovered.scenarios
              .filter((scenario) => scenario.priority !== 'critical')
              .map((scenario) => scenario.id)
          : [],
    },
  )

  const completedAt = new Date()
  const result: EvalResult = {
    schemaVersion: 1,
    runId,
    profile,
    rulesetVersion: RULESET_VERSION,
    datasetVersion: DATASET_VERSION,
    engineCommit,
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
    profileCoverage: {
      profile,
      fixtureSelection: config.fixtureSelection,
      filtered,
      interrupted,
      intentionallyExcluded: [
        ...new Set(
          (
            coverage as Array<{ intentionallyExcluded: readonly string[] }>
          ).flatMap((entry) => entry.intentionallyExcluded),
        ),
      ],
      missing: [
        ...new Set(
          (coverage as Array<{ missing: readonly string[] }>).flatMap(
            (entry) => entry.missing,
          ),
        ),
      ],
      completeInScope: (coverage as Array<{ scope: string; complete: boolean }>)
        .filter((entry) => entry.scope === 'in-scope')
        .every((entry) => entry.complete),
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
      concurrency,
      maxDurationMs: maxDuration,
      simulationConfig: simConfig ?? null,
    },
  }

  resetEvalRuntime()

  if (persist) {
    const dir = evalPath('results', runId)
    writeJsonAtomic(join(dir, 'summary.json'), result)
    writeJsonAtomic(join(dir, 'failures.json'), failures)
    writeJsonAtomic(join(dir, 'performance.json'), result.performance)
    writeJsonAtomic(join(dir, 'configuration.json'), result.configuration)
    writeJsonAtomic(join(dir, 'coverage.json'), result.coverage)
    writeJsonAtomic(join(dir, 'profile-coverage.json'), result.profileCoverage)
    const truncatedTraces = outcomes
      .filter(
        (outcome) =>
          outcome.id.startsWith('SIM-') &&
          outcome.actual &&
          typeof outcome.actual === 'object' &&
          'trace' in outcome.actual,
      )
      .map((outcome) => ({
        id: outcome.id,
        actual: outcome.actual,
      }))
    if (truncatedTraces.length > 0) {
      writeJsonAtomic(join(dir, 'truncated-simulations.json'), truncatedTraces)
    }
    writeTextAtomic(join(dir, 'report.md'), renderMarkdown(result))
  }

  return result
}
