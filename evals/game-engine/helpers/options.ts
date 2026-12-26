import type {
  EvalOptions,
  EvalProfileName,
  ScenarioCategory,
} from '../types.ts'

const PROFILES: readonly EvalProfileName[] = [
  'smoke',
  'standard',
  'extended',
  'stress',
  'exhaustive',
]

const CATEGORIES: readonly ScenarioCategory[] = [
  'catalog',
  'initialization',
  'requests',
  'declarations',
  'ownership',
  'voting',
  'endgame',
  'timers',
  'transitions',
  'scoring',
  'privacy',
  'legality',
  'randomness',
  'invalid-inputs',
  'properties',
  'simulations',
  'replay',
  'regression',
]

function isFiniteInteger(value: number | undefined): boolean {
  return (
    value === undefined || (Number.isInteger(value) && Number.isFinite(value))
  )
}

export function validateEvalOptions(options: EvalOptions): string[] {
  const errors: string[] = []
  if (options.profile && !PROFILES.includes(options.profile)) {
    errors.push(`unknown profile ${options.profile}`)
  }
  if (options.category && !CATEGORIES.includes(options.category)) {
    errors.push(`unknown category ${options.category}`)
  }
  if (!isFiniteInteger(options.seed)) errors.push('seed must be an integer')
  if (
    options.games !== undefined &&
    (!Number.isInteger(options.games) || options.games < 0)
  ) {
    errors.push('games must be a nonnegative integer')
  }
  if (
    options.propertyCases !== undefined &&
    (!Number.isInteger(options.propertyCases) || options.propertyCases < 0)
  ) {
    errors.push('propertyCases must be a nonnegative integer')
  }
  if (
    options.maxTransitionsPerGame !== undefined &&
    (!Number.isInteger(options.maxTransitionsPerGame) ||
      options.maxTransitionsPerGame < 1)
  ) {
    errors.push('maxTransitionsPerGame must be a positive integer')
  }
  if (
    options.maxDurationMs !== undefined &&
    (!Number.isInteger(options.maxDurationMs) || options.maxDurationMs < 1)
  ) {
    errors.push('maxDurationMs must be a positive integer')
  }
  if (
    options.concurrency !== undefined &&
    (!Number.isInteger(options.concurrency) || options.concurrency < 1)
  ) {
    errors.push('concurrency must be a positive integer')
  }
  return errors
}
