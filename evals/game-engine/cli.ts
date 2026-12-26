import { renderTerminal } from './reporter.ts'
import { optionsFromFailureFile } from './helpers/replay-failure.ts'
import { resolveInputPath } from './helpers/cli-path.ts'
import { requestEvalInterrupt, runGameEngineEvals } from './runner.ts'
import { validateEvalOptions } from './helpers/options.ts'
import type { EvalOptions, EvalProfileName, ScenarioCategory } from './types.ts'

function help(): string {
  return `Literature game-engine evaluation

Usage:
  npm run eval:game-engine -- [options]

Options:
  --profile smoke|standard|extended|stress|exhaustive
  --category catalog|initialization|requests|declarations|ownership|voting|endgame|timers|transitions|scoring|privacy|legality|randomness|invalid-inputs|properties|simulations|replay|regression
  --scenario <id>
  --seed <n>
  --games <n>
  --property-cases <n>
  --max-transitions <n>
  --max-duration-ms <n>
  --concurrency <n>
  --fail-fast
  --replay-failure <path>
  --no-persist
  --help
`
}

type MutableEvalOptions = {
  -readonly [K in keyof EvalOptions]: EvalOptions[K]
} & { help?: boolean }

function requireValue(flag: string, value: string | undefined): string {
  if (value === undefined || value.startsWith('--')) {
    throw new Error(`${flag} requires a value`)
  }
  return value
}

function parseArgs(argv: string[]): MutableEvalOptions {
  const options: MutableEvalOptions = {}
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index]
    const next = argv[index + 1]
    if (arg === '--help' || arg === '-h') options.help = true
    else if (arg === '--profile') {
      options.profile = requireValue(arg, next) as EvalProfileName
      index += 1
    } else if (arg === '--category') {
      options.category = requireValue(arg, next) as ScenarioCategory
      index += 1
    } else if (arg === '--scenario') {
      options.scenarioId = requireValue(arg, next)
      index += 1
    } else if (arg === '--seed') {
      options.seed = Number(requireValue(arg, next))
      index += 1
    } else if (arg === '--games') {
      options.games = Number(requireValue(arg, next))
      index += 1
    } else if (arg === '--property-cases') {
      options.propertyCases = Number(requireValue(arg, next))
      index += 1
    } else if (arg === '--max-transitions') {
      options.maxTransitionsPerGame = Number(requireValue(arg, next))
      index += 1
    } else if (arg === '--max-duration-ms') {
      options.maxDurationMs = Number(requireValue(arg, next))
      index += 1
    } else if (arg === '--concurrency') {
      options.concurrency = Number(requireValue(arg, next))
      index += 1
    } else if (arg === '--fail-fast') options.failFast = true
    else if (arg === '--no-persist') options.persistResults = false
    else if (arg === '--replay-failure') {
      options.replayFailurePath = requireValue(arg, next)
      index += 1
    } else {
      throw new Error(`unknown option ${arg}`)
    }
  }
  return options
}

process.on('SIGINT', () => {
  requestEvalInterrupt()
})

try {
  const parsed = parseArgs(process.argv.slice(2))
  if (parsed.help) {
    console.log(help())
    process.exit(0)
  }

  let options: EvalOptions = parsed
  if (parsed.replayFailurePath) {
    options = optionsFromFailureFile(
      resolveInputPath(parsed.replayFailurePath),
      parsed,
    )
  }

  const optionErrors = validateEvalOptions(options)
  if (optionErrors.length > 0) {
    console.error(optionErrors.join('; '))
    process.exit(1)
  }

  const result = await runGameEngineEvals(options)
  console.log(renderTerminal(result))
  if (result.status === 'completed' && result.summary.failed === 0) {
    process.exit(0)
  }
  process.exit(1)
} catch (error) {
  console.error(error instanceof Error ? error.message : String(error))
  process.exit(1)
}
