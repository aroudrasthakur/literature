import { existsSync, readFileSync } from 'node:fs'
import { isAbsolute, resolve } from 'node:path'
import { evalPath } from './helpers/paths.ts'
import { renderTerminal } from './reporter.ts'
import { requestEvalInterrupt, runGameEngineEvals } from './runner.ts'
import type { EvalOptions, EvalProfileName, ScenarioCategory } from './types.ts'

function resolveInputPath(path: string): string {
  if (isAbsolute(path)) return path
  const candidates = [
    resolve(process.cwd(), path),
    evalPath(path),
    resolve(evalPath('..', '..'), path),
  ]
  return candidates.find((candidate) => existsSync(candidate)) ?? candidates[0]
}

function help(): string {
  return `Literature game-engine evaluation

Usage:
  npm run eval:game-engine -- [options]

Options:
  --profile smoke|standard|extended|stress|exhaustive
  --category <name>
  --scenario <id>
  --seed <n>
  --games <n>
  --property-cases <n>
  --max-transitions <n>
  --max-duration-ms <n>
  --fail-fast
  --replay-failure <path>
  --no-persist
  --help
`
}

type MutableEvalOptions = {
  -readonly [K in keyof EvalOptions]: EvalOptions[K]
} & { help?: boolean }

function parseArgs(argv: string[]): MutableEvalOptions {
  const options: MutableEvalOptions = {}
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index]
    const next = argv[index + 1]
    if (arg === '--help' || arg === '-h') options.help = true
    else if (arg === '--profile') {
      options.profile = next as EvalProfileName
      index += 1
    } else if (arg === '--category') {
      options.category = next as ScenarioCategory
      index += 1
    } else if (arg === '--scenario') {
      options.scenarioId = next
      index += 1
    } else if (arg === '--seed') {
      options.seed = Number(next)
      index += 1
    } else if (arg === '--games') {
      options.games = Number(next)
      index += 1
    } else if (arg === '--property-cases') {
      options.propertyCases = Number(next)
      index += 1
    } else if (arg === '--max-transitions') {
      options.maxTransitionsPerGame = Number(next)
      index += 1
    } else if (arg === '--max-duration-ms') {
      options.maxDurationMs = Number(next)
      index += 1
    } else if (arg === '--fail-fast') options.failFast = true
    else if (arg === '--no-persist') options.persistResults = false
    else if (arg === '--replay-failure') {
      options.replayFailurePath = next
      index += 1
    }
  }
  return options
}

process.on('SIGINT', () => {
  requestEvalInterrupt()
})

const parsed = parseArgs(process.argv.slice(2))
if (parsed.help) {
  console.log(help())
  process.exit(0)
}

if (parsed.replayFailurePath) {
  const replayPath = resolveInputPath(parsed.replayFailurePath)
  if (!existsSync(replayPath)) {
    console.error(`replay failure file not found: ${parsed.replayFailurePath}`)
    process.exit(1)
  }
  const recorded = JSON.parse(readFileSync(replayPath, 'utf8')) as {
    scenarioId?: string
  }
  if (recorded.scenarioId) parsed.scenarioId = recorded.scenarioId
}

const result = await runGameEngineEvals(parsed)
console.log(renderTerminal(result))
if (result.status === 'completed' && result.summary.failed === 0) {
  process.exit(0)
}
process.exit(1)
