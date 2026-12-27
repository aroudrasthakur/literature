import { spawnSync } from 'node:child_process'
import { mkdirSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = join(dirname(fileURLToPath(import.meta.url)), '..', '..')
const profileArg = process.argv.find((arg) => arg.startsWith('--profile='))
const profileFlagIndex = process.argv.indexOf('--profile')
const profile =
  profileArg?.slice('--profile='.length) ??
  (profileFlagIndex >= 0 ? process.argv[profileFlagIndex + 1] : 'smoke')

const filters: Record<string, string[]> = {
  smoke: ['tests/convex/hardening.test.ts', 'tests/convex/rooms.test.ts'],
  standard: ['tests/convex'],
  extended: ['tests/convex'],
}

const selected = filters[profile ?? 'smoke']
if (selected === undefined) {
  throw new Error(`Unknown profile: ${profile}`)
}

const startedAt = new Date().toISOString()
const result = spawnSync(
  'npx',
  ['vitest', 'run', '--config', 'vitest.config.ts', ...selected],
  { cwd: root, encoding: 'utf8', shell: true },
)

const report = {
  profile,
  startedAt,
  finishedAt: new Date().toISOString(),
  exitCode: result.status,
  stdout: result.stdout,
  stderr: result.stderr,
}

const resultsDir = join(root, 'evals', 'convex', 'results')
mkdirSync(resultsDir, { recursive: true })
writeFileSync(
  join(resultsDir, `${profile}.json`),
  `${JSON.stringify(report, null, 2)}\n`,
)
writeFileSync(
  join(resultsDir, `${profile}.md`),
  `# Convex evaluation (${profile})\n\nExit code: ${result.status}\n`,
)

process.stdout.write(result.stdout)
process.stderr.write(result.stderr)
process.exit(result.status ?? 1)
