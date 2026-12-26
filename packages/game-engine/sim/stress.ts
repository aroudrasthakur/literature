import { captureIfFailed } from './failure.ts'
import { runGame } from './runner.ts'

const start = Number(process.env.SEED_START ?? '1')
const count = Number(process.env.SEED_COUNT ?? '100000')
let failures = 0
for (let seed = start; seed < start + count; seed += 1) {
  const result = captureIfFailed(runGame(seed, 800))
  if (
    result.violations > 0 ||
    (result.status === 'truncated' && result.winner)
  ) {
    failures += 1
    console.error(JSON.stringify({ seed: result.seed, status: result.status }))
  }
}
if (failures > 0) {
  process.exitCode = 1
} else {
  console.log(`stress ok: ${count} seeds from ${start}`)
}
