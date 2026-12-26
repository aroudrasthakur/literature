import { describe, expect, it } from 'vitest'
import { captureIfFailed } from '../../sim/failure.ts'
import { runGame } from '../../sim/runner.ts'

describe('extended simulation', () => {
  it('plays 10000 seeded games with zero invariant violations', () => {
    const seed = Number(process.env.EXTENDED_SEED ?? '1')
    console.log(`EXTENDED_SEED=${seed}`)
    let violations = 0
    for (let index = 0; index < 10_000; index += 1) {
      const result = captureIfFailed(runGame(seed + index, 800))
      violations += result.violations
      if (result.status === 'truncated') {
        expect(result.winner).toBeNull()
      }
    }
    expect(violations).toBe(0)
  }, 1_800_000)
})
