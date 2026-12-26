import { describe, expect, it } from 'vitest'
import { captureIfFailed } from '../../sim/failure.ts'
import { runGame } from '../../sim/runner.ts'

describe('simulation smoke', () => {
  it('plays 100 seeded games through the observation runner with no invariant violations', () => {
    let completed = 0
    let truncated = 0
    for (let seed = 1; seed <= 100; seed += 1) {
      const result = captureIfFailed(runGame(seed, 800))
      expect(result.violations).toBe(0)
      if (result.status === 'truncated') {
        expect(result.winner).toBeNull()
        truncated += 1
      } else {
        expect(result.winner === 'A' || result.winner === 'B').toBe(true)
        completed += 1
      }
    }
    expect(completed + truncated).toBe(100)
    expect(completed).toBeGreaterThan(0)
  }, 15_000)
})
