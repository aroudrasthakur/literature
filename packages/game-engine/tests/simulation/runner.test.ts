import { describe, expect, it } from 'vitest'
import { runGame } from '../../sim/runner.ts'

describe('R13.4 R17 simulation runner', () => {
  it('plays seeded games with observation-only choices and no invariant violations', () => {
    let completed = 0
    for (let seed = 1; seed <= 20; seed += 1) {
      const result = runGame(seed, 500)
      expect(result.violations).toBe(0)
      if (result.status === 'truncated') {
        expect(result.winner).toBeNull()
      } else {
        expect(result.winner === 'A' || result.winner === 'B').toBe(true)
        completed += 1
      }
    }
    expect(completed).toBeGreaterThan(0)
  })
})
