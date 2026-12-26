import { describe, expect, it } from 'vitest'
import { runGame } from '../../sim/runner.ts'

describe('simulation truncation', () => {
  it('treats a step limit as truncation with no winner, draw, or outcome', () => {
    const result = runGame(1, 1)
    expect(result.status).toBe('truncated')
    expect(result.winner).toBeNull()
    expect(result.transitions).toBe(1)
  })
})
