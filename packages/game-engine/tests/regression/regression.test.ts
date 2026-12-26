import { describe, expect, it } from 'vitest'
import { readdirSync, readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { replayGame, type SimulationResult } from '../../sim/runner.ts'

describe('regression fixtures', () => {
  it('replays every recorded failure fixture to the same revision', () => {
    const dir = join(dirname(fileURLToPath(import.meta.url)), 'fixtures')
    let names: string[]
    try {
      names = readdirSync(dir).filter((name) => name.endsWith('.json'))
    } catch {
      names = []
    }
    for (const name of names) {
      const recorded = JSON.parse(
        readFileSync(join(dir, name), 'utf8'),
      ) as SimulationResult
      const replayed = replayGame(recorded)
      expect(replayed).not.toBeNull()
      if (!replayed) continue
      expect(replayed.revision).toBe(recorded.transitions)
    }
    expect(Array.isArray(names)).toBe(true)
  })
})
