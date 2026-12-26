import { describe, expect, it } from 'vitest'
import * as host from '../../src/index.ts'
import * as client from '../../src/client.ts'
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

describe('R15 public API and package boundary', () => {
  it('exports the nine host functions', () => {
    expect(typeof host.initializeGame).toBe('function')
    expect(typeof host.applyAction).toBe('function')
    expect(typeof host.validateAction).toBe('function')
    expect(typeof host.getLegalActions).toBe('function')
    expect(typeof host.getPublicState).toBe('function')
    expect(typeof host.getPlayerObservation).toBe('function')
    expect(typeof host.validateInvariants).toBe('function')
    expect(typeof host.getCurrentDeadline).toBe('function')
    expect(typeof host.isGameFinished).toBe('function')
  })

  it('keeps the client entry free of host transition functions', () => {
    expect('applyAction' in client).toBe(false)
    expect('initializeGame' in client).toBe(false)
    const source = readFileSync(
      join(dirname(fileURLToPath(import.meta.url)), '../../src/client.ts'),
      'utf8',
    )
    expect(source.includes('transition')).toBe(false)
    expect(source.includes('initialize')).toBe(false)
  })
})
