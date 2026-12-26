import { describe, expect, it } from 'vitest'
import { readdirSync, readFileSync, statSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const IDS = [
  'R1',
  'R2',
  'R3',
  'R4',
  'R5',
  'R6.0',
  'R6.1',
  'R6.2',
  'R6.3',
  'R6.4',
  'R7.1',
  'R7.2',
  'R7.3',
  'R7.4',
  'R7.5',
  'R8',
  'R9.1',
  'R9.2',
  'R9.3',
  'R10.1',
  'R10.2',
  'R10.3',
  'R10.4',
  'R10.5',
  'R11.0',
  'R11.1',
  'R11.2',
  'R11.3',
  'R12.1',
  'R12.2',
  'R12.3',
  'R13.1',
  'R13.2',
  'R13.3',
  'R13.4',
  'R14',
  'R15',
  'R16',
  'R17',
  'R18',
]

function collectTitles(dir: string): string {
  let text = ''
  for (const name of readdirSync(dir)) {
    const path = join(dir, name)
    if (statSync(path).isDirectory()) text += collectTitles(path)
    else if (name.endsWith('.test.ts') && name !== 'traceability.test.ts') {
      const source = readFileSync(path, 'utf8')
      for (const match of source.matchAll(/\b(?:it|describe)\(\s*'([^']+)'/g)) {
        text += `${match[1]}\n`
      }
    }
  }
  return text
}

describe('requirements traceability', () => {
  it('mentions every rule ID in a test title', () => {
    const root = join(dirname(fileURLToPath(import.meta.url)), '..')
    const text = collectTitles(root)
    const missing = IDS.filter((id) => !text.includes(id))
    expect(missing).toEqual([])
  })
})
