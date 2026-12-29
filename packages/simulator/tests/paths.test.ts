import assert from 'node:assert/strict'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { after, describe, it } from 'node:test'
import {
  bundleRootFor,
  commonBundleRoot,
  normalizeManifestPath,
  resolveManifestPath,
  storedManifestPath,
} from '../src/runner/paths.ts'

const work = mkdtempSync(join(tmpdir(), 'literature-paths-'))

after(() => rmSync(work, { recursive: true, force: true }))

describe('portable dataset paths', () => {
  it('normalizes Windows and POSIX separators and rejects absolute paths', () => {
    assert.equal(
      normalizeManifestPath('blocks\\block-00000', 'block'),
      'blocks/block-00000',
    )
    assert.equal(normalizeManifestPath('../pc1', 'source'), '../pc1')
    assert.throws(() => normalizeManifestPath('C:\\\\data\\\\pc1', 'source'))
    assert.throws(() => normalizeManifestPath('/var/data/pc1', 'source'))
    assert.throws(() => normalizeManifestPath('\\\\server\\share', 'source'))
  })

  it('stores sibling references and rejects traversal outside the bundle', () => {
    const bundle = join(work, 'literature production')
    const pc1 = join(bundle, 'pc1')
    const merged = join(bundle, 'merged')
    mkdirSync(pc1, { recursive: true })
    mkdirSync(merged, { recursive: true })
    writeFileSync(join(pc1, 'manifest.json'), '{}\n')
    const root = commonBundleRoot([pc1, merged])
    const stored = storedManifestPath(merged, pc1, root)
    assert.equal(stored, '../pc1')
    assert.equal(
      resolveManifestPath(
        merged,
        stored,
        'source',
        bundleRootFor(merged, [stored]),
      ),
      pc1,
    )
    assert.throws(() =>
      resolveManifestPath(merged, '../../outside', 'source', bundle),
    )
  })
})
