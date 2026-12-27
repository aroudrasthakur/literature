import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import {
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join, relative } from 'node:path'
import { after, describe, it } from 'node:test'
import { fileURLToPath } from 'node:url'
import { gunzipSync, gzipSync } from 'node:zlib'
import {
  everyPhase,
  generateDataset,
  resolveConfig,
  verifyDataset,
  verifyReplay,
} from '../src/index.ts'
import type { PublicManifest, ReplayRow } from '../src/index.ts'
import { PLAIN, play, TEST_SEED } from './helpers.ts'

const work = mkdtempSync(join(tmpdir(), 'literature-sim-'))
after(() => rmSync(work, { recursive: true, force: true }))

const config = resolveConfig({
  ...PLAIN,
  games: 24,
  shards: 3,
  waitPerMille: everyPhase(30),
})

function contents(directory: string): [string, string][] {
  return readdirSync(directory, { recursive: true, withFileTypes: true })
    .filter((entry) => entry.isFile())
    .map((entry) => join(entry.parentPath, entry.name))
    .sort()
    .map((path) => [
      relative(directory, path),
      readFileSync(path).toString('base64'),
    ])
}

describe('exact replay', () => {
  const { replay } = play(1, { waitPerMille: everyPhase(100) })
  const copy = (): ReplayRow => structuredClone(replay)

  it('reproduces the game from the record alone', () => {
    const result = verifyReplay(copy())
    assert.ok(result.ok, result.ok ? '' : result.failure)
  })

  it('is deterministic when the game is played again', () => {
    assert.deepEqual(play(1, { waitPerMille: everyPhase(100) }).replay, replay)
  })

  it('detects each kind of tampering', () => {
    const tampered: [string, (row: ReplayRow) => unknown][] = [
      ['hash', (row) => ({ ...row, finalHash: '0'.repeat(64) })],
      ['dropped step', (row) => ({ ...row, steps: row.steps.slice(0, -1) })],
      [
        'changed time',
        (row) => ({
          ...row,
          steps: [{ ...row.steps[0], nowMs: 10 ** 9 }, ...row.steps.slice(1)],
        }),
      ],
      [
        'changed deal',
        (row) => ({
          ...row,
          init: {
            ...row.init,
            randomWords: [
              row.init.randomWords[0] ^ 1,
              ...row.init.randomWords.slice(1),
            ],
          },
        }),
      ],
      ['status', (row) => ({ ...row, termination: 'truncated' })],
      [
        'ruleset',
        (row) => ({
          ...row,
          versions: { ...row.versions, rulesetVersion: '0' },
        }),
      ],
    ]
    for (const [name, change] of tampered) {
      assert.equal(
        verifyReplay(change(copy()) as ReplayRow).ok,
        false,
        `${name} was not detected`,
      )
    }
  })

  it('keeps the master seed out of the record', () => {
    assert.ok(!JSON.stringify(replay).includes(TEST_SEED))
  })
})

describe('dataset directory', () => {
  const one = join(work, 'one')
  const eight = join(work, 'eight')

  it('has identical bytes with 1 and 8 workers', async () => {
    for (const [outDir, workers] of [
      [one, 1],
      [eight, 8],
    ] as const) {
      await generateDataset({
        masterSeed: TEST_SEED,
        config,
        outDir,
        workers,
      })
    }
    // Seven tables of three shards, and two manifests.
    assert.equal(contents(one).length, 23)
    assert.deepEqual(contents(eight), contents(one))
  })

  it('verifies, and keeps the seed in the restricted manifest only', async () => {
    const report = await verifyDataset(one)
    assert.deepEqual(report.failures, [])
    assert.equal(report.verified, 24)
    assert.ok(report.engineMatches)
    for (const [name, data] of contents(one)) {
      const bytes = Buffer.from(data, 'base64')
      const text = String(name.endsWith('.gz') ? gunzipSync(bytes) : bytes)
      const restricted =
        name.replaceAll('\\', '/') === 'restricted/manifest.json'
      assert.equal(text.includes(TEST_SEED), restricted, name)
    }
  })

  it('counts recorded decisions and transitions in the manifest', async () => {
    const path = join(eight, 'manifest.json')
    const original = readFileSync(path, 'utf8')
    const manifest = JSON.parse(original) as PublicManifest
    const { decisions, dispositions, transitions, timeouts } = manifest.stats
    assert.ok(timeouts > 0)
    assert.equal(dispositions.ACT, transitions - timeouts)
    assert.equal(decisions, dispositions.ACT + dispositions.WAIT)
    const { tables } = await verifyDataset(eight)
    assert.equal(tables.actor_inputs.rows, decisions)
    try {
      for (const [name, failure] of [
        ['decisions', 'decision count differs from the manifest'],
        ['transitions', 'transition count differs from the manifest'],
      ] as const) {
        const stats = { ...manifest.stats, [name]: manifest.stats[name] + 1 }
        writeFileSync(path, JSON.stringify({ ...manifest, stats }))
        assert.deepEqual((await verifyDataset(eight)).failures, [failure])
      }
    } finally {
      writeFileSync(path, original)
    }
  })

  it('detects a file edited after generation', async () => {
    const shard = join(eight, 'restricted/replays/part-00000.jsonl.gz')
    const text = String(gunzipSync(readFileSync(shard)))
    writeFileSync(shard, gzipSync(text.replace('"nowMs":', '"nowMs":1')))
    const report = await verifyDataset(eight)
    assert.ok(report.failures.some((line) => line.includes('checksum')))
  })

  it('refuses to write into a directory that holds data', async () => {
    await assert.rejects(
      generateDataset({
        masterSeed: TEST_SEED,
        config,
        outDir: one,
        workers: 1,
      }),
      /not empty/,
    )
  })

  it('runs generate and replay from the command line', () => {
    const cli = fileURLToPath(new URL('../src/cli.ts', import.meta.url))
    const run = (...args: string[]) =>
      spawnSync(
        process.execPath,
        ['--experimental-strip-types', cli, ...args],
        { encoding: 'utf8', env: { ...process.env, INIT_CWD: work } },
      )
    const generated = run(
      ...['generate', '--out', 'cli', '--games', '6', '--workers', '2'],
    )
    assert.equal(generated.status, 0, generated.stderr)
    const { masterSeed } = JSON.parse(
      readFileSync(join(work, 'cli/restricted/manifest.json'), 'utf8'),
    )
    assert.match(masterSeed, /^[0-9a-f]{64}$/)
    assert.ok(!(generated.stdout + generated.stderr).includes(masterSeed))
    const replayed = run('replay', '--in', 'cli')
    assert.equal(replayed.status, 0, replayed.stderr)
    assert.equal(JSON.parse(replayed.stdout).verified, 6)
    assert.equal(run('generate').status, 2)
  })
})
