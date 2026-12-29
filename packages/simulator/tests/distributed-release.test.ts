import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import {
  cpSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { after, describe, it } from 'node:test'
import { TEST_SEED } from './helpers.ts'

const work = mkdtempSync(join(tmpdir(), 'literature-distributed-'))
const cli = join(process.cwd(), 'src/cli.ts')

after(() => rmSync(work, { recursive: true, force: true }))

function simulate(args: string[]): {
  status: number
  stdout: string
  stderr: string
} {
  const result = spawnSync(
    process.execPath,
    ['--experimental-strip-types', cli, ...args],
    {
      cwd: process.cwd(),
      encoding: 'utf8',
      env: { ...process.env, INIT_CWD: process.cwd() },
    },
  )
  return {
    status: result.status ?? 1,
    stdout: result.stdout,
    stderr: result.stderr,
  }
}

describe('distributed generation release workflow', () => {
  it('generates, resumes, merges, exports and rejects planted corruption', () => {
    const bundle = join(work, 'literature-production')
    mkdirSync(bundle, { recursive: true })
    const pc1 = join(bundle, 'pc1')
    const pc2 = join(bundle, 'pc2')
    const config = join(work, 'production.json')
    writeFileSync(
      config,
      `${JSON.stringify(
        {
          shards: 1,
          difficulty: { kind: 'fixed', rating: 100 },
        },
        null,
        2,
      )}\n`,
    )

    const generatedA = simulate([
      'corpus',
      '--out',
      pc1,
      '--games',
      '10',
      '--block-size',
      '5',
      '--workers',
      '1',
      '--corpus',
      'release-pc1',
      '--seed',
      TEST_SEED,
      '--config',
      config,
    ])
    assert.equal(generatedA.status, 0, generatedA.stderr)
    const generatedB = simulate([
      'corpus',
      '--out',
      pc2,
      '--games',
      '10',
      '--block-size',
      '5',
      '--workers',
      '1',
      '--corpus',
      'release-pc2',
      '--seed',
      TEST_SEED,
      '--config',
      config,
    ])
    assert.equal(generatedB.status, 0, generatedB.stderr)

    const interrupted = join(work, 'interrupted')
    const firstBlock = simulate([
      'corpus',
      '--out',
      interrupted,
      '--games',
      '10',
      '--block-size',
      '5',
      '--workers',
      '1',
      '--corpus',
      'release-pc1',
      '--seed',
      TEST_SEED,
      '--config',
      config,
    ])
    assert.equal(firstBlock.status, 0, firstBlock.stderr)
    const uninterrupted = readFileSync(
      join(interrupted, 'manifest.json'),
      'utf8',
    )
    rmSync(join(interrupted, 'manifest.json'))
    rmSync(join(interrupted, 'blocks/block-00001'), {
      recursive: true,
      force: true,
    })
    const kept = readFileSync(
      join(interrupted, 'blocks/block-00000/manifest.json'),
      'utf8',
    )
    const resumed = simulate([
      'corpus',
      '--out',
      interrupted,
      '--games',
      '10',
      '--block-size',
      '5',
      '--workers',
      '2',
      '--corpus',
      'release-pc1',
      '--seed',
      TEST_SEED,
      '--config',
      config,
      '--resume',
    ])
    assert.equal(resumed.status, 0, resumed.stderr)
    assert.equal(
      readFileSync(
        join(interrupted, 'blocks/block-00000/manifest.json'),
        'utf8',
      ),
      kept,
    )
    assert.equal(
      readFileSync(join(interrupted, 'manifest.json'), 'utf8'),
      uninterrupted,
    )

    assert.equal(
      simulate(['corpus-verify', '--in', pc1, '--workers', '1']).status,
      0,
    )
    assert.equal(
      simulate(['corpus-verify', '--in', pc2, '--workers', '1']).status,
      0,
    )

    const merged = join(bundle, 'merged')
    const merge = simulate([
      'corpus-merge',
      '--out',
      merged,
      '--workers',
      '1',
      pc1,
      pc2,
    ])
    assert.equal(merge.status, 0, merge.stderr)
    const mergeManifest = JSON.parse(
      readFileSync(join(merged, 'manifest.json'), 'utf8'),
    ) as { sources: { path: string }[]; games: number; playerActions: number }
    assert.equal(mergeManifest.games, 20)
    assert.equal(
      mergeManifest.sources.every((source) => !source.path.includes(':')),
      true,
    )
    const pc1Before = readFileSync(join(pc1, 'manifest.json'), 'utf8')
    assert.equal(
      simulate(['corpus-verify', '--in', merged, '--workers', '1']).status,
      0,
    )
    assert.equal(readFileSync(join(pc1, 'manifest.json'), 'utf8'), pc1Before)

    const views = join(bundle, 'merged-views')
    for (const split of ['all', 'train', 'validation', 'test'] as const) {
      const out =
        split === 'all' ? views : join(bundle, `merged-views-${split}`)
      const exported = simulate([
        'export-views',
        '--in',
        merged,
        '--out',
        out,
        '--split',
        split,
      ])
      assert.equal(exported.status, 0, exported.stderr)
    }
    const allViews = JSON.parse(
      readFileSync(join(views, 'manifest.json'), 'utf8'),
    ) as {
      views: number
    }
    const splitTotal = ['train', 'validation', 'test'].reduce((sum, split) => {
      const manifest = JSON.parse(
        readFileSync(
          join(bundle, `merged-views-${split}`, 'manifest.json'),
          'utf8',
        ),
      ) as { views: number }
      return sum + manifest.views
    }, 0)
    assert.equal(splitTotal, allViews.views)
    assert.equal(allViews.views, mergeManifest.playerActions)

    const portable = join(work, 'kaggle-bundle')
    cpSync(views, portable, { recursive: true })
    rmSync(bundle, { recursive: true, force: true })
    assert.equal(existsSync(join(portable, 'manifest.json')), true)
    assert.equal(existsSync(join(portable, 'restricted-provenance.json')), true)

    const negatives = join(work, 'negatives')
    mkdirSync(negatives, { recursive: true })
    const copyPc1 = join(negatives, 'pc1')
    const copyPc2 = join(negatives, 'pc2')
    // The original bundle was removed after the portability copy; regenerate small sources.
    assert.equal(
      simulate([
        'corpus',
        '--out',
        copyPc1,
        '--games',
        '2',
        '--block-size',
        '1',
        '--workers',
        '1',
        '--corpus',
        'neg-pc1',
        '--seed',
        TEST_SEED,
        '--config',
        config,
      ]).status,
      0,
    )
    assert.equal(
      simulate([
        'corpus',
        '--out',
        copyPc2,
        '--games',
        '2',
        '--block-size',
        '1',
        '--workers',
        '1',
        '--corpus',
        'neg-pc2',
        '--seed',
        TEST_SEED,
        '--config',
        config,
      ]).status,
      0,
    )
    const mergedNeg = join(negatives, 'merged')
    assert.equal(
      simulate([
        'corpus-merge',
        '--out',
        mergedNeg,
        '--workers',
        '1',
        copyPc1,
        copyPc2,
      ]).status,
      0,
    )

    const wrong = join(negatives, 'wrong-config')
    cpSync(copyPc1, wrong, { recursive: true })
    const restricted = JSON.parse(
      readFileSync(join(wrong, 'restricted-corpus.json'), 'utf8'),
    ) as { config: { generation: { transitionLimit: number } } }
    restricted.config.generation.transitionLimit = 12
    writeFileSync(
      join(wrong, 'restricted-corpus.json'),
      `${JSON.stringify(restricted, null, 2)}\n`,
    )
    assert.notEqual(simulate(['corpus-verify', '--in', wrong]).status, 0)

    assert.notEqual(
      simulate([
        'corpus-merge',
        '--out',
        join(negatives, 'dup-merge'),
        copyPc1,
        copyPc1,
      ]).status,
      0,
    )

    const badCount = join(negatives, 'bad-count')
    cpSync(copyPc1, badCount, { recursive: true })
    const root = JSON.parse(
      readFileSync(join(badCount, 'manifest.json'), 'utf8'),
    ) as {
      playerActions: number
    }
    root.playerActions += 3
    writeFileSync(
      join(badCount, 'manifest.json'),
      `${JSON.stringify(root, null, 2)}\n`,
    )
    assert.notEqual(simulate(['corpus-verify', '--in', badCount]).status, 0)

    writeFileSync(
      join(
        copyPc2,
        'blocks/block-00000/restricted/behavior/part-00000.jsonl.gz',
      ),
      'corrupt',
    )
    assert.notEqual(
      simulate([
        'export-views',
        '--in',
        mergedNeg,
        '--out',
        join(negatives, 'bad-export'),
      ]).status,
      0,
    )
  })
})
