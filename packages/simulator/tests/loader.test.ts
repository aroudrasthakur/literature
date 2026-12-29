import assert from 'node:assert/strict'
import {
  cpSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  truncateSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { after, before, describe, it } from 'node:test'
import { gunzipSync, gzipSync } from 'node:zlib'
import {
  buildActorInput,
  dealFingerprint,
  deriveTables,
  everyPhase,
  generateDataset,
  loadActorInputs,
  loadTrainingExamples,
  readRows,
  resolveConfig,
  sha256Hex,
  shardPath,
  splitConflicts,
  splitOf,
  TABLE_NAMES,
  verifyDataset,
} from '../src/index.ts'
import type { TrainingExample } from '../src/index.ts'
import { PLAIN, play, TEST_SEED } from './helpers.ts'

describe('actor input', () => {
  const { replay } = play(1, { waitPerMille: everyPhase(100) })
  const { actor_inputs, public_events, seat_events } = deriveTables(replay, 's')
  const row = actor_inputs[60]
  const build = (change: object = {}, events = public_events) =>
    buildActorInput({ ...row, ...change }, events, seat_events)

  it('shows the seat itself as seat 0 and holds no names or IDs', () => {
    const input = build()
    assert.equal(input.table.cardCounts[0], row.ownHand.length)
    assert.equal(input.history.length, row.eventCursor + 1)
    assert.equal(input.history[input.history.length - 1].eventsAgo, 0)
    const text = JSON.stringify(
      actor_inputs.map((entry) =>
        buildActorInput(entry, public_events, seat_events),
      ),
    )
    assert.doesNotMatch(text, /"[AB][1-3]"|[0-9a-f]{32}|random-legal/)
  })

  it('leaves out forgotten events but keeps the present table', () => {
    const kept = build({ retainedEvents: [0, 5], retainedSeatEvents: [] })
    const full = build()
    assert.deepEqual(
      kept.history.map(({ event, cardCountChanges }) => ({
        event,
        cardCountChanges,
      })),
      [full.history[0], full.history[5]].map(({ event, cardCountChanges }) => ({
        event,
        cardCountChanges,
      })),
    )
    assert.deepEqual(kept.privateHistory, [])
    assert.deepEqual(kept.table, full.table)
    assert.equal(kept.history[0].missingLater > 0, true)
  })

  it('rejects future, repeated, missing and foreign events', () => {
    const { eventCursor } = row
    assert.throws(() => build({ retainedEvents: [eventCursor + 1] }), /future/)
    assert.throws(() => build({ retainedEvents: [3, 3] }), /in order/)
    assert.throws(() => build({ retainedEvents: [3, 2] }), /in order/)
    assert.throws(() => build({}, public_events.slice(1)), /misplaced/)
    assert.throws(() => build({ gameId: '0'.repeat(32) }), /misplaced/)
    const last = seat_events.filter((entry) => entry.seatId === row.seatId)
    assert.throws(
      () => build({ seatEventCursor: last.length }),
      /missing|future/,
    )
    assert.throws(() => build({ ownHand: row.ownHand.slice(1) }), /hand/)
  })

  it('never reads rows after the cursor', () => {
    const cut = public_events.slice(0, row.eventCursor + 1)
    assert.deepEqual(build({}, cut), build())
  })
})

describe('splits', () => {
  it('depend on the deal group and the salt only', () => {
    const { replay } = play(2)
    const other = { ...replay, gameId: 'f'.repeat(32), tags: ['x'] }
    assert.equal(
      deriveTables(other, 'salt').games[0].split,
      deriveTables(replay, 'salt').games[0].split,
    )
    const ids = Array.from({ length: 200 }, (_, index) => `group-${index}`)
    const all = (salt: string) => ids.map((id) => splitOf(id, salt)).join()
    assert.equal(all('a'), all('a'))
    assert.notEqual(all('a'), all('b'))
  })

  it('recognise a rotated deal and report a crossing', () => {
    const owners = Array.from({ length: 54 }, (_, index) => (index * 5) % 6)
    const turned = owners.map((owner) => (owner + 2) % 6)
    const fingerprint = dealFingerprint(owners)
    assert.equal(dealFingerprint(turned), fingerprint)
    const swapped = [owners[1], owners[0], ...owners.slice(2)]
    assert.notEqual(dealFingerprint(swapped), fingerprint)
    const entry = {
      gameId: 'game-a',
      dealGroupId: 'g',
      fingerprint,
      relatedDealKey: fingerprint,
      split: 'train',
    }
    assert.deepEqual(splitConflicts([entry]), [])
    assert.ok(
      splitConflicts([entry, { ...entry, gameId: 'game-b', split: 'test' }])
        .length >= 2,
    )
  })
})

describe('stored dataset', () => {
  const work = mkdtempSync(join(tmpdir(), 'literature-load-'))
  const good = join(work, 'good')
  after(() => rmSync(work, { recursive: true, force: true }))
  before(() =>
    generateDataset({
      masterSeed: TEST_SEED,
      config: resolveConfig({
        ...PLAIN,
        games: 12,
        shards: 2,
        waitPerMille: everyPhase(100),
        // Leaves some games finished and some truncated.
        transitionLimit: 400,
      }),
      outDir: good,
      workers: 2,
    }),
  )

  async function damaged(
    name: string,
    file: string,
    change: (text: string) => string,
  ) {
    const directory = join(work, name)
    cpSync(good, directory, { recursive: true })
    const path = join(directory, file)
    const text = String(gunzipSync(readFileSync(path)))
    const changed = change(text)
    assert.notEqual(changed, text)
    writeFileSync(path, gzipSync(changed))
    return directory
  }

  it('gives the same report with one worker and with several', async () => {
    const one = await verifyDataset(good)
    assert.deepEqual(one.failures, [])
    assert.equal(one.decisionsLoaded, one.tables.labels.rows)
    assert.ok(one.tables.behavior.rows > one.decisionsLoaded)
    assert.deepEqual(await verifyDataset(good, { workers: 2 }), one)
  })

  it('reads actor inputs without opening the restricted folder', async () => {
    const directory = join(work, 'actor-only')
    cpSync(good, directory, { recursive: true })
    rmSync(join(directory, 'restricted'), { recursive: true })
    let decisions = 0
    for (let shard = 0; shard < 2; shard += 1) {
      for await (const game of loadActorInputs(directory, shard)) {
        decisions += game.decisions.length
      }
    }
    assert.ok(decisions > 1000)
  })

  it('joins targets, keeps splits apart and censors truncated games', async () => {
    const gamesIn = new Map<string, Set<string>>()
    const outcomes = new Set<string>()
    let total = 0
    for (const split of ['train', 'validation', 'test'] as const) {
      const ids = new Set<string>()
      for await (const example of loadTrainingExamples(good, {
        split,
        includeWaits: true,
      })) {
        const { input, targets } = example
        ids.add(targets.gameId)
        outcomes.add(targets.outcome)
        total += 1
        assert.deepEqual(Object.keys(example).sort(), [
          'decisionId',
          'input',
          'metadata',
          'targets',
        ])
        assert.equal('policyId' in example.input, false)
        assert.equal(typeof example.decisionId, 'string')
        // The seat's own cards are known, and seat 0 holds them.
        const own = targets.owners.filter((owner) => owner === 0).length
        assert.equal(own, input.ownHand.length)
        assert.ok(
          !targets.unknownMask.some(
            (unknown, card) => unknown && targets.owners[card] === 0,
          ),
        )
      }
      gamesIn.set(split, ids)
    }
    const all = [...gamesIn.values()].flatMap((ids) => [...ids])
    assert.equal(new Set(all).size, 12)
    assert.equal(all.length, 12)
    assert.deepEqual([...outcomes].sort(), ['censored', 'loss', 'win'])
    assert.equal(total, (await verifyDataset(good)).decisionsLoaded)
  })

  it('stops early without holding files open', async () => {
    const directory = join(work, 'early')
    cpSync(good, directory, { recursive: true })
    const examples: TrainingExample[] = []
    for await (const example of loadTrainingExamples(directory, {
      split: 'train',
    })) {
      examples.push(example)
      break
    }
    assert.equal(examples.length, 1)
    rmSync(directory, { recursive: true })
  })

  it('reports an unknown field, a changed label and a missing row', async () => {
    const cases = [
      [
        'field',
        'actor/actor_inputs/part-00000.jsonl.gz',
        (text: string) => text.replace('{', '{"policyId":"x",'),
        /loader: actor_inputs\.policyId/,
      ],
      [
        'label',
        'restricted/labels/part-00000.jsonl.gz',
        (text: string) => text.replace('"owners":[', '"owners":[0,'),
        /schema: labels\.owners/,
      ],
      [
        'row',
        'actor/public_events/part-00000.jsonl.gz',
        (text: string) => text.slice(text.indexOf('\n') + 1),
        /loader: actor input/,
      ],
    ] as const
    for (const [name, file, change, expected] of cases) {
      const { failures } = await verifyDataset(
        await damaged(name, file, change),
      )
      assert.ok(
        failures.some((line) => expected.test(line)),
        failures.join(),
      )
      assert.ok(failures.some((line) => line.includes('checksum')))
      assert.ok(failures.some((line) => line.includes('its replays')))
    }
  })

  it('reports a cut-off file and an unfinished dataset', async () => {
    const directory = join(work, 'cut')
    cpSync(good, directory, { recursive: true })
    const file = 'actor/seat_events/part-00001.jsonl.gz'
    truncateSync(join(directory, file), 200)
    const { failures } = await verifyDataset(directory, { workers: 2 })
    assert.ok(
      failures.some((line) => line.includes(file)),
      failures.join(),
    )
    rmSync(join(directory, 'manifest.json'))
    await assert.rejects(verifyDataset(directory), /incomplete/)
  })

  it('places games in shards by a hash of the game ID only', async () => {
    for (const table of TABLE_NAMES) {
      for (const shard of [0, 1]) {
        for await (const line of readRows(
          join(good, shardPath(table, shard)),
        )) {
          const { gameId } = JSON.parse(line)
          const hash = parseInt(sha256Hex(gameId).slice(0, 8), 16)
          assert.equal(hash % 2, shard)
        }
      }
    }
  })

  it('keeps the split salt and seed out of the shareable files', () => {
    const manifest = readFileSync(join(good, 'manifest.json'), 'utf8')
    assert.doesNotMatch(manifest, /splitSalt|masterSeed/)
    const { schemaVersion } = JSON.parse(manifest)
    assert.equal(schemaVersion, 'literature-dataset/2')
  })
})
