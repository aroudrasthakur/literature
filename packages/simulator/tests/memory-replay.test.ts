import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { deriveTables, verifyReplay } from '../src/index.ts'
import { play } from './helpers.ts'

describe('memory snapshots on replay', () => {
  it('replays rating 100 with complete snapshots', () => {
    const { replay } = play(0)
    assert.equal(replay.schemaVersion, 'literature-dataset/2')
    assert.equal(replay.versions.memoryVersion, 'symbolic-v1')
    assert.equal(replay.versions.beliefProvider, 'symbolic/1')
    assert.deepEqual(replay.steps[0].actorMemory, { public: 'all', own: 'all' })
    const result = verifyReplay(replay)
    assert.ok(result.ok, result.ok ? '' : result.failure)
    const tables = deriveTables(replay, 'salt')
    assert.equal(tables.actor_inputs[0].retainedEvents, 'all')
  })

  it('replays partial memory and keeps snapshots within capacity', () => {
    const { replay } = play(0, { difficulty: { kind: 'fixed', rating: 20 } })
    const result = verifyReplay(replay)
    assert.ok(result.ok, result.ok ? '' : result.failure)
    const tables = deriveTables(replay, 'salt')
    for (const row of tables.actor_inputs) {
      assert.notEqual(row.retainedEvents, 'all')
      const size =
        (row.retainedEvents as number[]).length +
        (row.retainedSeatEvents as number[]).length
      assert.ok(size <= 14)
    }
  })

  it('rejects a returned identity and a wrong all marker', () => {
    const { replay } = play(1, { difficulty: { kind: 'fixed', rating: 20 } })
    const broken = structuredClone(replay)
    const step = broken.steps.find((entry) => entry.actorMemory)
    assert.ok(step?.actorMemory && step.actorMemory.public !== 'all')
    const tampered = {
      ...broken,
      steps: broken.steps.map((entry, index) =>
        index === 0
          ? { ...entry, actorMemory: { public: 'all', own: 'all' } }
          : entry,
      ),
    }
    const result = verifyReplay(tampered as typeof replay)
    assert.equal(result.ok, false)
  })
})
