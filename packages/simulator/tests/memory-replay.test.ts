import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { deriveTables, verifyReplay } from '../src/index.ts'
import { play } from './helpers.ts'

describe('memory snapshots on replay', () => {
  it('replays rating 100 with complete snapshots', () => {
    const { replay } = play(0)
    assert.equal(replay.schemaVersion, 'literature-dataset/2')
    assert.equal(replay.versions.memoryVersion, 'symbolic-v1.1')
    assert.equal(replay.versions.beliefProvider, 'symbolic/1.1')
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

    const resurrected = structuredClone(replay)
    const seen = new Map<string, { kept: number[]; gone: number | null }>()
    let restored = false
    const snapshots = resurrected.steps.flatMap((entry) => {
      const rows: {
        seatId: string
        memory: { public: number[]; own: number[] }
      }[] = []
      if (entry.command.actor.kind === 'player' && entry.actorMemory) {
        const kept = entry.actorMemory.public
        const own = entry.actorMemory.own
        if (kept !== 'all' && own !== 'all') {
          rows.push({
            seatId: entry.command.actor.playerId,
            memory: entry.actorMemory as { public: number[]; own: number[] },
          })
        }
      }
      for (const turn of entry.turns) {
        if (turn.disposition !== 'WAIT' || !turn.memory) continue
        const kept = turn.memory.public
        const own = turn.memory.own
        if (kept !== 'all' && own !== 'all') {
          rows.push({
            seatId: turn.seatId,
            memory: turn.memory as { public: number[]; own: number[] },
          })
        }
      }
      return rows
    })
    for (const row of snapshots) {
      const previous = seen.get(row.seatId) ?? { kept: [], gone: null }
      const lost = previous.kept.find(
        (index) => !row.memory.public.includes(index),
      )
      if (
        previous.gone !== null &&
        !row.memory.public.includes(previous.gone)
      ) {
        const next = row.memory.public
          .filter(
            (index) =>
              index !== row.memory.public[row.memory.public.length - 1],
          )
          .concat(previous.gone)
          .sort((left, right) => left - right)
        row.memory.public = next
        restored = true
        break
      }
      seen.set(row.seatId, {
        kept: [...row.memory.public],
        gone: lost ?? previous.gone,
      })
    }
    assert.equal(restored, true)
    const returned = verifyReplay(resurrected)
    assert.equal(returned.ok, false)
    if (!returned.ok) assert.match(returned.failure, /returned entry/)
  })
})
