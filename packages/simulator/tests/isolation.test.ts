import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { fileURLToPath } from 'node:url'
import { getPlayerObservation } from '@literature/game-engine'
import { ESLint } from 'eslint'
import { canonicalJson, deriveTables, randomPolicy } from '../src/index.ts'
import type { PolicyInput } from '../src/index.ts'
import { play, TEST_SEED, walk } from './helpers.ts'

function record(gameIndex: number) {
  const inputs: PolicyInput[] = []
  const game = play(
    gameIndex,
    {},
    {
      policyFor: () => ({
        id: 'recording',
        decide: (input) => {
          inputs.push(input)
          return randomPolicy.decide(input)
        },
      }),
    },
  )
  return { ...game, inputs }
}

describe('what a policy receives', () => {
  const { replay, inputs } = record(0)

  it('is exactly the observation, the seat’s recorded events and a draw', () => {
    const tables = deriveTables(replay, 'salt')
    let next = 0
    for (const { state, step } of walk(replay)) {
      if (step.command.actor.kind !== 'player') continue
      const input = inputs[next]
      assert.deepEqual(Object.keys(input).sort(), [
        'confidenceCap',
        'confidenceHalfLife',
        'memory',
        'observation',
        'pacing',
        'random',
        'rating',
      ])
      const row = tables.actor_inputs[next]
      assert.deepEqual(Object.keys(input.random), ['int'])
      const seen = JSON.stringify(input.observation)
      assert.equal(input.observation.public.finalHands, null)
      assert.ok(!seen.includes(TEST_SEED))
      assert.ok(!seen.includes(replay.gameId))
      assert.equal('revision' in input.observation.public, false)
      assert.equal('gameId' in input.observation.public, false)
      assert.equal('deadline' in input.observation.public.phase, false)
      assert.equal(
        input.observation.ownHand.join(),
        getPlayerObservation(
          state,
          step.command.actor.playerId,
          step.nowMs,
        ).ownHand.join(),
      )
      // The memory holds what the dataset stores for this seat, up to now.
      assert.equal(
        canonicalJson(
          input.memory.publicEvents.map(
            ({ eventIndex, event, cardCountChanges, eventsAgo }) => ({
              eventIndex,
              event,
              cardCountChanges,
              eventsAgo,
            }),
          ),
        ),
        canonicalJson(
          tables.public_events
            .slice(0, row.eventCursor + 1)
            .map(({ eventIndex, event, cardCountChanges }) => ({
              eventIndex,
              event,
              cardCountChanges,
              eventsAgo: row.eventCursor - eventIndex,
            })),
        ),
      )
      assert.equal(
        canonicalJson(
          input.memory.ownEvents.map(
            ({ afterEventIndex, event, seatEventIndex, eventsAgo }) => ({
              afterEventIndex,
              event,
              seatEventIndex,
              eventsAgo,
            }),
          ),
        ),
        canonicalJson(
          tables.seat_events
            .filter(
              ({ seatId, afterEventIndex }) =>
                seatId === row.seatId && afterEventIndex <= row.eventCursor,
            )
            .map(({ afterEventIndex, event, seatEventIndex }) => ({
              afterEventIndex,
              event,
              seatEventIndex,
              eventsAgo: row.eventCursor - afterEventIndex,
            })),
        ),
      )
      next += 1
    }
    assert.equal(next, inputs.length)
    assert.ok(next > 20)
  })

  it('cannot be changed by the policy', () => {
    const { memory, observation } = inputs[0]
    assert.throws(() => (memory.publicEvents as unknown[]).pop())
    assert.throws(() => {
      ;(memory.ownEvents[0] as { afterEventIndex: number }).afterEventIndex = 9
    })
    assert.throws(() => (observation.ownHand as string[]).push('S:2'))
    assert.throws(() => {
      ;(observation.public.scores as { A: number }).A = 9
    })
  })

  it('leaves the game unchanged when a policy tries to keep a handle', () => {
    const changed = play(
      0,
      {},
      {
        policyFor: () => ({
          // The replay records the ID, so it must match the other run.
          id: 'recording',
          decide: (input) => {
            const chosen = randomPolicy.decide(input)
            // Runs after the runner has taken its copy of the action.
            queueMicrotask(() =>
              Object.assign(chosen?.action ?? {}, { type: 'X' }),
            )
            return chosen
          },
        }),
      },
    )
    assert.deepEqual(changed.replay, replay)
  })
})

describe('import boundary', () => {
  const root = fileURLToPath(new URL('../../..', import.meta.url))
  const eslint = new ESLint({ cwd: root })
  const errors = async (folder: string, code: string, name = 'probe') => {
    const [result] = await eslint.lintText(code, {
      filePath: `${root}packages/simulator/src/${folder}/${name}.ts`,
    })
    // Only the boundary rules count: another lint error proves nothing.
    return result.messages
      .map((message) => message.ruleId)
      .filter((rule) => rule?.startsWith('no-restricted-'))
  }

  const forbidden = [
    "import { applyAction } from '@literature/game-engine'\nexport const a = applyAction",
    "import type { GameState } from '@literature/game-engine'\nexport type S = GameState",
    "export { verifyReplay } from '../record/replay.ts'",
    "export * from './../runner/game.ts'",
    "export * from '@literature/simulator'",
    "import { readFileSync } from 'node:fs'\nexport const read = readFileSync",
    "export const load = () => import('@literature/game-engine')",
    "export type S = import('@literature/game-engine').GameState",
    'export const seed = process.env.SEED',
    'export const value = Math.random()',
  ]

  it('blocks host, file and global access from agents and memory', async () => {
    for (const folder of ['agents', 'memory']) {
      for (const code of forbidden) {
        assert.notDeepEqual(await errors(folder, code), [], code)
      }
    }
  })

  it('allows the client entry and sibling files', async () => {
    const code = [
      "import type { PlayerObservation } from '@literature/game-engine/client'",
      "import type { Policy } from './types.ts'",
      'export type Seen = [PlayerObservation, Policy]',
    ].join('\n')
    assert.deepEqual(await errors('agents', code), [])
  })

  it('keeps the actor loader away from the host entry and restricted data', async () => {
    for (const code of forbidden) {
      assert.notDeepEqual(await errors('loader', code, 'actor'), [], code)
      assert.notDeepEqual(await errors('record', code, 'schema'), [], code)
    }
    const allowed =
      "import type { SeatId } from '../record/schema.ts'\nexport type S = SeatId"
    assert.deepEqual(await errors('loader', allowed, 'actor'), [])
  })

  it('does not apply to the runner', async () => {
    assert.deepEqual(await errors('runner', forbidden[0]), [])
  })
})
