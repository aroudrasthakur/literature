import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { fileURLToPath } from 'node:url'
import { getPlayerObservation } from '@literature/game-engine'
import { ESLint } from 'eslint'
import { canonicalJson, randomPolicy } from '../src/index.ts'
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

  it('is exactly the engine observation and a random draw', () => {
    let next = 0
    for (const { state, step } of walk(replay)) {
      if (step.command.actor.kind !== 'player') continue
      const input = inputs[next]
      next += 1
      assert.deepEqual(Object.keys(input).sort(), ['observation', 'random'])
      assert.deepEqual(Object.keys(input.random), ['int'])
      assert.equal(
        canonicalJson(input.observation),
        canonicalJson(
          getPlayerObservation(state, step.command.actor.playerId, step.nowMs),
        ),
      )
      assert.equal(input.observation.public.finalHands, null)
      assert.ok(!JSON.stringify(input.observation).includes(TEST_SEED))
    }
    assert.equal(next, inputs.length)
    assert.ok(next > 20)
  })

  it('cannot be changed by the policy', () => {
    const { observation } = inputs[0]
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
          id: 'mutating',
          decide: (input) => {
            const action = randomPolicy.decide(input)
            // Runs after the runner has taken its copy of the action.
            queueMicrotask(() => Object.assign(action ?? {}, { type: 'X' }))
            return action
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
  const errors = async (folder: string, code: string) => {
    const [result] = await eslint.lintText(code, {
      filePath: `${root}packages/simulator/src/${folder}/probe.ts`,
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

  it('does not apply to the runner', async () => {
    assert.deepEqual(await errors('runner', forbidden[0]), [])
  })
})
