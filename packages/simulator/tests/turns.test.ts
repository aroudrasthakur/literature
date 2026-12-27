import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  getCurrentDeadline,
  getLegalActions,
  getPublicState,
} from '@literature/game-engine'
import {
  createStream,
  deriveTables,
  everyPhase,
  hasLegalAction,
  randomPolicy,
  resolveConfig,
  scheduleSeats,
  SEAT_IDS,
  verifyReplay,
} from '../src/index.ts'
import type { ReplayRow, ReplayStep } from '../src/index.ts'
import { candidateSeats } from '../src/record/actors.ts'
import { thinkingTimeMs } from '../src/runner/clock.ts'
import { play, TEST_SEED, walk } from './helpers.ts'

/** Every disposition and cause is common with these settings. */
const RESTLESS = { waitPerMille: everyPhase(250), overrunPerMille: 250 }
const stream = (name: 'timing' | 'order', index: number, seat?: number) =>
  createStream({
    masterSeed: TEST_SEED,
    corpus: 'test',
    scope: 'game',
    index,
    stream: name,
    seat,
  })

describe('turns to act', () => {
  const { waitPerMille, overrunPerMille } = resolveConfig()
  const games = [
    ...[0, 1, 2, 3, 4, 5].map((index) =>
      play(index, { ...RESTLESS, transitionLimit: 300 }),
    ),
    // A declarer with a missing card and no teammate left to name.
    play(0, { waitPerMille, overrunPerMille }),
  ]

  it('record one outcome for every seat of the acting group', () => {
    const seen = new Map<string, number>()
    for (const { replay } of games) {
      for (const { state, step } of walk(replay)) {
        const { actor } = step.command
        const seats = [
          ...step.turns.map((turn) => turn.seatId),
          ...(actor.kind === 'player' ? [actor.playerId] : []),
        ].sort()
        assert.deepEqual(seats, candidateSeats(getPublicState(state)).sort())
        for (const { seatId, disposition } of step.turns) {
          seen.set(disposition, (seen.get(disposition) ?? 0) + 1)
          const legal = getLegalActions(state, seatId, state.lastAcceptedAtMs)
          assert.equal(hasLegalAction(legal), disposition !== 'NO_LEGAL_ACTION')
        }
      }
    }
    assert.deepEqual(
      [...seen.keys()].sort(),
      ['NO_LEGAL_ACTION', 'OVERRUN', 'SUPERSEDED', 'WAIT'].sort(),
    )
  })

  it('give each deadline its cause', () => {
    const causes = new Set<string>()
    for (const { replay } of games) {
      for (const { turns, trigger, expiryCause } of replay.steps) {
        assert.equal(expiryCause === null, trigger === 'player')
        if (!expiryCause) continue
        causes.add(expiryCause)
        const kinds = new Set(turns.map((turn) => turn.disposition))
        kinds.delete('NO_LEGAL_ACTION')
        const expected =
          kinds.size === 0
            ? 'no_legal_action'
            : kinds.size === 2
              ? 'mixed'
              : kinds.has('WAIT')
                ? 'wait'
                : 'overrun'
        assert.equal(expiryCause, expected)
      }
    }
    assert.deepEqual([...causes].sort(), [
      'mixed',
      'no_legal_action',
      'overrun',
      'wait',
    ])
  })

  it('store a row for each turn, and an input only when a policy was asked', () => {
    for (const { replay, summary } of games) {
      const tables = deriveTables(replay, 'salt')
      const count = (name: string) =>
        tables.behavior.filter((row) => row.disposition === name).length
      for (const name of [
        'ACT',
        'WAIT',
        'NO_LEGAL_ACTION',
        'SUPERSEDED',
        'OVERRUN',
      ]) {
        assert.equal(count(name), summary.dispositions[name] ?? 0, name)
      }
      assert.equal(count('ACT') + count('WAIT'), tables.actor_inputs.length)
      assert.equal(summary.decisions, tables.actor_inputs.length)
    }
  })

  it('state the chance of waiting and of acting', () => {
    for (const { replay } of games.slice(0, 2)) {
      const plain = new Map<string, number>()
      for (const { state, step } of walk(replay)) {
        for (const { disposition, probability } of step.turns) {
          assert.equal(probability, disposition === 'WAIT' ? 0.25 : null)
        }
        const { actor, action } = step.command
        if (actor.kind !== 'player' || action.type === 'SUBMIT_DECLARATION') {
          continue
        }
        const legal = getLegalActions(state, actor.playerId, step.nowMs)
        const decision = randomPolicy.decide({
          observation: { playerId: actor.playerId, legalActions: legal },
          random: { int: () => 0 },
        } as never)
        const alone = decision?.probability as number
        assert.equal(step.actionProbability, (alone * 750) / 1000)
        plain.set(action.type, alone)
      }
      assert.ok(plain.size > 1)
    }
  })

  it('are checked against the engine on replay', () => {
    const { replay } = games[0]
    const at = (test: (step: ReplayStep) => boolean) =>
      replay.steps.findIndex(test)
    const change = (
      index: number,
      edit: (step: ReplayStep) => object,
    ): ReplayRow => ({
      ...replay,
      steps: replay.steps.map((step, i) =>
        i === index ? { ...step, ...edit(step) } : step,
      ),
    })
    const expired = at((step) => step.expiryCause === 'wait')
    const waited = at((step) => step.turns[0]?.disposition === 'WAIT')
    const passed = at((step) =>
      step.turns.some((turn) => turn.disposition === 'SUPERSEDED'),
    )
    const cases: [ReplayRow, RegExp][] = [
      [change(expired, () => ({ expiryCause: 'overrun' })), /cause/],
      [
        change(expired, () => ({ automaticResult: 'random_teammate' })),
        /automatic result/,
      ],
      [change(waited, () => ({ turns: [] })), /do not cover/],
      [
        change(waited, ({ turns }) => ({
          turns: [{ ...turns[0], atMs: 10 ** 9 }, ...turns.slice(1)],
        })),
        /out of order/,
      ],
      [
        change(passed, ({ turns }) => ({
          turns: turns.map((turn) =>
            turn.disposition === 'SUPERSEDED'
              ? { ...turn, disposition: 'NO_LEGAL_ACTION' }
              : turn,
          ),
        })),
        /legal actions/,
      ],
      [
        change(passed, ({ turns }) => ({
          turns: turns.map((turn) =>
            turn.disposition === 'SUPERSEDED'
              ? { ...turn, disposition: 'OVERRUN' }
              : turn,
          ),
        })),
        /overran/,
      ],
    ]
    assert.ok(verifyReplay(replay).ok)
    for (const [changed, expected] of cases) {
      const result = verifyReplay(changed)
      assert.ok(!result.ok)
      assert.match(result.failure, expected)
    }
  })
})

describe('thinking time', () => {
  const { thinkingTimeMs: ranges } = resolveConfig()

  it('has the configured median and range in every phase', () => {
    for (const [phase, range] of Object.entries(ranges)) {
      const draws = stream('timing', 0, 0)
      const times = Array.from({ length: 20_000 }, (_, position) =>
        thinkingTimeMs(range, 60_000, draws.source(position)),
      ).sort((a, b) => a - b)
      assert.ok(times[0] >= range.minMs && times[0] < range.medianMs, phase)
      const last = times[times.length - 1]
      assert.ok(last <= range.maxMs && last > range.maxMs * 0.9, phase)
      const median = times[10_000]
      assert.ok(Math.abs(median / range.medianMs - 1) < 0.05, phase)
    }
  })

  it('can be recomputed from public facts and the timing stream', () => {
    const config = resolveConfig({ ...RESTLESS })
    const timing = SEAT_IDS.map((_, seat) => stream('timing', 2, seat))
    const { replay } = play(2, { ...RESTLESS, transitionLimit: 300 })
    let compared = 0
    for (const { state, step } of walk(replay)) {
      const schedule = scheduleSeats({
        view: getPublicState(state),
        nowMs: state.lastAcceptedAtMs,
        deadlineMs: getCurrentDeadline(state)?.expiresAtMs as number,
        config,
        timing,
        order: stream('order', 2),
      })
      const ready = new Map(
        schedule.map((entry) => [entry.playerId, entry.atMs]),
      )
      for (const { seatId, atMs, disposition } of step.turns) {
        if (disposition === 'WAIT') assert.equal(atMs, ready.get(seatId))
        if (disposition === 'OVERRUN') assert.equal(ready.get(seatId), null)
        compared += 1
      }
      if (step.command.actor.kind === 'player') {
        assert.equal(step.nowMs, ready.get(step.command.actor.playerId))
        compared += 1
      }
    }
    assert.ok(compared > 200)
  })

  it('does not change with the policy or its choices', () => {
    const first = (name: string) => {
      const { replay } = play(6, {
        rosterMix: [{ weight: 1, seats: [name] }],
        transitionLimit: 1,
      })
      return replay.steps[0].nowMs
    }
    assert.equal(first('random-legal'), first('heuristic-balanced'))
    assert.equal(first('random-legal'), first('heuristic-basic'))
  })
})
