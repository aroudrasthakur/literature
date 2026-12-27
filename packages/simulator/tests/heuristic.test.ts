import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { canonicalCardIds, setIdOf } from '@literature/game-engine/client'
import type { PlayerObservation } from '@literature/game-engine/client'
import {
  deduce,
  deriveTables,
  HEURISTICS,
  POLICIES,
  resolveConfig,
  verifyReplay,
} from '../src/index.ts'
import type { Policy, PolicyInput, PolicyMemory } from '../src/index.ts'
import { play } from './helpers.ts'

const CARDS = canonicalCardIds()
const HEURISTIC_NAMES = Object.keys(HEURISTICS)
const seatsWith = (name: string) => ({
  rosterMix: [{ weight: 1, seats: [name] }],
})

/** Plays a game and keeps each input with the decision it led to. */
function recorded(policy: Policy, gameIndex: number) {
  const calls: { input: PolicyInput; decision: unknown }[] = []
  const game = play(
    gameIndex,
    {},
    {
      policyFor: () => ({
        id: policy.id,
        decide: (input) => {
          const decision = policy.decide(input)
          calls.push({ input, decision })
          return decision
        },
      }),
    },
  )
  return { ...game, calls, tables: deriveTables(game.replay, 'salt') }
}

describe('ownership reasoning', () => {
  it('never contradicts the true owners, at either depth', () => {
    let deduced = 0
    let unknown = 0
    for (const gameIndex of [0, 1, 2, 3]) {
      const { calls, tables } = recorded(
        POLICIES['heuristic-balanced'],
        gameIndex,
      )
      calls.forEach(({ input }, at) => {
        const { owners } = tables.labels[at]
        const own = new Set<string>(input.observation.ownHand)
        for (const depth of ['facts', 'full'] as const) {
          const { chance, known } = deduce(
            input.observation,
            input.memory,
            depth,
          )
          CARDS.forEach((card, index) => {
            const owner = owners[index]
            const total = chance[index].reduce((sum, value) => sum + value, 0)
            if (owner === null) {
              assert.equal(total, 0)
              return
            }
            assert.ok(Math.abs(total - 1) < 1e-9)
            // The truth is never ruled out, and a known card is never wrong.
            assert.ok(chance[index][owner] > 0, `${card} was ruled out`)
            if (known[index] >= 0) assert.equal(known[index], owner)
            if (depth === 'full' && !own.has(card)) {
              if (known[index] >= 0) deduced += 1
              else unknown += 1
            }
          })
        }
      })
    }
    assert.ok(deduced > 500 && unknown > 500, `${deduced}, ${unknown}`)
  })

  // A position written out by hand, so each rule can be seen on its own.
  const me = CARDS.filter((card) => ['S:2', 'S:9', 'C:2'].includes(card))
  const position = (
    events: PolicyMemory['publicEvents'][number]['event'][],
    cardCounts = [3, 17, 5, 17, 6, 6],
  ) => {
    const observation = {
      playerId: 'A1',
      ownHand: me,
      public: {
        revision: events.length,
        awardedSets: [],
        players: ['A1', 'B1', 'A2', 'B2', 'A3', 'B3'].map((playerId, seat) => ({
          playerId,
          teamId: playerId[0],
          seatIndex: seat,
          cardCount: cardCounts[seat],
        })),
      },
    } as unknown as PlayerObservation
    const start = { kind: 'game_started', activePlayerId: 'A1' } as const
    const memory = {
      publicEvents: [start, ...events].map((event, eventIndex) => ({
        eventIndex,
        event,
        cardCountChanges: [0, 0, 0, 0, 0, 0],
      })),
      ownEvents: [
        { afterEventIndex: 0, event: { kind: 'initial_hand', cards: me } },
      ],
    } as PolicyMemory
    return deduce(observation, memory, 'full')
  }
  const at = (card: string) => CARDS.indexOf(card as (typeof CARDS)[number])
  const request = (
    requesterId: string,
    targetId: string,
    cardId: string,
    outcome: 'success' | 'failure',
  ) =>
    ({
      kind: 'request_resolved',
      requesterId,
      targetId,
      cardId: cardId as (typeof CARDS)[number],
      outcome,
    }) as const

  it('places a transferred card with the player who asked', () => {
    const { chance } = position([request('B1', 'A2', 'H:3', 'success')])
    assert.deepEqual(chance[at('H:3')], [0, 1, 0, 0, 0, 0])
  })

  it('rules out both players after a failed request', () => {
    const { chance } = position([request('B1', 'A2', 'H:3', 'failure')])
    const row = chance[at('H:3')]
    assert.equal(row[1], 0)
    assert.equal(row[2], 0)
    assert.ok(row[3] > 0 && row[4] > 0 && row[5] > 0)
  })

  it('raises the chance that a requester holds the rest of the set', () => {
    const before = position([])
    const after = position([request('A3', 'B1', 'H:3', 'failure')])
    assert.ok(after.chance[at('H:4')][4] > before.chance[at('H:4')][4])
  })

  it('finds the one card that explains a request', () => {
    // A3 asked in this set and lacks every other card of it but the seven.
    const { known } = position([
      request('A3', 'B1', 'H:2', 'failure'),
      request('A3', 'B1', 'H:3', 'failure'),
      request('A3', 'B1', 'H:4', 'failure'),
      request('A3', 'B1', 'H:5', 'failure'),
      request('A3', 'B1', 'H:6', 'failure'),
    ])
    assert.equal(known[at('H:7')], 4)
  })

  it('gives cards to no one whose hand is empty or fully known', () => {
    const { chance } = position([], [3, 17, 0, 17, 11, 6])
    CARDS.forEach((_, card) => assert.equal(chance[card][2], 0))
  })

  it('rebuilds beliefs from a memory with gaps', () => {
    const { calls } = recorded(POLICIES['heuristic-balanced'], 0)
    const { observation, memory } = calls[5].input
    const publicEvents = memory.publicEvents.filter((_, index) => index !== 2)
    const beliefs = deduce(observation, { ...memory, publicEvents }, 'full')
    assert.equal(beliefs.chance.length, 54)
  })
})

describe('heuristic policies', () => {
  it('have IDs that change with their settings', () => {
    const ids = HEURISTIC_NAMES.map((name) => POLICIES[name].id)
    assert.equal(new Set(ids.map((id) => id.split('/')[2])).size, ids.length)
    for (const id of ids) assert.match(id, /^heuristic-[a-z]+\/1\/[0-9a-f]{8}$/)
  })

  it('finish their games, which replay exactly', () => {
    for (const name of HEURISTIC_NAMES) {
      for (const gameIndex of [0, 1]) {
        const { replay, summary } = play(gameIndex, seatsWith(name))
        assert.equal(summary.termination, 'finished', name)
        const result = verifyReplay(replay)
        assert.ok(result.ok, result.ok ? '' : result.failure)
      }
    }
  })

  it('decide the same again from the same input', () => {
    for (const name of HEURISTIC_NAMES) {
      const first = play(3, seatsWith(name))
      assert.deepEqual(play(3, seatsWith(name)).replay, first.replay)
    }
  })

  it('state the exact chance of each request', () => {
    // Every possible draw is tried on a few inputs, and the shares compared.
    const policy = POLICIES['heuristic-basic']
    const { calls } = recorded(policy, 1)
    let compared = 0
    for (const { input } of calls.filter((_, index) => index % 12 === 0)) {
      if (input.observation.legalActions.kind !== 'question') continue
      const stated = new Map<string, number>()
      const counted = new Map<string, number>()
      const DRAWS = 400
      for (let draw = 0; draw < DRAWS; draw += 1) {
        const decision = policy.decide({
          ...input,
          random: {
            int: (bound) => Math.floor(((draw + 0.5) * bound) / DRAWS),
          },
        })
        assert.ok(decision && decision.probability !== null)
        const key = JSON.stringify(decision.action)
        stated.set(key, decision.probability)
        counted.set(key, (counted.get(key) ?? 0) + 1 / DRAWS)
      }
      for (const [key, share] of counted) {
        assert.ok(Math.abs(share - (stated.get(key) as number)) < 2 / DRAWS)
        compared += 1
      }
    }
    assert.ok(compared > 20, `${compared} compared`)
  })

  it('ask for cards they know an opponent holds before guessing', () => {
    const { calls } = recorded(POLICIES['heuristic-balanced'], 2)
    let sure = 0
    for (const { input, decision } of calls) {
      const { legalActions } = input.observation
      if (legalActions.kind !== 'question') continue
      const { action } = decision as { action: { type: string } }
      if (action.type !== 'REQUEST_CARD') continue
      const { chance, seatOf } = deduce(input.observation, input.memory, 'full')
      const success = ({
        cardId,
        targetId,
      }: {
        cardId: string
        targetId: string
      }) => chance[at(cardId)][seatOf(targetId)]
      if (!legalActions.requests.some((entry) => success(entry) === 1)) continue
      sure += 1
      assert.equal(success(action as never), 1)
    }
    assert.ok(sure > 10, `${sure} sure requests`)
  })
  const at = (card: string) => CARDS.indexOf(card as (typeof CARDS)[number])

  it('submit assignments that name each card once, with the known owners', () => {
    let checked = 0
    for (const gameIndex of [0, 1, 2]) {
      const { calls } = recorded(POLICIES['heuristic-cautious'], gameIndex)
      for (const { input, decision } of calls) {
        const { legalActions } = input.observation
        if (legalActions.kind !== 'assignment') continue
        const { assignments } = (
          decision as {
            action: { assignments: { cardId: string; ownerId: string }[] }
          }
        ).action
        const { known, seatOf } = deduce(
          input.observation,
          input.memory,
          'full',
        )
        assert.equal(new Set(assignments.map(({ cardId }) => cardId)).size, 6)
        for (const { cardId, ownerId } of assignments) {
          assert.equal(
            setIdOf(cardId as (typeof CARDS)[number]),
            legalActions.setId,
          )
          const owner = known[at(cardId)]
          if (owner >= 0) assert.equal(owner, seatOf(ownerId))
          checked += 1
        }
      }
    }
    assert.ok(checked > 50)
  })
})

describe('rosters', () => {
  it('give each team one policy, on either side', () => {
    const rosterMix = [
      { weight: 1, teams: ['heuristic-basic', 'random-legal'] as const },
    ]
    const sides = new Set<string>()
    for (let gameIndex = 0; gameIndex < 12; gameIndex += 1) {
      const { replay } = play(gameIndex, { rosterMix, transitionLimit: 1 })
      const ids = replay.roster.map((seat) => seat.policyId.split('/')[0])
      assert.deepEqual([ids[2], ids[4]], [ids[0], ids[0]])
      assert.deepEqual([ids[3], ids[5]], [ids[1], ids[1]])
      assert.notEqual(ids[0], ids[1])
      sides.add(ids[0])
    }
    assert.equal(sides.size, 2)
  })

  it('mix policies within a team, and do not change the deal', () => {
    const { rosterMix } = resolveConfig()
    const rosters = new Set<string>()
    for (let gameIndex = 0; gameIndex < 30; gameIndex += 1) {
      const { replay } = play(gameIndex, { rosterMix, transitionLimit: 1 })
      rosters.add(replay.roster.map((seat) => seat.policyId).join())
      assert.deepEqual(
        replay.init,
        play(gameIndex, { transitionLimit: 1 }).replay.init,
      )
    }
    assert.ok(rosters.size > 8, `${rosters.size} rosters`)
  })
})
