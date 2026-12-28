import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { canonicalCardIds, setIdOf } from '@literature/game-engine/client'
import { applyAction, initializeGame } from '@literature/game-engine'
import { deduce, POLICIES, verifyReplay } from '../src/index.ts'
import type { PolicyInput } from '../src/index.ts'
import { DEFAULT_MEMORY } from '../src/memory/config.ts'
import { controlOf } from '../src/memory/control.ts'
import { publicEvidence } from '../src/memory/evidence.ts'
import { hazardOf } from '../src/memory/hazard.ts'
import type { ObservationFacts } from '../src/memory/types.ts'
import { play } from './helpers.ts'

const CARDS = canonicalCardIds()
const RATINGS = [0, 10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 99, 100]
const POLICIES_UNDER_TEST = [
  'random-legal',
  'heuristic-basic',
  'heuristic-cautious',
  'heuristic-bold',
  'heuristic-balanced',
] as const

function ownersAt(replay: ReturnType<typeof play>['replay']) {
  const started = initializeGame(
    { gameId: replay.gameId, seats: replay.init.seats },
    { nowMs: replay.init.startTimeMs, randomWords: replay.init.randomWords },
  )
  if (!started.ok) throw new Error(started.error.code)
  let state = started.state
  const owners: (Map<string, number> | undefined)[] = []
  const record = () => {
    const map = new Map<string, number>()
    state.hands.forEach((hand, seat) =>
      hand.cards.forEach((card) => map.set(card, seat)),
    )
    owners[state.revision] = map
  }
  record()
  for (const step of replay.steps) {
    const result = applyAction(state, step.command, {
      nowMs: step.nowMs,
      randomWords: step.randomWords,
    })
    if (!result.ok) throw new Error(result.error.code)
    state = result.state
    record()
  }
  return owners
}

describe('difficulty assignment', () => {
  it('gives each seat its own rating under per_seat', () => {
    const { replay } = play(0, {
      difficulty: {
        kind: 'per_seat',
        ratings: [
          { rating: 0, weight: 1 },
          { rating: 100, weight: 1 },
        ],
      },
    })
    const ratings = replay.roster.map((seat) => seat.difficulty)
    assert.equal(new Set(ratings).size > 1, true)
    assert.ok(ratings.every((rating) => rating === 0 || rating === 100))
  })

  it('gives each team one rating under per_team', () => {
    const { replay } = play(1, {
      difficulty: {
        kind: 'per_team',
        ratings: [
          { rating: 20, weight: 1 },
          { rating: 80, weight: 1 },
        ],
      },
    })
    const ratings = replay.roster.map((seat) => seat.difficulty)
    assert.equal(ratings[0], ratings[2])
    assert.equal(ratings[2], ratings[4])
    assert.equal(ratings[1], ratings[3])
    assert.equal(ratings[3], ratings[5])
    assert.ok(ratings.every((rating) => rating === 20 || rating === 80))
  })

  it('applies teamRatings and swaps them with the sides', () => {
    const seen = new Set<string>()
    for (let gameIndex = 0; gameIndex < 12; gameIndex += 1) {
      const { replay } = play(gameIndex, {
        rosterMix: [
          {
            weight: 1,
            teams: ['heuristic-balanced', 'random-legal'],
            teamRatings: [0, 50],
          },
        ],
      })
      const ratings = replay.roster.map((seat) => seat.difficulty)
      assert.deepEqual(
        [ratings[0], ratings[2], ratings[4]],
        [ratings[0], ratings[0], ratings[0]],
      )
      assert.deepEqual(
        [ratings[1], ratings[3], ratings[5]],
        [ratings[1], ratings[1], ratings[1]],
      )
      assert.ok(
        (ratings[0] === 0 && ratings[1] === 50) ||
          (ratings[0] === 50 && ratings[1] === 0),
      )
      seen.add(ratings.join())
    }
    assert.equal(seen.size, 2)
  })
})

describe('partial-memory soundness', () => {
  it('never crashes or states a wrong hard owner across ratings and policies', () => {
    for (const policy of POLICIES_UNDER_TEST) {
      for (const rating of [0, 25, 50, 75, 99, 100]) {
        const inputs: PolicyInput[] = []
        const { replay } = play(
          0,
          {
            difficulty: { kind: 'fixed', rating },
            rosterMix: [{ weight: 1, seats: [policy] }],
          },
          {
            policyFor: () => ({
              id: POLICIES[policy].id,
              decide: (input) => {
                inputs.push(input)
                return POLICIES[policy].decide(input)
              },
            }),
          },
        )
        const checked = verifyReplay(replay)
        assert.ok(checked.ok, checked.ok ? '' : checked.failure)
        if (policy === 'random-legal') continue
        const owners = ownersAt(replay)
        const depth = policy === 'heuristic-basic' ? 'facts' : 'full'
        for (const input of inputs) {
          const cursor = input.memory.publicEvents.reduce(
            (value, entry) =>
              Math.max(value, entry.eventIndex + (entry.eventsAgo ?? 0)),
            0,
          )
          const truth = owners[cursor]
          const beliefs = deduce(
            input.observation,
            input.memory,
            depth,
            rating,
            {
              confidenceHalfLife: input.confidenceHalfLife,
              confidenceCap: input.confidenceCap,
            },
          )
          CARDS.forEach((card, index) => {
            const owner = truth?.get(card)
            if (owner === undefined) return
            assert.ok(
              beliefs.chance[index][owner] > 0,
              `${policy} ${rating} ruled out ${card}`,
            )
            if (beliefs.known[index] >= 0) {
              assert.equal(beliefs.known[index], owner)
            }
          })
        }
      }
    }
  })

  it('changes a soft belief when the confidence coefficients change', () => {
    const inputs: PolicyInput[] = []
    play(
      0,
      {
        difficulty: { kind: 'fixed', rating: 40 },
        rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }],
      },
      {
        policyFor: () => ({
          id: 'probe',
          decide: (input) => {
            inputs.push(input)
            return POLICIES['heuristic-balanced'].decide(input)
          },
        }),
      },
    )
    const differs = inputs.some((input) => {
      const wide = deduce(input.observation, input.memory, 'full', 40, {
        confidenceHalfLife: 24,
        confidenceCap: 0.98,
      })
      const narrow = deduce(input.observation, input.memory, 'full', 40, {
        confidenceHalfLife: 4,
        confidenceCap: 0.5,
      })
      return wide.chance.some((row, card) =>
        row.some(
          (value, seat) => Math.abs(value - narrow.chance[card][seat]) > 1e-9,
        ),
      )
    })
    assert.equal(differs, true)
  })
})

describe('replay memory identities', () => {
  it('rejects a forgotten identity that returns', () => {
    const { replay } = play(2, { difficulty: { kind: 'fixed', rating: 20 } })
    const broken = structuredClone(replay)
    const seen = new Map<
      string,
      { kept: readonly number[]; gone: number | null }
    >()
    let restored = false
    for (const step of broken.steps) {
      if (step.command.actor.kind !== 'player' || !step.actorMemory) continue
      const kept = step.actorMemory.public
      if (kept === 'all') continue
      const previous = seen.get(step.command.actor.playerId) ?? {
        kept: [],
        gone: null,
      }
      const lost = previous.kept.find((index) => !kept.includes(index))
      if (previous.gone !== null && !kept.includes(previous.gone)) {
        const memory = step.actorMemory as { public: number[]; own: number[] }
        memory.public = kept
          .filter((index) => index !== kept[kept.length - 1])
          .concat(previous.gone)
          .sort((left, right) => left - right)
        restored = true
        break
      }
      seen.set(step.command.actor.playerId, {
        kept,
        gone: lost ?? previous.gone,
      })
    }
    assert.equal(restored, true)
    const result = verifyReplay(broken)
    assert.equal(result.ok, false)
    if (!result.ok) assert.match(result.failure, /returned entry/)
  })
})

describe('approved forgetting rules', () => {
  const facts = (scores: { A: number; B: number }): ObservationFacts => ({
    self: 0,
    hand: ['S:2'],
    cardCounts: [9, 9, 9, 9, 9, 9],
    awardedSets: [],
    scores,
    lockedSet: null,
  })
  const entry = publicEvidence(
    1,
    {
      kind: 'request_resolved',
      requesterId: 'B1',
      targetId: 'A2',
      cardId: 'H:3',
      outcome: 'success',
    },
    [0, 0, 0, 0, 0, 0],
    0,
  )

  it('drops the strategic multiplier only when the opponents have four points', () => {
    const ownAhead = hazardOf({
      entry,
      retained: [entry],
      facts: facts({ A: 4, B: 0 }),
      playerId: 'A1',
      rating: 50,
      requestCount: 4,
      memory: DEFAULT_MEMORY,
      control: 'proven',
    })
    const opponentsAhead = hazardOf({
      entry,
      retained: [entry],
      facts: facts({ A: 0, B: 4 }),
      playerId: 'A1',
      rating: 50,
      requestCount: 4,
      memory: DEFAULT_MEMORY,
      control: 'proven',
    })
    assert.ok(ownAhead.hazard > opponentsAhead.hazard)
    assert.ok(Math.abs(ownAhead.hazard / opponentsAhead.hazard - 2.5) < 1e-12)
  })

  it('ends a team-control claim when the card moves to an opponent', () => {
    const held = publicEvidence(
      1,
      {
        kind: 'request_resolved',
        requesterId: 'A1',
        targetId: 'B1',
        cardId: 'H:3',
        outcome: 'success',
      },
      [0, 0, 0, 0, 0, 0],
      1,
    )
    const lost = publicEvidence(
      2,
      {
        kind: 'request_resolved',
        requesterId: 'B2',
        targetId: 'A1',
        cardId: 'H:3',
        outcome: 'success',
      },
      [0, 0, 0, 0, 0, 0],
      2,
    )
    const before = controlOf(
      setIdOf('H:3'),
      [held],
      {
        self: 0,
        hand: ['H:3'],
        cardCounts: [9, 8, 9, 9, 9, 9],
        awardedSets: [],
        scores: { A: 0, B: 0 },
        lockedSet: null,
      },
      1,
      50,
    )
    const after = controlOf(
      setIdOf('H:3'),
      [held, lost],
      {
        self: 0,
        hand: [],
        cardCounts: [8, 8, 9, 9, 9, 9],
        awardedSets: [],
        scores: { A: 0, B: 0 },
        lockedSet: null,
      },
      2,
      50,
    )
    assert.equal(before.kind === 'proven' || before.kind === 'suspected', false)
    assert.notEqual(after.covered, 0)
  })
})

describe('mixed difficulty games', () => {
  it('finishes or truncates without crashing for every policy at mixed ratings', () => {
    for (const policy of POLICIES_UNDER_TEST) {
      const { replay, summary } = play(0, {
        rosterMix: [
          {
            weight: 1,
            teams: [policy, policy],
            teamRatings: [0, 100],
          },
        ],
      })
      const ratings = replay.roster.map((seat) => seat.difficulty)
      assert.ok(ratings.includes(0) && ratings.includes(100))
      const result = verifyReplay(replay)
      assert.ok(result.ok, result.ok ? '' : result.failure)
      assert.ok(
        summary.termination === 'finished' ||
          summary.termination === 'truncated',
      )
    }
  })
})

describe('rating coverage', () => {
  it('records the configured rating on every seat', () => {
    for (const rating of RATINGS) {
      const { replay } = play(0, {
        difficulty: { kind: 'fixed', rating },
        rosterMix: [{ weight: 1, seats: ['random-legal'] }],
      })
      assert.ok(replay.roster.every((seat) => seat.difficulty === rating))
      const result = verifyReplay(replay)
      assert.ok(result.ok, result.ok ? '' : result.failure)
    }
  })
})
