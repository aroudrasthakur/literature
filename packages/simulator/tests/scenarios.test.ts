import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  canonicalCardIds,
  getPlayerObservation,
  initializeGame,
} from '@literature/game-engine'
import type { CardId } from '@literature/game-engine/client'
import {
  detectAll,
  detectCollection,
  detectSacrifice,
} from '../src/scenarios/detectors.ts'
import {
  coverageGaps,
  mineReplay,
  summarizeMining,
} from '../src/scenarios/mining.ts'
import { CONCEPTS } from '../src/scenarios/registry.ts'
import { policyObservation } from '../src/runner/observation.ts'
import { play, walk } from './helpers.ts'

const CARDS = canonicalCardIds()

function openingInput(gameIndex = 0) {
  const { replay } = play(gameIndex, {
    rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }],
  })
  const started = initializeGame(
    { gameId: replay.gameId, seats: replay.init.seats },
    { nowMs: replay.init.startTimeMs, randomWords: replay.init.randomWords },
  )
  if (!started.ok) throw new Error(started.error.code)
  const actorId =
    started.state.phase.kind === 'question'
      ? started.state.phase.activePlayerId
      : 'A1'
  const observation = getPlayerObservation(
    started.state,
    actorId,
    replay.init.startTimeMs,
  )
  const own = started.state.hands.find((hand) => hand.playerId === actorId)
  return {
    replay,
    actorId,
    observation,
    input: {
      observation: policyObservation(observation, replay.init.startTimeMs),
      memory: {
        publicEvents: [
          {
            eventIndex: 0,
            event: {
              kind: 'game_started' as const,
              activePlayerId: actorId,
            },
            cardCountChanges: [0, 0, 0, 0, 0, 0],
            eventsAgo: 0,
            missingLater: 0,
          },
        ],
        ownEvents: [
          {
            afterEventIndex: 0,
            event: {
              kind: 'initial_hand' as const,
              cards: own?.cards ?? [],
            },
            seatEventIndex: 0,
            eventsAgo: 0,
            missingLater: 0,
          },
        ],
      },
      legalActions: observation.legalActions,
      rating: 100,
      actorId,
    },
  }
}

describe('scenario registry', () => {
  it('names every required concept', () => {
    assert.deepEqual(
      CONCEPTS.map((concept) => concept.id),
      [
        'opponent_collection',
        'opponent_threat',
        'teammate_opportunity',
        'possible_sacrifice',
        'opponent_control',
        'memory_gap',
        'endgame_admin',
      ],
    )
  })
})

describe('observable detectors', () => {
  it('does not treat a single request as collection', () => {
    const { input } = openingInput()
    const opponent = input.observation.public.players.find(
      (player) => player.playerId[0] !== input.actorId[0],
    )
    assert.ok(opponent)
    const one = detectCollection({
      ...input,
      memory: {
        ...input.memory,
        publicEvents: [
          ...input.memory.publicEvents,
          {
            eventIndex: 1,
            event: {
              kind: 'request_resolved',
              requesterId: opponent.playerId,
              targetId: input.actorId,
              cardId: 'S:2',
              outcome: 'failure',
            },
            cardCountChanges: [0, 0, 0, 0, 0, 0],
            eventsAgo: 0,
            missingLater: 0,
          },
        ],
      },
    })
    assert.notEqual(one.polarity, 'positive')
    const many = detectCollection({
      ...input,
      memory: {
        ...input.memory,
        publicEvents: [
          ...input.memory.publicEvents,
          ...[1, 2, 3, 4].map((eventIndex) => ({
            eventIndex,
            event: {
              kind: 'request_resolved' as const,
              requesterId: opponent.playerId,
              targetId: input.actorId,
              cardId: (['S:2', 'S:3', 'S:4', 'S:5'] as const)[eventIndex - 1],
              outcome: 'success' as const,
            },
            cardCountChanges: [0, 0, 0, 0, 0, 0],
            eventsAgo: 4 - eventIndex,
            missingLater: 0,
          })),
        ],
      },
    })
    assert.equal(many.polarity, 'positive')
  })

  it('keeps detector output as a hint rather than a quality label', () => {
    const { replay } = play(1, {
      rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }],
    })
    const mined = mineReplay(replay)
    assert.ok(mined.length > 0)
    for (const decision of mined) {
      for (const hit of decision.hits) {
        assert.equal('supported' in hit, false)
        assert.equal('harmful' in hit, false)
        assert.ok(
          ['positive', 'negative', 'ambiguous', 'near_boundary'].includes(
            hit.polarity,
          ),
        )
      }
    }
  })

  it('marks rating-100 memory as complete and a forgotten latest request as a gap', () => {
    const { input } = openingInput(2)
    const complete = detectAll(input).find(
      (hit) => hit.concept === 'memory_gap',
    )
    assert.equal(complete?.polarity, 'negative')
    const forgotten = detectAll({
      ...input,
      rating: 40,
      observation: {
        ...input.observation,
        public: {
          ...input.observation.public,
          latestRequest: {
            requesterId: 'B1',
            targetId: 'A1',
            cardId: 'H:3',
            outcome: 'failure',
          },
        },
      },
    }).find((hit) => hit.concept === 'memory_gap')
    assert.equal(forgotten?.polarity, 'positive')
  })

  it('treats a fifth-point declaration as not a possible sacrifice', () => {
    const { input } = openingInput(3)
    const safe = detectSacrifice({
      ...input,
      legalActions: {
        kind: 'question',
        requests: [],
        canStartDeclaration: true,
      },
    })
    assert.equal(safe.polarity, 'positive')
    const fifth = detectSacrifice({
      ...input,
      observation: {
        ...input.observation,
        public: {
          ...input.observation.public,
          scores: {
            A: input.actorId[0] === 'A' ? 0 : 4,
            B: input.actorId[0] === 'B' ? 0 : 4,
          },
        },
      },
      legalActions: {
        kind: 'question',
        requests: [],
        canStartDeclaration: true,
      },
    })
    assert.equal(fifth.polarity, 'negative')
  })

  it('gives the same observable answer after an unnoticeable hidden-card swap', () => {
    const { replay } = play(2, {
      rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }],
    })
    const original = mineReplay(replay)
    const started = initializeGame(
      { gameId: replay.gameId, seats: replay.init.seats },
      { nowMs: replay.init.startTimeMs, randomWords: replay.init.randomWords },
    )
    if (!started.ok) throw new Error(started.error.code)
    const actorId =
      started.state.phase.kind === 'question'
        ? started.state.phase.activePlayerId
        : 'A1'
    const others = started.state.hands.filter(
      (hand) => hand.playerId !== actorId,
    )
    const left = others[0]
    const right = others[1]
    assert.ok(left && right)
    const swappedHands = started.state.hands.map((hand) => {
      if (hand.playerId === left.playerId) {
        return [right.cards[0], ...hand.cards.slice(1)]
      }
      if (hand.playerId === right.playerId) {
        return [left.cards[0], ...hand.cards.slice(1)]
      }
      return [...hand.cards]
    })
    const starter = replay.init.seats.findIndex(
      (seat) =>
        started.state.phase.kind === 'question' &&
        seat.playerId === started.state.phase.activePlayerId,
    )
    const words = wordsForHands(swappedHands, starter)
    const swapped = initializeGame(
      { gameId: replay.gameId, seats: replay.init.seats },
      { nowMs: replay.init.startTimeMs, randomWords: words },
    )
    if (!swapped.ok) throw new Error(swapped.error.code)
    const first = original[0]
    const observation = getPlayerObservation(
      swapped.state,
      first.actorId,
      replay.init.startTimeMs,
    )
    const originalObservation = getPlayerObservation(
      started.state,
      first.actorId,
      replay.init.startTimeMs,
    )
    assert.deepEqual(observation.ownHand, originalObservation.ownHand)
    const again = detectAll({
      observation: policyObservation(observation, replay.init.startTimeMs),
      memory: {
        publicEvents: [
          {
            eventIndex: 0,
            event: {
              kind: 'game_started',
              activePlayerId: first.actorId,
            },
            cardCountChanges: [0, 0, 0, 0, 0, 0],
          },
        ],
        ownEvents: [
          {
            afterEventIndex: 0,
            event: { kind: 'initial_hand', cards: observation.ownHand },
          },
        ],
      },
      legalActions: observation.legalActions,
      rating: 100,
      actorId: first.actorId,
    })
    const baseline = detectAll({
      observation: policyObservation(
        originalObservation,
        replay.init.startTimeMs,
      ),
      memory: {
        publicEvents: [
          {
            eventIndex: 0,
            event: {
              kind: 'game_started',
              activePlayerId: first.actorId,
            },
            cardCountChanges: [0, 0, 0, 0, 0, 0],
          },
        ],
        ownEvents: [
          {
            afterEventIndex: 0,
            event: { kind: 'initial_hand', cards: originalObservation.ownHand },
          },
        ],
      },
      legalActions: originalObservation.legalActions,
      rating: 100,
      actorId: first.actorId,
    })
    assert.deepEqual(
      again.map(({ concept, polarity, score }) => ({
        concept,
        polarity,
        score,
      })),
      baseline.map(({ concept, polarity, score }) => ({
        concept,
        polarity,
        score,
      })),
    )
  })
})

describe('natural mining', () => {
  it('mines finished and truncated games without treating hints as labels', () => {
    const finished = play(0, {
      rosterMix: [{ weight: 1, seats: ['random-legal'] }],
    })
    const truncated = play(0, {
      rosterMix: [{ weight: 1, seats: ['random-legal'] }],
      transitionLimit: 12,
    })
    const report = summarizeMining([
      mineReplay(finished.replay),
      mineReplay(truncated.replay),
    ])
    assert.equal(report.games, 2)
    assert.ok(report.decisions > 0)
    assert.equal(truncated.replay.termination, 'truncated')
    const gaps = coverageGaps(report)
    assert.ok(Array.isArray(gaps))
  })

  it('records privileged sacrifice separately from the observable hint', () => {
    const { replay } = play(3, {
      rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }],
    })
    const mined = mineReplay(replay, { privileged: true })
    assert.ok(
      mined.some((decision) =>
        decision.hits.some((hit) => hit.evidenceRegime === 'privileged'),
      ),
    )
    const first = mined[0]
    const step = [...walk(replay)].find(
      (entry) => entry.step === replay.steps[first.stepIndex],
    )
    assert.ok(step)
    const observable = detectSacrifice({
      observation: policyObservation(
        getPlayerObservation(
          step.state,
          first.actorId,
          replay.steps[first.stepIndex].nowMs,
        ),
        replay.steps[first.stepIndex].nowMs,
      ),
      memory: { publicEvents: [], ownEvents: [] },
      legalActions: getPlayerObservation(
        step.state,
        first.actorId,
        replay.steps[first.stepIndex].nowMs,
      ).legalActions,
      rating: 100,
      actorId: first.actorId,
    })
    assert.equal(observable.evidenceRegime, 'observable')
  })

  it('reconstructs rating-100 memory with every public event up to the decision', () => {
    const { replay } = play(4, {
      rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }],
      transitionLimit: 20,
    })
    const mined = mineReplay(replay)
    assert.ok(mined.length > 0)
    for (const { state, step } of walk(replay)) {
      if (step.command.actor.kind !== 'player' || !step.actorMemory) continue
      assert.equal(step.actorMemory.public, 'all')
      const observation = getPlayerObservation(
        state,
        step.command.actor.playerId,
        step.nowMs,
      )
      assert.equal(observation.public.revision, state.revision)
      break
    }
  })

  it('reports missing polarities instead of inventing labels', () => {
    const report = summarizeMining([
      mineReplay(
        play(5, {
          rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }],
          transitionLimit: 8,
        }).replay,
      ),
    ])
    const gaps = coverageGaps(report)
    for (const gap of gaps) {
      assert.match(gap, /has no (positive|negative|ambiguous) example/)
    }
    assert.ok(report.counts.memory_gap.negative > 0)
    assert.equal(report.counts.memory_gap.positive, 0)
  })
})

function wordsForHands(
  hands: readonly (readonly CardId[])[],
  starter: number,
): number[] {
  const target = Array<CardId>(54)
  hands.forEach((hand, seat) =>
    hand.forEach((card, round) => {
      target[round * 6 + seat] = card as CardId
    }),
  )
  const deck = CARDS.slice()
  const words: number[] = []
  for (let index = 53; index >= 1; index -= 1) {
    const from = deck.indexOf(target[index])
    words.push(from)
    ;[deck[index], deck[from]] = [deck[from], deck[index]]
  }
  return [...words, starter]
}
