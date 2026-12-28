import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  canonicalCardIds,
  getPlayerObservation,
  initializeGame,
} from '@literature/game-engine'
import { decisionMemory, mineReplay } from '../src/scenarios/mining.ts'
import {
  reconstructSeatMemory,
  sampleInformationSet,
  verifyWorld,
} from '../src/scenarios/information.ts'
import { SEATS } from '../src/runner/game.ts'
import { play, TEST_SEED, walk } from './helpers.ts'

const CARDS = canonicalCardIds()

function openingMemory(gameIndex: number) {
  const { replay } = play(gameIndex, {
    rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }],
  })
  const started = initializeGame(
    { gameId: replay.gameId, seats: replay.init.seats },
    { nowMs: replay.init.startTimeMs, randomWords: replay.init.randomWords },
  )
  if (!started.ok) throw new Error(started.error.code)
  if (started.state.phase.kind !== 'question')
    throw new Error('expected question')
  const actorId = started.state.phase.activePlayerId
  const observation = getPlayerObservation(
    started.state,
    actorId,
    replay.init.startTimeMs,
  )
  const memory = {
    publicEvents: [
      {
        eventIndex: 0,
        event: { kind: 'game_started' as const, activePlayerId: actorId },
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
          cards: observation.ownHand,
        },
      },
    ],
  }
  return { replay, actorId, observation, memory, started }
}

function decisionAt(gameIndex: number, pick: 'early' | 'late') {
  const { replay } = play(gameIndex, {
    rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }],
  })
  const mined = mineReplay(replay)
  const decision = pick === 'late' ? mined[mined.length - 1] : mined[1]
  const memory = decisionMemory(replay, decision.stepIndex, decision.actorId)
  const walked = [...walk(replay)][decision.stepIndex]
  const observation = getPlayerObservation(
    walked.state,
    decision.actorId,
    replay.steps[decision.stepIndex].nowMs,
  )
  return { replay, decision, memory, observation }
}

const BUDGET = {
  samples: 24,
  masterSeed: TEST_SEED,
  corpus: 'sampler',
}

function worldKey(hands: Record<string, readonly string[]>) {
  return SEATS.map(
    (seat) =>
      `${seat.playerId}:${[...(hands[seat.playerId] ?? [])].sort().join(',')}`,
  ).join('|')
}

describe('information-set sampler', () => {
  it('marks lower ratings unsupported', () => {
    const { replay, actorId, memory, observation } = openingMemory(0)
    const report = sampleInformationSet({
      rating: 70,
      actorId,
      memory,
      observation,
      gameId: replay.gameId,
      startTimeMs: replay.init.startTimeMs,
      budget: BUDGET,
    })
    assert.equal(report.status, 'unsupported')
    assert.equal(report.samples.length, 0)
    assert.equal(report.behaviouralPosterior, false)
  })

  it('samples opening deals uniformly from the remaining cards', () => {
    const { replay, actorId, memory, observation } = openingMemory(1)
    const report = sampleInformationSet({
      rating: 100,
      actorId,
      memory,
      observation,
      gameId: replay.gameId,
      startTimeMs: replay.init.startTimeMs,
      budget: BUDGET,
    })
    assert.equal(report.status, 'ok')
    assert.equal(report.method, 'opening_uniform')
    assert.equal(report.enumerationComplete, false)
    assert.equal(report.samples.length, 24)
    assert.equal(report.worlds.length, 0)
    const own = memory.ownEvents[0].event
    if (own.kind !== 'initial_hand') throw new Error('expected hand')
    for (const world of report.samples) {
      assert.deepEqual([...world.hands[actorId]].sort(), [...own.cards].sort())
      assert.equal(
        verifyWorld(
          world,
          actorId,
          memory,
          observation.ownHand,
          replay.gameId,
          replay.init.startTimeMs,
        ),
        true,
      )
    }
    assert.ok(report.uniqueWorldCount > 1)
  })

  it('does not treat the original deal as the only legal opening world', () => {
    const { replay, actorId, memory, observation, started } = openingMemory(2)
    const report = sampleInformationSet({
      rating: 100,
      actorId,
      memory,
      observation,
      gameId: replay.gameId,
      startTimeMs: replay.init.startTimeMs,
      budget: BUDGET,
    })
    const original = worldKey(
      Object.fromEntries(
        started.state.hands.map((hand) => [hand.playerId, hand.cards]),
      ),
    )
    assert.ok(
      report.samples.some((world) => worldKey(world.hands) !== original),
    )
  })

  it('enumerates a later position and retains a small information set', () => {
    const { replay, decision, memory, observation } = decisionAt(4, 'late')
    const report = sampleInformationSet({
      rating: 100,
      actorId: decision.actorId,
      memory,
      observation,
      gameId: replay.gameId,
      startTimeMs: replay.init.startTimeMs,
      budget: { ...BUDGET, samples: 8 },
    })
    assert.equal(report.status, 'ok')
    assert.equal(report.enumerationComplete, true)
    assert.ok(Number(report.compatibleDealCount) > 0)
    assert.equal(report.worlds.length, Number(report.compatibleDealCount))
    assert.equal(report.worldWeight, 1 / report.worlds.length)
    const checked = report.worlds
    for (const world of checked) {
      assert.equal(
        verifyWorld(
          world,
          decision.actorId,
          memory,
          observation.ownHand,
          replay.gameId,
          replay.init.startTimeMs,
        ),
        true,
      )
    }
  })

  it('returns inconclusive when the search budget is exhausted', () => {
    const { replay, decision, memory, observation } = decisionAt(4, 'late')
    const report = sampleInformationSet({
      rating: 100,
      actorId: decision.actorId,
      memory,
      observation,
      gameId: replay.gameId,
      startTimeMs: replay.init.startTimeMs,
      budget: { ...BUDGET, maxNodes: 1, maxMs: 1 },
    })
    assert.equal(report.status, 'inconclusive')
    assert.equal(report.enumerationComplete, false)
    assert.equal(report.worlds.length, 0)
    assert.equal(report.samples.length, 0)
  })

  it('reconstructs another seat without copying private events or exposing the hand', () => {
    const { replay, actorId, observation, memory } = openingMemory(3)
    const report = sampleInformationSet({
      rating: 100,
      actorId,
      memory,
      observation,
      gameId: replay.gameId,
      startTimeMs: replay.init.startTimeMs,
      budget: BUDGET,
    })
    const other = replay.init.seats.find((seat) => seat.playerId !== actorId)
    assert.ok(other)
    const rebuilt = reconstructSeatMemory(
      report.samples[0],
      other.playerId,
      actorId,
      memory,
    )
    const hidden = rebuilt.ownEvents[0].event
    if (hidden.kind !== 'initial_hand') throw new Error('expected hand')
    assert.equal(rebuilt.ownEvents.length, 1)
    assert.equal(
      JSON.stringify(observation).includes(hidden.cards.join(',')),
      false,
    )
  })

  it('matches an independent brute-force set on a tractable position', () => {
    const { replay, decision, memory, observation } = decisionAt(4, 'late')
    const domains = independentDomains(decision.actorId, memory)
    const report = sampleInformationSet({
      rating: 100,
      actorId: decision.actorId,
      memory,
      observation,
      gameId: replay.gameId,
      startTimeMs: replay.init.startTimeMs,
      budget: { ...BUDGET, samples: 8, maxMs: 20_000, maxNodes: 2_000_000 },
    })
    assert.equal(report.status, 'ok')
    assert.equal(report.enumerationComplete, true)
    const reference = bruteForce(
      decision.actorId,
      memory,
      observation,
      replay.gameId,
      replay.init.startTimeMs,
      domains,
    )
    const emitted = new Set(
      (report.worlds.length > 0 ? report.worlds : report.samples).map((world) =>
        worldKey(world.hands),
      ),
    )
    assert.deepEqual([...emitted].sort(), [...reference].sort())
  })

  it('rejects a deal that changes a public request result', () => {
    const { replay, decision, memory, observation } = decisionAt(4, 'early')
    const started = initializeGame(
      { gameId: replay.gameId, seats: replay.init.seats },
      { nowMs: replay.init.startTimeMs, randomWords: replay.init.randomWords },
    )
    if (!started.ok) throw new Error(started.error.code)
    const hands = Object.fromEntries(
      started.state.hands.map((hand) => [hand.playerId, [...hand.cards]]),
    )
    const starter =
      started.state.phase.kind === 'question'
        ? started.state.phase.activePlayerId
        : decision.actorId
    assert.equal(
      verifyWorld(
        { hands, starter },
        decision.actorId,
        memory,
        observation.ownHand,
        replay.gameId,
        replay.init.startTimeMs,
      ),
      true,
    )
    const request = memory.publicEvents.find(
      (entry) => entry.event.kind === 'request_resolved',
    )
    assert.ok(request && request.event.kind === 'request_resolved')
    if (request.event.kind !== 'request_resolved') throw new Error('request')
    const requestEvent = request.event
    const target = requestEvent.targetId
    const other = SEATS.find(
      (seat) =>
        seat.playerId !== target &&
        seat.playerId !== decision.actorId &&
        hands[seat.playerId]?.includes(requestEvent.cardId) === false,
    )
    assert.ok(other)
    const moved = requestEvent.cardId
    const targetHand = hands[target].filter((card) => card !== moved)
    const otherCard = hands[other.playerId][0]
    hands[target] = [...targetHand, otherCard]
    hands[other.playerId] = [
      ...hands[other.playerId].filter((card) => card !== otherCard),
      moved,
    ]
    assert.equal(
      verifyWorld(
        { hands, starter },
        decision.actorId,
        memory,
        observation.ownHand,
        replay.gameId,
        replay.init.startTimeMs,
      ),
      false,
    )
  })

  it('gives the same authorized key for equivalent hidden worlds', () => {
    const left = decisionAt(1, 'early')
    const right = decisionAt(1, 'early')
    const leftReport = sampleInformationSet({
      rating: 100,
      actorId: left.decision.actorId,
      memory: left.memory,
      observation: left.observation,
      gameId: left.replay.gameId,
      startTimeMs: left.replay.init.startTimeMs,
      budget: BUDGET,
    })
    const rightReport = sampleInformationSet({
      rating: 100,
      actorId: right.decision.actorId,
      memory: right.memory,
      observation: right.observation,
      gameId: right.replay.gameId,
      startTimeMs: right.replay.init.startTimeMs,
      budget: BUDGET,
    })
    assert.equal(leftReport.authorizedKey, rightReport.authorizedKey)
    assert.equal(
      leftReport.compatibleDealCount,
      rightReport.compatibleDealCount,
    )
  })
})

function independentDomains(
  actorId: string,
  memory: ReturnType<typeof decisionMemory>,
): number[][] {
  const actorSeat = SEATS.findIndex((seat) => seat.playerId === actorId)
  const initial = memory.ownEvents.find(
    (entry) => entry.event.kind === 'initial_hand',
  )
  if (!initial || initial.event.kind !== 'initial_hand') {
    throw new Error('missing hand')
  }
  const own = new Set(initial.event.cards)
  const domains = CARDS.map((card) =>
    own.has(card)
      ? [actorSeat]
      : [0, 1, 2, 3, 4, 5].filter((seat) => seat !== actorSeat),
  )
  const moved = new Set<string>()
  for (const entry of memory.publicEvents) {
    if (
      entry.event.kind !== 'request_resolved' ||
      moved.has(entry.event.cardId)
    ) {
      continue
    }
    const request = entry.event
    const card = CARDS.indexOf(request.cardId)
    const target = SEATS.findIndex((seat) => seat.playerId === request.targetId)
    if (entry.event.outcome === 'success') {
      domains[card] = [target]
      moved.add(entry.event.cardId)
    } else {
      domains[card] = domains[card].filter((seat) => seat !== target)
    }
  }
  return domains
}

function bruteForce(
  actorId: string,
  memory: ReturnType<typeof decisionMemory>,
  observation: ReturnType<typeof getPlayerObservation>,
  gameId: string,
  startTimeMs: number,
  domains: readonly (readonly number[])[],
): Set<string> {
  const unknown = domains.flatMap((domain, index) =>
    domain.length > 1 ? [index] : [],
  )
  if (unknown.length > 14) {
    throw new Error(`brute force refused ${unknown.length} unknown cards`)
  }
  const owners = domains.map((domain) => (domain.length === 1 ? domain[0] : -1))
  const counts = [0, 0, 0, 0, 0, 0]
  owners.forEach((seat) => {
    if (seat >= 0) counts[seat] += 1
  })
  const found = new Set<string>()
  const starter = memory.publicEvents[0].event
  if (starter.kind !== 'game_started') throw new Error('missing start')
  const search = (offset: number) => {
    if (offset === unknown.length) {
      if (counts.some((count) => count !== 9)) return
      const hands = Object.fromEntries(
        SEATS.map((seat) => [seat.playerId, [] as (typeof CARDS)[number][]]),
      )
      owners.forEach((seat, card) => {
        hands[SEATS[seat].playerId].push(CARDS[card])
      })
      if (
        verifyWorld(
          { hands, starter: starter.activePlayerId },
          actorId,
          memory,
          observation.ownHand,
          gameId,
          startTimeMs,
        )
      ) {
        found.add(worldKey(hands))
      }
      return
    }
    const card = unknown[offset]
    for (const seat of domains[card]) {
      if (counts[seat] >= 9) continue
      owners[card] = seat
      counts[seat] += 1
      search(offset + 1)
      counts[seat] -= 1
      owners[card] = -1
    }
  }
  search(0)
  return found
}
