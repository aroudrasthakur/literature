import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  applyAction,
  canonicalCardIds,
  getCurrentDeadline,
  getPlayerObservation,
  getPublicState,
} from '@literature/game-engine'
import type { GameState } from '@literature/game-engine'
import type { CardId, PlayerId, SetId } from '@literature/game-engine/client'
import { cardsInSet, SET_IDS } from '@literature/game-engine/client'
import type { AgentAction, PolicyMemory } from '../src/agents/types.ts'
import { projectPrivate, projectPublic } from '../src/record/project.ts'
import { SEATS } from '../src/runner/game.ts'
import { createStream } from '../src/rng/streams.ts'
import {
  completePartialDeal,
  initializeAuthoredDeal,
} from '../src/scenarios/deal.ts'
import {
  sampleInformationSet,
  seatMemoryFromWorld,
  verifyWorld,
} from '../src/scenarios/information.ts'
import { replayAuthorized } from '../src/scenarios/verify.ts'
import { decisionMemory, mineReplay } from '../src/scenarios/mining.ts'
import { play, TEST_SEED, walk } from './helpers.ts'

const CARDS = canonicalCardIds()

interface Fixture {
  readonly state: GameState
  readonly memory: PolicyMemory
  readonly observation: ReturnType<typeof getPlayerObservation>
  readonly actorId: PlayerId
  readonly hands: Readonly<Record<PlayerId, readonly CardId[]>>
  readonly starter: PlayerId
  readonly gameId: string
  readonly startTimeMs: number
}

function dealWith(
  specified: Partial<Record<PlayerId, readonly CardId[]>>,
  starter: PlayerId,
) {
  return completePartialDeal({
    specified,
    masterSeed: TEST_SEED,
    corpus: 'authored-sampler',
    index: 1,
    starter,
  })
}

function playFixture(
  hands: Readonly<Record<PlayerId, readonly CardId[]>>,
  starter: PlayerId,
  actorId: PlayerId,
  steps: readonly (
    | { readonly playerId: PlayerId; readonly action: AgentAction }
    | { readonly timer: true }
  )[],
): Fixture {
  const gameId = 'a'.repeat(32)
  const startTimeMs = 1_000
  const started = initializeAuthoredDeal({
    gameId,
    deal: { hands, starter },
    nowMs: startTimeMs,
  })
  let state = started.state
  let view = getPublicState(state)
  const publicEvents: PolicyMemory['publicEvents'][number][] = [
    {
      eventIndex: 0,
      event: { kind: 'game_started', activePlayerId: starter },
      cardCountChanges: [0, 0, 0, 0, 0, 0],
    },
  ]
  const ownEvents: PolicyMemory['ownEvents'][number][] = [
    {
      afterEventIndex: 0,
      event: {
        kind: 'initial_hand',
        cards: hands[actorId] ?? [],
      },
    },
  ]
  for (const [index, step] of steps.entries()) {
    const before = view
    const timer = 'timer' in step
    const deadline = getCurrentDeadline(state)
    const nowMs = timer
      ? (deadline?.expiresAtMs ?? state.lastAcceptedAtMs)
      : state.lastAcceptedAtMs
    const command = timer
      ? {
          actionId: `f${index}`,
          expectedPhaseId: state.phase.phaseId,
          actor: { kind: 'system' as const },
          action: { type: 'TIMER_EXPIRED' as const },
        }
      : {
          actionId: `f${index}`,
          expectedPhaseId: state.phase.phaseId,
          actor: { kind: 'player' as const, playerId: step.playerId },
          action: step.action,
        }
    const result = applyAction(state, command, {
      nowMs,
      randomWords: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    })
    if (!result.ok)
      throw new Error(`${result.error.code} at fixture step ${index}`)
    state = result.state
    view = getPublicState(state)
    const projected = projectPublic(before, view, nowMs)
    publicEvents.push({
      eventIndex: projected.eventIndex,
      event: projected.event,
      cardCountChanges: projected.cardCountChanges,
    })
    if (!timer) {
      const priv = projectPrivate(before, command)
      if (priv && step.playerId === actorId) {
        ownEvents.push({ afterEventIndex: state.revision, event: priv })
      }
    }
  }
  const observation = getPlayerObservation(
    state,
    actorId,
    state.lastAcceptedAtMs,
  )
  return {
    state,
    memory: { publicEvents, ownEvents },
    observation,
    actorId,
    hands,
    starter,
    gameId,
    startTimeMs,
  }
}

function trueWorld(fixture: Fixture) {
  return { hands: fixture.hands, starter: fixture.starter }
}

function declare(
  declarer: PlayerId,
  setId: SetId,
  owners: Readonly<Record<string, PlayerId>>,
): AgentAction {
  return {
    type: 'SUBMIT_DECLARATION',
    assignments: cardsInSet(setId).map((cardId) => ({
      cardId,
      ownerId: owners[cardId] ?? declarer,
    })),
  }
}

function ownersOf(
  hands: Readonly<Record<PlayerId, readonly CardId[]>>,
  setId: SetId,
): Record<string, PlayerId> {
  const owners: Record<string, PlayerId> = {}
  for (const card of cardsInSet(setId)) {
    const seat = SEATS.find((entry) => hands[entry.playerId]?.includes(card))
    if (!seat) throw new Error(`missing ${card}`)
    owners[card] = seat.playerId
  }
  return owners
}

function currentHands(state: GameState): Record<PlayerId, CardId[]> {
  return Object.fromEntries(
    state.hands.map((hand) => [hand.playerId, [...hand.cards]]),
  ) as Record<PlayerId, CardId[]>
}

function holderOf(
  hands: Readonly<Record<PlayerId, readonly CardId[]>>,
  cardId: CardId,
): PlayerId {
  const seat = SEATS.find((entry) => hands[entry.playerId]?.includes(cardId))
  if (!seat) throw new Error(`missing holder for ${cardId}`)
  return seat.playerId
}

function collectUntilUnknown(actorId: PlayerId, maxUnknown: number): Fixture {
  const witnesses = SET_IDS.map((setId) => cardsInSet(setId)[0])
  const counters = SET_IDS.map((setId) => cardsInSet(setId)[1])
  const deal = dealWith({ A1: witnesses, B1: counters }, 'A1')
  const steps: { playerId: PlayerId; action: AgentAction }[] = []
  const started = initializeAuthoredDeal({
    gameId: 'b'.repeat(32),
    deal,
    nowMs: 1_000,
  })
  let state = started.state
  while (steps.length < 120) {
    const fixture = playFixture(deal.hands, 'A1', actorId, steps)
    const domains = independentDomains(actorId, fixture.memory)
    const unknown = domains.filter((domain) => domain.length > 1).length
    if (
      unknown <= maxUnknown &&
      (fixture.state.phase.kind === 'question' ||
        fixture.state.phase.kind === 'endgame_idle')
    ) {
      const report = sampleInformationSet({
        rating: 100,
        actorId,
        memory: fixture.memory,
        observation: fixture.observation,
        gameId: fixture.gameId,
        startTimeMs: fixture.startTimeMs,
        budget: {
          samples: 4,
          masterSeed: TEST_SEED,
          corpus: 'authored-sampler',
          maxMs: 20_000,
          maxNodes: 2_000_000,
        },
      })
      if (
        report.status === 'ok' &&
        report.enumerationComplete &&
        report.worlds.length > 0 &&
        report.worlds.length <= 256
      ) {
        return fixture
      }
    }
    if (state.phase.kind === 'teammate_selection') {
      const outgoing = state.phase.outgoingPlayerId
      const selection = getPlayerObservation(
        state,
        outgoing,
        state.lastAcceptedAtMs,
      )
      if (selection.legalActions.kind !== 'teammate_selection') break
      steps.push({
        playerId: outgoing,
        action: {
          type: 'SELECT_TEAMMATE',
          teammateId: selection.legalActions.eligibleTeammateIds[0],
        },
      })
      const selected = applyAction(
        state,
        {
          actionId: `c${steps.length}`,
          expectedPhaseId: state.phase.phaseId,
          actor: { kind: 'player', playerId: outgoing },
          action: steps[steps.length - 1].action,
        },
        { nowMs: state.lastAcceptedAtMs, randomWords: [] },
      )
      if (!selected.ok) throw new Error(selected.error.code)
      state = selected.state
      continue
    }
    if (state.phase.kind !== 'question') break
    const actor = state.phase.activePlayerId
    const observation = getPlayerObservation(
      state,
      actor,
      state.lastAcceptedAtMs,
    )
    if (observation.legalActions.kind !== 'question') break
    const hands = currentHands(state)
    const moved = new Set(
      fixture.memory.publicEvents.flatMap((entry) =>
        entry.event.kind === 'request_resolved' &&
        entry.event.outcome === 'success'
          ? [entry.event.cardId]
          : [],
      ),
    )
    const unmovedTeammateCards = SEATS.filter(
      (seat) => seat.playerId[0] === 'A' && seat.playerId !== actorId,
    ).reduce(
      (sum, seat) =>
        sum +
        (hands[seat.playerId] ?? []).filter((card) => !moved.has(card)).length,
      0,
    )
    const success =
      unmovedTeammateCards > 0 && actor[0] === 'A'
        ? undefined
        : observation.legalActions.requests.find((request) => {
            const holder = holderOf(hands, request.cardId)
            return (
              holder === request.targetId &&
              holder !== actorId &&
              !moved.has(request.cardId)
            )
          })
    const chosen =
      success ??
      observation.legalActions.requests.find((request) => {
        const holder = holderOf(hands, request.cardId)
        return holder !== request.targetId && request.targetId === 'B1'
      }) ??
      observation.legalActions.requests.find((request) => {
        const holder = holderOf(hands, request.cardId)
        return holder !== request.targetId
      })
    if (!chosen) break
    steps.push({
      playerId: actor,
      action: {
        type: 'REQUEST_CARD',
        cardId: chosen.cardId,
        targetId: chosen.targetId,
      },
    })
    const result = applyAction(
      state,
      {
        actionId: `c${steps.length}`,
        expectedPhaseId: state.phase.phaseId,
        actor: { kind: 'player', playerId: actor },
        action: steps[steps.length - 1].action,
      },
      { nowMs: state.lastAcceptedAtMs, randomWords: [] },
    )
    if (!result.ok) throw new Error(result.error.code)
    state = result.state
  }
  throw new Error('Could not reach a tractable authored position')
}

function emptyOpponents(): {
  readonly deal: ReturnType<typeof dealWith>
  readonly steps: (
    | { readonly playerId: PlayerId; readonly action: AgentAction }
    | { readonly timer: true }
  )[]
} {
  const witnesses = SET_IDS.map((setId) => cardsInSet(setId)[0])
  const deal = dealWith({ A1: witnesses }, 'A1')
  const steps: (
    | { readonly playerId: PlayerId; readonly action: AgentAction }
    | { readonly timer: true }
  )[] = []
  const started = initializeAuthoredDeal({
    gameId: 'c'.repeat(32),
    deal,
    nowMs: 1_000,
  })
  let state = started.state
  while (steps.length < 90) {
    const view = getPublicState(state)
    const remainingB = view.players
      .filter((player) => player.teamId === 'B')
      .reduce((sum, player) => sum + player.cardCount, 0)
    if (remainingB === 0) return { deal, steps }
    if (state.phase.kind === 'teammate_selection') {
      const observation = getPlayerObservation(
        state,
        state.phase.outgoingPlayerId,
        state.lastAcceptedAtMs,
      )
      if (observation.legalActions.kind !== 'teammate_selection') {
        throw new Error('expected teammate selection')
      }
      const teammateId = observation.legalActions.eligibleTeammateIds[0]
      steps.push({
        playerId: state.phase.outgoingPlayerId,
        action: { type: 'SELECT_TEAMMATE', teammateId },
      })
    } else if (state.phase.kind === 'question') {
      const actor = state.phase.activePlayerId
      const observation = getPlayerObservation(
        state,
        actor,
        state.lastAcceptedAtMs,
      )
      if (observation.legalActions.kind !== 'question') {
        throw new Error('expected question')
      }
      const hands = currentHands(state)
      const takeB = observation.legalActions.requests.find((request) => {
        const holder = holderOf(hands, request.cardId)
        return holder === request.targetId && holder[0] === 'B'
      })
      const failToB = observation.legalActions.requests.find(
        (request) => request.targetId[0] === 'B',
      )
      const chosen = actor[0] === 'A' ? (takeB ?? failToB) : failToB
      if (!chosen) throw new Error('no request available while emptying team B')
      steps.push({
        playerId: actor,
        action: {
          type: 'REQUEST_CARD',
          cardId: chosen.cardId,
          targetId: chosen.targetId,
        },
      })
    } else {
      throw new Error(`unexpected phase ${state.phase.kind}`)
    }
    const last = steps[steps.length - 1]
    const timer = 'timer' in last
    const deadline = getCurrentDeadline(state)
    const result = applyAction(
      state,
      timer
        ? {
            actionId: `e${steps.length}`,
            expectedPhaseId: state.phase.phaseId,
            actor: { kind: 'system' },
            action: { type: 'TIMER_EXPIRED' },
          }
        : {
            actionId: `e${steps.length}`,
            expectedPhaseId: state.phase.phaseId,
            actor: { kind: 'player', playerId: last.playerId },
            action: last.action,
          },
      {
        nowMs: timer
          ? (deadline?.expiresAtMs ?? state.lastAcceptedAtMs)
          : state.lastAcceptedAtMs,
        randomWords: [0, 1, 2, 3, 4, 5, 6, 7],
      },
    )
    if (!result.ok) throw new Error(result.error.code)
    state = result.state
  }
  throw new Error('Team B was not emptied')
}

function worldKey(hands: Readonly<Record<string, readonly string[]>>) {
  return SEATS.map(
    (seat) =>
      `${seat.playerId}:${[...(hands[seat.playerId] ?? [])].sort().join(',')}`,
  ).join('|')
}

function independentDomains(
  actorId: string,
  memory: PolicyMemory,
  observation?: ReturnType<typeof getPlayerObservation>,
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
    if (request.outcome === 'success') {
      domains[card] = [target]
      moved.add(request.cardId)
    } else {
      domains[card] = domains[card].filter((seat) => seat !== target)
    }
  }
  if (observation) {
    const empty = new Set(
      observation.public.players
        .filter((player) => player.cardCount === 0)
        .map((player) =>
          SEATS.findIndex((seat) => seat.playerId === player.playerId),
        ),
    )
    const moved = new Set(
      memory.publicEvents.flatMap((entry) =>
        entry.event.kind === 'request_resolved' &&
        entry.event.outcome === 'success'
          ? [entry.event.cardId]
          : [],
      ),
    )
    const awarded = new Set(
      observation.public.awardedSets.flatMap((set) => cardsInSet(set.setId)),
    )
    domains.forEach((domain, card) => {
      if (moved.has(CARDS[card]) || awarded.has(CARDS[card])) return
      domains[card] = domain.filter((seat) => !empty.has(seat))
    })
  }
  return domains
}

function bruteForce(
  actorId: PlayerId,
  memory: PolicyMemory,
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
        SEATS.map((seat) => [seat.playerId, [] as CardId[]]),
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

const SET1 = cardsInSet(1)

describe('authored information-set fixtures', () => {
  it('accepts a correct declaration and reconstructs a determined assignment', () => {
    const deal = dealWith({ A1: SET1 }, 'A1')
    const fixture = playFixture(deal.hands, 'A1', 'A2', [
      { playerId: 'A1', action: { type: 'START_DECLARATION' } },
      { playerId: 'A1', action: { type: 'SELECT_SET', setId: 1 } },
      {
        playerId: 'A1',
        action: declare('A1', 1, ownersOf(deal.hands, 1)),
      },
    ])
    assert.equal(
      verifyWorld(
        trueWorld(fixture),
        'A2',
        fixture.memory,
        fixture.observation.ownHand,
        fixture.gameId,
        fixture.startTimeMs,
      ),
      true,
    )
    const rebuilt = seatMemoryFromWorld(
      trueWorld(fixture),
      'A1',
      'A2',
      fixture.memory,
      fixture.observation.ownHand,
      fixture.gameId,
      fixture.startTimeMs,
    )
    assert.ok(rebuilt)
    assert.equal(
      rebuilt.ownEvents.some((entry) => entry.event.kind === 'own_declaration'),
      true,
    )
    assert.equal(
      JSON.stringify(fixture.observation).includes('own_declaration'),
      false,
    )
  })

  it('keeps a wrong teammate assignment ambiguous for another seat', () => {
    const deal = dealWith(
      {
        A1: [SET1[0]],
        A2: [SET1[1], SET1[2], SET1[3]],
        A3: [SET1[4], SET1[5]],
      },
      'A1',
    )
    const wrong = ownersOf(deal.hands, 1)
    wrong[SET1[1]] = 'A3'
    const fixture = playFixture(deal.hands, 'A1', 'A2', [
      { playerId: 'A1', action: { type: 'START_DECLARATION' } },
      { playerId: 'A1', action: { type: 'SELECT_SET', setId: 1 } },
      { playerId: 'A1', action: declare('A1', 1, wrong) },
    ])
    const result = fixture.memory.publicEvents.at(-1)?.event
    assert.equal(result?.kind, 'declaration_result')
    if (result?.kind === 'declaration_result')
      assert.equal(result.outcome, 'incorrect')
    assert.equal(
      verifyWorld(
        trueWorld(fixture),
        'A2',
        fixture.memory,
        fixture.observation.ownHand,
        fixture.gameId,
        fixture.startTimeMs,
      ),
      true,
    )
    assert.equal(
      seatMemoryFromWorld(
        trueWorld(fixture),
        'A1',
        'A2',
        fixture.memory,
        fixture.observation.ownHand,
        fixture.gameId,
        fixture.startTimeMs,
      ),
      null,
    )
    const sampled = sampleInformationSet({
      rating: 100,
      actorId: 'A2',
      memory: fixture.memory,
      observation: fixture.observation,
      gameId: fixture.gameId,
      startTimeMs: fixture.startTimeMs,
      budget: {
        samples: 4,
        masterSeed: TEST_SEED,
        corpus: 'authored-sampler',
        maxMs: 20_000,
      },
    })
    if (sampled.status === 'ok') {
      assert.equal(sampled.privateHistory, 'ambiguous')
      assert.equal(sampled.continuationSupported, false)
    }
  })

  it('accepts an incorrect declaration caused by opponent ownership', () => {
    const deal = dealWith({ A1: SET1.slice(0, 5), B1: [SET1[5]] }, 'A1')
    const claimed = ownersOf(deal.hands, 1)
    claimed[SET1[5]] = 'A2'
    const fixture = playFixture(deal.hands, 'A1', 'B1', [
      { playerId: 'A1', action: { type: 'START_DECLARATION' } },
      { playerId: 'A1', action: { type: 'SELECT_SET', setId: 1 } },
      { playerId: 'A1', action: declare('A1', 1, claimed) },
    ])
    const result = fixture.memory.publicEvents.at(-1)?.event
    assert.equal(result?.kind, 'declaration_result')
    if (result?.kind === 'declaration_result')
      assert.equal(result.outcome, 'incorrect')
    assert.equal(
      verifyWorld(
        trueWorld(fixture),
        'B1',
        fixture.memory,
        fixture.observation.ownHand,
        fixture.gameId,
        fixture.startTimeMs,
      ),
      true,
    )
    assert.equal(
      seatMemoryFromWorld(
        trueWorld(fixture),
        'A1',
        'B1',
        fixture.memory,
        fixture.observation.ownHand,
        fixture.gameId,
        fixture.startTimeMs,
      ),
      null,
    )
  })

  it('accepts an assignment timeout without inventing a private assignment', () => {
    const deal = dealWith({ A1: [SET1[0]] }, 'A1')
    const fixture = playFixture(deal.hands, 'A1', 'B1', [
      { playerId: 'A1', action: { type: 'START_DECLARATION' } },
      { playerId: 'A1', action: { type: 'SELECT_SET', setId: 1 } },
      { timer: true },
    ])
    const result = fixture.memory.publicEvents.at(-1)?.event
    assert.equal(result?.kind, 'declaration_result')
    if (result?.kind === 'declaration_result') {
      assert.equal(result.outcome, 'assignment_timeout')
    }
    assert.equal(
      verifyWorld(
        trueWorld(fixture),
        'B1',
        fixture.memory,
        fixture.observation.ownHand,
        fixture.gameId,
        fixture.startTimeMs,
      ),
      true,
    )
    const rebuilt = seatMemoryFromWorld(
      trueWorld(fixture),
      'A1',
      'B1',
      fixture.memory,
      fixture.observation.ownHand,
      fixture.gameId,
      fixture.startTimeMs,
    )
    assert.ok(rebuilt)
    assert.equal(
      rebuilt.ownEvents.some((entry) => entry.event.kind === 'own_declaration'),
      false,
    )
  })

  it('treats unseen vote ballots as an ambiguous private history', () => {
    const deal = dealWith({}, 'A1')
    const fixture = playFixture(deal.hands, 'A1', 'A1', [
      { timer: true },
      { playerId: 'B1', action: { type: 'CAST_VOTE', candidateId: 'B1' } },
      { playerId: 'B2', action: { type: 'CAST_VOTE', candidateId: 'B1' } },
    ])
    assert.equal(
      fixture.memory.publicEvents.some(
        (entry) => entry.event.kind === 'vote_result',
      ),
      true,
    )
    assert.equal(
      verifyWorld(
        trueWorld(fixture),
        'A1',
        fixture.memory,
        fixture.observation.ownHand,
        fixture.gameId,
        fixture.startTimeMs,
      ),
      true,
    )
    assert.equal(
      seatMemoryFromWorld(
        trueWorld(fixture),
        'B1',
        'A1',
        fixture.memory,
        fixture.observation.ownHand,
        fixture.gameId,
        fixture.startTimeMs,
      ),
      null,
    )
  })

  it('accepts a public random vote outcome', () => {
    const deal = dealWith({}, 'A1')
    const fixture = playFixture(deal.hands, 'A1', 'A2', [
      { timer: true },
      { timer: true },
      { timer: true },
      { timer: true },
    ])
    const vote = fixture.memory.publicEvents.find(
      (entry) => entry.event.kind === 'vote_result',
    )
    assert.ok(vote && vote.event.kind === 'vote_result')
    assert.equal(vote.event.method, 'random')
    assert.equal(
      verifyWorld(
        trueWorld(fixture),
        'A2',
        fixture.memory,
        fixture.observation.ownHand,
        fixture.gameId,
        fixture.startTimeMs,
      ),
      true,
    )
  })

  it('records the actor private declaration assignment', () => {
    const deal = dealWith({ A1: SET1 }, 'A1')
    const fixture = playFixture(deal.hands, 'A1', 'A1', [
      { playerId: 'A1', action: { type: 'START_DECLARATION' } },
      { playerId: 'A1', action: { type: 'SELECT_SET', setId: 1 } },
      {
        playerId: 'A1',
        action: declare('A1', 1, ownersOf(deal.hands, 1)),
      },
    ])
    assert.equal(
      fixture.memory.ownEvents.some(
        (entry) => entry.event.kind === 'own_declaration',
      ),
      true,
    )
    assert.equal(
      verifyWorld(
        trueWorld(fixture),
        'A1',
        fixture.memory,
        fixture.observation.ownHand,
        fixture.gameId,
        fixture.startTimeMs,
      ),
      true,
    )
  })

  it('accepts an endgame declaration from a reconstructed history', () => {
    const emptied = emptyOpponents()
    const afterEmpty = playFixture(
      emptied.deal.hands,
      'A1',
      'A2',
      emptied.steps,
    )
    assert.equal(
      ['endgame_idle', 'endgame_vote', 'assignment', 'question'].includes(
        afterEmpty.state.phase.kind,
      ),
      true,
    )
    const initiator =
      afterEmpty.state.phase.kind === 'endgame_idle'
        ? (getPublicState(afterEmpty.state).players.find(
            (player) => player.teamId === 'A' && player.cardCount > 0,
          )?.playerId ?? 'A1')
        : 'A1'
    const observation = getPlayerObservation(
      afterEmpty.state,
      initiator,
      afterEmpty.state.lastAcceptedAtMs,
    )
    const setId =
      observation.legalActions.kind === 'endgame_idle'
        ? observation.legalActions.eligibleSetIds[0]
        : 1
    const steps = [
      ...emptied.steps,
      {
        playerId: initiator,
        action: { type: 'INITIATE_ENDGAME_VOTE' as const, setId },
      },
      { playerId: initiator, action: { type: 'VOLUNTEER' as const } },
    ]
    let cursor = playFixture(emptied.deal.hands, 'A1', 'A2', steps)
    while (cursor.state.phase.kind === 'endgame_vote') {
      const voter = getPublicState(cursor.state).players.find((player) => {
        if (player.teamId !== 'A' || player.cardCount === 0) return false
        const seen = getPlayerObservation(
          cursor.state,
          player.playerId,
          cursor.state.lastAcceptedAtMs,
        )
        return seen.legalActions.kind === 'voting' && seen.legalActions.canVote
      })
      if (!voter) break
      steps.push({
        playerId: voter.playerId,
        action: { type: 'CAST_VOTE', candidateId: initiator },
      })
      cursor = playFixture(emptied.deal.hands, 'A1', 'A2', steps)
    }
    const assigned = cursor
    const declarer =
      assigned.state.phase.kind === 'assignment'
        ? assigned.state.phase.declarerId
        : initiator
    const current = currentHands(assigned.state)
    const owners = ownersOf(current, setId)
    const fixture = playFixture(emptied.deal.hands, 'A1', 'A2', [
      ...steps,
      {
        playerId: declarer,
        action: declare(declarer, setId, owners),
      },
    ])
    const result = fixture.memory.publicEvents.at(-1)?.event
    assert.equal(result?.kind, 'declaration_result')
    assert.equal(
      verifyWorld(
        trueWorld(fixture),
        'A2',
        fixture.memory,
        fixture.observation.ownHand,
        fixture.gameId,
        fixture.startTimeMs,
      ),
      true,
    )
  })

  it('ignores clock fields without changing the decision state', () => {
    const deal = dealWith({ A1: SET1 }, 'A1')
    const fixture = playFixture(deal.hands, 'A1', 'A2', [
      { playerId: 'A1', action: { type: 'START_DECLARATION' } },
      { playerId: 'A1', action: { type: 'SELECT_SET', setId: 1 } },
      {
        playerId: 'A1',
        action: declare('A1', 1, ownersOf(deal.hands, 1)),
      },
    ])
    const shifted = {
      ...fixture.memory,
      publicEvents: fixture.memory.publicEvents.map((entry) => {
        if (
          entry.event.kind === 'selection_opened' ||
          entry.event.kind === 'assignment_started'
        ) {
          return {
            ...entry,
            event: {
              ...entry.event,
              expiresAtMs: entry.event.expiresAtMs + 5_000,
            },
          }
        }
        return entry
      }),
    }
    assert.equal(
      verifyWorld(
        trueWorld(fixture),
        'A2',
        shifted,
        fixture.observation.ownHand,
        fixture.gameId,
        fixture.startTimeMs,
      ),
      true,
    )
    const original = sampleInformationSet({
      rating: 100,
      actorId: 'A2',
      memory: fixture.memory,
      observation: fixture.observation,
      gameId: fixture.gameId,
      startTimeMs: fixture.startTimeMs,
      budget: {
        samples: 4,
        masterSeed: TEST_SEED,
        corpus: 'authored-sampler',
        maxMs: 20_000,
      },
    })
    const moved = sampleInformationSet({
      rating: 100,
      actorId: 'A2',
      memory: shifted,
      observation: fixture.observation,
      gameId: fixture.gameId,
      startTimeMs: fixture.startTimeMs,
      budget: {
        samples: 4,
        masterSeed: TEST_SEED,
        corpus: 'authored-sampler',
        maxMs: 20_000,
      },
    })
    assert.equal(original.authorizedKey, moved.authorizedKey)
    assert.equal(original.status, moved.status)
    assert.equal(original.compatibleDealCount, moved.compatibleDealCount)
    const left = replayAuthorized(
      trueWorld(fixture),
      'A2',
      fixture.memory,
      fixture.observation.ownHand,
      fixture.gameId,
      fixture.startTimeMs,
    )
    const right = replayAuthorized(
      trueWorld(fixture),
      'A2',
      shifted,
      fixture.observation.ownHand,
      fixture.gameId,
      fixture.startTimeMs,
    )
    assert.equal(left.ok, true)
    assert.equal(right.ok, true)
    assert.ok(left.state && right.state)
    assert.equal(left.state.phase.kind, right.state.phase.kind)
    assert.deepEqual(
      getPublicState(left.state).players.map((player) => player.cardCount),
      getPublicState(right.state).players.map((player) => player.cardCount),
    )
    const leftObs = getPlayerObservation(
      left.state,
      'A2',
      left.state.lastAcceptedAtMs,
    )
    const rightObs = getPlayerObservation(
      right.state,
      'A2',
      right.state.lastAcceptedAtMs,
    )
    assert.equal(leftObs.legalActions.kind, rightObs.legalActions.kind)
    assert.deepEqual([...leftObs.ownHand].sort(), [...rightObs.ownHand].sort())
  })
})

describe('uniform selection and extra enumeration', () => {
  it('selects the same worlds from a complete set for the same seed', () => {
    const { replay } = play(4, {
      rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }],
    })
    const mined = mineReplay(replay)
    const decision = mined[mined.length - 1]
    const memory = decisionMemory(replay, decision.stepIndex, decision.actorId)
    const walked = [...walk(replay)][decision.stepIndex]
    const observation = getPlayerObservation(
      walked.state,
      decision.actorId,
      replay.steps[decision.stepIndex].nowMs,
    )
    const complete = sampleInformationSet({
      rating: 100,
      actorId: decision.actorId,
      memory,
      observation,
      gameId: replay.gameId,
      startTimeMs: replay.init.startTimeMs,
      budget: {
        samples: 8,
        masterSeed: TEST_SEED,
        corpus: 'sampler',
      },
    })
    assert.equal(complete.status, 'ok')
    assert.equal(complete.enumerationComplete, true)
    const retained = new Set(
      complete.worlds.map((world) => worldKey(world.hands)),
    )
    const budget = {
      samples: 8,
      masterSeed: TEST_SEED,
      corpus: 'sampler',
      retainAllUpTo: 0,
    }
    const first = sampleInformationSet({
      rating: 100,
      actorId: decision.actorId,
      memory,
      observation,
      gameId: replay.gameId,
      startTimeMs: replay.init.startTimeMs,
      budget,
    })
    const second = sampleInformationSet({
      rating: 100,
      actorId: decision.actorId,
      memory,
      observation,
      gameId: replay.gameId,
      startTimeMs: replay.init.startTimeMs,
      budget,
    })
    assert.equal(first.worlds.length, 0)
    assert.equal(first.samples.length, 8)
    assert.deepEqual(
      first.samples.map((world) => worldKey(world.hands)),
      second.samples.map((world) => worldKey(world.hands)),
    )
    for (const world of first.samples) {
      assert.equal(retained.has(worldKey(world.hands)), true)
    }
    const stream = createStream({
      masterSeed: TEST_SEED,
      corpus: 'sampler',
      scope: 'game',
      index: 0,
      stream: 'deal',
    })
    let tick = 0
    const expected = Array.from({ length: 8 }, () => {
      const index = stream.source(++tick).int(complete.worlds.length)
      return worldKey(complete.worlds[index].hands)
    })
    assert.deepEqual(
      first.samples.map((world) => worldKey(world.hands)),
      expected,
    )
  })

  it('matches an independent brute-force set on an authored tractable position', () => {
    const fixture = collectUntilUnknown('A2', 12)
    const domains = independentDomains(
      'A2',
      fixture.memory,
      fixture.observation,
    )
    const report = sampleInformationSet({
      rating: 100,
      actorId: 'A2',
      memory: fixture.memory,
      observation: fixture.observation,
      gameId: fixture.gameId,
      startTimeMs: fixture.startTimeMs,
      budget: {
        samples: 8,
        masterSeed: TEST_SEED,
        corpus: 'authored-sampler',
        maxMs: 20_000,
        maxNodes: 2_000_000,
      },
    })
    assert.equal(report.status, 'ok')
    assert.equal(report.enumerationComplete, true)
    const reference = bruteForce(
      'A2',
      fixture.memory,
      fixture.observation,
      fixture.gameId,
      fixture.startTimeMs,
      domains,
    )
    const emitted = new Set(report.worlds.map((world) => worldKey(world.hands)))
    assert.deepEqual([...emitted].sort(), [...reference].sort())
    assert.ok(reference.size > 0)
  })

  it('matches an independent brute-force set on a second natural position', () => {
    const { replay } = play(4, {
      rosterMix: [{ weight: 1, seats: ['heuristic-cautious'] }],
    })
    const mined = mineReplay(replay)
    const decision = mined[mined.length - 1]
    const memory = decisionMemory(replay, decision.stepIndex, decision.actorId)
    const walked = [...walk(replay)][decision.stepIndex]
    const observation = getPlayerObservation(
      walked.state,
      decision.actorId,
      replay.steps[decision.stepIndex].nowMs,
    )
    const domains = independentDomains(decision.actorId, memory, observation)
    const unknown = domains.filter((domain) => domain.length > 1).length
    assert.ok(unknown <= 14)
    const report = sampleInformationSet({
      rating: 100,
      actorId: decision.actorId,
      memory,
      observation,
      gameId: replay.gameId,
      startTimeMs: replay.init.startTimeMs,
      budget: {
        samples: 8,
        masterSeed: TEST_SEED,
        corpus: 'sampler',
        maxMs: 20_000,
        maxNodes: 2_000_000,
      },
    })
    assert.equal(report.status, 'ok')
    const reference = bruteForce(
      decision.actorId,
      memory,
      observation,
      replay.gameId,
      replay.init.startTimeMs,
      domains,
    )
    const emitted = new Set(report.worlds.map((world) => worldKey(world.hands)))
    assert.deepEqual([...emitted].sort(), [...reference].sort())
  })
})
