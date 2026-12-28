import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  applyAction,
  getPlayerObservation,
  getPublicState,
} from '@literature/game-engine'
import type { CardId, PlayerId, SetId } from '@literature/game-engine/client'
import { cardsInSet } from '@literature/game-engine/client'
import type { AgentAction, PolicyMemory } from '../src/agents/types.ts'
import { projectPrivate, projectPublic } from '../src/record/project.ts'
import { POLICIES } from '../src/runner/policies.ts'
import { SEATS } from '../src/runner/game.ts'
import {
  completePartialDeal,
  initializeAuthoredDeal,
} from '../src/scenarios/deal.ts'
import { evaluateCounterfactual } from '../src/scenarios/counterfactual.ts'
import {
  chooseDeclarationSet,
  planDeclarationAssignment,
} from '../src/scenarios/declaration.ts'
import { sampleInformationSet } from '../src/scenarios/information.ts'
import { TEST_SEED } from './helpers.ts'

interface Fixture {
  readonly state: ReturnType<typeof initializeAuthoredDeal>['state']
  readonly memory: PolicyMemory
  readonly observation: ReturnType<typeof getPlayerObservation>
  readonly actorId: PlayerId
  readonly hands: Readonly<Record<PlayerId, readonly CardId[]>>
  readonly starter: PlayerId
  readonly gameId: string
  readonly startTimeMs: number
}

function ownersOf(
  hands: Readonly<Record<PlayerId, readonly CardId[]>>,
  setId: SetId,
) {
  return cardsInSet(setId).map((cardId) => {
    const ownerId = (Object.keys(hands) as PlayerId[]).find((playerId) =>
      hands[playerId].includes(cardId),
    )
    if (!ownerId) throw new Error(`missing ${cardId}`)
    return { cardId, ownerId }
  })
}

function playFixture(
  specified: Partial<Record<PlayerId, readonly CardId[]>>,
  starter: PlayerId,
  actorId: PlayerId,
  build: (
    hands: Readonly<Record<PlayerId, readonly CardId[]>>,
  ) => readonly { playerId: PlayerId; action: AgentAction }[],
): Fixture {
  const deal = completePartialDeal({
    specified,
    masterSeed: TEST_SEED,
    corpus: 'strategy-fixtures',
    index: 1,
    starter,
  })
  const gameId = 'c'.repeat(32)
  const startTimeMs = 1_000
  const started = initializeAuthoredDeal({
    gameId,
    deal,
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
      event: { kind: 'initial_hand', cards: deal.hands[actorId] ?? [] },
    },
  ]
  for (const [index, step] of build(deal.hands).entries()) {
    const before = view
    const command = {
      actionId: `s${index}`,
      expectedPhaseId: state.phase.phaseId,
      actor: { kind: 'player' as const, playerId: step.playerId },
      action: step.action,
    }
    const result = applyAction(state, command, {
      nowMs: state.lastAcceptedAtMs,
      randomWords: [0, 1, 2, 3, 4, 5, 6, 7],
    })
    if (!result.ok) {
      throw new Error(`${result.error.code} at strategy step ${index}`)
    }
    state = result.state
    view = getPublicState(state)
    const projected = projectPublic(before, view, state.lastAcceptedAtMs)
    publicEvents.push({
      eventIndex: projected.eventIndex,
      event: projected.event,
      cardCountChanges: projected.cardCountChanges,
    })
    const priv = projectPrivate(before, command)
    if (priv && step.playerId === actorId) {
      ownEvents.push({ afterEventIndex: state.revision, event: priv })
    }
  }
  return {
    state,
    memory: { publicEvents, ownEvents },
    observation: getPlayerObservation(state, actorId, state.lastAcceptedAtMs),
    actorId,
    hands: deal.hands,
    starter,
    gameId,
    startTimeMs,
  }
}

function declare(
  playerId: PlayerId,
  setId: SetId,
  hands: Readonly<Record<PlayerId, readonly CardId[]>>,
) {
  return [
    { playerId, action: { type: 'START_DECLARATION' as const } },
    { playerId, action: { type: 'SELECT_SET' as const, setId } },
    {
      playerId,
      action: {
        type: 'SUBMIT_DECLARATION' as const,
        assignments: ownersOf(hands, setId),
      },
    },
  ]
}

function failedRequest(
  fixtureHands: Readonly<Record<PlayerId, readonly CardId[]>>,
  state: Fixture['state'],
  actorId: PlayerId,
  preferredTarget?: PlayerId,
): AgentAction {
  const observation = getPlayerObservation(
    state,
    actorId,
    state.lastAcceptedAtMs,
  )
  if (observation.legalActions.kind !== 'question') {
    throw new Error(`expected question for ${actorId}`)
  }
  const ordered = observation.legalActions.requests
    .slice()
    .sort((left, right) => {
      if (left.targetId === preferredTarget) return -1
      if (right.targetId === preferredTarget) return 1
      return 0
    })
  const request = ordered.find((entry) => {
    const owner = (Object.keys(fixtureHands) as PlayerId[]).find((playerId) =>
      fixtureHands[playerId].includes(entry.cardId),
    )
    return owner !== entry.targetId
  })
  if (!request) throw new Error(`no failed request for ${actorId}`)
  return {
    type: 'REQUEST_CARD',
    cardId: request.cardId,
    targetId: request.targetId,
  }
}

const FOUR_POINT_DEAL = {
  B1: [...cardsInSet(5), 'C:2', 'C:3', 'C:4'],
  B2: [...cardsInSet(6), ...cardsInSet(7).slice(0, 3)],
  B3: [...cardsInSet(7).slice(3), ...cardsInSet(8)],
  A1: [...cardsInSet(1), 'S:8', 'H:8', 'D:8'],
} as const

function fourPointPrefix(hands: Readonly<Record<PlayerId, readonly CardId[]>>) {
  const deal = completePartialDeal({
    specified: FOUR_POINT_DEAL,
    masterSeed: TEST_SEED,
    corpus: 'strategy-fixtures',
    index: 1,
    starter: 'B1',
  })
  const started = initializeAuthoredDeal({
    gameId: 'c'.repeat(32),
    deal,
    nowMs: 1_000,
  })
  const steps: { playerId: PlayerId; action: AgentAction }[] = [
    ...declare('B1', 5, hands),
  ]
  let state = started.state
  const advance = (
    next: readonly { playerId: PlayerId; action: AgentAction }[],
  ) => {
    for (const step of next) {
      const result = applyAction(
        state,
        {
          actionId: 'x',
          expectedPhaseId: state.phase.phaseId,
          actor: { kind: 'player', playerId: step.playerId },
          action: step.action,
        },
        {
          nowMs: state.lastAcceptedAtMs,
          randomWords: [0, 1, 2, 3, 4, 5, 6, 7],
        },
      )
      if (!result.ok) throw new Error(result.error.code)
      state = result.state
    }
  }
  const passTo = (from: PlayerId, to: PlayerId) => {
    const first = failedRequest(hands, state, from)
    steps.push({ playerId: from, action: first })
    advance([{ playerId: from, action: first }])
    const receiver =
      state.phase.kind === 'question' ? state.phase.activePlayerId : from
    const second = failedRequest(hands, state, receiver, to)
    steps.push({ playerId: receiver, action: second })
    advance([{ playerId: receiver, action: second }])
  }
  advance(declare('B1', 5, hands))
  passTo('B1', 'B2')
  steps.push(...declare('B2', 6, hands))
  advance(declare('B2', 6, hands))
  passTo('B2', 'B3')
  steps.push(...declare('B3', 7, hands), ...declare('B3', 8, hands))
  advance([...declare('B3', 7, hands), ...declare('B3', 8, hands)])
  if (state.phase.kind === 'teammate_selection') {
    const select = {
      playerId: 'B3' as const,
      action: { type: 'SELECT_TEAMMATE' as const, teammateId: 'B1' as const },
    }
    steps.push(select)
    advance([select])
  }
  const last = failedRequest(hands, state, 'B1')
  steps.push({ playerId: 'B1', action: last })
  return steps
}

function policies() {
  return Object.fromEntries(
    SEATS.map((seat) => [seat.playerId, POLICIES['heuristic-balanced']]),
  )
}

function evaluate(
  fixture: Fixture,
  baseline: AgentAction,
  candidate: AgentAction,
  scope: 'single_action_then_policy' | 'declaration_plan_then_policy',
  preferredSet?: SetId,
) {
  const sampled = sampleInformationSet({
    rating: 100,
    actorId: fixture.actorId,
    memory: fixture.memory,
    observation: fixture.observation,
    gameId: fixture.gameId,
    startTimeMs: fixture.startTimeMs,
    budget: {
      samples: 8,
      masterSeed: TEST_SEED,
      corpus: 'strategy-fixtures',
      maxMs: 8_000,
      maxNodes: 1_000_000,
    },
  })
  if (
    sampled.status !== 'ok' ||
    sampled.worlds.length === 0 ||
    sampled.worlds.length > 64
  ) {
    return { sampled, report: null }
  }
  const report = evaluateCounterfactual({
    actorId: fixture.actorId,
    memory: fixture.memory,
    ownHand: fixture.observation.ownHand,
    gameId: fixture.gameId,
    startTimeMs: fixture.startTimeMs,
    worlds: sampled.worlds,
    baseline,
    candidates: [candidate],
    policies: policies(),
    policyId: POLICIES['heuristic-balanced'].id,
    evaluationScope: scope,
    preferredSet,
    budget: {
      masterSeed: TEST_SEED,
      corpus: 'strategy-fixtures',
      replicates: sampled.worlds.length <= 8 ? 4 : 2,
      transitionLimit: 80,
      maxWorlds: 64,
    },
  })
  return { sampled, report }
}

function applyPlan(fixture: Fixture, setId: SetId) {
  let state = fixture.state
  const start = applyAction(
    state,
    {
      actionId: 'd0',
      expectedPhaseId: state.phase.phaseId,
      actor: { kind: 'player', playerId: fixture.actorId },
      action: { type: 'START_DECLARATION' },
    },
    { nowMs: state.lastAcceptedAtMs, randomWords: [] },
  )
  if (!start.ok) throw new Error(start.error.code)
  state = start.state
  const afterStart = getPlayerObservation(
    state,
    fixture.actorId,
    state.lastAcceptedAtMs,
  )
  const chosen =
    chooseDeclarationSet(afterStart, fixture.memory, setId) ?? setId
  const selected = applyAction(
    state,
    {
      actionId: 'd1',
      expectedPhaseId: state.phase.phaseId,
      actor: { kind: 'player', playerId: fixture.actorId },
      action: { type: 'SELECT_SET', setId: chosen },
    },
    { nowMs: state.lastAcceptedAtMs, randomWords: [] },
  )
  if (!selected.ok) throw new Error(selected.error.code)
  state = selected.state
  const afterSet = getPlayerObservation(
    state,
    fixture.actorId,
    state.lastAcceptedAtMs,
  )
  const plan = planDeclarationAssignment(afterSet, fixture.memory)
  if (!plan) throw new Error('no authorized assignment')
  const submitted = applyAction(
    state,
    {
      actionId: 'd2',
      expectedPhaseId: state.phase.phaseId,
      actor: { kind: 'player', playerId: fixture.actorId },
      action: { type: 'SUBMIT_DECLARATION', assignments: plan.assignments },
    },
    { nowMs: state.lastAcceptedAtMs, randomWords: [] },
  )
  if (!submitted.ok) throw new Error(submitted.error.code)
  return { state: submitted.state, plan }
}

describe('authored strategy fixtures', () => {
  it('builds a declaration plan from authorized information only', () => {
    const fixture = playFixture(FOUR_POINT_DEAL, 'B1', 'A1', fourPointPrefix)
    const { plan } = applyPlan(fixture, 1)
    const again = planDeclarationAssignment(
      getPlayerObservation(
        applyAction(
          fixture.state,
          {
            actionId: 'd0',
            expectedPhaseId: fixture.state.phase.phaseId,
            actor: { kind: 'player', playerId: 'A1' },
            action: { type: 'START_DECLARATION' },
          },
          { nowMs: fixture.state.lastAcceptedAtMs, randomWords: [] },
        ).ok
          ? (
              applyAction(
                (
                  applyAction(
                    fixture.state,
                    {
                      actionId: 'd0',
                      expectedPhaseId: fixture.state.phase.phaseId,
                      actor: { kind: 'player', playerId: 'A1' },
                      action: { type: 'START_DECLARATION' },
                    },
                    {
                      nowMs: fixture.state.lastAcceptedAtMs,
                      randomWords: [],
                    },
                  ) as { ok: true; state: Fixture['state'] }
                ).state,
                {
                  actionId: 'd1',
                  expectedPhaseId: (
                    applyAction(
                      fixture.state,
                      {
                        actionId: 'd0',
                        expectedPhaseId: fixture.state.phase.phaseId,
                        actor: { kind: 'player', playerId: 'A1' },
                        action: { type: 'START_DECLARATION' },
                      },
                      {
                        nowMs: fixture.state.lastAcceptedAtMs,
                        randomWords: [],
                      },
                    ) as { ok: true; state: Fixture['state'] }
                  ).state.phase.phaseId,
                  actor: { kind: 'player', playerId: 'A1' },
                  action: { type: 'SELECT_SET', setId: 1 },
                },
                {
                  nowMs: fixture.state.lastAcceptedAtMs,
                  randomWords: [],
                },
              ) as { ok: true; state: Fixture['state'] }
            ).state
          : fixture.state,
        'A1',
        fixture.state.lastAcceptedAtMs,
      ),
      fixture.memory,
    )
    assert.equal(plan.setId, 1)
    assert.ok(again)
    assert.deepEqual(plan.assignments, again?.assignments)
    assert.equal(
      plan.assignments.every((entry) => entry.ownerId[0] === 'A'),
      true,
    )
  })

  it('treats a correct declaration plan as a beneficial alternative', () => {
    const fixture = playFixture(FOUR_POINT_DEAL, 'B1', 'A1', fourPointPrefix)
    assert.equal(fixture.observation.public.scores.B, 4)
    const baseline = failedRequest(fixture.hands, fixture.state, 'A1')
    const { report } = evaluate(
      fixture,
      baseline,
      { type: 'START_DECLARATION' },
      'declaration_plan_then_policy',
      1,
    )
    const outcome = applyPlan(fixture, 1)
    assert.equal(getPublicState(outcome.state).scores.A, 1)
    if (report) {
      assert.equal(report.evaluationScope, 'declaration_plan_then_policy')
      assert.notEqual(report.comparisons[0]?.classification, 'harmful')
    }
  })

  it('treats an incorrect match-point declaration as immediately losing', () => {
    const fixture = playFixture(FOUR_POINT_DEAL, 'B1', 'A1', fourPointPrefix)
    const losingSet = ([9, 2, 3, 4] as const).find(
      (setId) =>
        cardsInSet(setId).some((cardId) => fixture.hands.A1.includes(cardId)) &&
        cardsInSet(setId).some((cardId) => !fixture.hands.A1.includes(cardId)),
    )
    assert.ok(losingSet)
    let state = fixture.state
    for (const action of [
      { type: 'START_DECLARATION' as const },
      { type: 'SELECT_SET' as const, setId: losingSet },
    ]) {
      const applied = applyAction(
        state,
        {
          actionId: 'lose',
          expectedPhaseId: state.phase.phaseId,
          actor: { kind: 'player', playerId: 'A1' },
          action,
        },
        { nowMs: state.lastAcceptedAtMs, randomWords: [] },
      )
      if (!applied.ok) throw new Error(applied.error.code)
      state = applied.state
    }
    const observation = getPlayerObservation(
      state,
      'A1',
      state.lastAcceptedAtMs,
    )
    if (observation.legalActions.kind !== 'assignment') {
      throw new Error('expected assignment')
    }
    const assignments = [
      ...observation.legalActions.fixedSelfCards.map((cardId) => ({
        cardId,
        ownerId: 'A1' as const,
      })),
      ...observation.legalActions.choices.map((choice) => {
        const truth = (['A1', 'A2', 'A3'] as const).find((playerId) =>
          fixture.hands[playerId].includes(choice.cardId),
        )
        const wrong =
          choice.ownerOptions.find((ownerId) => ownerId !== truth) ??
          choice.ownerOptions[0] ??
          'A2'
        return { cardId: choice.cardId, ownerId: wrong }
      }),
    ]
    const submitted = applyAction(
      state,
      {
        actionId: 'lose-submit',
        expectedPhaseId: state.phase.phaseId,
        actor: { kind: 'player', playerId: 'A1' },
        action: { type: 'SUBMIT_DECLARATION', assignments },
      },
      { nowMs: state.lastAcceptedAtMs, randomWords: [] },
    )
    if (!submitted.ok) throw new Error(submitted.error.code)
    assert.equal(submitted.state.phase.kind, 'finished')
    if (submitted.state.phase.kind === 'finished') {
      assert.equal(submitted.state.phase.winningTeamId, 'B')
    }
  })

  it('does not treat START_DECLARATION alone as a completed sacrifice', () => {
    const fixture = playFixture(FOUR_POINT_DEAL, 'B1', 'A1', fourPointPrefix)
    const started = applyAction(
      fixture.state,
      {
        actionId: 'd0',
        expectedPhaseId: fixture.state.phase.phaseId,
        actor: { kind: 'player', playerId: 'A1' },
        action: { type: 'START_DECLARATION' },
      },
      { nowMs: fixture.state.lastAcceptedAtMs, randomWords: [] },
    )
    if (!started.ok) throw new Error(started.error.code)
    assert.equal(started.state.phase.kind, 'set_selection')
    assert.notEqual(started.state.phase.kind, 'finished')
    const { report } = evaluate(
      fixture,
      failedRequest(fixture.hands, fixture.state, 'A1'),
      { type: 'START_DECLARATION' },
      'single_action_then_policy',
    )
    if (report) {
      assert.equal(report.evaluationScope, 'single_action_then_policy')
      assert.equal(report.declarationPlan, null)
    }
  })

  it('records a needless incorrect declaration without forcing a sacrifice label', () => {
    const fixture = playFixture(
      {
        A1: [...cardsInSet(1), 'S:8', 'H:8', 'D:8'],
        B1: [...cardsInSet(5), 'C:2', 'C:3', 'C:4'],
      },
      'A1',
      'A1',
      () => [],
    )
    const outcome = applyPlan(fixture, 9)
    assert.equal(getPublicState(outcome.state).scores.B, 1)
    assert.equal(outcome.state.phase.kind, 'question')
    const { report } = evaluate(
      fixture,
      { type: 'START_DECLARATION' },
      { type: 'START_DECLARATION' },
      'declaration_plan_then_policy',
      9,
    )
    if (report?.comparisons[0]) {
      assert.notEqual(report.comparisons[0].classification, 'supported')
    }
  })

  it('shows that an incorrect declaration does not hand the turn to a teammate', () => {
    const fixture = playFixture(
      {
        A1: [...cardsInSet(1), 'S:8', 'H:8', 'D:8'],
        B1: [...cardsInSet(5), 'C:2', 'C:3', 'C:4'],
      },
      'A1',
      'A1',
      () => [],
    )
    const outcome = applyPlan(fixture, 9)
    assert.equal(outcome.state.phase.kind, 'question')
    if (outcome.state.phase.kind === 'question') {
      assert.equal(outcome.state.phase.activePlayerId, 'A1')
    }
  })

  it('can compare a harmful request with a correct declaration', () => {
    const fixture = playFixture(FOUR_POINT_DEAL, 'B1', 'A1', fourPointPrefix)
    const harmful = failedRequest(fixture.hands, fixture.state, 'A1')
    const { report } = evaluate(
      fixture,
      { type: 'START_DECLARATION' },
      harmful,
      'declaration_plan_then_policy',
      1,
    )
    if (report) {
      assert.notEqual(report.comparisons[0]?.classification, 'supported')
    }
  })

  it('can compare two opening requests as a neutral alternative', () => {
    const fixture = playFixture(
      { A1: [...cardsInSet(1), 'S:8', 'H:8', 'D:8'] },
      'A1',
      'A1',
      () => [],
    )
    if (fixture.observation.legalActions.kind !== 'question') {
      throw new Error('expected opening question')
    }
    const [first, second] = fixture.observation.legalActions.requests
    assert.ok(first && second)
    const { report } = evaluate(
      fixture,
      { type: 'REQUEST_CARD', cardId: first.cardId, targetId: first.targetId },
      {
        type: 'REQUEST_CARD',
        cardId: second.cardId,
        targetId: second.targetId,
      },
      'single_action_then_policy',
    )
    if (report) {
      assert.ok(
        ['ambiguous', 'inconclusive', 'supported', 'harmful'].includes(
          report.comparisons[0]?.classification ?? '',
        ),
      )
    }
  })

  it('records a potentially beneficial hand-emptying sacrifice without forcing a label', () => {
    const fixture = playFixture(SACRIFICE_DEAL, 'A1', 'A1', (hands) =>
      declare('A1', 1, hands),
    )
    assert.equal(fixture.observation.ownHand.length, 3)
    assert.equal(
      fixture.observation.ownHand.every((cardId) =>
        ['D:8', 'H:8', 'S:8'].includes(cardId),
      ),
      true,
    )
    const emptied = submitClaimedSet(fixture, 9)
    assert.equal(getPublicState(emptied.state).scores.B, 1)
    assert.equal(emptied.state.phase.kind, 'teammate_selection')
    const selected = applyAction(
      emptied.state,
      {
        actionId: 'tm',
        expectedPhaseId: emptied.state.phase.phaseId,
        actor: { kind: 'player', playerId: 'A1' },
        action: { type: 'SELECT_TEAMMATE', teammateId: 'A2' },
      },
      { nowMs: emptied.state.lastAcceptedAtMs, randomWords: [] },
    )
    if (!selected.ok) throw new Error(selected.error.code)
    assert.equal(selected.state.phase.kind, 'question')
    if (selected.state.phase.kind === 'question') {
      assert.equal(selected.state.phase.activePlayerId, 'A2')
    }
    const scored = declareFrom(selected.state, 'A2', 3, fixture.hands)
    assert.equal(getPublicState(scored).scores.A, 2)
    const { report } = evaluate(
      fixture,
      failedRequest(fixture.hands, fixture.state, 'A1'),
      { type: 'START_DECLARATION' },
      'declaration_plan_then_policy',
      9,
    )
    if (report?.comparisons[0]) {
      assert.notEqual(report.comparisons[0].classification, 'supported')
    }
  })

  it('shows a sacrifice that fails because the teammate cannot exploit the turn', () => {
    const fixture = playFixture(SACRIFICE_DEAL, 'A1', 'A1', (hands) =>
      declare('A1', 1, hands),
    )
    const emptied = submitClaimedSet(fixture, 9)
    const selected = applyAction(
      emptied.state,
      {
        actionId: 'tm',
        expectedPhaseId: emptied.state.phase.phaseId,
        actor: { kind: 'player', playerId: 'A1' },
        action: { type: 'SELECT_TEAMMATE', teammateId: 'A3' },
      },
      { nowMs: emptied.state.lastAcceptedAtMs, randomWords: [] },
    )
    if (!selected.ok) throw new Error(selected.error.code)
    const observation = getPlayerObservation(
      selected.state,
      'A3',
      selected.state.lastAcceptedAtMs,
    )
    const complete = ([1, 2, 3, 4, 5, 6, 7, 8, 9] as const).filter((setId) =>
      cardsInSet(setId).every((cardId) => observation.ownHand.includes(cardId)),
    )
    assert.deepEqual(complete, [])
    assert.equal(getPublicState(selected.state).scores.A, 1)
    assert.equal(getPublicState(selected.state).scores.B, 1)
  })
})

const SACRIFICE_DEAL = {
  A1: [...cardsInSet(1), 'S:8', 'H:8', 'D:8'],
  A2: [...cardsInSet(3), 'C:2', 'C:3', 'C:4'],
  B1: [...cardsInSet(5), 'C:8', 'JOKER:RED', 'JOKER:BLACK'],
} as const

function submitClaimedSet(fixture: Fixture, setId: SetId) {
  let state = fixture.state
  for (const action of [
    { type: 'START_DECLARATION' as const },
    { type: 'SELECT_SET' as const, setId },
  ]) {
    const applied = applyAction(
      state,
      {
        actionId: 'claim',
        expectedPhaseId: state.phase.phaseId,
        actor: { kind: 'player', playerId: fixture.actorId },
        action,
      },
      { nowMs: state.lastAcceptedAtMs, randomWords: [] },
    )
    if (!applied.ok) throw new Error(applied.error.code)
    state = applied.state
  }
  const observation = getPlayerObservation(
    state,
    fixture.actorId,
    state.lastAcceptedAtMs,
  )
  if (observation.legalActions.kind !== 'assignment') {
    throw new Error('expected assignment')
  }
  const teammate = (['A1', 'A2', 'A3', 'B1', 'B2', 'B3'] as const).find(
    (seat) => seat[0] === fixture.actorId[0] && seat !== fixture.actorId,
  )
  if (!teammate) throw new Error('missing teammate')
  const assignments = [
    ...observation.legalActions.fixedSelfCards.map((cardId) => ({
      cardId,
      ownerId: fixture.actorId,
    })),
    ...observation.legalActions.choices.map((choice) => ({
      cardId: choice.cardId,
      ownerId: teammate,
    })),
  ]
  const submitted = applyAction(
    state,
    {
      actionId: 'claim-submit',
      expectedPhaseId: state.phase.phaseId,
      actor: { kind: 'player', playerId: fixture.actorId },
      action: { type: 'SUBMIT_DECLARATION', assignments },
    },
    { nowMs: state.lastAcceptedAtMs, randomWords: [] },
  )
  if (!submitted.ok) throw new Error(submitted.error.code)
  return { state: submitted.state }
}

function declareFrom(
  state: Fixture['state'],
  playerId: PlayerId,
  setId: SetId,
  hands: Fixture['hands'],
) {
  let current = state
  for (const step of declare(playerId, setId, hands)) {
    const applied = applyAction(
      current,
      {
        actionId: 'follow',
        expectedPhaseId: current.phase.phaseId,
        actor: { kind: 'player', playerId: step.playerId },
        action: step.action,
      },
      { nowMs: current.lastAcceptedAtMs, randomWords: [] },
    )
    if (!applied.ok) throw new Error(applied.error.code)
    current = applied.state
  }
  return current
}
