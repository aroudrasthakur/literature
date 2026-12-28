import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { cardsInSet } from '@literature/game-engine/client'
import {
  completePartialDeal,
  initializeAuthoredDeal,
} from '../src/scenarios/deal.ts'
import { evaluateCounterfactual } from '../src/scenarios/counterfactual.ts'
import { POLICIES } from '../src/runner/policies.ts'
import { SEATS } from '../src/runner/game.ts'
import { TEST_SEED } from './helpers.ts'
import {
  applyAction,
  getPlayerObservation,
  getPublicState,
} from '@literature/game-engine'
import { projectPublic } from '../src/record/project.ts'
import type { PolicyMemory } from '../src/agents/types.ts'

describe('restricted counterfactual evaluation', () => {
  it('refuses an ambiguous private history', () => {
    const set1 = cardsInSet(1)
    const deal = completePartialDeal({
      specified: {
        A1: [set1[0]],
        A2: [set1[1], set1[2], set1[3]],
        A3: [set1[4], set1[5]],
      },
      masterSeed: TEST_SEED,
      corpus: 'authored-sampler',
      index: 1,
      starter: 'A1',
    })
    const gameId = 'd'.repeat(32)
    const started = initializeAuthoredDeal({
      gameId,
      deal,
      nowMs: 1_000,
    })
    let state = started.state
    let view = getPublicState(state)
    const publicEvents: PolicyMemory['publicEvents'][number][] = [
      {
        eventIndex: 0,
        event: { kind: 'game_started', activePlayerId: 'A1' },
        cardCountChanges: [0, 0, 0, 0, 0, 0],
      },
    ]
    const ownEvents: PolicyMemory['ownEvents'][number][] = [
      {
        afterEventIndex: 0,
        event: { kind: 'initial_hand', cards: deal.hands.A2 },
      },
    ]
    const wrong = Object.fromEntries(
      set1.map((card) => {
        const owner = SEATS.find((seat) =>
          deal.hands[seat.playerId].includes(card),
        )
        return [card, owner?.playerId ?? 'A1']
      }),
    ) as Record<string, 'A1' | 'A2' | 'A3' | 'B1' | 'B2' | 'B3'>
    wrong[set1[1]] = 'A3'
    const actions = [
      {
        playerId: 'A1' as const,
        action: { type: 'START_DECLARATION' as const },
      },
      {
        playerId: 'A1' as const,
        action: { type: 'SELECT_SET' as const, setId: 1 as const },
      },
      {
        playerId: 'A1' as const,
        action: {
          type: 'SUBMIT_DECLARATION' as const,
          assignments: set1.map((cardId) => ({
            cardId,
            ownerId: wrong[cardId],
          })),
        },
      },
    ]
    for (const [index, step] of actions.entries()) {
      const before = view
      const result = applyAction(
        state,
        {
          actionId: `t${index}`,
          expectedPhaseId: state.phase.phaseId,
          actor: { kind: 'player', playerId: step.playerId },
          action: step.action,
        },
        { nowMs: state.lastAcceptedAtMs, randomWords: [] },
      )
      if (!result.ok) throw new Error(result.error.code)
      state = result.state
      view = getPublicState(state)
      const projected = projectPublic(before, view, state.lastAcceptedAtMs)
      publicEvents.push({
        eventIndex: projected.eventIndex,
        event: projected.event,
        cardCountChanges: projected.cardCountChanges,
      })
    }
    const observation = getPlayerObservation(
      state,
      'A2',
      state.lastAcceptedAtMs,
    )
    const report = evaluateCounterfactual({
      actorId: 'A2',
      memory: { publicEvents, ownEvents },
      ownHand: observation.ownHand,
      gameId,
      startTimeMs: 1_000,
      worlds: [{ hands: deal.hands, starter: 'A1' }],
      baseline: { type: 'START_DECLARATION' },
      candidates: [],
      policies: Object.fromEntries(
        SEATS.map((seat) => [seat.playerId, POLICIES['heuristic-balanced']]),
      ),
      policyId: POLICIES['heuristic-balanced'].id,
      budget: {
        masterSeed: TEST_SEED,
        corpus: 'pilot-55',
        replicates: 1,
        transitionLimit: 20,
        maxWorlds: 8,
      },
    })
    assert.equal(report.status, 'unsupported')
    assert.equal(report.samplingUncertainty, false)
  })
})
