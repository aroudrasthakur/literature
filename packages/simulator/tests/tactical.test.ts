import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  applyAction,
  getCurrentDeadline,
  getPlayerObservation,
  getPublicState,
} from '@literature/game-engine'
import { cardsInSet } from '@literature/game-engine/client'
import type { PlayerId } from '@literature/game-engine/client'
import { deriveTables } from '../src/record/tables.ts'
import { dealFingerprint } from '../src/record/split.ts'
import { loadTrainingExamples } from '../src/loader/training.ts'
import { branchGame, legalAlternatives } from '../src/scenarios/branch.ts'
import { compileConstraints } from '../src/scenarios/constraints.ts'
import {
  completePartialDeal,
  initializeAuthoredDeal,
} from '../src/scenarios/deal.ts'
import { projectPrivate, projectPublic } from '../src/record/project.ts'
import type { PolicyMemory } from '../src/agents/types.ts'
import { resolveConfig } from '../src/runner/config.ts'
import { collectVersions } from '../src/version.ts'
import {
  checkEstimateRow,
  estimateIdOf,
  sidecarBytes,
  TACTICAL_SCHEMA,
} from '../src/scenarios/sidecar.ts'
import {
  holdoutIsolationFailures,
  playHoldoutGame,
} from '../src/scenarios/holdout.ts'
import { ESTIMATOR_VERSION } from '../src/scenarios/stats.ts'
import { play, TEST_SEED } from './helpers.ts'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { generateDataset } from '../src/runner/generate.ts'

function sampleRow(
  overrides: Partial<ReturnType<typeof checkEstimateRow>> = {},
) {
  return checkEstimateRow({
    schemaVersion: TACTICAL_SCHEMA,
    estimateId: estimateIdOf({
      gameId: 'a'.repeat(32),
      decisionId: 'b'.repeat(32),
      candidate: { type: 'START_DECLARATION' },
      policyId: 'heuristic-balanced',
    }),
    gameId: 'a'.repeat(32),
    decisionId: 'b'.repeat(32),
    stepIndex: 4,
    actorId: 'A1',
    concept: 'possible_sacrifice',
    baseline: { type: 'REQUEST_CARD', cardId: 'S:2', targetId: 'B1' },
    candidate: { type: 'START_DECLARATION' },
    evaluationScope: 'declaration_plan_then_policy',
    conditioning: 'information_set',
    worlds: 4,
    worldWeight: 0.25,
    continuationPolicyId: 'heuristic-balanced',
    replicates: 4,
    meanDifference: 0.1,
    interval: [0.03, 0.17],
    conservativeInterval: [0.03, 0.17],
    truncatedPairs: 0,
    pairedFinished: 16,
    classification: 'supported',
    estimatorVersion: ESTIMATOR_VERSION,
    experimental: true,
    policyTarget: false,
    provenance: 'authored_deal',
    dealGroupId: 'c'.repeat(32),
    ...overrides,
  })
}

describe('assignment timeout memory', () => {
  it('compiles the timed-out declarer without inventing an assignment', () => {
    const deal = completePartialDeal({
      specified: { A1: [cardsInSet(1)[0]] },
      masterSeed: TEST_SEED,
      corpus: 'timeout-compile',
      index: 1,
      starter: 'A1',
    })
    const started = initializeAuthoredDeal({
      gameId: 'e'.repeat(32),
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
        event: { kind: 'initial_hand', cards: deal.hands.A1 },
      },
    ]
    const applyPlayer = (
      playerId: PlayerId,
      action: { type: 'START_DECLARATION' } | { type: 'SELECT_SET'; setId: 1 },
    ) => {
      const before = view
      const command = {
        actionId: 't',
        expectedPhaseId: state.phase.phaseId,
        actor: { kind: 'player' as const, playerId },
        action,
      }
      const result = applyAction(state, command, {
        nowMs: state.lastAcceptedAtMs,
        randomWords: [],
      })
      if (!result.ok) throw new Error(result.error.code)
      state = result.state
      view = getPublicState(state)
      const projected = projectPublic(before, view, state.lastAcceptedAtMs)
      publicEvents.push({
        eventIndex: projected.eventIndex,
        event: projected.event,
        cardCountChanges: projected.cardCountChanges,
      })
      const priv = projectPrivate(before, command)
      if (priv) {
        ownEvents.push({ afterEventIndex: state.revision, event: priv })
      }
    }
    applyPlayer('A1', { type: 'START_DECLARATION' })
    applyPlayer('A1', { type: 'SELECT_SET', setId: 1 })
    const deadline = getCurrentDeadline(state)
    if (!deadline) throw new Error('missing assignment deadline')
    const before = view
    const timed = applyAction(
      state,
      {
        actionId: 'timeout',
        expectedPhaseId: state.phase.phaseId,
        actor: { kind: 'system' },
        action: { type: 'TIMER_EXPIRED' },
      },
      { nowMs: deadline.expiresAtMs, randomWords: [] },
    )
    if (!timed.ok) throw new Error(timed.error.code)
    state = timed.state
    view = getPublicState(state)
    const projected = projectPublic(before, view, deadline.expiresAtMs)
    publicEvents.push({
      eventIndex: projected.eventIndex,
      event: projected.event,
      cardCountChanges: projected.cardCountChanges,
    })
    const memory = { publicEvents, ownEvents }
    const last = publicEvents.at(-1)?.event
    assert.equal(last?.kind, 'declaration_result')
    if (last?.kind === 'declaration_result') {
      assert.equal(last.outcome, 'assignment_timeout')
    }
    assert.equal(
      ownEvents.some((entry) => entry.event.kind === 'own_declaration'),
      false,
    )
    compileConstraints(
      'A1',
      memory,
      getPlayerObservation(state, 'A1', state.lastAcceptedAtMs),
    )
  })
})

describe('literature-tactical/1 sidecar', () => {
  it('accepts a complete experimental row and rejects policy-target leaks', () => {
    const row = sampleRow()
    assert.equal(row.schemaVersion, TACTICAL_SCHEMA)
    assert.throws(() => sampleRow({ policyTarget: true }))
    assert.throws(() =>
      sampleRow({
        classification: 'inconclusive',
        policyTarget: true,
        experimental: false,
      }),
    )
    assert.throws(() =>
      sampleRow({
        conditioning: 'actual_state',
        policyTarget: true,
        experimental: false,
      }),
    )
    assert.throws(() =>
      sampleRow({
        classification: 'ambiguous',
        policyTarget: true,
        experimental: false,
      }),
    )
    assert.throws(() =>
      sampleRow({
        provenance: 'authored_deal',
        policyTarget: true,
        experimental: false,
      }),
    )
    assert.throws(() =>
      sampleRow({
        interval: [0.03, 1.2],
      }),
    )
    const again = sampleRow()
    assert.equal(sidecarBytes([row]), sidecarBytes([again]))
  })
})

describe('tactical holdout isolation', () => {
  it('marks authored holdout games and keeps them out of training', async () => {
    const holdout = playHoldoutGame({ masterSeed: TEST_SEED, index: 0 })
    const tables = deriveTables(holdout.replay, 'salt')
    assert.equal(tables.games[0]?.split, 'tactical_holdout')
    const natural = play(0)
    const naturalTables = deriveTables(natural.replay, 'salt')
    assert.deepEqual(
      holdoutIsolationFailures(
        [holdout],
        [
          {
            fingerprint: holdout.fingerprint,
            dealGroupId: natural.replay.dealGroupId,
            split: naturalTables.games[0]?.split ?? 'train',
          },
        ],
      ),
      ['a holdout fingerprint appears in another split'],
    )
    const work = mkdtempSync(join(tmpdir(), 'literature-holdout-'))
    try {
      await generateDataset({
        masterSeed: TEST_SEED,
        config: resolveConfig({ corpus: 'test', games: 2, shards: 1 }),
        outDir: work,
        workers: 1,
      })
      const loaded = []
      for await (const example of loadTrainingExamples(work, {
        split: 'tactical_holdout',
      })) {
        loaded.push(example)
      }
      assert.equal(loaded.length, 0)
    } finally {
      rmSync(work, { recursive: true, force: true })
    }
  })

  it('keeps a branch on the parent deal group and holdout split', () => {
    const parent = playHoldoutGame({ masterSeed: TEST_SEED, index: 1 })
    assert.equal(parent.replay.seeds.corpus, 'tactical-holdout')
    assert.equal(
      deriveTables(parent.replay, 'other-salt').games[0]?.split,
      'tactical_holdout',
    )
    const stepIndex = parent.replay.steps.findIndex(
      (step) => step.command.actor.kind === 'player',
    )
    const alternatives = legalAlternatives(parent.replay, stepIndex)
    const original = parent.replay.steps[stepIndex]?.command.action
    const action =
      alternatives.find(
        (candidate) => JSON.stringify(candidate) !== JSON.stringify(original),
      ) ?? alternatives[0]
    assert.ok(action)
    const child = branchGame(
      {
        masterSeed: TEST_SEED,
        config: resolveConfig({ corpus: 'should-not-leak' }),
        gameIndex: 1,
        versions: collectVersions(),
      },
      parent.replay,
      stepIndex,
      action,
    )
    assert.equal(child.game.replay.seeds.corpus, 'tactical-holdout')
    assert.equal(child.game.replay.dealGroupId, parent.replay.dealGroupId)
    assert.equal(
      deriveTables(child.game.replay, 'other-salt').games[0]?.split,
      'tactical_holdout',
    )
    const natural = play(0)
    const naturalTables = deriveTables(natural.replay, 'salt')
    assert.deepEqual(
      holdoutIsolationFailures(
        [parent],
        [
          {
            fingerprint: dealFingerprint(
              naturalTables.labels[0].owners.map(Number),
            ),
            dealGroupId: natural.replay.dealGroupId,
            split: naturalTables.games[0]?.split ?? 'train',
          },
        ],
      ),
      [],
    )
  })
})

describe('holdout generation versions', () => {
  it('records generator versions on the holdout replay', () => {
    const holdout = playHoldoutGame({ masterSeed: TEST_SEED, index: 2 })
    assert.equal(
      holdout.replay.versions.generatorVersion,
      collectVersions().generatorVersion,
    )
  })
})
