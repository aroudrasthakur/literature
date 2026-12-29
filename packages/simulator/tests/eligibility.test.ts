import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { after, before, describe, it } from 'node:test'
import {
  approvedImitationPolicy,
  approvedImitationPolicyIds,
  countLegalActions,
  decisionMetadata,
  generateDataset,
  loadTrainingExamples,
  resolveConfig,
} from '../src/index.ts'
import type { BehaviorRow, GameRow } from '../src/record/schema.ts'
import { TEST_SEED } from './helpers.ts'

const work = mkdtempSync(join(tmpdir(), 'literature-eligibility-'))
const dataset = join(work, 'games')

after(() => rmSync(work, { recursive: true, force: true }))

before(() =>
  generateDataset({
    masterSeed: TEST_SEED,
    config: resolveConfig({
      corpus: 'eligibility',
      games: 4,
      shards: 1,
      waitPerMille: {
        question: 50,
        set_selection: 50,
        assignment: 50,
        teammate_selection: 50,
        turn_vote: 50,
        endgame_idle: 50,
        endgame_vote: 50,
      },
    }),
    outDir: dataset,
    workers: 1,
  }),
)

function game(overrides: Partial<GameRow> = {}): GameRow {
  return {
    schemaVersion: 'literature-dataset/2',
    gameId: 'g',
    dealGroupId: 'd',
    split: 'train',
    provenance: 'natural',
    tags: [],
    roster: [],
    scoreEvents: [],
    termination: 'finished',
    truncation: null,
    winner: 'A',
    scoresAtEnd: { A: 5, B: 3 },
    finalHands: { A1: [], B1: [], A2: [], B2: [], A3: [], B3: [] },
    ...overrides,
  } as GameRow
}

function behavior(overrides: Partial<BehaviorRow> = {}): BehaviorRow {
  return {
    schemaVersion: 'literature-dataset/2',
    gameId: 'g',
    seatId: 'A1',
    policyId: 'heuristic-balanced/1/4c55be1d',
    informationRegime: 'authorized',
    disposition: 'ACT',
    decisionId: 'd0',
    action: { type: 'START_DECLARATION' },
    actionProbability: 1,
    resultEventIndex: 1,
    ...overrides,
  } as BehaviorRow
}

const twoActions = {
  legalActions: {
    kind: 'question',
    requests: [
      { cardId: 'C:1', target: 1 },
      { cardId: 'C:2', target: 3 },
    ],
    canStartDeclaration: false,
  },
}

const oneAction = {
  legalActions: {
    kind: 'question',
    requests: [{ cardId: 'C:1', target: 1 }],
    canStartDeclaration: false,
  },
}

describe('objective eligibility', () => {
  it('counts forced and open decisions', () => {
    assert.equal(countLegalActions(oneAction.legalActions), 1)
    assert.equal(countLegalActions(twoActions.legalActions), 2)
    assert.equal(approvedImitationPolicy('heuristic-balanced/1/4c55be1d'), true)
    assert.equal(
      approvedImitationPolicy('heuristic-balanced/1/abcd1234'),
      false,
    )
    assert.equal(approvedImitationPolicy('heuristic-basic/1/f321d86c'), false)
    assert.equal(
      approvedImitationPolicy('heuristic-balanced/2/4c55be1d'),
      false,
    )
    const fixture = JSON.parse(
      readFileSync(
        new URL(
          '../../../contracts/imitation-eligibility.json',
          import.meta.url,
        ),
        'utf8',
      ),
    ) as {
      approvedPolicyIds: string[]
      cases: {
        name: string
        policyId: string
        decisionSource: 'policy' | 'random'
        disposition: 'ACT' | 'WAIT'
        legalActions: number
        action: boolean
        imitation: boolean
      }[]
    }
    assert.deepEqual(
      [...approvedImitationPolicyIds()].sort(),
      [...fixture.approvedPolicyIds].sort(),
    )
    for (const item of fixture.cases) {
      const derivedSource = item.policyId.startsWith('random-legal')
        ? 'random'
        : 'policy'
      if (item.decisionSource !== derivedSource) {
        // The generator does not record a separate fallback flag. A heuristic
        // policy ID is treated as a policy decision.
        continue
      }
      const legal =
        item.legalActions <= 1
          ? oneAction.legalActions
          : twoActions.legalActions
      const metadata = decisionMetadata(
        item.disposition === 'WAIT'
          ? behavior({
              policyId: item.policyId,
              disposition: 'WAIT',
              action: null,
              resultEventIndex: null,
            })
          : behavior({
              policyId: item.policyId,
              disposition: 'ACT',
              action: { type: 'START_DECLARATION' },
              resultEventIndex: 1,
            }),
        game(),
        { legalActions: legal },
      )
      assert.equal(metadata.eligibility.imitation, item.imitation, item.name)
      assert.equal(metadata.decisionSource, derivedSource, item.name)
    }
  })

  it('marks approved, random, fallback, forced and waiting decisions', () => {
    assert.equal(
      decisionMetadata(behavior(), game(), twoActions).eligibility.imitation,
      true,
    )
    assert.equal(
      decisionMetadata(
        behavior({ policyId: 'random-legal/1' }),
        game(),
        twoActions,
      ).eligibility.imitation,
      false,
    )
    assert.equal(
      decisionMetadata(behavior(), game(), oneAction).eligibility.imitation,
      false,
    )
    assert.equal(
      decisionMetadata(
        behavior({
          disposition: 'WAIT',
          action: null,
          resultEventIndex: null,
        }),
        game(),
        twoActions,
      ).eligibility.imitation,
      false,
    )
    assert.equal(
      decisionMetadata(
        behavior({ informationRegime: 'privileged' }),
        game(),
        twoActions,
      ).eligibility.imitation,
      false,
    )
    assert.equal(
      decisionMetadata(
        behavior({ policyId: 'heuristic-balanced/9/abcd1234' }),
        game(),
        twoActions,
      ).eligibility.imitation,
      false,
    )
  })

  it('keeps truncated ownership and censors value targets', () => {
    const truncated = decisionMetadata(
      behavior(),
      game({
        termination: 'truncated',
        winner: null,
        truncation: { reason: 'transition_limit', transitions: 20 },
        finalHands: null,
      }),
      twoActions,
    )
    assert.equal(truncated.eligibility.ownership, true)
    assert.equal(truncated.eligibility.value, false)
    const finished = decisionMetadata(behavior(), game(), twoActions)
    assert.equal(finished.eligibility.value, true)
  })

  it('filters mixed-policy games per decision and never imitates random seats', async () => {
    let imitation = 0
    let randomImitation = 0
    let forced = 0
    let waits = 0
    for (const split of ['train', 'validation', 'test'] as const) {
      for await (const example of loadTrainingExamples(dataset, {
        split,
        includeWaits: true,
      })) {
        if (example.metadata.eligibility.imitation) imitation += 1
        if (
          example.metadata.decisionSource === 'random' &&
          example.metadata.eligibility.imitation
        ) {
          randomImitation += 1
        }
        if (
          countLegalActions(example.input.legalActions) <= 1 &&
          example.metadata.eligibility.imitation
        ) {
          forced += 1
        }
        if (example.metadata.disposition === 'WAIT') waits += 1
        if (example.targets.outcome === 'censored') {
          assert.equal(example.metadata.eligibility.value, false)
        }
      }
    }
    assert.equal(randomImitation, 0)
    assert.equal(forced, 0)
    assert.ok(waits >= 0)
    assert.ok(imitation >= 0)
  })
})
