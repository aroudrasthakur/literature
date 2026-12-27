import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { DEFAULT_MEMORY } from '../src/memory/config.ts'
import { privateEvidence, publicEvidence } from '../src/memory/evidence.ts'
import { applyBatch, emptyMemory, snapshotOf } from '../src/memory/store.ts'
import type { MemoryBatch, ObservationFacts } from '../src/memory/types.ts'

const FACTS: ObservationFacts = {
  self: 0,
  hand: ['S:2'],
  cardCounts: [9, 9, 9, 9, 9, 9],
  awardedSets: [],
  scores: { A: 0, B: 0 },
  lockedSet: null,
}

const never = () => 0xffff_ffff
const always = () => 0

function started(rating: number) {
  return applyBatch(
    emptyMemory('symbolic-v1/test', rating),
    {
      revision: 0,
      publicEvent: publicEvidence(
        0,
        { kind: 'game_started', activePlayerId: 'A1' },
        [0, 0, 0, 0, 0, 0],
        0,
      ),
      privateEvents: [
        privateEvidence(0, 0, { kind: 'initial_hand', cards: ['S:2'] }, 0),
      ],
    },
    FACTS,
    never,
    DEFAULT_MEMORY,
    'A1',
  )
}

function request(revision: number, requestCount: number): MemoryBatch {
  return {
    revision,
    publicEvent: publicEvidence(
      revision,
      {
        kind: 'request_resolved',
        requesterId: 'A1',
        targetId: 'B1',
        cardId: 'S:3',
        outcome: 'failure',
      },
      [0, 0, 0, 0, 0, 0],
      requestCount,
    ),
    privateEvents: [],
  }
}

describe('seat memory store', () => {
  it('starts empty and admits the opening batch', () => {
    const empty = emptyMemory('symbolic-v1/test', 100)
    assert.equal(empty.entries.length, 0)
    const state = started(100)
    assert.equal(state.entries.length, 2)
    assert.deepEqual(
      state.entries.map((entry) => entry.id),
      ['p:0', 's:0'],
    )
  })

  it('keeps a public and a private event at rating 100', () => {
    const state = applyBatch(
      started(100),
      {
        revision: 1,
        publicEvent: publicEvidence(
          1,
          {
            kind: 'declaration_result',
            declarerId: 'A1',
            setId: 1,
            outcome: 'incorrect',
            winningTeamId: 'B',
          },
          [0, 0, 0, 0, 0, 0],
          0,
        ),
        privateEvents: [
          privateEvidence(
            1,
            1,
            { kind: 'own_declaration', setId: 1, assignments: [] },
            0,
          ),
        ],
      },
      FACTS,
      never,
      DEFAULT_MEMORY,
      'A1',
    )
    assert.equal(
      state.entries.some((entry) => entry.id === 's:1'),
      true,
    )
  })

  it('treats an identical retry as a no-op and rejects changed content', () => {
    const first = started(50)
    const batch = {
      revision: 0,
      publicEvent: publicEvidence(
        0,
        { kind: 'game_started', activePlayerId: 'A1' },
        [0, 0, 0, 0, 0, 0],
        0,
      ),
      privateEvents: [
        privateEvidence(0, 0, { kind: 'initial_hand', cards: ['S:2'] }, 0),
      ],
    }
    let draws = 0
    const again = applyBatch(
      first,
      batch,
      FACTS,
      () => {
        draws += 1
        return 0
      },
      DEFAULT_MEMORY,
      'A1',
    )
    assert.equal(again, first)
    assert.equal(draws, 0)
    assert.throws(() =>
      applyBatch(
        first,
        {
          ...batch,
          publicEvent: publicEvidence(
            0,
            { kind: 'game_started', activePlayerId: 'B1' },
            [0, 0, 0, 0, 0, 0],
            0,
          ),
        },
        FACTS,
        never,
        DEFAULT_MEMORY,
        'A1',
      ),
    )
  })

  it('rejects a missing or out-of-order batch', () => {
    assert.throws(() =>
      applyBatch(
        started(100),
        request(2, 1),
        FACTS,
        never,
        DEFAULT_MEMORY,
        'A1',
      ),
    )
  })

  it('does not advance the request clock for a vote', () => {
    const state = applyBatch(
      started(50),
      {
        revision: 1,
        publicEvent: publicEvidence(
          1,
          { kind: 'ballot_counted', candidateId: 'A1' },
          [0, 0, 0, 0, 0, 0],
          0,
        ),
        privateEvents: [],
      },
      FACTS,
      never,
      DEFAULT_MEMORY,
      'A1',
    )
    assert.equal(state.requestCount, 0)
    assert.equal(
      state.entries.some((entry) => entry.id === 'p:1'),
      true,
    )
  })

  it('makes no draw at rating 100 and stays complete', () => {
    let draws = 0
    let state = started(100)
    for (let revision = 1; revision <= 20; revision += 1) {
      state = applyBatch(
        state,
        request(revision, revision),
        FACTS,
        () => {
          draws += 1
          return 0
        },
        DEFAULT_MEMORY,
        'A1',
      )
    }
    assert.equal(draws, 0)
    assert.equal(state.entries.length, 22)
    assert.deepEqual(snapshotOf(state), { public: 'all', own: 'all' })
  })

  it('enforces capacity after a vote-only batch', () => {
    let state = started(0)
    for (let revision = 1; revision <= 12; revision += 1) {
      state = applyBatch(
        state,
        {
          revision,
          publicEvent: publicEvidence(
            revision,
            { kind: 'ballot_counted', candidateId: 'A1' },
            [0, 0, 0, 0, 0, 0],
            0,
          ),
          privateEvents: [],
        },
        FACTS,
        never,
        DEFAULT_MEMORY,
        'A1',
      )
    }
    assert.ok(state.entries.length <= 8)
    assert.equal(state.requestCount, 0)
  })

  it('can forget every entry and later refill', () => {
    let state = started(0)
    state = applyBatch(
      state,
      request(1, 1),
      FACTS,
      always,
      DEFAULT_MEMORY,
      'A1',
    )
    assert.equal(state.entries.length, 0)
    state = applyBatch(state, request(2, 2), FACTS, never, DEFAULT_MEMORY, 'A1')
    assert.equal(state.entries.length, 1)
  })

  it('freezes retained entries', () => {
    const state = started(100)
    assert.equal(Object.isFrozen(state.entries[0]), true)
  })
})
