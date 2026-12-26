import { describe, expect, it } from 'vitest'
import { cardsInSet } from '../../src/catalog.ts'
import {
  applyAction,
  getCurrentDeadline,
  getLegalActions,
  getPublicState,
} from '../../src/index.ts'
import type { CardId, PlayerId } from '../../src/types.ts'
import {
  applyOk,
  assignmentState,
  awardsFor,
  endgameVoteState,
  finishedState,
  NOW,
  questionState,
  teammateState,
} from '../support/fixtures.ts'
import { playerCommand } from '../support/harness.ts'
import { buildState, partition } from '../support/states.ts'

describe('public views and legal-action values', () => {
  it('publishes seat-ordered card counts, scores, and a copied latest request', () => {
    const question = questionState()
    const requested = applyOk(
      question,
      playerCommand(question, 'A1', {
        type: 'REQUEST_CARD',
        cardId: 'S:3',
        targetId: 'B1',
      }),
      NOW + 1,
    )
    const view = getPublicState(requested)
    expect(view.players.map((player) => player.seatIndex)).toEqual([
      0, 1, 2, 3, 4, 5,
    ])
    expect(view.players.map((player) => player.playerId)).toEqual([
      'A1',
      'B1',
      'A2',
      'B2',
      'A3',
      'B3',
    ])
    expect(view.players.map((player) => player.cardCount)).toEqual([
      10, 8, 9, 9, 9, 9,
    ])
    expect(view.scores).toEqual({ A: 0, B: 0 })
    expect(view.latestRequest).toEqual({
      requesterId: 'A1',
      targetId: 'B1',
      cardId: 'S:3',
      outcome: 'success',
    })
    const mutated = view.latestRequest as { outcome: string }
    mutated.outcome = 'failure'
    expect(getPublicState(requested).latestRequest?.outcome).toBe('success')
  })

  it('reports awarded-set scores and revealed hands only after the game ends', () => {
    const finished = finishedState(5, 0)
    const view = getPublicState(finished)
    expect(view.scores).toEqual({ A: 5, B: 0 })
    expect(view.awardedSets).toEqual([
      { setId: 1, winningTeamId: 'A' },
      { setId: 2, winningTeamId: 'A' },
      { setId: 3, winningTeamId: 'A' },
      { setId: 4, winningTeamId: 'A' },
      { setId: 5, winningTeamId: 'A' },
    ])
    expect(view.finalHands).toHaveLength(6)
    expect(getLegalActions(finished, 'A1', NOW + 1)).toEqual({ kind: 'none' })
    expect(getCurrentDeadline(finished)).toBeNull()
  })

  it('hides legal actions at the deadline and for inactive players', () => {
    const question = questionState()
    expect(getLegalActions(question, 'A1', 35_000)).toEqual({ kind: 'none' })
    expect(getLegalActions(question, 'B1', NOW + 1)).toEqual({ kind: 'none' })
    expect(getCurrentDeadline(question)).toEqual({
      phaseId: 4,
      expiresAtMs: 35_000,
    })
    const active = getLegalActions(question, 'A1', NOW + 1)
    expect(active.kind).toBe('question')
    if (active.kind !== 'question') return
    expect(active.canStartDeclaration).toBe(true)
    expect(active.requests.some((request) => request.targetId === 'A2')).toBe(
      false,
    )
  })

  it('excludes empty-handed teammates from turn-vote candidates and records tallies', () => {
    const owners = {} as Record<CardId, PlayerId>
    const holders: PlayerId[] = ['A1', 'A2', 'A3', 'B1', 'B2']
    let index = 0
    for (const setId of [1, 2, 3, 4, 5, 6, 7, 8, 9] as const) {
      for (const card of cardsInSet(setId)) {
        owners[card] = holders[index % holders.length]
        index += 1
      }
    }
    const state = buildState({
      hands: partition(owners),
      phase: {
        kind: 'turn_vote',
        phaseId: 4,
        timedOutPlayerId: 'A1',
        votingTeamId: 'B',
        vote: {
          round: 1,
          deadline: { startsAtMs: NOW, expiresAtMs: NOW + 60_000 },
          ballots: [{ voterId: 'B1', candidateId: 'B1' }],
        },
      },
    })
    const view = getPublicState(state)
    expect(view.phase.kind).toBe('turn_vote')
    if (view.phase.kind !== 'turn_vote') return
    expect(view.phase.candidateIds).toEqual(['B1', 'B2'])
    expect(view.phase.tally).toEqual([
      { candidateId: 'B1', votes: 1 },
      { candidateId: 'B2', votes: 0 },
    ])
    const voted = getLegalActions(state, 'B1', NOW + 1)
    expect(voted).toMatchObject({
      kind: 'voting',
      canVote: false,
      ownBallot: 'B1',
      candidateIds: ['B1', 'B2'],
    })
    const waiting = getLegalActions(state, 'B2', NOW + 1)
    expect(waiting).toMatchObject({
      kind: 'voting',
      canVote: true,
      ownBallot: null,
    })
  })

  it('advertises volunteer eligibility from set ownership', () => {
    const owners = {} as Record<CardId, PlayerId>
    for (const card of cardsInSet(1)) owners[card] = 'A1'
    const holders: PlayerId[] = ['A1', 'A2', 'A3']
    let index = 0
    for (const setId of [2, 3, 4, 5, 6, 7, 8, 9] as const) {
      for (const card of cardsInSet(setId)) {
        owners[card] = holders[index % 3]
        index += 1
      }
    }
    const state = buildState({
      hands: partition(owners),
      phase: {
        kind: 'endgame_vote',
        phaseId: 4,
        remainingTeamId: 'A',
        setId: 1,
        volunteers: ['A1'],
        vote: {
          round: 1,
          deadline: { startsAtMs: NOW, expiresAtMs: NOW + 60_000 },
          ballots: [],
        },
      },
    })
    expect(getLegalActions(state, 'A1', NOW + 1)).toMatchObject({
      kind: 'voting',
      canVolunteer: false,
      candidateIds: ['A1'],
    })
    expect(getLegalActions(state, 'A3', NOW + 1)).toMatchObject({
      kind: 'voting',
      canVolunteer: false,
    })
    expect(
      getLegalActions(endgameVoteState(1, []), 'A1', NOW + 1),
    ).toMatchObject({
      kind: 'voting',
      canVolunteer: true,
    })
  })

  it('lists only non-empty teammates during teammate selection', () => {
    const state = teammateState()
    expect(getLegalActions(state, 'A1', NOW + 1)).toEqual({
      kind: 'teammate_selection',
      eligibleTeammateIds: ['A2', 'A3'],
    })
    expect(getLegalActions(state, 'A2', NOW + 1)).toEqual({ kind: 'none' })
  })

  it('keeps assignment owner options limited to non-empty teammates', () => {
    const state = assignmentState()
    const legal = getLegalActions(state, 'A1', NOW + 1)
    expect(legal.kind).toBe('assignment')
    if (legal.kind !== 'assignment') return
    expect(legal.fixedSelfCards.length).toBeGreaterThan(0)
    for (const choice of legal.choices) {
      expect(choice.ownerOptions).toEqual(['A2', 'A3'])
    }
  })
})

describe('declaration assignment boundaries', () => {
  it('rejects duplicate cards, self-claims of unheld cards, and giving away a held card', () => {
    const state = assignmentState()
    const set = cardsInSet(1)
    const held = set.find((cardId) =>
      state.hands
        .find((hand) => hand.playerId === 'A1')
        ?.cards.includes(cardId),
    )
    const unheld = set.find((cardId) => cardId !== held)
    expect(held).toBeDefined()
    expect(unheld).toBeDefined()
    if (!held || !unheld) return
    const duplicate = set.map((cardId, index) => ({
      cardId: index === 5 ? set[0] : cardId,
      ownerId: 'A1' as const,
    }))
    expect(
      applyAction(
        state,
        playerCommand(state, 'A1', {
          type: 'SUBMIT_DECLARATION',
          assignments: duplicate,
        }),
        { nowMs: NOW + 1, randomWords: [] },
      ),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_ASSIGNMENT' } })
    const claimed = set.map((cardId) => ({
      cardId,
      ownerId: cardId === unheld ? ('A1' as const) : ('A1' as const),
    }))
    expect(
      applyAction(
        state,
        playerCommand(state, 'A1', {
          type: 'SUBMIT_DECLARATION',
          assignments: claimed,
        }),
        { nowMs: NOW + 1, randomWords: [] },
      ),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_ASSIGNMENT' } })
    const givenAway = set.map((cardId) => ({
      cardId,
      ownerId: cardId === held ? ('A2' as const) : ('A1' as const),
    }))
    expect(
      applyAction(
        state,
        playerCommand(state, 'A1', {
          type: 'SUBMIT_DECLARATION',
          assignments: givenAway,
        }),
        { nowMs: NOW + 1, randomWords: [] },
      ),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_ASSIGNMENT' } })
  })

  it('rejects selecting a resolved set', () => {
    const owners = {} as Record<CardId, PlayerId>
    const remaining: CardId[] = []
    for (const setId of [2, 3, 4, 5, 6, 7, 8, 9] as const) {
      remaining.push(...cardsInSet(setId))
    }
    remaining.forEach((card, index) => {
      owners[card] = (['A1', 'B1', 'A2', 'B2', 'A3', 'B3'] as const)[index % 6]
    })
    const state = buildState({
      hands: partition(owners),
      awards: awardsFor('B', [1], 'B1'),
      phase: {
        kind: 'set_selection',
        phaseId: 4,
        declarerId: 'A1',
        savedQuestionRemainingMs: 20_000,
        deadline: { startsAtMs: NOW, expiresAtMs: NOW + 10_000 },
      },
    })
    expect(
      applyAction(
        state,
        playerCommand(state, 'A1', { type: 'SELECT_SET', setId: 1 }),
        { nowMs: NOW + 1, randomWords: [] },
      ),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_SET' } })
  })
})
