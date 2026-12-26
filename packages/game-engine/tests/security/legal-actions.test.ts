import { describe, expect, it } from 'vitest'
import { canonicalCardIds, cardsInSet } from '../../src/catalog.ts'
import { getLegalActions, validateAction } from '../../src/index.ts'
import {
  assignmentState,
  NOW,
  PLAYERS,
  questionState,
  selectionState,
  teammateState,
  turnVoteState,
} from '../support/fixtures.ts'
import { playerCommand } from '../support/harness.ts'

describe('R13.4 legal action soundness and completeness', () => {
  it('every advertised question request passes validateAction and the accepted set matches 54 x 6 attempts', () => {
    const state = questionState()
    const legal = getLegalActions(state, 'A1', NOW + 1)
    expect(legal.kind).toBe('question')
    if (legal.kind !== 'question') return
    for (const request of legal.requests) {
      expect(
        validateAction(
          state,
          playerCommand(state, 'A1', {
            type: 'REQUEST_CARD',
            cardId: request.cardId,
            targetId: request.targetId,
          }),
          NOW + 1,
        ).ok,
      ).toBe(true)
    }
    const accepted: string[] = []
    for (const cardId of canonicalCardIds()) {
      for (const targetId of PLAYERS) {
        const result = validateAction(
          state,
          playerCommand(state, 'A1', {
            type: 'REQUEST_CARD',
            cardId,
            targetId,
          }),
          NOW + 1,
        )
        if (result.ok) accepted.push(`${cardId}|${targetId}`)
      }
    }
    const advertised = legal.requests.map(
      (request) => `${request.cardId}|${request.targetId}`,
    )
    expect(advertised.sort()).toEqual(accepted.sort())
  })

  it('enumerates all nine sets, candidates, and 6^6 assignment mappings against the advertised set', () => {
    const selection = selectionState()
    const sets = getLegalActions(selection, 'A1', NOW + 1)
    expect(sets.kind).toBe('set_selection')
    if (sets.kind === 'set_selection') {
      for (const setId of [1, 2, 3, 4, 5, 6, 7, 8, 9] as const) {
        const ok = validateAction(
          selection,
          playerCommand(selection, 'A1', { type: 'SELECT_SET', setId }),
          NOW + 1,
        ).ok
        expect(sets.eligibleSetIds.includes(setId)).toBe(ok)
      }
    }
    const vote = turnVoteState()
    const voting = getLegalActions(vote, 'B1', NOW + 1)
    expect(voting.kind).toBe('voting')
    if (voting.kind === 'voting') {
      for (const candidateId of PLAYERS) {
        const ok = validateAction(
          vote,
          playerCommand(vote, 'B1', { type: 'CAST_VOTE', candidateId }),
          NOW + 1,
        ).ok
        expect(voting.candidateIds.includes(candidateId)).toBe(ok)
      }
    }
    const assignment = assignmentState()
    const view = getLegalActions(assignment, 'A1', NOW + 1)
    expect(view.kind).toBe('assignment')
    if (view.kind !== 'assignment') return
    const set = cardsInSet(1)
    let advertised = 0
    let accepted = 0
    const owners = PLAYERS
    const total = 6 ** 6
    expect(total).toBe(46_656)
    for (let mask = 0; mask < total; mask += 1) {
      let value = mask
      const assignments = set.map((cardId) => {
        const ownerId = owners[value % 6]
        value = Math.floor(value / 6)
        return { cardId, ownerId }
      })
      const ok = validateAction(
        assignment,
        playerCommand(assignment, 'A1', {
          type: 'SUBMIT_DECLARATION',
          assignments,
        }),
        NOW + 1,
      ).ok
      if (ok) accepted += 1
      const matchesAdvertised = assignments.every((entry) => {
        if (view.fixedSelfCards.includes(entry.cardId)) {
          return entry.ownerId === 'A1'
        }
        const choice = view.choices.find((item) => item.cardId === entry.cardId)
        return choice?.ownerOptions.includes(entry.ownerId) ?? false
      })
      if (matchesAdvertised) advertised += 1
    }
    expect(accepted).toBe(advertised)
    expect(accepted).toBeGreaterThan(0)
  })

  it('hand-written expected teammate options guard a shared generator bug', () => {
    const state = teammateState()
    const legal = getLegalActions(state, 'A1', NOW + 1)
    expect(legal).toEqual({
      kind: 'teammate_selection',
      eligibleTeammateIds: ['A2', 'A3'],
    })
  })
})
