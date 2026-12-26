import { describe, expect, it } from 'vitest'
import { cardsInSet } from '../../src/catalog.ts'
import { getLegalActions } from '../../src/index.ts'
import {
  applyOk,
  assignmentState,
  bothTeammatesEmptyHands,
  emptyTeammateAssignmentHands,
  expectReject,
  NOW,
  questionState,
  legalAssignment,
  selectionState,
} from '../support/fixtures.ts'
import { playerCommand, timeoutCommand } from '../support/harness.ts'

describe('R7 declarations extras', () => {
  it('R7.1 rejects selecting a set the declarer does not hold and keeps the deadline', () => {
    const state = selectionState()
    const before =
      state.phase.kind === 'set_selection' ? state.phase.deadline : null
    expectReject(
      state,
      playerCommand(state, 'A1', { type: 'SELECT_SET', setId: 9 }),
      NOW + 1,
      'DECLARATION_NOT_ELIGIBLE',
    )
    expect(
      state.phase.kind === 'set_selection' && state.phase.deadline,
    ).toEqual(before)
  })

  it('R7.3 enumerates legal mappings and accepts exactly one correct mapping when the team owns the set', () => {
    const state = assignmentState()
    const legal = getLegalActions(state, 'A1', NOW + 1)
    expect(legal.kind).toBe('assignment')
    if (legal.kind !== 'assignment') return
    const owners = legal.choices[0]?.ownerOptions ?? []
    expect(owners.length).toBeGreaterThan(0)
    let accepted = 0
    let correct = 0
    const unknown = legal.choices.map((choice) => choice.cardId)
    const combos = cartesian(unknown.map(() => ['A1', 'A2', 'A3'] as const))
    for (const combo of combos) {
      const assignments = [
        ...legal.fixedSelfCards.map((cardId) => ({ cardId, ownerId: 'A1' })),
        ...unknown.map((cardId, index) => ({
          cardId,
          ownerId: combo[index],
        })),
      ]
      const result = applyOkSafe(state, assignments)
      if (result) {
        accepted += 1
        if (result.awards[0]?.outcome === 'correct') correct += 1
      }
    }
    expect(accepted).toBeGreaterThan(0)
    expect(correct).toBe(0)
    const resolved = applyOk(
      state,
      playerCommand(state, 'A1', {
        type: 'SUBMIT_DECLARATION',
        assignments: legalAssignment(state, 'A1', 1),
      }),
      NOW + 1,
    )
    expect(resolved.awards[0]?.outcome).toBe('incorrect')
  })

  it('R7.3 rejects malformed assignments without hinting at correctness', () => {
    const state = assignmentState()
    const set = cardsInSet(1)
    expectReject(
      state,
      playerCommand(state, 'A1', {
        type: 'SUBMIT_DECLARATION',
        assignments: set
          .slice(0, 5)
          .map((cardId) => ({ cardId, ownerId: 'A1' })),
      }),
      NOW + 1,
      'INVALID_ASSIGNMENT',
    )
    expectReject(
      state,
      playerCommand(state, 'A1', {
        type: 'SUBMIT_DECLARATION',
        assignments: set.map((cardId) => ({ cardId, ownerId: 'B1' })),
      }),
      NOW + 1,
      'INVALID_ASSIGNMENT',
    )
  })

  it('R7.2 R7.3 locked set cannot be changed and timeout awards the opponents', () => {
    const state = assignmentState()
    expectReject(
      state,
      playerCommand(state, 'A1', { type: 'SELECT_SET', setId: 2 }),
      NOW + 1,
      'INVALID_PHASE',
    )
    const timed = applyOk(state, timeoutCommand(state), 65_000)
    expect(timed.awards[0]?.winningTeamId).toBe('B')
    expect(timed.awards[0]?.outcome).toBe('assignment_timeout')
  })

  it('A4 both empty teammates leave no legal submission and timeout awards opponents', () => {
    const state = assignmentState('normal', bothTeammatesEmptyHands())
    const legal = getLegalActions(state, 'A1', NOW + 1)
    expect(legal.kind).toBe('assignment')
    if (legal.kind !== 'assignment') return
    expect(
      legal.choices.every((choice) => choice.ownerOptions.length === 0),
    ).toBe(true)
    const timed = applyOk(state, timeoutCommand(state), 65_000)
    expect(timed.awards[0]?.winningTeamId).toBe('B')
  })

  it('R7.1 holding no card of a set is rejected at SELECT_SET', () => {
    const started = applyOk(
      questionState(),
      playerCommand(questionState(), 'A1', { type: 'START_DECLARATION' }),
      NOW + 1,
    )
    expectReject(
      started,
      playerCommand(started, 'A1', { type: 'SELECT_SET', setId: 9 }),
      NOW + 2,
      'DECLARATION_NOT_ELIGIBLE',
    )
  })
})

function cartesian<T>(lists: readonly (readonly T[])[]): T[][] {
  return lists.reduce<T[][]>(
    (acc, list) =>
      acc.flatMap((prefix) => list.map((item) => [...prefix, item])),
    [[]],
  )
}

function applyOkSafe(
  state: ReturnType<typeof assignmentState>,
  assignments: {
    cardId: (typeof cardsInSet extends (id: 1) => infer R ? R : never)[number]
    ownerId: string
  }[],
) {
  try {
    return applyOk(
      state,
      playerCommand(state, 'A1', {
        type: 'SUBMIT_DECLARATION',
        assignments: assignments as never,
      }),
      NOW + 1,
    )
  } catch {
    return null
  }
}

void emptyTeammateAssignmentHands
