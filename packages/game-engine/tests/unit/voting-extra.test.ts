import { describe, expect, it } from 'vitest'
import { getPublicState } from '../../src/index.ts'
import {
  applyOk,
  endgameVoteState,
  expectReject,
  NOW,
  turnVoteState,
} from '../support/fixtures.ts'
import { playerCommand, timeoutCommand } from '../support/harness.ts'

describe('R12 voting extras', () => {
  it('R12.1 enumerates split ballots and ends round 1 on the third ballot', () => {
    const state = turnVoteState(1)
    const first = applyOk(
      state,
      playerCommand(state, 'B1', { type: 'CAST_VOTE', candidateId: 'B1' }),
      NOW + 1,
    )
    const second = applyOk(
      first,
      playerCommand(first, 'B2', { type: 'CAST_VOTE', candidateId: 'B2' }),
      NOW + 2,
    )
    expect(second.phase.kind).toBe('turn_vote')
    const third = applyOk(
      second,
      playerCommand(second, 'B3', { type: 'CAST_VOTE', candidateId: 'B3' }),
      NOW + 3,
    )
    expect(third.phase.kind).toBe('turn_vote')
    if (third.phase.kind === 'turn_vote') {
      expect(third.phase.vote.round).toBe(2)
      expect(third.phase.phaseId).not.toBe(state.phase.phaseId)
      expect(third.phase.vote.ballots).toEqual([])
    }
    expectReject(third, timeoutCommand(state), 65_000, 'STALE_PHASE')
  })

  it('R12.1 one or two ballots without a majority wait for the deadline', () => {
    const state = turnVoteState(1)
    const one = applyOk(
      state,
      playerCommand(state, 'B1', { type: 'CAST_VOTE', candidateId: 'B1' }),
      NOW + 1,
    )
    expect(one.phase.kind).toBe('turn_vote')
    if (one.phase.kind === 'turn_vote') {
      expect(one.phase.vote.round).toBe(1)
      expect(one.phase.vote.deadline.expiresAtMs).toBe(65_000)
    }
    const two = applyOk(
      one,
      playerCommand(one, 'B2', { type: 'CAST_VOTE', candidateId: 'B2' }),
      NOW + 2,
    )
    expect(two.phase.kind).toBe('turn_vote')
    if (two.phase.kind === 'turn_vote') expect(two.phase.vote.round).toBe(1)
    const next = applyOk(two, timeoutCommand(two), 65_000)
    if (next.phase.kind === 'turn_vote') expect(next.phase.vote.round).toBe(2)
  })

  it('R12.1 round-three split with an empty tape records no ballot', () => {
    let state = turnVoteState(3)
    state = applyOk(
      state,
      playerCommand(state, 'B1', { type: 'CAST_VOTE', candidateId: 'B1' }),
      NOW + 1,
    )
    state = applyOk(
      state,
      playerCommand(state, 'B2', { type: 'CAST_VOTE', candidateId: 'B2' }),
      NOW + 2,
    )
    expectReject(
      state,
      playerCommand(state, 'B3', { type: 'CAST_VOTE', candidateId: 'B3' }),
      NOW + 3,
      'RANDOMNESS_EXHAUSTED',
      [],
    )
    const resolved = applyOk(
      state,
      playerCommand(state, 'B3', { type: 'CAST_VOTE', candidateId: 'B3' }),
      NOW + 3,
      [4],
    )
    expect(resolved.phase.kind).toBe('question')
    expect(resolved.currentPublicEvent).toMatchObject({
      kind: 'vote_result',
      method: 'random',
    })
    const event = getPublicState(resolved).currentPublicEvent
    expect(event && Object.keys(event).sort()).toEqual(
      ['kind', 'method', 'selectedPlayerId'].sort(),
    )
    const serialized = JSON.stringify(event)
    expect(serialized.includes('pool')).toBe(false)
    expect(serialized.includes('B1')).toBe(
      resolved.currentPublicEvent?.kind === 'vote_result' &&
        resolved.currentPublicEvent.selectedPlayerId === 'B1',
    )
  })

  it('R12.1 rejects a second ballot, an opponent, and a changed vote', () => {
    const state = turnVoteState()
    const voted = applyOk(
      state,
      playerCommand(state, 'B1', { type: 'CAST_VOTE', candidateId: 'B1' }),
      NOW + 1,
    )
    expectReject(
      voted,
      playerCommand(voted, 'B1', { type: 'CAST_VOTE', candidateId: 'B2' }),
      NOW + 2,
      'ALREADY_VOTED',
    )
    expectReject(
      state,
      playerCommand(state, 'A1', { type: 'CAST_VOTE', candidateId: 'B1' }),
      NOW + 1,
      'UNAUTHORIZED_ACTOR',
    )
  })

  it('R12.3 R13.3 endgame votes for a non-volunteer return the same error for holders and non-holders', () => {
    const state = endgameVoteState(1, [])
    const holder = playerCommand(state, 'A2', {
      type: 'CAST_VOTE',
      candidateId: 'A1',
    })
    const other = playerCommand(state, 'A2', {
      type: 'CAST_VOTE',
      candidateId: 'A3',
    })
    expectReject(state, holder, NOW + 1, 'INVALID_CANDIDATE')
    expectReject(state, other, NOW + 1, 'INVALID_CANDIDATE')
  })

  it('R11.2 volunteers persist across rounds while ballots clear', () => {
    const state = endgameVoteState(1, [])
    const volunteered = applyOk(
      state,
      playerCommand(state, 'A1', { type: 'VOLUNTEER' }),
      NOW + 1,
    )
    const next = applyOk(volunteered, timeoutCommand(volunteered), 65_000)
    expect(next.phase.kind).toBe('endgame_vote')
    if (next.phase.kind === 'endgame_vote') {
      expect(next.phase.volunteers).toEqual(['A1'])
      expect(next.phase.vote.ballots).toEqual([])
      expect(next.phase.vote.round).toBe(2)
    }
  })
})
