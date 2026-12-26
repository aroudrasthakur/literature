import { describe, expect, it } from 'vitest'
import {
  applyOk,
  assignmentState,
  declarerEmptiedHands,
  endgameIdleState,
  endgameVoteState,
  fourPointEndgameAssignment,
  fourPointNormalAssignment,
  lastOpponentCardHands,
  legalAssignment,
  NOW,
  opposingTeamOnlySetHands,
  questionState,
  remainingTeamHands,
  selectionState,
  teammateState,
  trueAssignment,
  turnVoteState,
} from '../support/fixtures.ts'
import { playerCommand, timeoutCommand } from '../support/harness.ts'

describe('R15 29 transition edges', () => {
  it('question hit stays in question with the same active player', () => {
    const question = questionState()
    const hit = applyOk(
      question,
      playerCommand(question, 'A1', {
        type: 'REQUEST_CARD',
        cardId: 'S:3',
        targetId: 'B1',
      }),
      NOW + 1,
    )
    expect(hit.phase.kind).toBe('question')
    if (hit.phase.kind === 'question') {
      expect(hit.phase.activePlayerId).toBe('A1')
    }
    expect(hit.phase.phaseId).not.toBe(question.phase.phaseId)
  })

  it('question miss moves the turn to the targeted opponent', () => {
    const question = questionState()
    const miss = applyOk(
      question,
      playerCommand(question, 'A1', {
        type: 'REQUEST_CARD',
        cardId: 'S:3',
        targetId: 'B2',
      }),
      NOW + 1,
    )
    expect(miss.phase.kind).toBe('question')
    if (miss.phase.kind === 'question') {
      expect(miss.phase.activePlayerId).toBe('B2')
    }
  })

  it('question endgame starts endgame_idle when the opposing team is emptied', () => {
    const state = questionState(lastOpponentCardHands())
    const next = applyOk(
      state,
      playerCommand(state, 'A1', {
        type: 'REQUEST_CARD',
        cardId: 'S:3',
        targetId: 'B1',
      }),
      NOW + 1,
    )
    expect(next.phase.kind).toBe('endgame_idle')
  })

  it('question selection opens set_selection', () => {
    const question = questionState()
    expect(
      applyOk(
        question,
        playerCommand(question, 'A1', { type: 'START_DECLARATION' }),
        NOW + 1,
      ).phase.kind,
    ).toBe('set_selection')
  })

  it('question timeout vote opens turn_vote round 1', () => {
    const question = questionState()
    const vote = applyOk(question, timeoutCommand(question), 35_000)
    expect(vote.phase.kind).toBe('turn_vote')
    if (vote.phase.kind === 'turn_vote') expect(vote.phase.vote.round).toBe(1)
  })

  it('set_selection lock opens normal assignment', () => {
    const selection = selectionState(22_000)
    const locked = applyOk(
      selection,
      playerCommand(selection, 'A1', { type: 'SELECT_SET', setId: 1 }),
      NOW + 1,
    )
    expect(locked.phase.kind).toBe('assignment')
    if (locked.phase.kind === 'assignment') {
      expect(locked.phase.mode).toBe('normal')
    }
  })

  it('set_selection resume returns to question with remaining time', () => {
    const selection = selectionState(22_000)
    const resumed = applyOk(selection, timeoutCommand(selection), 15_000)
    expect(resumed.phase.kind).toBe('question')
    if (resumed.phase.kind === 'question') {
      expect(
        resumed.phase.deadline.expiresAtMs - resumed.phase.deadline.startsAtMs,
      ).toBe(12_000)
    }
  })

  it('set_selection timeout vote opens turn_vote when saved time is at most 10 seconds', () => {
    const short = selectionState(6_000)
    expect(applyOk(short, timeoutCommand(short), 15_000).phase.kind).toBe(
      'turn_vote',
    )
  })

  it('normal assignment finished ends the game at five points', () => {
    const state = fourPointNormalAssignment()
    const next = applyOk(
      state,
      playerCommand(state, 'A1', {
        type: 'SUBMIT_DECLARATION',
        assignments: trueAssignment(state, 5),
      }),
      NOW + 1,
    )
    expect(next.phase.kind).toBe('finished')
  })

  it('normal assignment endgame starts endgame_idle when a team is emptied', () => {
    const state = assignmentState('normal', opposingTeamOnlySetHands())
    const next = applyOk(
      state,
      playerCommand(state, 'A1', {
        type: 'SUBMIT_DECLARATION',
        assignments: legalAssignment(state, 'A1', 1),
      }),
      NOW + 1,
    )
    expect(next.phase.kind).toBe('endgame_idle')
  })

  it('normal assignment teammate selection starts when the declarer is emptied', () => {
    const state = assignmentState('normal', declarerEmptiedHands())
    const next = applyOk(
      state,
      playerCommand(state, 'A1', {
        type: 'SUBMIT_DECLARATION',
        assignments: legalAssignment(state, 'A1', 1),
      }),
      NOW + 1,
    )
    expect(next.phase.kind).toBe('teammate_selection')
  })

  it('normal assignment question continues when the declarer still has cards', () => {
    const state = assignmentState()
    const next = applyOk(
      state,
      playerCommand(state, 'A1', {
        type: 'SUBMIT_DECLARATION',
        assignments: legalAssignment(state, 'A1', 1),
      }),
      NOW + 1,
    )
    expect(next.phase.kind).toBe('question')
    if (next.phase.kind === 'question') {
      expect(next.phase.activePlayerId).toBe('A1')
    }
  })

  it('endgame assignment finished ends the game at five points', () => {
    const state = fourPointEndgameAssignment()
    const next = applyOk(
      state,
      playerCommand(state, 'A1', {
        type: 'SUBMIT_DECLARATION',
        assignments: trueAssignment(state, 5),
      }),
      NOW + 1,
    )
    expect(next.phase.kind).toBe('finished')
  })

  it('endgame assignment idle returns to endgame_idle when sets remain', () => {
    const state = assignmentState('endgame', remainingTeamHands())
    const next = applyOk(
      state,
      playerCommand(state, 'A1', {
        type: 'SUBMIT_DECLARATION',
        assignments: trueAssignment(state, 1),
      }),
      NOW + 1,
    )
    expect(next.phase.kind).toBe('endgame_idle')
  })

  it('teammate_selection question starts the chosen teammate turn', () => {
    const state = teammateState()
    const next = applyOk(
      state,
      playerCommand(state, 'A1', { type: 'SELECT_TEAMMATE', teammateId: 'A2' }),
      NOW + 1,
    )
    expect(next.phase.kind).toBe('question')
    if (next.phase.kind === 'question') {
      expect(next.phase.activePlayerId).toBe('A2')
    }
  })

  it('turn_vote ballot stays in the same round', () => {
    const vote = turnVoteState(1)
    const ballot = applyOk(
      vote,
      playerCommand(vote, 'B1', { type: 'CAST_VOTE', candidateId: 'B1' }),
      NOW + 1,
    )
    expect(ballot.phase.kind).toBe('turn_vote')
    expect(ballot.phase.phaseId).toBe(vote.phase.phaseId)
  })

  it('turn_vote majority starts the selected player question turn', () => {
    const vote = turnVoteState(1)
    const first = applyOk(
      vote,
      playerCommand(vote, 'B1', { type: 'CAST_VOTE', candidateId: 'B1' }),
      NOW + 1,
    )
    const majority = applyOk(
      first,
      playerCommand(first, 'B2', { type: 'CAST_VOTE', candidateId: 'B1' }),
      NOW + 2,
    )
    expect(majority.phase.kind).toBe('question')
    if (majority.phase.kind === 'question') {
      expect(majority.phase.activePlayerId).toBe('B1')
    }
  })

  it('turn_vote next round by deadline starts round 2', () => {
    const vote = turnVoteState(1)
    const round2 = applyOk(vote, timeoutCommand(vote), 65_000)
    expect(round2.phase.kind).toBe('turn_vote')
    if (round2.phase.kind === 'turn_vote') {
      expect(round2.phase.vote.round).toBe(2)
      expect(round2.phase.phaseId).not.toBe(vote.phase.phaseId)
    }
  })

  it('turn_vote next round by split starts round 2', () => {
    let split = turnVoteState(1)
    split = applyOk(
      split,
      playerCommand(split, 'B1', { type: 'CAST_VOTE', candidateId: 'B1' }),
      NOW + 1,
    )
    split = applyOk(
      split,
      playerCommand(split, 'B2', { type: 'CAST_VOTE', candidateId: 'B2' }),
      NOW + 2,
    )
    split = applyOk(
      split,
      playerCommand(split, 'B3', { type: 'CAST_VOTE', candidateId: 'B3' }),
      NOW + 3,
    )
    expect(split.phase.kind).toBe('turn_vote')
    if (split.phase.kind === 'turn_vote') expect(split.phase.vote.round).toBe(2)
  })

  it('turn_vote fallback by deadline selects a random eligible player', () => {
    const round3 = turnVoteState(3)
    const fallback = applyOk(round3, timeoutCommand(round3), 65_000, [2])
    expect(fallback.phase.kind).toBe('question')
    expect(fallback.currentPublicEvent).toMatchObject({ method: 'random' })
  })

  it('turn_vote fallback by split selects a random eligible player', () => {
    let fallback = turnVoteState(3)
    fallback = applyOk(
      fallback,
      playerCommand(fallback, 'B1', { type: 'CAST_VOTE', candidateId: 'B1' }),
      NOW + 1,
    )
    fallback = applyOk(
      fallback,
      playerCommand(fallback, 'B2', { type: 'CAST_VOTE', candidateId: 'B2' }),
      NOW + 2,
    )
    fallback = applyOk(
      fallback,
      playerCommand(fallback, 'B3', { type: 'CAST_VOTE', candidateId: 'B3' }),
      NOW + 3,
      [1],
    )
    expect(fallback.phase.kind).toBe('question')
    expect(fallback.currentPublicEvent).toMatchObject({ method: 'random' })
  })

  it('endgame_idle vote opens endgame_vote', () => {
    const state = endgameIdleState()
    expect(
      applyOk(
        state,
        playerCommand(state, 'A1', { type: 'INITIATE_ENDGAME_VOTE', setId: 1 }),
        NOW + 1,
      ).phase.kind,
    ).toBe('endgame_vote')
  })

  it('endgame_vote volunteer stays in the same round', () => {
    const volunteered = applyOk(
      endgameVoteState(),
      playerCommand(endgameVoteState(), 'A1', { type: 'VOLUNTEER' }),
      NOW + 1,
    )
    expect(volunteered.phase.kind).toBe('endgame_vote')
    if (volunteered.phase.kind === 'endgame_vote') {
      expect(volunteered.phase.volunteers).toContain('A1')
    }
  })

  it('endgame_vote ballot stays in the same round', () => {
    const vote = endgameVoteState(1, ['A1', 'A2', 'A3'])
    const ballot = applyOk(
      vote,
      playerCommand(vote, 'A1', { type: 'CAST_VOTE', candidateId: 'A1' }),
      NOW + 1,
    )
    expect(ballot.phase.kind).toBe('endgame_vote')
    expect(ballot.phase.phaseId).toBe(vote.phase.phaseId)
  })

  it('endgame_vote majority opens endgame assignment', () => {
    const vote = endgameVoteState(1, ['A1', 'A2', 'A3'])
    const first = applyOk(
      vote,
      playerCommand(vote, 'A1', { type: 'CAST_VOTE', candidateId: 'A1' }),
      NOW + 1,
    )
    const majority = applyOk(
      first,
      playerCommand(first, 'A2', { type: 'CAST_VOTE', candidateId: 'A1' }),
      NOW + 2,
    )
    expect(majority.phase.kind).toBe('assignment')
    if (majority.phase.kind === 'assignment') {
      expect(majority.phase.mode).toBe('endgame')
    }
  })

  it('endgame_vote next round by deadline starts round 2', () => {
    const vote = endgameVoteState(1, ['A1', 'A2', 'A3'])
    const nextRound = applyOk(vote, timeoutCommand(vote), 65_000)
    expect(nextRound.phase.kind).toBe('endgame_vote')
    if (nextRound.phase.kind === 'endgame_vote') {
      expect(nextRound.phase.vote.round).toBe(2)
    }
  })

  it('endgame_vote next round by split starts round 2', () => {
    let split = endgameVoteState(1, ['A1', 'A2', 'A3'])
    split = applyOk(
      split,
      playerCommand(split, 'A1', { type: 'CAST_VOTE', candidateId: 'A1' }),
      NOW + 1,
    )
    split = applyOk(
      split,
      playerCommand(split, 'A2', { type: 'CAST_VOTE', candidateId: 'A2' }),
      NOW + 2,
    )
    split = applyOk(
      split,
      playerCommand(split, 'A3', { type: 'CAST_VOTE', candidateId: 'A3' }),
      NOW + 3,
    )
    expect(split.phase.kind).toBe('endgame_vote')
    if (split.phase.kind === 'endgame_vote') {
      expect(split.phase.vote.round).toBe(2)
    }
  })

  it('endgame_vote fallback by deadline opens endgame assignment', () => {
    const fallback = applyOk(
      endgameVoteState(3),
      timeoutCommand(endgameVoteState(3)),
      65_000,
      [0],
    )
    expect(fallback.phase.kind).toBe('assignment')
  })

  it('endgame_vote fallback by split opens endgame assignment', () => {
    let split3 = endgameVoteState(3, ['A1', 'A2', 'A3'])
    split3 = applyOk(
      split3,
      playerCommand(split3, 'A1', { type: 'CAST_VOTE', candidateId: 'A1' }),
      NOW + 1,
    )
    split3 = applyOk(
      split3,
      playerCommand(split3, 'A2', { type: 'CAST_VOTE', candidateId: 'A2' }),
      NOW + 2,
    )
    split3 = applyOk(
      split3,
      playerCommand(split3, 'A3', { type: 'CAST_VOTE', candidateId: 'A3' }),
      NOW + 3,
      [2],
    )
    expect(split3.phase.kind).toBe('assignment')
  })
})
