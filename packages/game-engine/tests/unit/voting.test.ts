import { describe, expect, it } from 'vitest'
import {
  apply,
  handOf,
  mustApply,
  playerCommand,
  startGame,
  timeoutCommand,
} from '../support/harness.ts'

function openTurnVote() {
  const state = startGame()
  if (state.phase.kind !== 'question') throw new Error('phase')
  return mustApply(
    state,
    timeoutCommand(state),
    state.phase.deadline.expiresAtMs,
  )
}

describe('R12 voting', () => {
  it('R12.1 resolves immediately when a candidate reaches two votes', () => {
    const vote = openTurnVote()
    if (vote.phase.kind !== 'turn_vote') throw new Error('phase')
    const votingTeamId = vote.phase.votingTeamId
    const voters = vote.seats
      .filter((seat) => seat.teamId === votingTeamId)
      .map((seat) => seat.playerId)
    const candidate = voters.find((id) => handOf(vote, id).length > 0)
    if (!candidate) throw new Error('candidate')
    const first = mustApply(
      vote,
      playerCommand(vote, voters[0], {
        type: 'CAST_VOTE',
        candidateId: candidate,
      }),
      vote.lastAcceptedAtMs + 1,
    )
    const second = mustApply(
      first,
      playerCommand(first, voters[1], {
        type: 'CAST_VOTE',
        candidateId: candidate,
      }),
      first.lastAcceptedAtMs + 1,
    )
    expect(second.phase.kind).toBe('question')
    if (second.phase.kind === 'question') {
      expect(second.phase.activePlayerId).toBe(candidate)
    }
    expect(second.currentPublicEvent).toMatchObject({
      kind: 'vote_result',
      method: 'majority',
    })
  })

  it('R12.1 ends a three-way split when the third ballot arrives', () => {
    const vote = openTurnVote()
    if (vote.phase.kind !== 'turn_vote') throw new Error('phase')
    const votingTeamId = vote.phase.votingTeamId
    const voters = vote.seats
      .filter((seat) => seat.teamId === votingTeamId)
      .map((seat) => seat.playerId)
    const candidates = voters.filter((id) => handOf(vote, id).length > 0)
    if (candidates.length < 3) return
    let current = vote
    for (let index = 0; index < 3; index += 1) {
      current = mustApply(
        current,
        playerCommand(current, voters[index], {
          type: 'CAST_VOTE',
          candidateId: candidates[index],
        }),
        current.lastAcceptedAtMs + 1,
        [7],
      )
    }
    expect(current.phase.kind).toBe('turn_vote')
    if (current.phase.kind === 'turn_vote') {
      expect(current.phase.vote.round).toBe(2)
      expect(current.phase.vote.ballots).toEqual([])
    }
  })

  it('R12.2 rejects a vote for a player who is not an eligible candidate', () => {
    const vote = openTurnVote()
    if (vote.phase.kind !== 'turn_vote') throw new Error('phase')
    const votingTeamId = vote.phase.votingTeamId
    const voter = vote.seats.find((seat) => seat.teamId === votingTeamId)!
    const outsider = vote.seats.find((seat) => seat.teamId !== votingTeamId)!
    expect(
      apply(
        vote,
        playerCommand(vote, voter.playerId, {
          type: 'CAST_VOTE',
          candidateId: outsider.playerId,
        }),
        vote.lastAcceptedAtMs + 1,
      ),
    ).toMatchObject({ ok: false, error: { code: 'INVALID_CANDIDATE' } })
  })
})
