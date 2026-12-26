import { describe, expect, it } from 'vitest'
import {
  applyAction,
  getPublicState,
  validateInvariants,
} from '../../src/index.ts'
import { canonicalCardIds, cardsInSet } from '../../src/catalog.ts'
import type { GameState } from '../../src/types.ts'
import {
  assignmentState,
  endgameIdleState,
  endgameVoteState,
  finishedState,
  NOW,
  questionState,
  selectionState,
  teammateState,
  turnVoteState,
} from '../support/fixtures.ts'
import { playerCommand, timeoutCommand } from '../support/harness.ts'

function codes(state: GameState): string[] {
  return validateInvariants(state).map((item) => item.code)
}

function withHands(
  state: GameState,
  mutate: (cards: string[], playerId: string) => string[],
): GameState {
  return {
    ...state,
    hands: state.hands.map((hand) => ({
      playerId: hand.playerId,
      cards: mutate([...hand.cards], hand.playerId) as typeof hand.cards,
    })),
  }
}

describe('R16 one broken state per invariant', () => {
  it('R16.1 detects a duplicated or missing card from the 54-card deck', () => {
    const base = questionState()
    expect(canonicalCardIds()).toHaveLength(54)
    const missing = withHands(base, (cards, playerId) =>
      playerId === 'A1' ? cards.slice(1) : cards,
    )
    expect(codes(missing)).toContain('CARD_CONSERVATION')
    const duplicated = withHands(base, (cards, playerId) =>
      playerId === 'B1' ? [base.hands[0].cards[0], ...cards.slice(1)] : cards,
    )
    expect(codes(duplicated)).toContain('CARD_CONSERVATION')
  })

  it('R16.2 detects an unknown card that belongs to no set', () => {
    const broken = withHands(questionState(), (cards, playerId) =>
      playerId === 'A1' ? ['Z:9', ...cards.slice(1)] : cards,
    )
    expect(codes(broken)).toContain('UNKNOWN_CARD')
    expect(cardsInSet(1)).toHaveLength(6)
  })

  it('R16.3 detects an unresolved card with no owner', () => {
    const broken = withHands(questionState(), (cards, playerId) =>
      playerId === 'A1' ? cards.slice(1) : cards,
    )
    expect(codes(broken)).toContain('CARD_CONSERVATION')
  })

  it('R16.4 detects a resolved card that remains in a hand', () => {
    const base = questionState()
    const broken: GameState = {
      ...base,
      awards: [
        {
          setId: 1,
          winningTeamId: 'A',
          declaringPlayerId: 'A1',
          outcome: 'correct',
        },
      ],
    }
    expect(codes(broken)).toContain('RESOLVED_IN_HAND')
  })

  it('R16.5 detects a lost card that breaks the 54-card total', () => {
    const broken = withHands(questionState(), (cards, playerId) =>
      playerId === 'A2' ? cards.slice(1) : cards,
    )
    expect(codes(broken)).toContain('CARD_TOTAL')
  })

  it('R16.6 detects an award with an invalid winning team', () => {
    const finished = finishedState()
    const broken: GameState = {
      ...finished,
      awards: finished.awards.map((award, index) =>
        index === 0
          ? { ...award, winningTeamId: 'C' as typeof award.winningTeamId }
          : award,
      ),
    }
    expect(codes(broken)).toContain('AWARD_TEAM')
  })

  it('R16.7 keeps each team score equal to that team awards', () => {
    const finished = finishedState(5, 2)
    const view = getPublicState(finished)
    expect(view.scores.A).toBe(
      finished.awards.filter((award) => award.winningTeamId === 'A').length,
    )
    expect(view.scores.B).toBe(
      finished.awards.filter((award) => award.winningTeamId === 'B').length,
    )
    expect(validateInvariants(finished)).toEqual([])
  })

  it('R16.8 keeps the sum of scores equal to the number of resolved sets', () => {
    const finished = finishedState(5, 2)
    const view = getPublicState(finished)
    expect(view.scores.A + view.scores.B).toBe(finished.awards.length)
    expect(validateInvariants(finished)).toEqual([])
  })

  it('R16.9 detects a set awarded twice', () => {
    const finished = finishedState()
    const broken: GameState = {
      ...finished,
      awards: [
        ...finished.awards,
        { ...finished.awards[0], winningTeamId: 'B', outcome: 'incorrect' },
      ],
    }
    expect(codes(broken)).toContain('DOUBLE_AWARD')
  })

  it('R16.10 detects an ongoing game in which a team already has five points', () => {
    const finished = finishedState(5, 0)
    const broken: GameState = {
      ...finished,
      phase: {
        kind: 'question',
        phaseId: 4,
        activePlayerId: 'A1',
        deadline: { startsAtMs: NOW, expiresAtMs: NOW + 30_000 },
      },
    }
    expect(codes(broken)).toContain('UNFINISHED_WINNER')
  })

  it('R16.11 detects a finished game whose recorded winner is wrong', () => {
    const finished = finishedState(5, 0)
    const broken: GameState = {
      ...finished,
      phase: { kind: 'finished', phaseId: 4, winningTeamId: 'B' },
    }
    expect(codes(broken)).toContain('FINISHED_WINNER')
  })

  it('R16.12 detects a question actor who is not on the roster', () => {
    const base = questionState()
    if (base.phase.kind !== 'question') throw new Error('phase')
    const broken: GameState = {
      ...base,
      phase: { ...base.phase, activePlayerId: 'Z9' },
    }
    expect(codes(broken)).toContain('QUESTION_PLAYER')
  })

  it('R16.13 detects an empty-handed active player and an empty-handed declarer', () => {
    const question = withHands(questionState(), (cards, playerId) =>
      playerId === 'A1' ? [] : cards,
    )
    expect(codes(question)).toContain('EMPTY_ACTIVE')
    const selection = withHands(selectionState(), (cards, playerId) =>
      playerId === 'A1' ? [] : cards,
    )
    expect(codes(selection)).toContain('EMPTY_DECLARER')
  })

  it('R16.14 detects an assignment whose declarer does not hold the locked set', () => {
    const base = assignmentState()
    if (base.phase.kind !== 'assignment') throw new Error('phase')
    const broken: GameState = {
      ...base,
      phase: { ...base.phase, setId: 9 },
    }
    expect(codes(broken)).toContain('ASSIGNMENT_LOCK')
  })

  it('R16.15 detects a turn vote whose voting team is the timed-out player team', () => {
    const vote = turnVoteState()
    if (vote.phase.kind !== 'turn_vote') throw new Error('phase')
    const broken: GameState = {
      ...vote,
      phase: { ...vote.phase, votingTeamId: 'A' },
    }
    expect(codes(broken)).toContain('VOTE_TEAM')
  })

  it('R16.16 detects a deadline that ends before it starts', () => {
    const base = questionState()
    if (base.phase.kind !== 'question') throw new Error('phase')
    const broken: GameState = {
      ...base,
      phase: {
        ...base.phase,
        deadline: { startsAtMs: 10, expiresAtMs: 1 },
      },
    }
    expect(codes(broken)).toContain('DEADLINE')
  })

  it('R16.17 detects an endgame vote whose locked set is already resolved', () => {
    const vote = endgameVoteState()
    const broken: GameState = {
      ...vote,
      awards: [
        {
          setId: 1,
          winningTeamId: 'A',
          declaringPlayerId: 'A1',
          outcome: 'correct',
        },
      ],
    }
    expect(codes(broken)).toContain('ENDGAME_LOCK')
  })

  it('R16.18 applyAction rejects a command against a state that already has a winner', () => {
    const finished = finishedState()
    const beforeFinished = JSON.stringify(finished)
    expect(
      applyAction(
        finished,
        playerCommand(finished, 'A1', { type: 'START_DECLARATION' }),
        { nowMs: NOW + 1, randomWords: [] },
      ),
    ).toMatchObject({ ok: false, error: { code: 'GAME_FINISHED' } })
    expect(JSON.stringify(finished)).toBe(beforeFinished)

    const broken: GameState = {
      ...finished,
      phase: {
        kind: 'question',
        phaseId: 4,
        activePlayerId: 'A1',
        deadline: { startsAtMs: NOW, expiresAtMs: NOW + 30_000 },
      },
    }
    expect(codes(broken)).toContain('UNFINISHED_WINNER')
    const beforeBroken = JSON.stringify(broken)
    expect(
      applyAction(
        broken,
        playerCommand(broken, 'A1', { type: 'START_DECLARATION' }),
        { nowMs: NOW + 1, randomWords: [] },
      ),
    ).toMatchObject({ ok: false, error: { code: 'INVARIANT_VIOLATION' } })
    expect(JSON.stringify(broken)).toBe(beforeBroken)
  })

  it('R16.19 public views omit hidden hands while a game is unfinished', () => {
    const state = questionState()
    const view = getPublicState(state)
    expect(view.finalHands).toBeNull()
    const serialized = JSON.stringify(view)
    for (const hand of state.hands) {
      for (const card of hand.cards) {
        expect(serialized.includes(card)).toBe(false)
      }
    }
    expect(validateInvariants(state)).toEqual([])
  })

  it('R16.20 a broken roster is rejected before any player action is applied', () => {
    const base = questionState()
    const broken: GameState = {
      ...base,
      seats: base.seats.map((seat, index) =>
        index === 1 ? { ...seat, playerId: 'A1' } : seat,
      ),
    }
    expect(codes(broken)).toContain('DUPLICATE_PLAYER')
    const before = JSON.stringify(broken)
    expect(
      applyAction(
        broken,
        playerCommand(broken, 'A1', { type: 'START_DECLARATION' }),
        { nowMs: NOW + 1, randomWords: [] },
      ),
    ).toMatchObject({ ok: false, error: { code: 'INVARIANT_VIOLATION' } })
    expect(JSON.stringify(broken)).toBe(before)
  })

  it('R16.21 selection cancellation leaves awards unchanged', () => {
    const selection = selectionState(22_000)
    const cancelled = applyAction(selection, timeoutCommand(selection), {
      nowMs: 15_000,
      randomWords: [],
    })
    expect(cancelled.ok).toBe(true)
    if (!cancelled.ok) return
    expect(cancelled.state.awards).toEqual([])
    expect(cancelled.state.hands).toEqual(selection.hands)
    expect(getPublicState(cancelled.state).scores).toEqual({ A: 0, B: 0 })
    expect(validateInvariants(cancelled.state)).toEqual([])
  })

  it('R16.22 a locked assignment rejects selecting a different set', () => {
    const assignment = assignmentState()
    const result = applyAction(
      assignment,
      playerCommand(assignment, 'A1', { type: 'SELECT_SET', setId: 2 }),
      { nowMs: NOW + 1, randomWords: [] },
    )
    expect(result).toMatchObject({
      ok: false,
      error: { code: 'INVALID_PHASE' },
    })
    expect(validateInvariants(assignment)).toEqual([])
  })

  it('R16 detects remaining roster, seating, phase, ballot, and volunteer breaks', () => {
    const base = questionState()
    expect(
      codes({ ...base, rulesetId: 'other' as GameState['rulesetId'] }),
    ).toContain('RULESET')
    expect(codes({ ...base, seats: base.seats.slice(0, 5) })).toContain(
      'ROSTER_SIZE',
    )
    expect(
      codes({
        ...base,
        seats: base.seats.map((seat, index) =>
          index === 1 ? { ...seat, seatIndex: 0 } : seat,
        ),
      }),
    ).toContain('DUPLICATE_SEAT')
    expect(
      codes({
        ...base,
        seats: base.seats.map((seat) =>
          seat.playerId === 'B1' ? { ...seat, teamId: 'A' } : seat,
        ),
      }),
    ).toContain('TEAM_SIZE')
    expect(
      codes({
        ...base,
        seats: base.seats.map((seat) =>
          seat.seatIndex === 1 ? { ...seat, teamId: 'A' } : seat,
        ),
      }),
    ).toContain('SEATING')
    expect(
      codes({
        ...base,
        hands: base.hands.map((hand, index) =>
          index === 0 ? { ...hand, playerId: 'Z9' } : hand,
        ),
      }),
    ).toContain('HAND_PLAYER')
    const finished = finishedState(5, 0)
    expect(
      codes({
        ...finished,
        awards: [
          ...finished.awards,
          {
            setId: 6,
            winningTeamId: 'A',
            declaringPlayerId: 'A1',
            outcome: 'correct',
          },
        ],
      }),
    ).toContain('SCORE_CAP')
    const teammate = teammateState()
    expect(
      codes({
        ...teammate,
        hands: teammate.hands.map((hand) =>
          hand.playerId === 'A1'
            ? { ...hand, cards: ['S:2'] }
            : hand.playerId === 'B1'
              ? { ...hand, cards: hand.cards.filter((card) => card !== 'S:2') }
              : hand,
        ),
      }),
    ).toContain('TEAMMATE_NONEMPTY')
    const vote = turnVoteState()
    if (vote.phase.kind !== 'turn_vote') throw new Error('phase')
    expect(
      codes({
        ...vote,
        phase: {
          ...vote.phase,
          vote: {
            ...vote.phase.vote,
            ballots: [
              { voterId: 'B1', candidateId: 'B1' },
              { voterId: 'B2', candidateId: 'B1' },
            ],
          },
        },
      }),
    ).toContain('MAJORITY_OPEN')
    expect(
      codes({
        ...vote,
        phase: {
          ...vote.phase,
          vote: {
            ...vote.phase.vote,
            ballots: [
              { voterId: 'B1', candidateId: 'B1' },
              { voterId: 'B2', candidateId: 'B2' },
              { voterId: 'B3', candidateId: 'B3' },
            ],
          },
        },
      }),
    ).toContain('SPLIT_OPEN')
    expect(
      codes({
        ...vote,
        phase: {
          ...vote.phase,
          vote: { ...vote.phase.vote, round: 4 as 1 },
        },
      }),
    ).toContain('VOTE_ROUND')
    expect(
      codes({
        ...vote,
        phase: {
          ...vote.phase,
          vote: {
            ...vote.phase.vote,
            ballots: [{ voterId: 'A1', candidateId: 'B1' }],
          },
        },
      }),
    ).toContain('BALLOT_TEAM')
    expect(
      codes({
        ...vote,
        phase: {
          ...vote.phase,
          vote: {
            ...vote.phase.vote,
            ballots: [
              { voterId: 'B1', candidateId: 'B1' },
              { voterId: 'B1', candidateId: 'B2' },
            ],
          },
        },
      }),
    ).toContain('BALLOT_DUP')
    expect(
      codes({
        ...vote,
        phase: {
          ...vote.phase,
          vote: {
            ...vote.phase.vote,
            ballots: [{ voterId: 'B1', candidateId: 'Z9' }],
          },
        },
      }),
    ).toContain('BALLOT_CANDIDATE')
    expect(codes(endgameIdleState())).toEqual([])
    const endVote = endgameVoteState()
    if (endVote.phase.kind !== 'endgame_vote') throw new Error('phase')
    expect(
      codes({
        ...endVote,
        phase: { ...endVote.phase, volunteers: ['B1'] },
      }),
    ).toContain('VOLUNTEER')
    expect(
      codes({
        ...questionState(),
        phase: {
          kind: 'question',
          phaseId: 4,
          activePlayerId: 'A1',
          deadline: { startsAtMs: NOW, expiresAtMs: NOW + 30_000 },
        },
        hands: endgameIdleState().hands,
      }),
    ).toContain('QUESTION_ENDGAME')
  })
})
