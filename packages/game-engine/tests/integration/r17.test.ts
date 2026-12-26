import { describe, expect, it } from 'vitest'
import { cardsInSet } from '../../src/catalog.ts'
import {
  getPlayerObservation,
  getPublicState,
  validateAction,
} from '../../src/index.ts'
import {
  applyOk,
  assignmentState,
  declarerEmptiedHands,
  emptyOpponentHands,
  endgameIdleState,
  endgameVoteState,
  expectReject,
  finishedState,
  fourPointEndgameAssignment,
  fourPointNormalAssignment,
  jokerRequestHands,
  lastOpponentCardHands,
  legalAssignment,
  nonHolderEndgameIdleState,
  NOW,
  opposingTeamOnlySetHands,
  questionState,
  remainingTeamHands,
  selectionState,
  teammateState,
  teamOwnsSetHands,
  trueAssignment,
  turnVoteState,
} from '../support/fixtures.ts'
import { playerCommand, startGame, timeoutCommand } from '../support/harness.ts'

describe('R17 acceptance scenarios', () => {
  it('R17 Initial deal: six players have nine unique cards each', () => {
    const state = startGame()
    expect(state.hands.map((hand) => hand.cards.length)).toEqual([
      9, 9, 9, 9, 9, 9,
    ])
    expect(new Set(state.hands.flatMap((hand) => hand.cards)).size).toBe(54)
  })

  it('R17 Request a card outside all sets represented in own hand: reject without changing state', () => {
    const state = questionState()
    expectReject(
      state,
      playerCommand(state, 'A1', {
        type: 'REQUEST_CARD',
        cardId: 'C:8',
        targetId: 'B1',
      }),
      NOW + 1,
      'ILLEGAL_REQUEST',
    )
  })

  it('R17 Request a card already held by requester: reject without changing state', () => {
    const state = questionState()
    expectReject(
      state,
      playerCommand(state, 'A1', {
        type: 'REQUEST_CARD',
        cardId: 'S:2',
        targetId: 'B1',
      }),
      NOW + 1,
      'ILLEGAL_REQUEST',
    )
  })

  it('R17 Request from teammate or empty-handed opponent: reject without changing state', () => {
    const state = questionState()
    expectReject(
      state,
      playerCommand(state, 'A1', {
        type: 'REQUEST_CARD',
        cardId: 'S:3',
        targetId: 'A2',
      }),
      NOW + 1,
      'INVALID_TARGET',
    )
    const empty = questionState(emptyOpponentHands())
    expectReject(
      empty,
      playerCommand(empty, 'A1', {
        type: 'REQUEST_CARD',
        cardId: 'S:3',
        targetId: 'B3',
      }),
      NOW + 1,
      'INVALID_TARGET',
    )
  })

  it('R17 Request a joker while holding an eight: legal if all other conditions pass', () => {
    const state = questionState(jokerRequestHands(true))
    expect(
      validateAction(
        state,
        playerCommand(state, 'A1', {
          type: 'REQUEST_CARD',
          cardId: 'JOKER:RED',
          targetId: 'B1',
        }),
        NOW + 1,
      ).ok,
    ).toBe(true)
  })

  it('R17 Request a joker while holding only cards from other sets: illegal', () => {
    const state = questionState(jokerRequestHands(false))
    expectReject(
      state,
      playerCommand(state, 'A1', {
        type: 'REQUEST_CARD',
        cardId: 'JOKER:RED',
        targetId: 'B3',
      }),
      NOW + 1,
      'ILLEGAL_REQUEST',
    )
  })

  it('R17 Successful request: card transfers, same active player, fresh 30 seconds', () => {
    const state = questionState()
    const hit = applyOk(
      state,
      playerCommand(state, 'A1', {
        type: 'REQUEST_CARD',
        cardId: 'S:3',
        targetId: 'B1',
      }),
      NOW + 1,
    )
    expect(hit.hands.find((hand) => hand.playerId === 'A1')?.cards).toContain(
      'S:3',
    )
    if (hit.phase.kind === 'question') {
      expect(hit.phase.activePlayerId).toBe('A1')
      expect(
        hit.phase.deadline.expiresAtMs - hit.phase.deadline.startsAtMs,
      ).toBe(30_000)
    }
  })

  it('R17 Failed request: no card transfer, targeted opponent becomes active', () => {
    const state = questionState()
    const miss = applyOk(
      state,
      playerCommand(state, 'A1', {
        type: 'REQUEST_CARD',
        cardId: 'S:3',
        targetId: 'B2',
      }),
      NOW + 1,
    )
    expect(
      miss.hands.find((hand) => hand.playerId === 'A1')?.cards,
    ).not.toContain('S:3')
    if (miss.phase.kind === 'question') {
      expect(miss.phase.activePlayerId).toBe('B2')
    }
  })

  it('R17 Successful request empties the opposing team final hand: final declaration stage begins if game not finished', () => {
    const state = questionState(lastOpponentCardHands())
    expect(
      applyOk(
        state,
        playerCommand(state, 'A1', {
          type: 'REQUEST_CARD',
          cardId: 'S:3',
          targetId: 'B1',
        }),
        NOW + 1,
      ).phase.kind,
    ).toBe('endgame_idle')
  })

  it('R17 Declare a set without owning a card from it: reject', () => {
    const selection = selectionState()
    expectReject(
      selection,
      playerCommand(selection, 'A1', { type: 'SELECT_SET', setId: 9 }),
      NOW + 1,
      'DECLARATION_NOT_ELIGIBLE',
    )
  })

  it('R17 Declare during another player normal turn: reject', () => {
    const question = questionState()
    expectReject(
      question,
      playerCommand(question, 'B1', { type: 'START_DECLARATION' }),
      NOW + 1,
      'UNAUTHORIZED_ACTOR',
    )
  })

  it('R17 Correct assignment of all six cards: declaring team scores and set is removed', () => {
    const state = assignmentState('normal', teamOwnsSetHands())
    const resolved = applyOk(
      state,
      playerCommand(state, 'A1', {
        type: 'SUBMIT_DECLARATION',
        assignments: trueAssignment(state, 1),
      }),
      NOW + 1,
    )
    expect(resolved.awards[0]).toMatchObject({
      setId: 1,
      winningTeamId: 'A',
      outcome: 'correct',
    })
    expect(
      resolved.hands.every((hand) =>
        cardsInSet(1).every((card) => !hand.cards.includes(card)),
      ),
    ).toBe(true)
  })

  it('R17 Incorrect teammate assignment: opposing team scores and set is removed', () => {
    const state = assignmentState('normal', teamOwnsSetHands())
    const assignments = trueAssignment(state, 1).map((entry) =>
      entry.cardId === 'S:4' ? { ...entry, ownerId: 'A3' as const } : entry,
    )
    const resolved = applyOk(
      state,
      playerCommand(state, 'A1', {
        type: 'SUBMIT_DECLARATION',
        assignments,
      }),
      NOW + 1,
    )
    expect(resolved.awards[0]).toMatchObject({
      winningTeamId: 'B',
      outcome: 'incorrect',
    })
  })

  it('R17 Opponent holds a card in declared set: opposing team scores and set is removed', () => {
    const state = assignmentState()
    const resolved = applyOk(
      state,
      playerCommand(state, 'A1', {
        type: 'SUBMIT_DECLARATION',
        assignments: legalAssignment(state, 'A1', 1),
      }),
      NOW + 1,
    )
    expect(resolved.awards[0]).toMatchObject({
      winningTeamId: 'B',
      outcome: 'incorrect',
    })
  })

  it('R17 Open declaration while question timer has 22 seconds left: suspend question timer and start 10-second selection timer', () => {
    const question = questionState()
    const opened = applyOk(
      question,
      playerCommand(question, 'A1', { type: 'START_DECLARATION' }),
      NOW + 8_000,
    )
    expect(opened.phase.kind).toBe('set_selection')
    if (opened.phase.kind === 'set_selection') {
      expect(opened.phase.savedQuestionRemainingMs).toBe(22_000)
      expect(
        opened.phase.deadline.expiresAtMs - opened.phase.deadline.startsAtMs,
      ).toBe(10_000)
    }
    expect(
      JSON.stringify(getPublicState(opened)).includes('savedQuestion'),
    ).toBe(false)
  })

  it('R17 Select eligible set before 10-second deadline: lock set and start fresh 60-second assignment timer', () => {
    const selection = selectionState(22_000)
    const locked = applyOk(
      selection,
      playerCommand(selection, 'A1', { type: 'SELECT_SET', setId: 1 }),
      NOW + 1,
    )
    expect(locked.phase.kind).toBe('assignment')
    if (locked.phase.kind === 'assignment') {
      expect(locked.phase.setId).toBe(1)
      expect(
        locked.phase.deadline.expiresAtMs - locked.phase.deadline.startsAtMs,
      ).toBe(60_000)
    }
  })

  it('R17 Attempt to select a set not held by declarer: reject privately and selection timer does not reset', () => {
    const selection = selectionState()
    const before =
      selection.phase.kind === 'set_selection' ? selection.phase.deadline : null
    expectReject(
      selection,
      playerCommand(selection, 'A1', { type: 'SELECT_SET', setId: 9 }),
      NOW + 1,
      'DECLARATION_NOT_ELIGIBLE',
    )
    expect(
      selection.phase.kind === 'set_selection' && selection.phase.deadline,
    ).toEqual(before)
  })

  it('R17 Set selection expires with 22 seconds originally remaining: cancel with no score or card change and same player resumes with 12 seconds', () => {
    const selection = selectionState(22_000)
    const resumed = applyOk(selection, timeoutCommand(selection), 15_000)
    expect(resumed.awards).toEqual([])
    expect(resumed.hands).toEqual(selection.hands)
    if (resumed.phase.kind === 'question') {
      expect(resumed.phase.activePlayerId).toBe('A1')
      expect(
        resumed.phase.deadline.expiresAtMs - resumed.phase.deadline.startsAtMs,
      ).toBe(12_000)
    }
  })

  it('R17 Set selection expires with 6 seconds originally remaining: cancel with no score or card change and initiate question-timeout vote', () => {
    const selection = selectionState(6_000)
    const vote = applyOk(selection, timeoutCommand(selection), 15_000)
    expect(vote.awards).toEqual([])
    expect(vote.hands).toEqual(selection.hands)
    expect(vote.phase.kind).toBe('turn_vote')
  })

  it('R17 Try to change or cancel a locked declaration: reject and assignment timer continues', () => {
    const assignment = assignmentState()
    const before =
      assignment.phase.kind === 'assignment' ? assignment.phase.deadline : null
    expectReject(
      assignment,
      playerCommand(assignment, 'A1', { type: 'SELECT_SET', setId: 2 }),
      NOW + 1,
      'INVALID_PHASE',
    )
    expectReject(
      assignment,
      playerCommand(assignment, 'A1', { type: 'START_DECLARATION' }),
      NOW + 1,
      'INVALID_PHASE',
    )
    expect(
      assignment.phase.kind === 'assignment' && assignment.phase.deadline,
    ).toEqual(before)
  })

  it('R17 Incomplete assignment reaches 60 seconds: opposing team scores and set is removed', () => {
    const assignment = assignmentState()
    const timed = applyOk(assignment, timeoutCommand(assignment), 65_000)
    expect(timed.awards[0]).toMatchObject({
      winningTeamId: 'B',
      outcome: 'assignment_timeout',
    })
  })

  it('R17 Endgame vote selects a declarer: locked set is retained and 60-second assignment timer starts without selection', () => {
    const vote = endgameVoteState(1, ['A1', 'A2'])
    const first = applyOk(
      vote,
      playerCommand(vote, 'A1', { type: 'CAST_VOTE', candidateId: 'A1' }),
      NOW + 1,
    )
    const selected = applyOk(
      first,
      playerCommand(first, 'A2', { type: 'CAST_VOTE', candidateId: 'A1' }),
      NOW + 2,
    )
    expect(selected.phase.kind).toBe('assignment')
    if (selected.phase.kind === 'assignment') {
      expect(selected.phase.mode).toBe('endgame')
      expect(selected.phase.setId).toBe(1)
      expect(selected.phase.declarerId).toBe('A1')
      expect(
        selected.phase.deadline.expiresAtMs -
          selected.phase.deadline.startsAtMs,
      ).toBe(60_000)
    }
  })

  it('R17 Declaration resolves and active player still has cards: same player receives fresh 30 seconds', () => {
    const assignment = assignmentState()
    const resolved = applyOk(
      assignment,
      playerCommand(assignment, 'A1', {
        type: 'SUBMIT_DECLARATION',
        assignments: legalAssignment(assignment, 'A1', 1),
      }),
      NOW + 1,
    )
    expect(resolved.phase.kind).toBe('question')
    if (resolved.phase.kind === 'question') {
      expect(resolved.phase.activePlayerId).toBe('A1')
      expect(
        resolved.phase.deadline.expiresAtMs -
          resolved.phase.deadline.startsAtMs,
      ).toBe(30_000)
    }
  })

  it('R17 Teammate selection expires: random eligible teammate is selected and announced as random', () => {
    const state = teammateState()
    const expires =
      state.phase.kind === 'teammate_selection'
        ? state.phase.deadline.expiresAtMs
        : 0
    const timedOut = applyOk(state, timeoutCommand(state), expires, [0])
    expect(timedOut.phase.kind).toBe('question')
    expect(timedOut.currentPublicEvent).toMatchObject({
      kind: 'teammate_selected',
      method: 'random',
    })
  })

  it('R17 Active player loses all cards through a declaration: eligible teammate is selected unless endgame or victory takes precedence', () => {
    const assignment = assignmentState('normal', declarerEmptiedHands())
    const resolved = applyOk(
      assignment,
      playerCommand(assignment, 'A1', {
        type: 'SUBMIT_DECLARATION',
        assignments: legalAssignment(assignment, 'A1', 1),
      }),
      NOW + 1,
    )
    expect(resolved.phase.kind).toBe('teammate_selection')
    const endgame = assignmentState('normal', opposingTeamOnlySetHands())
    expect(
      applyOk(
        endgame,
        playerCommand(endgame, 'A1', {
          type: 'SUBMIT_DECLARATION',
          assignments: legalAssignment(endgame, 'A1', 1),
        }),
        NOW + 1,
      ).phase.kind,
    ).toBe('endgame_idle')
  })

  it('R17 Normal question timer expires: opposing team votes for next active player and no points are awarded', () => {
    const question = questionState()
    const vote = applyOk(question, timeoutCommand(question), 35_000)
    expect(vote.awards).toEqual([])
    expect(vote.phase.kind).toBe('turn_vote')
    if (vote.phase.kind === 'turn_vote') {
      expect(vote.phase.votingTeamId).toBe('B')
    }
  })

  it('R17 Two teammates vote for same eligible candidate: candidate selected', () => {
    const vote = turnVoteState()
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
    if (majority.phase.kind === 'question') {
      expect(majority.phase.activePlayerId).toBe('B1')
    }
  })

  it('R17 Three voting rounds end without majority: random eligible candidate selected', () => {
    const fallback = applyOk(
      turnVoteState(3),
      timeoutCommand(turnVoteState(3)),
      65_000,
      [1],
    )
    expect(fallback.currentPublicEvent).toMatchObject({ method: 'random' })
    expect(fallback.phase.kind).toBe('question')
  })

  it('R17 Endgame initiation by non-holder: reject without exposing other holders', () => {
    const idle = nonHolderEndgameIdleState()
    const result = validateAction(
      idle,
      playerCommand(idle, 'A1', {
        type: 'INITIATE_ENDGAME_VOTE',
        setId: 2,
      }),
      NOW + 1,
    )
    expect(result).toMatchObject({
      ok: false,
      error: { code: 'DECLARATION_NOT_ELIGIBLE' },
    })
    expect(JSON.stringify(result)).not.toMatch(/A2|A3/)
  })

  it('R17 Endgame initiation expires: lowest-numbered eligible unresolved set is locked and voting starts', () => {
    const idle = endgameIdleState()
    const expires =
      idle.phase.kind === 'endgame_idle' ? idle.phase.deadline.expiresAtMs : 0
    const timedOut = applyOk(idle, timeoutCommand(idle), expires)
    expect(timedOut.phase).toMatchObject({
      kind: 'endgame_vote',
      setId: 1,
      remainingTeamId: 'A',
    })
  })

  it('R17 Two endgame sets initiated simultaneously: first accepted operation locks its set and the other initiation is rejected', () => {
    const idle = endgameIdleState()
    const opened = applyOk(
      idle,
      playerCommand(idle, 'A1', { type: 'INITIATE_ENDGAME_VOTE', setId: 1 }),
      NOW + 1,
    )
    expectReject(
      opened,
      playerCommand(opened, 'A2', { type: 'INITIATE_ENDGAME_VOTE', setId: 2 }),
      NOW + 2,
      'INVALID_PHASE',
    )
  })

  it('R17 No endgame volunteers in three rounds: randomly select an eligible holder privately', () => {
    const fallback = applyOk(
      endgameVoteState(3),
      timeoutCommand(endgameVoteState(3)),
      65_000,
      [0],
    )
    expect(fallback.phase.kind).toBe('assignment')
    expect(fallback.currentPublicEvent).toMatchObject({ method: 'random' })
    expect(JSON.stringify(getPublicState(fallback))).not.toMatch(
      /pool|holders|eligible/,
    )
  })

  it('R17 Endgame declaration by non-selected player: reject', () => {
    const assigned = applyOk(
      endgameVoteState(3),
      timeoutCommand(endgameVoteState(3)),
      65_000,
      [0],
    )
    if (assigned.phase.kind !== 'assignment') throw new Error('phase')
    const declarerId = assigned.phase.declarerId
    const outsider = (['A1', 'A2', 'A3'] as const).find(
      (playerId) => playerId !== declarerId,
    )!
    expectReject(
      assigned,
      playerCommand(assigned, outsider, {
        type: 'SUBMIT_DECLARATION',
        assignments: legalAssignment(assigned, declarerId, 1),
      }),
      65_001,
      'UNAUTHORIZED_ACTOR',
    )
  })

  it('R17 Incorrect final declaration: empty team scores', () => {
    const state = assignmentState('endgame', remainingTeamHands())
    const assignments = trueAssignment(state, 1).map((entry, index) =>
      index === 1
        ? {
            ...entry,
            ownerId: entry.ownerId === 'A2' ? ('A3' as const) : ('A2' as const),
          }
        : entry,
    )
    const resolved = applyOk(
      state,
      playerCommand(state, 'A1', {
        type: 'SUBMIT_DECLARATION',
        assignments,
      }),
      NOW + 1,
    )
    expect(resolved.awards[0]).toMatchObject({
      winningTeamId: 'B',
      outcome: 'incorrect',
    })
  })

  it('R17 A team reaches five points during normal play or endgame: stop all gameplay and reveal remaining hands', () => {
    const normal = fourPointNormalAssignment()
    const finishedNormal = applyOk(
      normal,
      playerCommand(normal, 'A1', {
        type: 'SUBMIT_DECLARATION',
        assignments: trueAssignment(normal, 5),
      }),
      NOW + 1,
    )
    expect(finishedNormal.phase.kind).toBe('finished')
    expect(getPublicState(finishedNormal).finalHands).not.toBeNull()
    const endgame = fourPointEndgameAssignment()
    const finishedEndgame = applyOk(
      endgame,
      playerCommand(endgame, 'A1', {
        type: 'SUBMIT_DECLARATION',
        assignments: trueAssignment(endgame, 5),
      }),
      NOW + 1,
    )
    expect(finishedEndgame.phase.kind).toBe('finished')
    expect(getPublicState(finishedEndgame).finalHands).not.toBeNull()
  })

  it('R17 Player attempts to access another player private hand: reject or return only authorized information', () => {
    const question = questionState()
    const observation = getPlayerObservation(question, 'A1', NOW)
    expect(observation.ownHand).toEqual(
      question.hands.find((hand) => hand.playerId === 'A1')?.cards,
    )
    for (const other of question.hands) {
      if (other.playerId === 'A1') continue
      for (const card of other.cards) {
        if (!observation.ownHand.includes(card)) {
          expect(JSON.stringify(observation.public).includes(card)).toBe(false)
        }
      }
    }
    expect(() => getPlayerObservation(question, 'nobody', NOW)).toThrow()
  })

  it('R17 Player attempts to submit a duplicate declaration or old timer callback: no duplicate scoring or card removal', () => {
    const assignment = assignmentState()
    const once = applyOk(
      assignment,
      playerCommand(assignment, 'A1', {
        type: 'SUBMIT_DECLARATION',
        assignments: legalAssignment(assignment, 'A1', 1),
      }),
      NOW + 1,
    )
    expectReject(
      once,
      playerCommand(assignment, 'A1', {
        type: 'SUBMIT_DECLARATION',
        assignments: legalAssignment(assignment, 'A1', 1),
      }),
      NOW + 2,
      'STALE_PHASE',
    )
    expect(once.awards).toHaveLength(1)
    const finished = finishedState()
    expectReject(finished, timeoutCommand(finished), NOW + 1, 'GAME_FINISHED')
  })
})
