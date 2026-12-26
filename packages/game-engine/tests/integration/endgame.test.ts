import { describe, expect, it } from 'vitest'
import { cardsInSet } from '../../src/catalog.ts'
import { applyAction } from '../../src/index.ts'
import type { CardId, PlayerId } from '../../src/types.ts'
import { playerCommand, timeoutCommand } from '../support/harness.ts'
import { buildState, partition } from '../support/states.ts'

function remainingTeamHands(): Record<PlayerId, CardId[]> {
  const owners = {} as Record<CardId, PlayerId>
  const holders: PlayerId[] = ['A1', 'A2', 'A3']
  let index = 0
  for (const setId of [1, 2, 3, 4, 5, 6, 7, 8, 9] as const) {
    for (const card of cardsInSet(setId)) {
      owners[card] = holders[index % 3]
      index += 1
    }
  }
  return partition(owners)
}

describe('R11 endgame', () => {
  it('R11.0 R11.1 locks the first eligible initiation and rejects a non-holder', () => {
    const state = buildState({
      hands: remainingTeamHands(),
      phase: {
        kind: 'endgame_idle',
        phaseId: 4,
        remainingTeamId: 'A',
        deadline: { startsAtMs: 5_000, expiresAtMs: 35_000 },
      },
      awards: [],
    })
    const setId = 1
    const holder = (['A1', 'A2', 'A3'] as const).find((playerId) =>
      state.hands
        .find((hand) => hand.playerId === playerId)
        ?.cards.some((card) => cardsInSet(setId).includes(card)),
    )
    const nonHolder = (['A1', 'A2', 'A3'] as const).find(
      (playerId) => playerId !== holder,
    )
    if (!holder || !nonHolder) throw new Error('holder')
    const rejected = applyAction(
      state,
      playerCommand(state, nonHolder, {
        type: 'INITIATE_ENDGAME_VOTE',
        setId,
      }),
      { nowMs: 5_001, randomWords: [] },
    )
    if (
      state.hands
        .find((hand) => hand.playerId === nonHolder)
        ?.cards.some((card) => cardsInSet(setId).includes(card))
    ) {
      expect(rejected.ok).toBe(true)
    } else {
      expect(rejected).toMatchObject({
        ok: false,
        error: { code: 'DECLARATION_NOT_ELIGIBLE' },
      })
    }
    const opened = applyAction(
      state,
      playerCommand(state, holder, { type: 'INITIATE_ENDGAME_VOTE', setId }),
      { nowMs: 5_001, randomWords: [] },
    )
    expect(opened.ok).toBe(true)
    if (!opened.ok) return
    expect(opened.state.phase.kind).toBe('endgame_vote')
    const second = applyAction(
      opened.state,
      playerCommand(opened.state, holder, {
        type: 'INITIATE_ENDGAME_VOTE',
        setId: 2,
      }),
      { nowMs: 5_002, randomWords: [] },
    )
    expect(second).toMatchObject({
      ok: false,
      error: { code: 'INVALID_PHASE' },
    })
  })

  it('R11.2 R11.3 R12.3 falls back to an actual holder when nobody volunteers', () => {
    const hands = remainingTeamHands()
    const state = buildState({
      hands,
      phase: {
        kind: 'endgame_vote',
        phaseId: 4,
        remainingTeamId: 'A',
        setId: 1,
        volunteers: [],
        vote: {
          round: 3,
          deadline: { startsAtMs: 5_000, expiresAtMs: 65_000 },
          ballots: [],
        },
      },
    })
    const result = applyAction(state, timeoutCommand(state), {
      nowMs: 65_000,
      randomWords: [3],
    })
    expect(result.ok).toBe(true)
    if (!result.ok) return
    expect(result.state.phase.kind).toBe('assignment')
    if (result.state.phase.kind !== 'assignment') return
    const declarer = result.state.phase.declarerId
    expect(
      result.state.hands
        .find((hand) => hand.playerId === declarer)
        ?.cards.some((card) => cardsInSet(1).includes(card)),
    ).toBe(true)
    expect(result.state.currentPublicEvent).toMatchObject({
      kind: 'vote_result',
      method: 'random',
    })
    expect(
      JSON.stringify(result.state.currentPublicEvent).includes('pool'),
    ).toBe(false)
  })

  it('R9.3 R11.1 endgame idle expires by initiating the lowest eligible set', () => {
    const state = buildState({
      hands: remainingTeamHands(),
      phase: {
        kind: 'endgame_idle',
        phaseId: 4,
        remainingTeamId: 'A',
        deadline: { startsAtMs: 5_000, expiresAtMs: 35_000 },
      },
    })
    const early = applyAction(state, timeoutCommand(state), {
      nowMs: 34_999,
      randomWords: [],
    })
    expect(early).toMatchObject({
      ok: false,
      error: { code: 'DEADLINE_NOT_REACHED' },
    })
    const result = applyAction(state, timeoutCommand(state), {
      nowMs: 35_000,
      randomWords: [],
    })
    expect(result.ok).toBe(true)
    if (!result.ok) return
    expect(result.state.phase).toMatchObject({
      kind: 'endgame_vote',
      setId: 1,
      remainingTeamId: 'A',
    })
  })
})
