import { describe, expect, it } from 'vitest'
import {
  getLegalActions,
  getPlayerObservation,
  getPublicState,
  validateAction,
  validateInvariants,
} from '../../src/index.ts'
import { canonicalCardIds } from '../../src/catalog.ts'
import {
  NOW,
  phaseStates,
  PLAYERS,
  questionState,
  sampleAction,
} from '../support/fixtures.ts'
import { playerCommand } from '../support/harness.ts'
import type { GameState } from '../../src/types.ts'
import type {
  LegalActionsView,
  PublicGameView,
  PublicPhaseView,
} from '../../src/client-types.ts'

function swapHidden(state: GameState, observer: string): GameState | null {
  const others = state.hands.filter(
    (hand) => hand.playerId !== observer && hand.cards.length > 0,
  )
  for (let leftIndex = 0; leftIndex < others.length; leftIndex += 1) {
    for (
      let rightIndex = leftIndex + 1;
      rightIndex < others.length;
      rightIndex += 1
    ) {
      const left = others[leftIndex]
      const right = others[rightIndex]
      for (const leftCard of left.cards) {
        for (const rightCard of right.cards) {
          const hands = state.hands.map((hand) => {
            if (hand.playerId === left.playerId) {
              return {
                playerId: hand.playerId,
                cards: hand.cards.map((card) =>
                  card === leftCard ? rightCard : card,
                ),
              }
            }
            if (hand.playerId === right.playerId) {
              return {
                playerId: hand.playerId,
                cards: hand.cards.map((card) =>
                  card === rightCard ? leftCard : card,
                ),
              }
            }
            return hand
          })
          const swapped = { ...state, hands }
          if (validateInvariants(swapped).length === 0) return swapped
        }
      }
    }
  }
  return null
}

const PUBLIC_KEYS = [
  'awardedSets',
  'currentPublicEvent',
  'finalHands',
  'gameId',
  'latestRequest',
  'phase',
  'phaseId',
  'players',
  'revision',
  'scores',
]

const PHASE_KEYS: Record<PublicPhaseView['kind'], readonly string[]> = {
  question: ['activePlayerId', 'deadline', 'kind', 'phaseId'],
  set_selection: ['deadline', 'declarerId', 'kind', 'phaseId'],
  assignment: ['deadline', 'declarerId', 'kind', 'mode', 'phaseId', 'setId'],
  teammate_selection: ['deadline', 'kind', 'outgoingPlayerId', 'phaseId'],
  turn_vote: [
    'candidateIds',
    'deadline',
    'kind',
    'phaseId',
    'round',
    'tally',
    'votingTeamId',
  ],
  endgame_idle: ['deadline', 'kind', 'phaseId', 'remainingTeamId'],
  endgame_vote: [
    'deadline',
    'kind',
    'phaseId',
    'remainingTeamId',
    'round',
    'setId',
    'tally',
    'volunteerIds',
  ],
  finished: ['kind', 'phaseId', 'winningTeamId'],
}

const LEGAL_KEYS: Record<LegalActionsView['kind'], readonly string[]> = {
  none: ['kind'],
  question: ['canStartDeclaration', 'kind', 'requests'],
  set_selection: ['eligibleSetIds', 'kind'],
  assignment: ['choices', 'fixedSelfCards', 'kind', 'setId'],
  teammate_selection: ['eligibleTeammateIds', 'kind'],
  endgame_idle: ['eligibleSetIds', 'kind'],
  voting: [
    'canVolunteer',
    'canVote',
    'candidateIds',
    'kind',
    'ownBallot',
    'round',
  ],
}

function walkStrings(value: unknown, found: string[]): void {
  if (typeof value === 'string') {
    found.push(value)
    return
  }
  if (Array.isArray(value)) {
    for (const item of value) walkStrings(item, found)
    return
  }
  if (value && typeof value === 'object') {
    for (const item of Object.values(value)) walkStrings(item, found)
  }
}

function hiddenCards(state: GameState, observer: string): string[] {
  const own = new Set(
    state.hands.find((hand) => hand.playerId === observer)?.cards ?? [],
  )
  const allowed = new Set<string>(own)
  if (state.latestRequest) allowed.add(state.latestRequest.cardId)
  if (state.phase.kind === 'finished') {
    for (const hand of state.hands) {
      for (const card of hand.cards) allowed.add(card)
    }
  }
  return canonicalCardIds().filter((card) => !allowed.has(card))
}

describe('R13 isolation, leak scan, allowlist, error parity', () => {
  it('R13.2 paired hidden swaps keep public views, observations, and legal actions identical', () => {
    for (const state of Object.values(phaseStates())) {
      if (state.phase.kind === 'finished') continue
      for (const observer of PLAYERS) {
        const swapped = swapHidden(state, observer)
        if (!swapped) continue
        expect(JSON.stringify(getPublicState(swapped))).toBe(
          JSON.stringify(getPublicState(state)),
        )
        expect(
          JSON.stringify(getPlayerObservation(swapped, observer, NOW + 1)),
        ).toBe(JSON.stringify(getPlayerObservation(state, observer, NOW + 1)))
        expect(
          JSON.stringify(getLegalActions(swapped, observer, NOW + 1)),
        ).toBe(JSON.stringify(getLegalActions(state, observer, NOW + 1)))
      }
    }
  })

  it('R13.2 error parity holds across a hidden swap for the observer command set', () => {
    for (const state of Object.values(phaseStates())) {
      if (state.phase.kind === 'finished') continue
      for (const observer of PLAYERS) {
        const swapped = swapHidden(state, observer)
        if (!swapped) continue
        for (const cardId of canonicalCardIds()) {
          for (const targetId of PLAYERS) {
            const command = {
              type: 'REQUEST_CARD' as const,
              cardId,
              targetId,
            }
            expect(
              validateAction(
                state,
                playerCommand(state, observer, command),
                NOW + 1,
              ),
            ).toEqual(
              validateAction(
                swapped,
                playerCommand(swapped, observer, command),
                NOW + 1,
              ),
            )
          }
        }
        for (const type of [
          'START_DECLARATION',
          'SELECT_SET',
          'SUBMIT_DECLARATION',
          'SELECT_TEAMMATE',
          'INITIATE_ENDGAME_VOTE',
          'VOLUNTEER',
          'CAST_VOTE',
        ] as const) {
          const action = sampleAction(type)
          if (action.type === 'TIMER_EXPIRED') continue
          expect(
            validateAction(
              state,
              playerCommand(state, observer, action),
              NOW + 1,
            ),
          ).toEqual(
            validateAction(
              swapped,
              playerCommand(swapped, observer, action),
              NOW + 1,
            ),
          )
        }
      }
    }
  })

  it('R13.1 allowlist keys stay exact for every phase', () => {
    for (const state of Object.values(phaseStates())) {
      const view: PublicGameView = getPublicState(state)
      expect(Object.keys(view).sort()).toEqual(PUBLIC_KEYS)
      expect(Object.keys(view.phase).sort()).toEqual(
        PHASE_KEYS[view.phase.kind].slice().sort(),
      )
      if ('deadline' in view.phase) {
        expect(Object.keys(view.phase.deadline).sort()).toEqual([
          'expiresAtMs',
          'startsAtMs',
        ])
      }
      for (const player of view.players) {
        expect(Object.keys(player).sort()).toEqual([
          'cardCount',
          'playerId',
          'seatIndex',
          'teamId',
        ])
      }
      for (const award of view.awardedSets) {
        expect(Object.keys(award).sort()).toEqual(['setId', 'winningTeamId'])
      }
      for (const observer of PLAYERS) {
        const observation = getPlayerObservation(state, observer, NOW)
        expect(Object.keys(observation).sort()).toEqual([
          'legalActions',
          'ownHand',
          'playerId',
          'public',
        ])
        expect(Object.keys(observation.legalActions).sort()).toEqual(
          LEGAL_KEYS[observation.legalActions.kind].slice().sort(),
        )
      }
    }
  })

  it('R13.2 leak scan finds no hidden cards, tape words, saved question time, or other ballots', () => {
    for (const state of Object.values(phaseStates())) {
      const view = getPublicState(state)
      const publicStrings: string[] = []
      walkStrings(view, publicStrings)
      expect(JSON.stringify(view).includes('savedQuestionRemainingMs')).toBe(
        false,
      )
      expect(JSON.stringify(view).includes('randomWords')).toBe(false)
      expect(JSON.stringify(view).includes('voterId')).toBe(false)
      if (state.phase.kind !== 'finished') {
        expect(view.finalHands).toBeNull()
        for (const card of canonicalCardIds()) {
          if (state.latestRequest?.cardId === card) continue
          expect(publicStrings.includes(card)).toBe(false)
        }
      }
      for (const hand of state.hands) {
        const observation = getPlayerObservation(state, hand.playerId, NOW)
        const serialized = JSON.stringify(observation)
        expect(serialized.includes('savedQuestionRemainingMs')).toBe(false)
        expect(serialized.includes('randomWords')).toBe(false)
        expect(observation.ownHand).toEqual(hand.cards)
        const leaked = hiddenCards(state, hand.playerId)
        const publicStrings: string[] = []
        walkStrings(observation.public, publicStrings)
        for (const card of leaked) {
          expect(publicStrings.includes(card)).toBe(false)
          expect(
            observation.ownHand.includes(card as (typeof hand.cards)[number]),
          ).toBe(false)
        }
        const error = validateAction(
          state,
          playerCommand(state, hand.playerId, {
            type: 'REQUEST_CARD',
            cardId: 'S:3',
            targetId: 'B1',
          }),
          NOW + 1,
        )
        const errorStrings: string[] = []
        walkStrings(error, errorStrings)
        for (const card of leaked) {
          expect(errorStrings.includes(card)).toBe(false)
        }
      }
    }
  })

  it('R13.2 mutating a returned view does not change state', () => {
    const state = questionState()
    const view = getPublicState(state)
    const first = view.players[0] as { cardCount: number }
    first.cardCount = 0
    expect(getPublicState(state).players[0].cardCount).toBe(9)
    const observation = getPlayerObservation(state, 'A1', NOW)
    const hand = observation.ownHand as string[]
    hand.pop()
    expect(getPlayerObservation(state, 'A1', NOW).ownHand).toHaveLength(9)
  })

  it('R13.3 endgame volunteer signal exposes no card detail', () => {
    const vote = phaseStates().endgame_vote
    const view = getPublicState(vote)
    expect(view.phase.kind).toBe('endgame_vote')
    if (view.phase.kind !== 'endgame_vote') return
    expect(view.phase.volunteerIds).toEqual([])
    const serialized = JSON.stringify(view)
    for (const card of canonicalCardIds()) {
      expect(serialized.includes(card)).toBe(false)
    }
  })
})
