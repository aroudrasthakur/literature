import {
  cardsInSet,
  RULESET,
  validateInvariants,
  type CardId,
  type GamePhase,
  type GameState,
  type PlayerId,
  type SetAward,
  type SetId,
  type TeamId,
} from '@literature/game-engine'
import { sortCardIds } from '@literature/game-engine/client'
import { NOW, PLAYERS, SEATS } from './seats.ts'

export const QUESTION_HANDS: Record<PlayerId, CardId[]> = {
  A1: ['S:2', 'S:4', 'C:2', 'H:2', 'D:2', 'S:9', 'C:9', 'H:9', 'D:9'],
  B1: ['S:3', 'S:5', 'C:3', 'H:3', 'D:3', 'S:10', 'C:10', 'H:10', 'D:10'],
  A2: ['S:6', 'C:4', 'C:5', 'H:4', 'H:5', 'D:4', 'D:5', 'S:J', 'C:J'],
  B2: ['S:7', 'C:6', 'C:7', 'H:6', 'H:7', 'D:6', 'D:7', 'S:Q', 'C:Q'],
  A3: ['H:J', 'H:Q', 'H:K', 'H:A', 'D:J', 'D:Q', 'D:K', 'D:A', 'C:8'],
  B3: [
    'S:8',
    'H:8',
    'D:8',
    'JOKER:RED',
    'JOKER:BLACK',
    'S:K',
    'S:A',
    'C:K',
    'C:A',
  ],
}

function deadline(startsAtMs: number, durationMs: number) {
  return { startsAtMs, expiresAtMs: startsAtMs + durationMs }
}

export function partition(
  owners: Readonly<Record<CardId, PlayerId>>,
): Record<PlayerId, CardId[]> {
  const hands: Record<PlayerId, CardId[]> = {
    A1: [],
    B1: [],
    A2: [],
    B2: [],
    A3: [],
    B3: [],
  }
  for (const [cardId, playerId] of Object.entries(owners) as [
    CardId,
    PlayerId,
  ][]) {
    hands[playerId].push(cardId)
  }
  return hands
}

export function buildState(options: {
  hands: Readonly<Record<PlayerId, readonly CardId[]>>
  phase: GamePhase
  awards?: readonly SetAward[]
  revision?: number
  nowMs?: number
  requireInvariants?: boolean
}): GameState {
  const state: GameState = {
    gameId: 'eval-fixture',
    rulesetId: RULESET.id,
    revision: options.revision ?? 4,
    lastAcceptedAtMs: options.nowMs ?? NOW,
    seats: SEATS.map((seat) => ({ ...seat })),
    hands: SEATS.map((seat) => ({
      playerId: seat.playerId,
      cards: sortCardIds([...(options.hands[seat.playerId] ?? [])]),
    })),
    awards: options.awards ? options.awards.map((award) => ({ ...award })) : [],
    latestRequest: null,
    currentPublicEvent: null,
    phase: options.phase,
  }
  if (options.requireInvariants !== false) {
    const violations = validateInvariants(state)
    if (violations.length > 0) {
      throw new Error(
        `invalid fixture: ${violations.map((item) => item.code).join(',')}`,
      )
    }
  }
  return state
}

function turnVoteFixture(round: 1 | 2 | 3): GameState {
  return buildState({
    hands: QUESTION_HANDS,
    phase: {
      kind: 'turn_vote',
      phaseId: 4,
      timedOutPlayerId: 'A1',
      votingTeamId: 'B',
      vote: { round, deadline: deadline(NOW, 60_000), ballots: [] },
    },
  })
}

export function dealWithSetOwners(
  setId: SetId,
  setOwners: readonly PlayerId[],
): Record<PlayerId, CardId[]> {
  const owners = {} as Record<CardId, PlayerId>
  const setCards = cardsInSet(setId)
  setCards.forEach((cardId, index) => {
    owners[cardId] = setOwners[index] ?? 'A1'
  })
  const restPlayers: PlayerId[] = ['A1', 'B1', 'A2', 'B2', 'A3', 'B3']
  let cursor = 0
  for (const other of [1, 2, 3, 4, 5, 6, 7, 8, 9] as const) {
    if (other === setId) continue
    for (const cardId of cardsInSet(other)) {
      owners[cardId] = restPlayers[cursor % restPlayers.length]
      cursor += 1
    }
  }
  return partition(owners)
}

export function assignmentStateFor(
  setId: SetId,
  setOwners: readonly PlayerId[],
  declarerId: PlayerId = 'A1',
): GameState {
  return buildState({
    hands: dealWithSetOwners(setId, setOwners),
    phase: {
      kind: 'assignment',
      phaseId: 4,
      mode: 'normal',
      declarerId,
      setId,
      deadline: deadline(NOW, 60_000),
    },
  })
}

function selectionState(savedQuestionRemainingMs: number): GameState {
  return buildState({
    hands: QUESTION_HANDS,
    phase: {
      kind: 'set_selection',
      phaseId: 4,
      declarerId: 'A1',
      savedQuestionRemainingMs,
      deadline: deadline(NOW, 10_000),
    },
  })
}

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

function awardsFor(
  winningTeamId: TeamId,
  setIds: readonly SetId[],
  declaringPlayerId: PlayerId,
): SetAward[] {
  return setIds.map((setId) => ({
    setId,
    winningTeamId,
    declaringPlayerId,
    outcome: 'correct' as const,
  }))
}

export function finishedState(scoreA: number, scoreB: number): GameState {
  const allSets = [1, 2, 3, 4, 5, 6, 7, 8, 9] as const
  const aSets = allSets.slice(0, scoreA)
  const bSets = allSets.slice(scoreA, scoreA + scoreB)
  const awards = [
    ...awardsFor('A', aSets, 'A1'),
    ...awardsFor('B', bSets, 'B1'),
  ]
  const awarded = new Set(awards.map((award) => award.setId))
  const remaining: CardId[] = []
  for (const setId of [1, 2, 3, 4, 5, 6, 7, 8, 9] as const) {
    if (!awarded.has(setId)) remaining.push(...cardsInSet(setId))
  }
  const hands: Record<PlayerId, CardId[]> = {
    A1: [],
    B1: [],
    A2: [],
    B2: [],
    A3: [],
    B3: [],
  }
  remaining.forEach((card, index) => {
    hands[PLAYERS[index % 6]].push(card)
  })
  return buildState({
    hands,
    awards,
    phase: {
      kind: 'finished',
      phaseId: 20,
      winningTeamId: scoreA === 5 ? 'A' : 'B',
    },
  })
}

export function teammateHands(): Record<PlayerId, CardId[]> {
  return {
    A1: [],
    B1: ['S:2', 'S:3', 'S:4', 'S:5', 'S:6', 'S:7', 'C:2', 'C:3', 'C:4'],
    A2: ['C:5', 'C:6', 'C:7', 'H:2', 'H:3', 'H:4', 'H:5', 'H:6', 'H:7'],
    B2: ['D:2', 'D:3', 'D:4', 'D:5', 'D:6', 'D:7', 'S:9', 'S:10', 'S:J'],
    A3: ['S:Q', 'S:K', 'S:A', 'C:9', 'C:10', 'C:J', 'C:Q', 'C:K', 'C:A'],
    B3: [
      'H:9',
      'H:10',
      'H:J',
      'H:Q',
      'H:K',
      'H:A',
      'D:9',
      'D:10',
      'D:J',
      'D:Q',
      'D:K',
      'D:A',
      'C:8',
      'H:8',
      'D:8',
      'S:8',
      'JOKER:RED',
      'JOKER:BLACK',
    ],
  }
}

export const FIXTURES: Record<string, () => GameState> = {
  'question-standard': () =>
    buildState({
      hands: QUESTION_HANDS,
      phase: {
        kind: 'question',
        phaseId: 4,
        activePlayerId: 'A1',
        deadline: deadline(NOW, 30_000),
      },
    }),
  'question-a3': () =>
    buildState({
      hands: QUESTION_HANDS,
      phase: {
        kind: 'question',
        phaseId: 4,
        activePlayerId: 'A3',
        deadline: deadline(NOW, 30_000),
      },
    }),
  'selection-standard': () => selectionState(22_000),
  'selection-30s': () => selectionState(30_000),
  'selection-11s': () => selectionState(11_000),
  'selection-10s': () => selectionState(10_000),
  'selection-9s': () => selectionState(9_000),
  'selection-6s': () => selectionState(6_000),
  'selection-1ms': () => selectionState(1),
  'assignment-set1': () =>
    buildState({
      hands: QUESTION_HANDS,
      phase: {
        kind: 'assignment',
        phaseId: 4,
        mode: 'normal',
        declarerId: 'A1',
        setId: 1,
        deadline: deadline(NOW, 60_000),
      },
    }),
  'assignment-empty-teammate': () =>
    buildState({
      hands: {
        A1: ['S:2', 'S:4', 'C:2', 'H:2', 'D:2', 'S:9', 'C:9', 'H:9', 'D:9'],
        B1: ['S:3', 'S:5', 'C:3', 'H:3', 'D:3', 'S:10', 'C:10', 'H:10', 'D:10'],
        A2: ['S:6', 'C:4', 'C:5', 'H:4', 'H:5', 'D:4', 'D:5', 'S:J', 'C:J'],
        B2: ['S:7', 'C:6', 'C:7', 'H:6', 'H:7', 'D:6', 'D:7', 'S:Q', 'C:Q'],
        A3: [],
        B3: [
          'S:8',
          'H:8',
          'D:8',
          'JOKER:RED',
          'JOKER:BLACK',
          'S:K',
          'S:A',
          'C:K',
          'C:A',
          'H:J',
          'H:Q',
          'H:K',
          'H:A',
          'D:J',
          'D:Q',
          'D:K',
          'D:A',
          'C:8',
        ],
      },
      phase: {
        kind: 'assignment',
        phaseId: 4,
        mode: 'normal',
        declarerId: 'A1',
        setId: 1,
        deadline: deadline(NOW, 60_000),
      },
    }),
  'assignment-four-b': () => {
    const awards = awardsFor('B', [1, 2, 3, 4], 'B1')
    const remaining: CardId[] = []
    for (const setId of [5, 6, 7, 8, 9] as const) {
      remaining.push(...cardsInSet(setId))
    }
    const owners = {} as Record<CardId, PlayerId>
    const setCards = cardsInSet(5)
    setCards.forEach((card, index) => {
      owners[card] = index < 3 ? 'A1' : 'A2'
    })
    const holders: PlayerId[] = ['A2', 'A3', 'B1']
    remaining
      .filter((card) => !setCards.includes(card))
      .forEach((card, index) => {
        owners[card] = holders[index % holders.length]
      })
    return buildState({
      hands: partition(owners),
      awards,
      phase: {
        kind: 'assignment',
        phaseId: 4,
        mode: 'normal',
        declarerId: 'A1',
        setId: 5,
        deadline: deadline(NOW, 60_000),
      },
    })
  },
  'assignment-set1-team-a': () =>
    buildState({
      hands: {
        ...QUESTION_HANDS,
        A1: ['S:2', 'S:3', 'S:4', 'S:5', 'C:2', 'H:2', 'D:2', 'S:9', 'C:9'],
        B1: ['H:9', 'D:9', 'C:3', 'H:3', 'D:3', 'S:10', 'C:10', 'H:10', 'D:10'],
        A2: ['S:6', 'S:7', 'C:4', 'C:5', 'H:4', 'H:5', 'D:4', 'D:5', 'S:J'],
        B2: ['C:J', 'C:6', 'C:7', 'H:6', 'H:7', 'D:6', 'D:7', 'S:Q', 'C:Q'],
      },
      phase: {
        kind: 'assignment',
        phaseId: 4,
        mode: 'normal',
        declarerId: 'A1',
        setId: 1,
        deadline: deadline(NOW, 60_000),
      },
    }),
  'teammate-a1-empty': () =>
    buildState({
      hands: teammateHands(),
      phase: {
        kind: 'teammate_selection',
        phaseId: 4,
        outgoingPlayerId: 'A1',
        deadline: deadline(NOW, 30_000),
      },
    }),
  'turn-vote-round-1': () => turnVoteFixture(1),
  'turn-vote-round-3': () => turnVoteFixture(3),
  'endgame-idle-a': () =>
    buildState({
      hands: remainingTeamHands(),
      phase: {
        kind: 'endgame_idle',
        phaseId: 4,
        remainingTeamId: 'A',
        deadline: deadline(NOW, 30_000),
      },
    }),
  'endgame-vote-set1': () =>
    buildState({
      hands: remainingTeamHands(),
      phase: {
        kind: 'endgame_vote',
        phaseId: 4,
        remainingTeamId: 'A',
        setId: 1,
        volunteers: [],
        vote: { round: 1, deadline: deadline(NOW, 60_000), ballots: [] },
      },
    }),
  'endgame-assignment-set1': () =>
    buildState({
      hands: remainingTeamHands(),
      phase: {
        kind: 'assignment',
        phaseId: 4,
        mode: 'endgame',
        remainingTeamId: 'A',
        declarerId: 'A1',
        setId: 1,
        deadline: deadline(NOW, 60_000),
      },
    }),
  'finished-5-0': () => finishedState(5, 0),
  'finished-5-1': () => finishedState(5, 1),
  'finished-5-2': () => finishedState(5, 2),
  'finished-5-3': () => finishedState(5, 3),
  'finished-5-4': () => finishedState(5, 4),
  'finished-0-5': () => finishedState(0, 5),
  'finished-1-5': () => finishedState(1, 5),
  'finished-2-5': () => finishedState(2, 5),
  'finished-3-5': () => finishedState(3, 5),
  'finished-4-5': () => finishedState(4, 5),
}

export function resolveFixture(ref: string): GameState {
  const builder = FIXTURES[ref]
  if (!builder) throw new Error(`Unknown fixtureRef: ${ref}`)
  return builder()
}

export function listFixtureRefs(): string[] {
  return Object.keys(FIXTURES).sort()
}
