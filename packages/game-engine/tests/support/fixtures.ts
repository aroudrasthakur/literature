import { cardsInSet } from '../../src/catalog.ts'
import { applyAction, getCurrentDeadline } from '../../src/index.ts'
import type {
  CardId,
  Command,
  GamePhase,
  GameState,
  PlayerAction,
  PlayerId,
  SetAward,
  SetId,
  TeamId,
} from '../../src/types.ts'
import {
  apply,
  expectInvariants,
  playerCommand,
  timeoutCommand,
} from './harness.ts'
import { buildState, partition } from './states.ts'

export const NOW = 5_000
export const QUESTION_EXPIRES = 35_000
export const SELECTION_EXPIRES = 15_000
export const ASSIGNMENT_EXPIRES = 65_000
export const VOTE_EXPIRES = 65_000

export const PLAYERS = ['A1', 'B1', 'A2', 'B2', 'A3', 'B3'] as const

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

export function deadline(startsAtMs: number, durationMs: number) {
  return { startsAtMs, expiresAtMs: startsAtMs + durationMs }
}

export function questionPhase(
  activePlayerId: PlayerId = 'A1',
  phaseId = 4,
  startsAtMs = NOW,
): GamePhase {
  return {
    kind: 'question',
    phaseId,
    activePlayerId,
    deadline: deadline(startsAtMs, 30_000),
  }
}

export function questionState(
  hands: Record<PlayerId, CardId[]> = QUESTION_HANDS,
  activePlayerId: PlayerId = 'A1',
): GameState {
  return buildState({
    hands,
    phase: questionPhase(activePlayerId),
    nowMs: NOW,
  })
}

export function selectionState(
  savedQuestionRemainingMs = 22_000,
  declarerId: PlayerId = 'A1',
): GameState {
  return buildState({
    hands: QUESTION_HANDS,
    phase: {
      kind: 'set_selection',
      phaseId: 4,
      declarerId,
      savedQuestionRemainingMs,
      deadline: deadline(NOW, 10_000),
    },
    nowMs: NOW,
  })
}

export function assignmentState(
  mode: 'normal' | 'endgame' = 'normal',
  hands: Record<PlayerId, CardId[]> = QUESTION_HANDS,
  declarerId: PlayerId = 'A1',
  setId: SetId = 1,
): GameState {
  const phase: GamePhase =
    mode === 'normal'
      ? {
          kind: 'assignment',
          phaseId: 4,
          mode: 'normal',
          declarerId,
          setId,
          deadline: deadline(NOW, 60_000),
        }
      : {
          kind: 'assignment',
          phaseId: 4,
          mode: 'endgame',
          remainingTeamId: 'A',
          declarerId,
          setId,
          deadline: deadline(NOW, 60_000),
        }
  return buildState({
    hands,
    phase,
    nowMs: NOW,
  })
}

export function teammateState(): GameState {
  const hands: Record<PlayerId, CardId[]> = {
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
  return buildState({
    hands,
    phase: {
      kind: 'teammate_selection',
      phaseId: 4,
      outgoingPlayerId: 'A1',
      deadline: deadline(NOW, 30_000),
    },
    nowMs: NOW,
  })
}

export function turnVoteState(round: 1 | 2 | 3 = 1): GameState {
  return buildState({
    hands: QUESTION_HANDS,
    phase: {
      kind: 'turn_vote',
      phaseId: 4,
      timedOutPlayerId: 'A1',
      votingTeamId: 'B',
      vote: {
        round,
        deadline: deadline(NOW, 60_000),
        ballots: [],
      },
    },
    nowMs: NOW,
  })
}

export function remainingTeamHands(): Record<PlayerId, CardId[]> {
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

export function endgameIdleState(): GameState {
  return buildState({
    hands: remainingTeamHands(),
    phase: {
      kind: 'endgame_idle',
      phaseId: 4,
      remainingTeamId: 'A',
      deadline: deadline(NOW, 30_000),
    },
    nowMs: NOW,
  })
}

export function nonHolderEndgameIdleState(): GameState {
  const owners = {} as Record<CardId, PlayerId>
  for (const card of cardsInSet(2)) owners[card] = 'A2'
  const holders: PlayerId[] = ['A1', 'A2', 'A3']
  let index = 0
  for (const setId of [1, 3, 4, 5, 6, 7, 8, 9] as const) {
    for (const card of cardsInSet(setId)) {
      owners[card] = holders[index % 3]
      index += 1
    }
  }
  return buildState({
    hands: partition(owners),
    phase: {
      kind: 'endgame_idle',
      phaseId: 4,
      remainingTeamId: 'A',
      deadline: deadline(NOW, 30_000),
    },
    nowMs: NOW,
  })
}

export function endgameVoteState(
  round: 1 | 2 | 3 = 1,
  volunteers: readonly PlayerId[] = [],
): GameState {
  return buildState({
    hands: remainingTeamHands(),
    phase: {
      kind: 'endgame_vote',
      phaseId: 4,
      remainingTeamId: 'A',
      setId: 1,
      volunteers: volunteers.slice(),
      vote: {
        round,
        deadline: deadline(NOW, 60_000),
        ballots: [],
      },
    },
    nowMs: NOW,
  })
}

export function awardsFor(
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

export function finishedState(scoreA = 5, scoreB = 0): GameState {
  const aSets = ([1, 2, 3, 4, 5] as const).slice(0, scoreA)
  const bSets = ([6, 7, 8, 9] as const).slice(0, scoreB)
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
      phaseId: 4,
      winningTeamId: scoreA >= 5 ? 'A' : 'B',
    },
    nowMs: NOW,
  })
}

export function emptyTeammateAssignmentHands(): Record<PlayerId, CardId[]> {
  const owners = {} as Record<CardId, PlayerId>
  const set = cardsInSet(1)
  owners[set[0]] = 'A1'
  owners[set[1]] = 'A2'
  for (const card of set.slice(2)) owners[card] = 'B1'
  let toggle = 0
  for (const setId of [2, 3, 4, 5, 6, 7, 8, 9] as const) {
    for (const card of cardsInSet(setId)) {
      owners[card] = toggle % 2 === 0 ? 'B2' : 'B3'
      toggle += 1
    }
  }
  return partition(owners)
}

export function bothTeammatesEmptyHands(): Record<PlayerId, CardId[]> {
  const owners = {} as Record<CardId, PlayerId>
  const set = cardsInSet(1)
  owners[set[0]] = 'A1'
  for (const card of set.slice(1)) owners[card] = 'B1'
  const restPlayers: PlayerId[] = ['B2', 'B3', 'A1']
  let index = 0
  for (const setId of [2, 3, 4, 5, 6, 7, 8, 9] as const) {
    for (const card of cardsInSet(setId)) {
      owners[card] = restPlayers[index % restPlayers.length]
      index += 1
    }
  }
  return partition(owners)
}

export function emptyOpponentHands(): Record<PlayerId, CardId[]> {
  const hands: Record<PlayerId, CardId[]> = {
    A1: [...QUESTION_HANDS.A1],
    B1: [...QUESTION_HANDS.B1, ...QUESTION_HANDS.B3.slice(0, 5)],
    A2: [...QUESTION_HANDS.A2],
    B2: [...QUESTION_HANDS.B2, ...QUESTION_HANDS.B3.slice(5)],
    A3: [...QUESTION_HANDS.A3],
    B3: [],
  }
  return hands
}

export function jokerRequestHands(
  holdsEight: boolean,
): Record<PlayerId, CardId[]> {
  if (holdsEight) {
    return {
      A1: ['C:8', 'S:2', 'S:4', 'C:2', 'H:2', 'D:2', 'S:9', 'C:9', 'H:9'],
      B1: [
        'JOKER:RED',
        'S:3',
        'S:5',
        'C:3',
        'H:3',
        'D:3',
        'S:10',
        'C:10',
        'H:10',
      ],
      A2: ['S:6', 'C:4', 'C:5', 'H:4', 'H:5', 'D:4', 'D:5', 'S:J', 'C:J'],
      B2: ['S:7', 'C:6', 'C:7', 'H:6', 'H:7', 'D:6', 'D:7', 'S:Q', 'C:Q'],
      A3: ['H:J', 'H:Q', 'H:K', 'H:A', 'D:J', 'D:Q', 'D:K', 'D:A', 'D:9'],
      B3: [
        'S:8',
        'H:8',
        'D:8',
        'JOKER:BLACK',
        'S:K',
        'S:A',
        'C:K',
        'C:A',
        'D:10',
      ],
    }
  }
  return QUESTION_HANDS
}

export function teamOwnsSetHands(): Record<PlayerId, CardId[]> {
  const owners = {} as Record<CardId, PlayerId>
  const set = cardsInSet(1)
  owners[set[0]] = 'A1'
  owners[set[1]] = 'A1'
  owners[set[2]] = 'A2'
  owners[set[3]] = 'A2'
  owners[set[4]] = 'A3'
  owners[set[5]] = 'A3'
  const holders: PlayerId[] = ['A1', 'B1', 'A2', 'B2', 'A3', 'B3']
  let index = 0
  for (const setId of [2, 3, 4, 5, 6, 7, 8, 9] as const) {
    for (const card of cardsInSet(setId)) {
      owners[card] = holders[index % 6]
      index += 1
    }
  }
  return partition(owners)
}

export function declarerEmptiedHands(): Record<PlayerId, CardId[]> {
  const owners = {} as Record<CardId, PlayerId>
  const set = cardsInSet(1)
  owners[set[0]] = 'A1'
  owners[set[1]] = 'A1'
  owners[set[2]] = 'B1'
  owners[set[3]] = 'B1'
  owners[set[4]] = 'B2'
  owners[set[5]] = 'B2'
  const holders: PlayerId[] = ['A2', 'A3', 'B1', 'B2', 'B3']
  let index = 0
  for (const setId of [2, 3, 4, 5, 6, 7, 8, 9] as const) {
    for (const card of cardsInSet(setId)) {
      owners[card] = holders[index % holders.length]
      index += 1
    }
  }
  return partition(owners)
}

export function opposingTeamOnlySetHands(): Record<PlayerId, CardId[]> {
  const owners = {} as Record<CardId, PlayerId>
  const set = cardsInSet(1)
  owners[set[0]] = 'A1'
  for (const card of set.slice(1)) owners[card] = 'B1'
  const holders: PlayerId[] = ['A1', 'A2', 'A3']
  let index = 0
  for (const setId of [2, 3, 4, 5, 6, 7, 8, 9] as const) {
    for (const card of cardsInSet(setId)) {
      owners[card] = holders[index % 3]
      index += 1
    }
  }
  return partition(owners)
}

export function fourPointNormalAssignment(): GameState {
  const awards = awardsFor('A', [1, 2, 3, 4], 'A1')
  const remaining: CardId[] = []
  for (const setId of [5, 6, 7, 8, 9] as const) {
    remaining.push(...cardsInSet(setId))
  }
  const owners = {} as Record<CardId, PlayerId>
  for (const card of cardsInSet(5)) owners[card] = 'A1'
  const holders: PlayerId[] = ['A2', 'A3', 'B1']
  remaining
    .filter((card) => !cardsInSet(5).includes(card))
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
      deadline: { startsAtMs: NOW, expiresAtMs: NOW + 60_000 },
    },
    nowMs: NOW,
  })
}

export function fourPointEndgameAssignment(): GameState {
  const awards = awardsFor('A', [1, 2, 3, 4], 'A1')
  const remaining: CardId[] = []
  for (const setId of [5, 6, 7, 8, 9] as const) {
    remaining.push(...cardsInSet(setId))
  }
  const owners = {} as Record<CardId, PlayerId>
  const holders: PlayerId[] = ['A1', 'A2', 'A3']
  remaining.forEach((card, index) => {
    owners[card] = holders[index % 3]
  })
  return buildState({
    hands: partition(owners),
    awards,
    phase: {
      kind: 'assignment',
      phaseId: 4,
      mode: 'endgame',
      remainingTeamId: 'A',
      declarerId: 'A1',
      setId: 5,
      deadline: { startsAtMs: NOW, expiresAtMs: NOW + 60_000 },
    },
    nowMs: NOW,
  })
}

export function lastOpponentCardHands(): Record<PlayerId, CardId[]> {
  const owners = {} as Record<CardId, PlayerId>
  owners['S:2'] = 'A1'
  owners['S:3'] = 'B1'
  const rest: PlayerId[] = ['A1', 'A2', 'A3']
  let index = 0
  for (const card of [
    ...cardsInSet(1).filter((cardId) => cardId !== 'S:2' && cardId !== 'S:3'),
    ...([2, 3, 4, 5, 6, 7, 8, 9] as const).flatMap((setId) => [
      ...cardsInSet(setId),
    ]),
  ]) {
    owners[card] = rest[index % 3]
    index += 1
  }
  return partition(owners)
}

export function phaseStates(): Record<string, GameState> {
  return {
    question: questionState(),
    set_selection: selectionState(),
    assignment_normal: assignmentState('normal'),
    assignment_endgame: assignmentState('endgame', remainingTeamHands()),
    teammate_selection: teammateState(),
    turn_vote: turnVoteState(),
    endgame_idle: endgameIdleState(),
    endgame_vote: endgameVoteState(),
    finished: finishedState(),
  }
}

export function sampleAction(
  type: PlayerAction['type'] | 'TIMER_EXPIRED',
): PlayerAction | { type: 'TIMER_EXPIRED' } {
  switch (type) {
    case 'REQUEST_CARD':
      return { type, cardId: 'S:3', targetId: 'B1' }
    case 'START_DECLARATION':
      return { type }
    case 'SELECT_SET':
      return { type, setId: 1 }
    case 'SUBMIT_DECLARATION':
      return {
        type,
        assignments: cardsInSet(1).map((cardId) => ({
          cardId,
          ownerId: 'A1',
        })),
      }
    case 'SELECT_TEAMMATE':
      return { type, teammateId: 'A2' }
    case 'INITIATE_ENDGAME_VOTE':
      return { type, setId: 1 }
    case 'VOLUNTEER':
      return { type }
    case 'CAST_VOTE':
      return { type, candidateId: 'B1' }
    case 'TIMER_EXPIRED':
      return { type }
  }
}

export function commandForPhase(
  state: GameState,
  actorId: string,
  action: PlayerAction | { type: 'TIMER_EXPIRED' },
): Command {
  if (action.type === 'TIMER_EXPIRED') return timeoutCommand(state)
  return playerCommand(state, actorId, action)
}

export function expectReject(
  state: GameState,
  command: Command,
  nowMs: number,
  code: string,
  tape: readonly number[] = [],
): void {
  const before = JSON.stringify(state)
  const result = apply(state, command, nowMs, tape)
  if (result.ok) {
    throw new Error(`expected ${code}, command was accepted`)
  }
  if (result.error.code !== code) {
    throw new Error(`expected ${code}, got ${result.error.code}`)
  }
  if (JSON.stringify(state) !== before) {
    throw new Error('rejected command mutated state')
  }
}

export function applyOk(
  state: GameState,
  command: Command,
  nowMs: number,
  tape: readonly number[] = [],
): GameState {
  const result = applyAction(state, command, { nowMs, randomWords: tape })
  if (!result.ok) {
    throw new Error(`apply failed: ${result.error.code}`)
  }
  expectInvariants(result.state)
  return result.state
}

export function expire(
  state: GameState,
  tape: readonly number[] = [],
): GameState {
  const current = getCurrentDeadline(state)
  if (!current) throw new Error('no deadline')
  return applyOk(state, timeoutCommand(state), current.expiresAtMs, tape)
}

export function trueAssignment(
  state: GameState,
  setId: SetId,
): { cardId: CardId; ownerId: PlayerId }[] {
  return cardsInSet(setId).map((cardId) => {
    const owner = state.hands.find((hand) => hand.cards.includes(cardId))
    if (!owner) throw new Error(`missing ${cardId}`)
    return { cardId, ownerId: owner.playerId }
  })
}

export function legalAssignment(
  state: GameState,
  declarerId: PlayerId,
  setId: SetId,
): { cardId: CardId; ownerId: PlayerId }[] {
  const team = state.seats.find((seat) => seat.playerId === declarerId)?.teamId
  const teammate = state.seats.find(
    (seat) =>
      seat.teamId === team &&
      seat.playerId !== declarerId &&
      (state.hands.find((hand) => hand.playerId === seat.playerId)?.cards
        .length ?? 0) > 0,
  )?.playerId
  return cardsInSet(setId).map((cardId) => {
    const held = state.hands
      .find((hand) => hand.playerId === declarerId)
      ?.cards.includes(cardId)
    return {
      cardId,
      ownerId: held ? declarerId : (teammate ?? declarerId),
    }
  })
}
