import {
  applyAction,
  cardsInSet,
  getCurrentDeadline,
  getPlayerObservation,
  getPublicState,
  initializeGame,
  isGameFinished,
  type CardId,
  type Command,
  type GameState,
  type PlayerAction,
  type PlayerId,
  type SetId,
} from '@literature/game-engine'
import { setIdOf } from '@literature/game-engine/client'
import { writeJsonAtomic } from '../helpers/json.ts'
import { evalPath } from '../helpers/paths.ts'
import { SEATS } from '../helpers/seats.ts'
import { tapeFromSeed } from '../helpers/tape.ts'
import type { ReplayFixture } from '../types.ts'

export type ReplayMode =
  | 'normal'
  | 'request'
  | 'declaration'
  | 'voting'
  | 'timeout'
  | 'incorrect'
  | 'endgame'
  | 'terminal'

type ReplayMemory = {
  sawVote: boolean
  timeouts: number
}

function ownerOf(state: GameState, cardId: CardId): PlayerId | null {
  return (
    state.hands.find((hand) => hand.cards.includes(cardId))?.playerId ?? null
  )
}

function teamOf(state: GameState, playerId: PlayerId): 'A' | 'B' {
  return state.seats.find((seat) => seat.playerId === playerId)?.teamId ?? 'A'
}

function requesterHoldsSet(
  state: GameState,
  requesterId: PlayerId,
  cardId: CardId,
): boolean {
  const setId = setIdOf(cardId)
  return (
    state.hands
      .find((hand) => hand.playerId === requesterId)
      ?.cards.some((held) => setIdOf(held) === setId) ?? false
  )
}

function heldCard(
  state: GameState,
  requesterId: PlayerId,
  holderIds: readonly PlayerId[],
): { cardId: CardId; targetId: PlayerId } | null {
  const own = new Set(
    state.hands.find((hand) => hand.playerId === requesterId)?.cards ?? [],
  )
  for (const targetId of holderIds) {
    const cards =
      state.hands.find((hand) => hand.playerId === targetId)?.cards ?? []
    for (const cardId of cards) {
      if (!own.has(cardId) && requesterHoldsSet(state, requesterId, cardId)) {
        return { cardId, targetId }
      }
    }
  }
  return null
}

function teamHoldsSet(
  state: GameState,
  teamId: 'A' | 'B',
  setId: SetId,
): boolean {
  const members = new Set(
    state.seats
      .filter((seat) => seat.teamId === teamId)
      .map((seat) => seat.playerId),
  )
  return cardsInSet(setId).every((cardId) => {
    const owner = ownerOf(state, cardId)
    return owner !== null && members.has(owner)
  })
}

function preferredSet(
  state: GameState,
  playerId: PlayerId,
  eligibleSetIds: readonly SetId[],
  mode: ReplayMode,
): SetId | undefined {
  if (mode === 'incorrect') {
    return (
      eligibleSetIds.find(
        (setId) => !teamHoldsSet(state, teamOf(state, playerId), setId),
      ) ?? eligibleSetIds[0]
    )
  }
  if (mode === 'terminal' || mode === 'endgame') {
    return eligibleSetIds.find((setId) =>
      teamHoldsSet(state, teamOf(state, playerId), setId),
    )
  }
  return eligibleSetIds[0]
}

function missingRequest(
  state: GameState,
  targetIds: readonly PlayerId[],
  requests: readonly { cardId: CardId; targetId: PlayerId }[],
): PlayerAction | null {
  const request = requests.find((entry) => {
    if (!targetIds.includes(entry.targetId)) return false
    return ownerOf(state, entry.cardId) !== entry.targetId
  })
  if (!request) return null
  return {
    type: 'REQUEST_CARD',
    cardId: request.cardId,
    targetId: request.targetId,
  }
}

function incorrectAssignments(
  state: GameState,
  playerId: PlayerId,
  legal: Extract<
    ReturnType<typeof getPlayerObservation>['legalActions'],
    { kind: 'assignment' }
  >,
): PlayerAction | null {
  if (legal.choices.some((choice) => choice.ownerOptions.length === 0)) {
    return null
  }
  const assignments = [
    ...legal.fixedSelfCards.map((cardId) => ({
      cardId,
      ownerId: playerId,
    })),
    ...legal.choices.map((choice) => {
      const truth = ownerOf(state, choice.cardId)
      const wrong = choice.ownerOptions.find((ownerId) => ownerId !== truth)
      return {
        cardId: choice.cardId,
        ownerId: wrong ?? choice.ownerOptions[0] ?? playerId,
      }
    }),
  ]
  return { type: 'SUBMIT_DECLARATION', assignments }
}

function truthfulAssignments(
  state: GameState,
  playerId: PlayerId,
  legal: Extract<
    ReturnType<typeof getPlayerObservation>['legalActions'],
    { kind: 'assignment' }
  >,
): PlayerAction | null {
  if (legal.choices.some((choice) => choice.ownerOptions.length === 0)) {
    return null
  }
  return {
    type: 'SUBMIT_DECLARATION',
    assignments: [
      ...legal.fixedSelfCards.map((cardId) => ({
        cardId,
        ownerId: playerId,
      })),
      ...legal.choices.map((choice) => ({
        cardId: choice.cardId,
        ownerId: (() => {
          const truth = ownerOf(state, choice.cardId)
          if (truth && choice.ownerOptions.includes(truth)) return truth
          return choice.ownerOptions[0] ?? playerId
        })(),
      })),
    ],
  }
}

function choose(
  state: GameState,
  playerId: string,
  nowMs: number,
  pick: number,
  mode: ReplayMode,
  memory: ReplayMemory,
): PlayerAction | null {
  const observation = getPlayerObservation(state, playerId, nowMs)
  const legal = observation.legalActions
  const actor = playerId as PlayerId

  if (mode === 'voting' && !memory.sawVote && legal.kind === 'question') {
    return null
  }
  if (mode === 'timeout' && memory.timeouts < 3 && legal.kind === 'question') {
    return null
  }

  if (legal.kind === 'question') {
    const opponents = state.seats
      .filter((seat) => seat.teamId !== teamOf(state, actor))
      .map((seat) => seat.playerId)
    if (mode === 'endgame') {
      if (teamOf(state, actor) === 'A') {
        const held = heldCard(state, actor, opponents)
        if (held) {
          return {
            type: 'REQUEST_CARD',
            cardId: held.cardId,
            targetId: held.targetId,
          }
        }
      }
      return missingRequest(state, opponents, legal.requests)
    }
    if (
      (mode === 'declaration' ||
        mode === 'incorrect' ||
        mode === 'voting' ||
        mode === 'timeout') &&
      legal.canStartDeclaration
    ) {
      return { type: 'START_DECLARATION' }
    }
    if (mode === 'terminal' && legal.canStartDeclaration) {
      const teamSets = ([1, 2, 3, 4, 5, 6, 7, 8, 9] as const).filter((setId) =>
        teamHoldsSet(state, teamOf(state, actor), setId),
      )
      if (teamSets.length > 0) return { type: 'START_DECLARATION' }
    }
    if (mode === 'request' && pick % 11 === 0) return null
    if (legal.canStartDeclaration && pick % 5 === 0) {
      return { type: 'START_DECLARATION' }
    }
    const request = legal.requests[pick % Math.max(legal.requests.length, 1)]
    if (!request) {
      return legal.canStartDeclaration ? { type: 'START_DECLARATION' } : null
    }
    return {
      type: 'REQUEST_CARD',
      cardId: request.cardId,
      targetId: request.targetId,
    }
  }
  if (legal.kind === 'set_selection') {
    const setId = preferredSet(state, actor, legal.eligibleSetIds, mode)
    return setId ? { type: 'SELECT_SET', setId } : null
  }
  if (legal.kind === 'assignment') {
    if (mode === 'incorrect') {
      return incorrectAssignments(state, actor, legal)
    }
    if (mode === 'endgame' || mode === 'terminal') {
      return truthfulAssignments(state, actor, legal)
    }
    return {
      type: 'SUBMIT_DECLARATION',
      assignments: [
        ...legal.fixedSelfCards.map((cardId) => ({
          cardId,
          ownerId: actor,
        })),
        ...legal.choices.map((choice, index) => {
          const local = (Math.imul(pick + index + 1, 1103515245) + 12345) >>> 0
          return {
            cardId: choice.cardId,
            ownerId:
              choice.ownerOptions[
                local % Math.max(choice.ownerOptions.length, 1)
              ] ?? actor,
          }
        }),
      ],
    }
  }
  if (legal.kind === 'teammate_selection' && legal.eligibleTeammateIds[0]) {
    return {
      type: 'SELECT_TEAMMATE',
      teammateId: legal.eligibleTeammateIds[0],
    }
  }
  if (legal.kind === 'endgame_idle' && legal.eligibleSetIds[0]) {
    return {
      type: 'INITIATE_ENDGAME_VOTE',
      setId: legal.eligibleSetIds[0],
    }
  }
  if (legal.kind === 'voting') {
    if (legal.canVolunteer) return { type: 'VOLUNTEER' }
    if (legal.canVote && legal.candidateIds[0]) {
      return { type: 'CAST_VOTE', candidateId: legal.candidateIds[0] }
    }
  }
  return null
}

export function recordReplay(
  id: string,
  seed: number,
  description: string,
  mode: ReplayMode = 'normal',
): ReplayFixture {
  const tape = tapeFromSeed(seed, 256)
  const init = initializeGame(
    { gameId: id, seats: SEATS },
    { nowMs: 0, randomWords: tape },
  )
  if (!init.ok) throw new Error(init.error.code)
  let state = init.state
  let nowMs = 0
  let cursor = seed
  const memory: ReplayMemory = { sawVote: false, timeouts: 0 }
  const steps: ReplayFixture['steps'][number][] = []
  const stepLimit = 800
  while (!isGameFinished(state) && steps.length < stepLimit) {
    const view = getPublicState(state)
    if (view.phase.kind === 'turn_vote' || view.phase.kind === 'endgame_vote') {
      memory.sawVote = true
    }
    const actors =
      view.phase.kind === 'question'
        ? [view.phase.activePlayerId]
        : view.phase.kind === 'set_selection' ||
            view.phase.kind === 'assignment'
          ? [view.phase.declarerId]
          : view.phase.kind === 'teammate_selection'
            ? [view.phase.outgoingPlayerId]
            : view.players.map((player) => player.playerId)
    let progressed = false
    for (const playerId of actors) {
      cursor = (Math.imul(cursor, 1103515245) + 12345) >>> 0
      const action = choose(state, playerId, nowMs, cursor, mode, memory)
      if (!action) continue
      const command: Command = {
        actionId: `r${steps.length}`,
        expectedPhaseId: state.phase.phaseId,
        actor: { kind: 'player', playerId },
        action,
      }
      const randomWords = tapeFromSeed(seed + steps.length + 1, 8)
      const result = applyAction(state, command, { nowMs, randomWords })
      if (!result.ok) continue
      steps.push({
        command,
        nowMs,
        randomWords,
        randomWordsConsumed: result.randomWordsConsumed,
      })
      state = result.state
      progressed = true
      break
    }
    if (progressed) continue
    const deadline = getCurrentDeadline(state)
    if (!deadline) break
    nowMs = deadline.expiresAtMs
    const command: Command = {
      actionId: `t${steps.length}`,
      expectedPhaseId: state.phase.phaseId,
      actor: { kind: 'system' },
      action: { type: 'TIMER_EXPIRED' },
    }
    const randomWords = tapeFromSeed(seed + 999 + steps.length, 8)
    const result = applyAction(state, command, { nowMs, randomWords })
    if (!result.ok) break
    memory.timeouts += 1
    steps.push({
      command,
      nowMs,
      randomWords,
      randomWordsConsumed: result.randomWordsConsumed,
    })
    state = result.state
  }
  return {
    schemaVersion: 1,
    id,
    description,
    classification: 'regression-baseline',
    seats: SEATS,
    gameId: id,
    initialNowMs: 0,
    initialTape: tape,
    steps,
    expectedWinner:
      state.phase.kind === 'finished' ? state.phase.winningTeamId : null,
    expectedRevision: state.revision,
  }
}

export function writeRecordedReplays(): void {
  const fixtures = [
    recordReplay('REPLAY-NORMAL-001', 7, 'Normal seeded full or partial game'),
    recordReplay('REPLAY-REQUEST-001', 11, 'Request-oriented seeded game'),
    recordReplay('REPLAY-DECLARE-001', 19, 'Declaration-oriented seeded game'),
    recordReplay(
      'REPLAY-VOTING-001',
      23,
      'Voting-oriented seeded game',
      'voting',
    ),
    recordReplay(
      'REPLAY-TIMEOUT-001',
      29,
      'Timeout-oriented seeded game',
      'timeout',
    ),
    recordReplay(
      'REPLAY-INCORRECT-001',
      31,
      'Incorrect-declaration-oriented seeded game',
      'incorrect',
    ),
    recordReplay(
      'REPLAY-ENDGAME-001',
      42,
      'Endgame-oriented seeded game',
      'endgame',
    ),
    recordReplay(
      'REPLAY-TERMINAL-001',
      41,
      'Terminal-transition seeded game',
      'terminal',
    ),
  ]
  for (const fixture of fixtures) {
    writeJsonAtomic(evalPath('tests', 'replay', `${fixture.id}.json`), fixture)
  }
}
