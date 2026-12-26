import {
  applyAction,
  getCurrentDeadline,
  getPlayerObservation,
  getPublicState,
  initializeGame,
  isGameFinished,
  type Command,
  type GameState,
} from '@literature/game-engine'
import { writeJsonAtomic } from '../helpers/json.ts'
import { evalPath } from '../helpers/paths.ts'
import { SEATS } from '../helpers/seats.ts'
import { tapeFromSeed } from '../helpers/tape.ts'
import type { ReplayFixture } from '../types.ts'

function choose(
  state: GameState,
  playerId: string,
  nowMs: number,
  pick: number,
) {
  const observation = getPlayerObservation(state, playerId, nowMs)
  const legal = observation.legalActions
  if (legal.kind === 'question') {
    if (legal.canStartDeclaration && pick % 5 === 0) {
      return { type: 'START_DECLARATION' as const }
    }
    const request = legal.requests[pick % Math.max(legal.requests.length, 1)]
    if (!request) return null
    return {
      type: 'REQUEST_CARD' as const,
      cardId: request.cardId,
      targetId: request.targetId,
    }
  }
  if (legal.kind === 'set_selection' && legal.eligibleSetIds[0]) {
    return { type: 'SELECT_SET' as const, setId: legal.eligibleSetIds[0] }
  }
  if (legal.kind === 'assignment') {
    return {
      type: 'SUBMIT_DECLARATION' as const,
      assignments: [
        ...legal.fixedSelfCards.map((cardId) => ({
          cardId,
          ownerId: playerId,
        })),
        ...legal.choices.map((choice) => ({
          cardId: choice.cardId,
          ownerId: choice.ownerOptions[0] ?? playerId,
        })),
      ],
    }
  }
  if (legal.kind === 'teammate_selection' && legal.eligibleTeammateIds[0]) {
    return {
      type: 'SELECT_TEAMMATE' as const,
      teammateId: legal.eligibleTeammateIds[0],
    }
  }
  if (legal.kind === 'endgame_idle' && legal.eligibleSetIds[0]) {
    return {
      type: 'INITIATE_ENDGAME_VOTE' as const,
      setId: legal.eligibleSetIds[0],
    }
  }
  if (legal.kind === 'voting') {
    if (legal.canVolunteer) return { type: 'VOLUNTEER' as const }
    if (legal.canVote && legal.candidateIds[0]) {
      return { type: 'CAST_VOTE' as const, candidateId: legal.candidateIds[0] }
    }
  }
  return null
}

export function recordReplay(
  id: string,
  seed: number,
  description: string,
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
  const steps: ReplayFixture['steps'][number][] = []
  while (!isGameFinished(state) && steps.length < 400) {
    const view = getPublicState(state)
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
      const action = choose(state, playerId, nowMs, cursor)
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
  ]
  for (const fixture of fixtures) {
    writeJsonAtomic(evalPath('tests', 'replay', `${fixture.id}.json`), fixture)
  }
}
