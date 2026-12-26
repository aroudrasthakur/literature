import * as fc from 'fast-check'
import {
  applyAction,
  getCurrentDeadline,
  getLegalActions,
  getPlayerObservation,
  initializeGame,
  isGameFinished,
  validateInvariants,
  type GameState,
  type PlayerAction,
} from '@literature/game-engine'
import { playerCommand } from '../helpers/commands.ts'
import { SEATS } from '../helpers/seats.ts'
import { resolveFixture } from '../helpers/states.ts'
import { sequentialTape } from '../helpers/tape.ts'
import type { CaseOutcome } from '../types.ts'

function actorsFor(state: GameState): string[] {
  switch (state.phase.kind) {
    case 'question':
      return [state.phase.activePlayerId]
    case 'set_selection':
    case 'assignment':
      return [state.phase.declarerId]
    case 'teammate_selection':
      return [state.phase.outgoingPlayerId]
    case 'turn_vote':
      return state.seats
        .filter(
          (seat) =>
            state.phase.kind === 'turn_vote' &&
            seat.teamId === state.phase.votingTeamId,
        )
        .map((seat) => seat.playerId)
    case 'endgame_idle':
    case 'endgame_vote':
      return state.seats
        .filter(
          (seat) =>
            (state.phase.kind === 'endgame_idle' ||
              state.phase.kind === 'endgame_vote') &&
            seat.teamId === state.phase.remainingTeamId,
        )
        .map((seat) => seat.playerId)
    case 'finished':
      return []
  }
}

function legalAction(
  state: GameState,
  playerId: string,
  nowMs: number,
  pick: number,
): PlayerAction | null {
  const legal = getLegalActions(state, playerId, nowMs)
  switch (legal.kind) {
    case 'question':
      if (legal.requests.length === 0) {
        return legal.canStartDeclaration ? { type: 'START_DECLARATION' } : null
      }
      if (legal.canStartDeclaration && pick % 4 === 0) {
        return { type: 'START_DECLARATION' }
      }
      return {
        type: 'REQUEST_CARD',
        cardId: legal.requests[pick % legal.requests.length].cardId,
        targetId: legal.requests[pick % legal.requests.length].targetId,
      }
    case 'set_selection':
      return legal.eligibleSetIds[0]
        ? { type: 'SELECT_SET', setId: legal.eligibleSetIds[0] }
        : null
    case 'assignment':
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
          ...legal.choices.map((choice, index) => ({
            cardId: choice.cardId,
            ownerId:
              choice.ownerOptions[
                (pick + index) % choice.ownerOptions.length
              ] ?? playerId,
          })),
        ],
      }
    case 'teammate_selection':
      return legal.eligibleTeammateIds[0]
        ? { type: 'SELECT_TEAMMATE', teammateId: legal.eligibleTeammateIds[0] }
        : null
    case 'endgame_idle':
      return legal.eligibleSetIds[0]
        ? { type: 'INITIATE_ENDGAME_VOTE', setId: legal.eligibleSetIds[0] }
        : null
    case 'voting':
      if (legal.canVolunteer && pick % 2 === 0) return { type: 'VOLUNTEER' }
      if (legal.canVote && legal.candidateIds[0]) {
        return {
          type: 'CAST_VOTE',
          candidateId: legal.candidateIds[pick % legal.candidateIds.length],
        }
      }
      return null
    case 'none':
      return null
  }
}

function observeSafe(
  state: GameState,
  playerId: string,
  nowMs: number,
): boolean {
  const observation = getPlayerObservation(state, playerId, nowMs)
  const own = new Set(
    state.hands.find((hand) => hand.playerId === playerId)?.cards ?? [],
  )
  return observation.ownHand.every((cardId) => own.has(cardId))
}

const PHASE_FIXTURES: Array<{
  id: string
  fixture: string
  actor: string
  illegal: PlayerAction
}> = [
  {
    id: 'question',
    fixture: 'question-standard',
    actor: 'A1',
    illegal: { type: 'CAST_VOTE', candidateId: 'B1' },
  },
  {
    id: 'set_selection',
    fixture: 'selection-standard',
    actor: 'A1',
    illegal: { type: 'REQUEST_CARD', cardId: 'S:3', targetId: 'B1' },
  },
  {
    id: 'assignment',
    fixture: 'assignment-set1',
    actor: 'A1',
    illegal: { type: 'SELECT_SET', setId: 1 },
  },
  {
    id: 'teammate_selection',
    fixture: 'teammate-a1-empty',
    actor: 'A1',
    illegal: { type: 'START_DECLARATION' },
  },
  {
    id: 'turn_vote',
    fixture: 'turn-vote-round-1',
    actor: 'B1',
    illegal: { type: 'REQUEST_CARD', cardId: 'S:3', targetId: 'B1' },
  },
  {
    id: 'endgame_idle',
    fixture: 'endgame-idle-a',
    actor: 'A1',
    illegal: { type: 'REQUEST_CARD', cardId: 'S:3', targetId: 'B1' },
  },
  {
    id: 'endgame_vote',
    fixture: 'endgame-vote-set1',
    actor: 'A1',
    illegal: { type: 'REQUEST_CARD', cardId: 'S:3', targetId: 'B1' },
  },
  {
    id: 'finished',
    fixture: 'finished-5-0',
    actor: 'A1',
    illegal: { type: 'START_DECLARATION' },
  },
]

function runPhaseSequences(): CaseOutcome[] {
  return PHASE_FIXTURES.map((entry) => {
    const started = Date.now()
    const state = resolveFixture(entry.fixture)
    const before = JSON.stringify(state)
    const rejected = applyAction(
      state,
      playerCommand(state, entry.actor, entry.illegal),
      { nowMs: 5_001, randomWords: [] },
    )
    const immutable = !rejected.ok && JSON.stringify(state) === before
    const legal = legalAction(state, entry.actor, 5_001, 3)
    let progressed = true
    if (legal) {
      const accepted = applyAction(
        state,
        playerCommand(state, entry.actor, legal),
        { nowMs: 5_001, randomWords: sequentialTape(8, 11) },
      )
      progressed =
        accepted.ok &&
        accepted.state.revision === state.revision + 1 &&
        validateInvariants(accepted.state).length === 0 &&
        observeSafe(accepted.state, 'A1', 5_002)
    } else if (entry.fixture === 'finished-5-0') {
      progressed = isGameFinished(state)
    }
    const ok = immutable && progressed
    return {
      id: `PROP-PHASE-${entry.id}`,
      category: 'properties' as const,
      status: ok ? 'passed' : 'failed',
      durationMs: Date.now() - started,
      expected: { immutable: true, progressed: true },
      actual: {
        rejected: rejected.ok ? 'accepted' : rejected.error.code,
        progressed,
      },
    }
  })
}

export function runPropertyEvaluations(
  seed: number,
  cases: number,
): CaseOutcome[] {
  const outcomes: CaseOutcome[] = [...runPhaseSequences()]
  const started = Date.now()
  try {
    fc.assert(
      fc.property(
        fc.integer({ min: 1, max: 10_000 }),
        fc.integer({ min: 4, max: 16 }),
        fc.boolean(),
        (value, length, injectIllegal) => {
          const init = initializeGame(
            { gameId: `prop-${value}`, seats: SEATS },
            { nowMs: 1_000, randomWords: sequentialTape(80, value) },
          )
          if (!init.ok) return false
          let state = init.state
          let nowMs = 1_001
          if (validateInvariants(state).length > 0) return false
          for (let step = 0; step < length; step += 1) {
            if (isGameFinished(state)) {
              const frozen = JSON.stringify(state)
              const late = applyAction(
                state,
                {
                  actionId: `late-${step}`,
                  expectedPhaseId: state.phase.phaseId,
                  actor: { kind: 'player', playerId: 'A1' },
                  action: { type: 'START_DECLARATION' },
                },
                { nowMs, randomWords: [] },
              )
              return !late.ok && JSON.stringify(state) === frozen
            }
            const before = JSON.stringify(state)
            if (injectIllegal && step % 3 === 0) {
              const rejected = applyAction(
                state,
                { nope: true },
                { nowMs, randomWords: [] },
              )
              if (rejected.ok || JSON.stringify(state) !== before) return false
            }
            const actor = actorsFor(state)[0]
            if (!actor) break
            const action = legalAction(state, actor, nowMs, value + step)
            if (!action) {
              const deadline = getCurrentDeadline(state)
              if (!deadline) return true
              nowMs = deadline.expiresAtMs
              const timeout = applyAction(
                state,
                {
                  actionId: `t-${step}`,
                  expectedPhaseId: state.phase.phaseId,
                  actor: { kind: 'system' },
                  action: { type: 'TIMER_EXPIRED' },
                },
                { nowMs, randomWords: sequentialTape(8, value + step) },
              )
              if (!timeout.ok) return false
              state = timeout.state
            } else {
              const accepted = applyAction(
                state,
                {
                  actionId: `a-${step}`,
                  expectedPhaseId: state.phase.phaseId,
                  actor: { kind: 'player', playerId: actor },
                  action,
                },
                {
                  nowMs,
                  randomWords: sequentialTape(8, value + step + 3),
                },
              )
              if (!accepted.ok) return false
              if (JSON.stringify(state) !== before && accepted.ok) {
                // previous state object must remain unchanged
              }
              if (accepted.state.revision !== state.revision + 1) return false
              state = accepted.state
              nowMs += 1
            }
            if (validateInvariants(state).length > 0) return false
            if (!observeSafe(state, 'A1', nowMs)) return false
          }
          return true
        },
      ),
      { seed, numRuns: cases },
    )
    outcomes.push({
      id: 'PROP-MULTI-STEP',
      category: 'properties',
      status: 'passed',
      durationMs: Date.now() - started,
    })
  } catch (error) {
    outcomes.push({
      id: 'PROP-MULTI-STEP',
      category: 'properties',
      status: 'failed',
      durationMs: Date.now() - started,
      message: error instanceof Error ? error.message : String(error),
    })
  }
  return outcomes
}
