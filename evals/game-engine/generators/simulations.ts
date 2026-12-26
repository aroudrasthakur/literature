import {
  applyAction,
  getCurrentDeadline,
  getPlayerObservation,
  getPublicState,
  initializeGame,
  isGameFinished,
  validateInvariants,
  type Command,
  type GameState,
  type PlayerAction,
} from '@literature/game-engine'
import { SEATS } from '../helpers/seats.ts'
import { tapeFromSeed } from '../helpers/tape.ts'
import type { SimulationConfig } from '../types.ts'

export type SimulationGameResult = {
  readonly seed: number
  readonly status: 'completed' | 'truncated' | 'failed'
  readonly reason:
    | 'finished'
    | 'max-transitions'
    | 'rejected-legal-action'
    | 'timeout-failed'
    | 'invariant'
    | 'stalled'
    | 'init-failed'
  readonly winner: 'A' | 'B' | null
  readonly transitions: number
  readonly violations: number
}

function actorsFor(state: GameState): string[] {
  const view = getPublicState(state)
  const phase = view.phase
  switch (phase.kind) {
    case 'question':
      return [phase.activePlayerId]
    case 'set_selection':
    case 'assignment':
      return [phase.declarerId]
    case 'teammate_selection':
      return [phase.outgoingPlayerId]
    case 'turn_vote':
      return view.players
        .filter((player) => player.teamId === phase.votingTeamId)
        .map((player) => player.playerId)
    case 'endgame_idle':
    case 'endgame_vote':
      return view.players
        .filter((player) => player.teamId === phase.remainingTeamId)
        .map((player) => player.playerId)
    case 'finished':
      return []
  }
}

function choose(
  observation: ReturnType<typeof getPlayerObservation>,
  pick: number,
  strategy: SimulationConfig['agents'][number]['strategy'],
): PlayerAction | null {
  const legal = observation.legalActions
  const playerId = observation.playerId
  switch (legal.kind) {
    case 'question': {
      if (strategy === 'timeout-heavy') return null
      if (legal.requests.length === 0) {
        return legal.canStartDeclaration ? { type: 'START_DECLARATION' } : null
      }
      const declareChance =
        strategy === 'declaration-heavy'
          ? 2
          : strategy === 'request-heavy'
            ? 11
            : 5
      if (legal.canStartDeclaration && pick % declareChance === 0) {
        return { type: 'START_DECLARATION' }
      }
      const request = legal.requests[pick % legal.requests.length]
      return {
        type: 'REQUEST_CARD',
        cardId: request.cardId,
        targetId: request.targetId,
      }
    }
    case 'set_selection':
      return legal.eligibleSetIds.length === 0
        ? null
        : {
            type: 'SELECT_SET',
            setId: legal.eligibleSetIds[pick % legal.eligibleSetIds.length],
          }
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
          ...legal.choices.map((choice, index) => {
            const local =
              (Math.imul(pick + index + 1, 1103515245) + 12345) >>> 0
            return {
              cardId: choice.cardId,
              ownerId:
                choice.ownerOptions[local % choice.ownerOptions.length] ??
                playerId,
            }
          }),
        ],
      }
    case 'teammate_selection':
      return legal.eligibleTeammateIds.length === 0
        ? null
        : {
            type: 'SELECT_TEAMMATE',
            teammateId:
              legal.eligibleTeammateIds[
                pick % legal.eligibleTeammateIds.length
              ],
          }
    case 'endgame_idle':
      return legal.eligibleSetIds.length === 0
        ? null
        : {
            type: 'INITIATE_ENDGAME_VOTE',
            setId: legal.eligibleSetIds[pick % legal.eligibleSetIds.length],
          }
    case 'voting':
      if (legal.canVolunteer && pick % 2 === 0) return { type: 'VOLUNTEER' }
      if (!legal.canVote || legal.candidateIds.length === 0) return null
      return {
        type: 'CAST_VOTE',
        candidateId: legal.candidateIds[pick % legal.candidateIds.length],
      }
    case 'none':
      return null
  }
}

export function runSimulationGame(
  seed: number,
  config: SimulationConfig,
): SimulationGameResult {
  const tape = tapeFromSeed(seed, 256)
  const init = initializeGame(
    { gameId: `eval-${seed}`, seats: SEATS },
    { nowMs: 0, randomWords: tape },
  )
  if (!init.ok) {
    return {
      seed,
      status: 'failed',
      reason: 'init-failed',
      winner: null,
      transitions: 0,
      violations: 1,
    }
  }
  let state = init.state
  let nowMs = 0
  let transitions = 0
  let violations = validateInvariants(state).length
  let cursor = seed
  while (!isGameFinished(state) && transitions < config.maxTransitionsPerGame) {
    const deadline = getCurrentDeadline(state)
    let progressed = false
    for (const playerId of actorsFor(state)) {
      cursor = (Math.imul(cursor, 1103515245) + 12345) >>> 0
      const seat = SEATS.find((entry) => entry.playerId === playerId)
      const strategy =
        config.agents.find((agent) => agent.seat === seat?.seatIndex)
          ?.strategy ?? 'random'
      const observation = getPlayerObservation(state, playerId, nowMs)
      const action = choose(observation, cursor, strategy)
      if (!action) continue
      const command: Command = {
        actionId: `s${transitions}`,
        expectedPhaseId: state.phase.phaseId,
        actor: { kind: 'player', playerId },
        action,
      }
      const result = applyAction(state, command, {
        nowMs,
        randomWords: tapeFromSeed(seed + transitions + 1, 8),
      })
      if (!result.ok) {
        return {
          seed,
          status: 'failed',
          reason: 'rejected-legal-action',
          winner: null,
          transitions,
          violations,
        }
      }
      state = result.state
      transitions += 1
      if (config.assertInvariantsAfterEveryTransition) {
        violations += validateInvariants(state).length
      }
      progressed = true
      break
    }
    if (progressed) continue
    if (!deadline) {
      return {
        seed,
        status: 'failed',
        reason: 'stalled',
        winner: null,
        transitions,
        violations,
      }
    }
    nowMs = deadline.expiresAtMs
    const timeout = applyAction(
      state,
      {
        actionId: `t${transitions}`,
        expectedPhaseId: state.phase.phaseId,
        actor: { kind: 'system' },
        action: { type: 'TIMER_EXPIRED' },
      },
      { nowMs, randomWords: tapeFromSeed(seed + 999 + transitions, 8) },
    )
    if (!timeout.ok) {
      return {
        seed,
        status: 'failed',
        reason: 'timeout-failed',
        winner: null,
        transitions,
        violations,
      }
    }
    state = timeout.state
    transitions += 1
    if (config.assertInvariantsAfterEveryTransition) {
      violations += validateInvariants(state).length
    }
  }
  if (violations > 0) {
    return {
      seed,
      status: 'failed',
      reason: 'invariant',
      winner: null,
      transitions,
      violations,
    }
  }
  if (isGameFinished(state) && state.phase.kind === 'finished') {
    return {
      seed,
      status: 'completed',
      reason: 'finished',
      winner: state.phase.winningTeamId,
      transitions,
      violations,
    }
  }
  return {
    seed,
    status: 'truncated',
    reason: 'max-transitions',
    winner: null,
    transitions,
    violations,
  }
}
