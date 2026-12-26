import {
  applyAction,
  getCurrentDeadline,
  getPlayerObservation,
  getPublicState,
  initializeGame,
  isGameFinished,
  validateInvariants,
} from '../src/index.ts'
import type { Command, GameState, Seat } from '../src/types.ts'
import { chooseFromObservation, type PolicyName } from './policies.ts'
import { tapeFromSeed } from './prng.ts'

const SEATS: readonly Seat[] = [
  { playerId: 'A1', teamId: 'A', seatIndex: 0 },
  { playerId: 'B1', teamId: 'B', seatIndex: 1 },
  { playerId: 'A2', teamId: 'A', seatIndex: 2 },
  { playerId: 'B2', teamId: 'B', seatIndex: 3 },
  { playerId: 'A3', teamId: 'A', seatIndex: 4 },
  { playerId: 'B3', teamId: 'B', seatIndex: 5 },
]

export type RecordedStep = {
  readonly command: Command
  readonly nowMs: number
  readonly randomWords: readonly number[]
}

export type SimulationResult = {
  readonly seed: number
  readonly strategy: PolicyName
  readonly status: 'completed' | 'truncated'
  readonly winner: 'A' | 'B' | null
  readonly transitions: number
  readonly violations: number
  readonly steps: readonly RecordedStep[]
  readonly tape: readonly number[]
}

function actorsFor(state: GameState): string[] {
  const view = getPublicState(state)
  const phase = view.phase
  switch (phase.kind) {
    case 'question':
      return [phase.activePlayerId]
    case 'set_selection':
      return [phase.declarerId]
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

export function runGame(
  seed: number,
  maxTransitions = 400,
  strategy: PolicyName = 'random',
): SimulationResult {
  const tape = tapeFromSeed(seed, 256)
  const init = initializeGame(
    { gameId: `sim-${seed}`, seats: SEATS },
    { nowMs: 0, randomWords: tape },
  )
  if (!init.ok) {
    return {
      seed,
      strategy,
      status: 'truncated',
      winner: null,
      transitions: 0,
      violations: 1,
      steps: [],
      tape,
    }
  }
  let state = init.state
  let nowMs = 0
  let transitions = 0
  let violations = validateInvariants(state).length
  let cursor = seed
  const steps: RecordedStep[] = []
  while (!isGameFinished(state) && transitions < maxTransitions) {
    const deadline = getCurrentDeadline(state)
    let progressed = false
    for (const playerId of actorsFor(state)) {
      cursor = (Math.imul(cursor, 1103515245) + 12345) >>> 0
      const observation = getPlayerObservation(state, playerId, nowMs)
      const action = chooseFromObservation(observation, cursor, strategy)
      if (!action) continue
      const command: Command = {
        actionId: `s${transitions}`,
        expectedPhaseId: state.phase.phaseId,
        actor: { kind: 'player', playerId },
        action,
      }
      const randomWords = tapeFromSeed(seed + transitions + 1, 8)
      const result = applyAction(state, command, { nowMs, randomWords })
      if (!result.ok) continue
      steps.push({ command, nowMs, randomWords })
      state = result.state
      transitions += 1
      violations += validateInvariants(state).length
      progressed = true
      break
    }
    if (progressed) continue
    if (!deadline) break
    nowMs = deadline.expiresAtMs
    const command: Command = {
      actionId: `t${transitions}`,
      expectedPhaseId: state.phase.phaseId,
      actor: { kind: 'system' },
      action: { type: 'TIMER_EXPIRED' },
    }
    const randomWords = tapeFromSeed(seed + 999 + transitions, 8)
    const timeout = applyAction(state, command, { nowMs, randomWords })
    if (!timeout.ok) break
    steps.push({ command, nowMs, randomWords })
    state = timeout.state
    transitions += 1
    violations += validateInvariants(state).length
  }
  if (isGameFinished(state) && state.phase.kind === 'finished') {
    return {
      seed,
      strategy,
      status: 'completed',
      winner: state.phase.winningTeamId,
      transitions,
      violations,
      steps,
      tape,
    }
  }
  return {
    seed,
    strategy,
    status: 'truncated',
    winner: null,
    transitions,
    violations,
    steps,
    tape,
  }
}

export function replayGame(result: SimulationResult): GameState | null {
  const init = initializeGame(
    { gameId: `sim-${result.seed}`, seats: SEATS },
    { nowMs: 0, randomWords: result.tape },
  )
  if (!init.ok) return null
  let state = init.state
  for (const step of result.steps) {
    const next = applyAction(state, step.command, {
      nowMs: step.nowMs,
      randomWords: step.randomWords,
    })
    if (!next.ok) return null
    state = next.state
  }
  return state
}
