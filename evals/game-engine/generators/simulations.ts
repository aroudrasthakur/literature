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
import { createSeededRng, pickIndex } from '../helpers/rng.ts'
import { SEATS } from '../helpers/seats.ts'
import { tapeFromSeed } from '../helpers/tape.ts'
import type { SimulationConfig } from '../types.ts'

export type SimulationDiagnostics = {
  readonly actionCounts: Readonly<Record<string, number>>
  readonly phaseCounts: Readonly<Record<string, number>>
  readonly successfulRequests: number
  readonly failedRequests: number
  readonly timeouts: number
  readonly declarations: number
  readonly votes: number
  readonly uniqueExactStates: number
  readonly repeatedExactStates: number
  readonly uniquePublicStates: number
  readonly repeatedPublicStates: number
  readonly prolonged: boolean
}

export type SimulationTraceStep = {
  readonly n: number
  readonly actor: string
  readonly action: string
  readonly from: string
  readonly to: string
  readonly nowMs: number
  readonly revision: number
}

export type SimulationGameResult = {
  readonly seed: number
  readonly status: 'completed' | 'truncated' | 'failed' | 'cancelled'
  readonly reason:
    | 'finished'
    | 'max-transitions'
    | 'rejected-legal-action'
    | 'timeout-failed'
    | 'invariant'
    | 'stalled'
    | 'init-failed'
    | 'cancelled'
  readonly winner: 'A' | 'B' | null
  readonly transitions: number
  readonly violations: number
  readonly diagnostics?: SimulationDiagnostics
  readonly trace?: readonly SimulationTraceStep[]
}

function emptyDiagnostics(): SimulationDiagnostics {
  return {
    actionCounts: {},
    phaseCounts: {},
    successfulRequests: 0,
    failedRequests: 0,
    timeouts: 0,
    declarations: 0,
    votes: 0,
    uniqueExactStates: 0,
    repeatedExactStates: 0,
    uniquePublicStates: 0,
    repeatedPublicStates: 0,
    prolonged: false,
  }
}

function exactFingerprint(state: GameState): string {
  const phase = { ...state.phase } as Record<string, unknown>
  delete phase.deadline
  delete phase.phaseId
  if (phase.vote && typeof phase.vote === 'object') {
    const vote = { ...(phase.vote as Record<string, unknown>) }
    delete vote.deadline
    phase.vote = vote
  }
  return JSON.stringify({
    phase,
    hands: state.hands,
    awards: state.awards,
    latestRequest: state.latestRequest,
  })
}

function publicFingerprint(state: GameState): string {
  const view = getPublicState(state)
  return JSON.stringify({
    phase: view.phase.kind,
    scores: view.scores,
    cardCounts: view.players.map((player) => player.cardCount),
  })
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

export function chooseSimulationAction(
  observation: ReturnType<typeof getPlayerObservation>,
  rng: () => number,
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
      if (legal.canStartDeclaration && pickIndex(rng, declareChance) === 0) {
        return { type: 'START_DECLARATION' }
      }
      const request = legal.requests[pickIndex(rng, legal.requests.length)]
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
            setId:
              legal.eligibleSetIds[pickIndex(rng, legal.eligibleSetIds.length)],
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
          ...legal.choices.map((choice) => ({
            cardId: choice.cardId,
            ownerId:
              choice.ownerOptions[pickIndex(rng, choice.ownerOptions.length)] ??
              playerId,
          })),
        ],
      }
    case 'teammate_selection':
      return legal.eligibleTeammateIds.length === 0
        ? null
        : {
            type: 'SELECT_TEAMMATE',
            teammateId:
              legal.eligibleTeammateIds[
                pickIndex(rng, legal.eligibleTeammateIds.length)
              ],
          }
    case 'endgame_idle':
      return legal.eligibleSetIds.length === 0
        ? null
        : {
            type: 'INITIATE_ENDGAME_VOTE',
            setId:
              legal.eligibleSetIds[pickIndex(rng, legal.eligibleSetIds.length)],
          }
    case 'voting':
      if (legal.canVolunteer && pickIndex(rng, 2) === 0) {
        return { type: 'VOLUNTEER' }
      }
      if (!legal.canVote || legal.candidateIds.length === 0) return null
      return {
        type: 'CAST_VOTE',
        candidateId:
          legal.candidateIds[pickIndex(rng, legal.candidateIds.length)],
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
      diagnostics: emptyDiagnostics(),
    }
  }
  let state = init.state
  let nowMs = 0
  let transitions = 0
  let violations = validateInvariants(state).length
  const rng = createSeededRng(seed)
  const actionCounts: Record<string, number> = {}
  const phaseCounts: Record<string, number> = {}
  const exactStates = new Map<string, number>()
  const publicStates = new Map<string, number>()
  const trace: SimulationTraceStep[] = []
  let successfulRequests = 0
  let failedRequests = 0
  let timeouts = 0
  let declarations = 0
  let votes = 0
  const noteState = (actor: string, action: string, from: string) => {
    const view = getPublicState(state)
    actionCounts[action] = (actionCounts[action] ?? 0) + 1
    phaseCounts[view.phase.kind] = (phaseCounts[view.phase.kind] ?? 0) + 1
    const exact = exactFingerprint(state)
    const pub = publicFingerprint(state)
    exactStates.set(exact, (exactStates.get(exact) ?? 0) + 1)
    publicStates.set(pub, (publicStates.get(pub) ?? 0) + 1)
    trace.push({
      n: transitions,
      actor,
      action,
      from,
      to: view.phase.kind,
      nowMs,
      revision: state.revision,
    })
  }
  const diagnostics = (prolonged: boolean): SimulationDiagnostics => ({
    actionCounts,
    phaseCounts,
    successfulRequests,
    failedRequests,
    timeouts,
    declarations,
    votes,
    uniqueExactStates: exactStates.size,
    repeatedExactStates: [...exactStates.values()].filter((count) => count > 1)
      .length,
    uniquePublicStates: publicStates.size,
    repeatedPublicStates: [...publicStates.values()].filter(
      (count) => count > 1,
    ).length,
    prolonged,
  })
  while (!isGameFinished(state) && transitions < config.maxTransitionsPerGame) {
    const deadline = getCurrentDeadline(state)
    let progressed = false
    for (const playerId of actorsFor(state)) {
      const seat = SEATS.find((entry) => entry.playerId === playerId)
      const strategy =
        config.agents.find((agent) => agent.seat === seat?.seatIndex)
          ?.strategy ?? 'random'
      const observation = getPlayerObservation(state, playerId, nowMs)
      const action = chooseSimulationAction(observation, rng, strategy)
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
          diagnostics: diagnostics(false),
        }
      }
      const from = getPublicState(state).phase.kind
      state = result.state
      transitions += 1
      if (action.type === 'REQUEST_CARD') {
        if (getPublicState(state).latestRequest?.outcome === 'success') {
          successfulRequests += 1
        } else {
          failedRequests += 1
        }
      }
      if (action.type === 'SUBMIT_DECLARATION') declarations += 1
      if (action.type === 'CAST_VOTE') votes += 1
      noteState(playerId, action.type, from)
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
        diagnostics: diagnostics(false),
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
        diagnostics: diagnostics(false),
      }
    }
    const from = getPublicState(state).phase.kind
    state = timeout.state
    transitions += 1
    timeouts += 1
    noteState('system', 'TIMER_EXPIRED', from)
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
      diagnostics: diagnostics(false),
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
      diagnostics: diagnostics(false),
    }
  }
  return {
    seed,
    status: 'truncated',
    reason: 'max-transitions',
    winner: null,
    transitions,
    violations,
    diagnostics: diagnostics(true),
    trace,
  }
}
