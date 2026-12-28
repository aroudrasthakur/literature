/**
 * Restricted information-set counterfactual evaluation.
 *
 * Compatible deals are weighted equally. Exhaustive evaluation of a small
 * enumerated set is not a sample. Heuristic continuations are stochastic, so
 * uncertainty comes from continuation replicates. Truncated rollouts are
 * censored. No action is labelled optimal.
 *
 * Single-action evaluation applies one legal action and then the continuation
 * policy. A declaration plan applies START_DECLARATION, an authorized set
 * choice and an authorized assignment before that policy continues.
 */
import {
  applyAction,
  getCurrentDeadline,
  getPlayerObservation,
  getPublicState,
  isGameFinished,
} from '@literature/game-engine'
import type { GameState } from '@literature/game-engine'
import type { CardId, PlayerId, SetId } from '@literature/game-engine/client'
import { hasLegalAction } from '../agents/legal.ts'
import type { AgentAction, Policy, PolicyMemory } from '../agents/types.ts'
import { candidateSeats } from '../record/actors.ts'
import { projectPrivate, projectPublic } from '../record/project.ts'
import { SEATS } from '../runner/game.ts'
import { policyObservation } from '../runner/observation.ts'
import { createStream } from '../rng/streams.ts'
import {
  chooseDeclarationSet,
  planDeclarationAssignment,
} from './declaration.ts'
import type { DeclarationPlan } from './declaration.ts'
import type { SampledWorld } from './information.ts'
import { ESTIMATOR_VERSION, estimateClusteredComparison } from './stats.ts'
import type { ComparisonClass, PairedReplicate } from './stats.ts'
import { replayAuthorized } from './verify.ts'

export type EvaluationScope =
  'single_action_then_policy' | 'declaration_plan_then_policy'

export interface CounterfactualBudget {
  readonly masterSeed: string
  readonly corpus: string
  readonly replicates: number
  readonly transitionLimit: number
  readonly maxWorlds: number
}

export interface ActionEstimate {
  readonly action: AgentAction
  readonly finished: number
  readonly truncated: number
  readonly wins: number
  readonly winRate: number | null
}

export interface ComparisonEstimate {
  readonly candidate: AgentAction
  readonly baseline: AgentAction
  readonly pairedFinished: number
  readonly truncatedPairs: number
  readonly meanDifference: number | null
  readonly interval: readonly [number, number] | null
  readonly conservativeInterval: readonly [number, number] | null
  readonly classification: ComparisonClass
  readonly reason: string | null
  readonly estimatorVersion: typeof ESTIMATOR_VERSION
}

export interface CounterfactualReport {
  readonly status: 'ok' | 'unsupported' | 'inconclusive'
  readonly reason: string | null
  readonly policyId: string
  readonly evaluationScope: EvaluationScope
  readonly candidateSelection: 'predeclared_authorized'
  readonly estimatorVersion: typeof ESTIMATOR_VERSION
  readonly worlds: number
  readonly worldWeight: number | null
  readonly replicates: number
  readonly continuations: number
  readonly truncated: number
  readonly exhaustive: boolean
  readonly stochastic: true
  readonly samplingUncertainty: false
  readonly declarationPlan: DeclarationPlan | null
  readonly actions: readonly ActionEstimate[]
  readonly comparisons: readonly ComparisonEstimate[]
  readonly elapsedMs: number
}

function teamOf(playerId: PlayerId): 'A' | 'B' {
  return playerId[0] === 'A' ? 'A' : 'B'
}

function mean(values: readonly number[]): number {
  return values.reduce((sum, value) => sum + value, 0) / values.length
}

function command(
  state: GameState,
  actor: { kind: 'player'; playerId: PlayerId } | { kind: 'system' },
  action: AgentAction | { type: 'TIMER_EXPIRED' },
  step: number,
) {
  if (actor.kind === 'system' || action.type === 'TIMER_EXPIRED') {
    return {
      actionId: `c${step}`,
      expectedPhaseId: state.phase.phaseId,
      actor: { kind: 'system' as const },
      action: { type: 'TIMER_EXPIRED' as const },
    }
  }
  return {
    actionId: `c${step}`,
    expectedPhaseId: state.phase.phaseId,
    actor,
    action,
  }
}

function cloneMemory(memory: PolicyMemory): {
  publicEvents: PolicyMemory['publicEvents'][number][]
  ownEvents: PolicyMemory['ownEvents'][number][]
} {
  return {
    publicEvents: [...memory.publicEvents],
    ownEvents: [...memory.ownEvents],
  }
}

function continueGame(input: {
  readonly state: GameState
  readonly memories: Record<string, PolicyMemory>
  readonly policies: Readonly<Record<string, Policy>>
  readonly masterSeed: string
  readonly corpus: string
  readonly replicate: number
  readonly transitionLimit: number
}): { readonly winner: 'A' | 'B' | null; readonly truncated: boolean } {
  let state = input.state
  const memories = Object.fromEntries(
    Object.entries(input.memories).map(([seat, memory]) => [
      seat,
      cloneMemory(memory),
    ]),
  ) as Record<
    string,
    {
      publicEvents: PolicyMemory['publicEvents'][number][]
      ownEvents: PolicyMemory['ownEvents'][number][]
    }
  >
  let step = 0
  while (!isGameFinished(state) && step < input.transitionLimit) {
    const deadline = getCurrentDeadline(state)
    if (!deadline) break
    const now = state.lastAcceptedAtMs
    const view = getPublicState(state)
    let acted: { playerId: PlayerId; action: AgentAction } | null = null
    for (const playerId of candidateSeats(view)) {
      const observation = getPlayerObservation(state, playerId, now)
      if (!hasLegalAction(observation.legalActions)) continue
      const seat = SEATS.find((entry) => entry.playerId === playerId)
      if (!seat) continue
      const stream = createStream({
        masterSeed: input.masterSeed,
        corpus: input.corpus,
        scope: 'game',
        index: input.replicate,
        stream: 'policy',
        seat: seat.seatIndex,
      })
      const decision = input.policies[playerId].decide({
        observation: policyObservation(observation, now),
        memory: memories[playerId],
        random: stream.source(step + 1),
        rating: 100,
      })
      if (!decision) continue
      acted = { playerId, action: decision.action }
      break
    }
    const before = view
    const atMs = acted ? now : deadline.expiresAtMs
    const applied = acted
      ? applyAction(
          state,
          command(
            state,
            { kind: 'player', playerId: acted.playerId },
            acted.action,
            step,
          ),
          { nowMs: atMs, randomWords: [0, 1, 2, 3, 4, 5, 6, 7] },
        )
      : applyAction(
          state,
          command(state, { kind: 'system' }, { type: 'TIMER_EXPIRED' }, step),
          { nowMs: atMs, randomWords: [0, 1, 2, 3, 4, 5, 6, 7] },
        )
    if (!applied.ok) {
      return { winner: null, truncated: true }
    }
    state = applied.state
    const projected = projectPublic(before, getPublicState(state), atMs)
    for (const seat of SEATS) {
      memories[seat.playerId].publicEvents.push({
        eventIndex: projected.eventIndex,
        event: projected.event,
        cardCountChanges: projected.cardCountChanges,
      })
    }
    if (acted) {
      const priv = projectPrivate(before, {
        actionId: `c${step}`,
        expectedPhaseId: before.phase.phaseId,
        actor: { kind: 'player', playerId: acted.playerId },
        action: acted.action,
      })
      if (priv) {
        memories[acted.playerId].ownEvents.push({
          afterEventIndex: state.revision,
          event: priv,
        })
      }
    }
    step += 1
  }
  if (state.phase.kind === 'finished') {
    return { winner: state.phase.winningTeamId, truncated: false }
  }
  return { winner: null, truncated: true }
}

function recordAction(
  state: GameState,
  memories: Record<
    string,
    {
      publicEvents: PolicyMemory['publicEvents'][number][]
      ownEvents: PolicyMemory['ownEvents'][number][]
    }
  >,
  actorId: PlayerId,
  action: AgentAction,
  step: number,
): GameState | null {
  const before = getPublicState(state)
  const applied = applyAction(
    state,
    command(state, { kind: 'player', playerId: actorId }, action, step),
    {
      nowMs: state.lastAcceptedAtMs,
      randomWords: [0, 1, 2, 3, 4, 5, 6, 7],
    },
  )
  if (!applied.ok) return null
  const projected = projectPublic(
    before,
    getPublicState(applied.state),
    applied.state.lastAcceptedAtMs,
  )
  for (const seat of SEATS) {
    memories[seat.playerId].publicEvents.push({
      eventIndex: projected.eventIndex,
      event: projected.event,
      cardCountChanges: projected.cardCountChanges,
    })
  }
  const priv = projectPrivate(before, {
    actionId: `c${step}`,
    expectedPhaseId: before.phase.phaseId,
    actor: { kind: 'player', playerId: actorId },
    action,
  })
  if (priv) {
    memories[actorId].ownEvents.push({
      afterEventIndex: applied.state.revision,
      event: priv,
    })
  }
  return applied.state
}

function applyEvaluatedAction(input: {
  readonly state: GameState
  readonly memories: Record<string, PolicyMemory>
  readonly actorId: PlayerId
  readonly action: AgentAction
  readonly scope: EvaluationScope
  readonly preferredSet?: SetId
}): {
  readonly state: GameState | null
  readonly memories: Record<string, PolicyMemory>
  readonly plan: DeclarationPlan | null
} {
  const memories = Object.fromEntries(
    Object.entries(input.memories).map(([seat, memory]) => [
      seat,
      cloneMemory(memory),
    ]),
  ) as Record<
    string,
    {
      publicEvents: PolicyMemory['publicEvents'][number][]
      ownEvents: PolicyMemory['ownEvents'][number][]
    }
  >
  let state = recordAction(
    input.state,
    memories,
    input.actorId,
    input.action,
    0,
  )
  if (!state) return { state: null, memories, plan: null }
  if (
    input.scope !== 'declaration_plan_then_policy' ||
    input.action.type !== 'START_DECLARATION'
  ) {
    return { state, memories, plan: null }
  }
  const afterStart = getPlayerObservation(
    state,
    input.actorId,
    state.lastAcceptedAtMs,
  )
  const setId = chooseDeclarationSet(
    afterStart,
    memories[input.actorId],
    input.preferredSet,
  )
  if (setId === null) return { state: null, memories, plan: null }
  state = recordAction(
    state,
    memories,
    input.actorId,
    { type: 'SELECT_SET', setId },
    1,
  )
  if (!state) return { state: null, memories, plan: null }
  const afterSet = getPlayerObservation(
    state,
    input.actorId,
    state.lastAcceptedAtMs,
  )
  const plan = planDeclarationAssignment(afterSet, memories[input.actorId])
  if (!plan) return { state: null, memories, plan: null }
  state = recordAction(
    state,
    memories,
    input.actorId,
    { type: 'SUBMIT_DECLARATION', assignments: plan.assignments },
    2,
  )
  return { state, memories, plan }
}

export function evaluateCounterfactual(input: {
  readonly actorId: PlayerId
  readonly memory: PolicyMemory
  readonly ownHand: readonly CardId[]
  readonly gameId: string
  readonly startTimeMs: number
  readonly worlds: readonly SampledWorld[]
  readonly baseline: AgentAction
  readonly candidates: readonly AgentAction[]
  readonly policies: Readonly<Record<string, Policy>>
  readonly policyId: string
  readonly budget: CounterfactualBudget
  readonly evaluationScope?: EvaluationScope
  readonly preferredSet?: SetId
}): CounterfactualReport {
  const started = Date.now()
  const scope = input.evaluationScope ?? 'single_action_then_policy'
  const empty = (
    status: CounterfactualReport['status'],
    reason: string,
  ): CounterfactualReport => ({
    status,
    reason,
    policyId: input.policyId,
    evaluationScope: scope,
    candidateSelection: 'predeclared_authorized',
    estimatorVersion: ESTIMATOR_VERSION,
    worlds: input.worlds.length,
    worldWeight: input.worlds.length === 0 ? null : 1 / input.worlds.length,
    replicates: input.budget.replicates,
    continuations: 0,
    truncated: 0,
    exhaustive: false,
    stochastic: true,
    samplingUncertainty: false,
    declarationPlan: null,
    actions: [],
    comparisons: [],
    elapsedMs: Date.now() - started,
  })
  if (
    input.worlds.length === 0 ||
    input.worlds.length > input.budget.maxWorlds
  ) {
    return empty(
      'unsupported',
      'world set is empty or above the pilot world budget',
    )
  }

  const actions = [input.baseline, ...input.candidates]
  const outcomes = new Map<
    string,
    { winner: 'A' | 'B' | null; truncated: boolean }[]
  >()
  for (const action of actions) outcomes.set(JSON.stringify(action), [])

  let continuations = 0
  let truncated = 0
  let recordedPlan: DeclarationPlan | null = null
  const actorTeam = teamOf(input.actorId)

  for (const world of input.worlds) {
    const replayed = replayAuthorized(
      world,
      input.actorId,
      input.memory,
      input.ownHand,
      input.gameId,
      input.startTimeMs,
    )
    if (
      !replayed.ok ||
      !replayed.state ||
      replayed.privateHistory === 'ambiguous'
    ) {
      return empty(
        'unsupported',
        'private history cannot be reconstructed for continuation',
      )
    }
    const memories: Record<string, PolicyMemory> = {}
    for (const seat of SEATS) {
      memories[seat.playerId] = {
        publicEvents: input.memory.publicEvents,
        ownEvents: replayed.ownEvents[seat.playerId] ?? [],
      }
    }

    for (const action of actions) {
      for (
        let replicate = 0;
        replicate < input.budget.replicates;
        replicate += 1
      ) {
        continuations += 1
        const applied = applyEvaluatedAction({
          state: replayed.state,
          memories,
          actorId: input.actorId,
          action,
          scope,
          preferredSet: input.preferredSet,
        })
        if (applied.plan && !recordedPlan) recordedPlan = applied.plan
        if (!applied.state) {
          outcomes.get(JSON.stringify(action))?.push({
            winner: null,
            truncated: true,
          })
          truncated += 1
          continue
        }
        const result = continueGame({
          state: applied.state,
          memories: applied.memories,
          policies: input.policies,
          masterSeed: input.budget.masterSeed,
          corpus: input.budget.corpus,
          replicate,
          transitionLimit: input.budget.transitionLimit,
        })
        if (result.truncated) truncated += 1
        outcomes.get(JSON.stringify(action))?.push(result)
      }
    }
  }

  const estimates: ActionEstimate[] = actions.map((action) => {
    const rows = outcomes.get(JSON.stringify(action)) ?? []
    const stride = input.budget.replicates
    const worldRates: number[] = []
    let finished = 0
    let truncatedCount = 0
    let wins = 0
    for (
      let worldIndex = 0;
      worldIndex < input.worlds.length;
      worldIndex += 1
    ) {
      const worldRows = rows.slice(
        worldIndex * stride,
        (worldIndex + 1) * stride,
      )
      const worldFinished = worldRows.filter((row) => !row.truncated)
      truncatedCount += worldRows.length - worldFinished.length
      finished += worldFinished.length
      const worldWins = worldFinished.filter(
        (row) => row.winner === actorTeam,
      ).length
      wins += worldWins
      if (worldFinished.length > 0) {
        worldRates.push(worldWins / worldFinished.length)
      }
    }
    return {
      action,
      finished,
      truncated: truncatedCount,
      wins,
      winRate: worldRates.length === 0 ? null : mean(worldRates),
    }
  })

  const comparisons: ComparisonEstimate[] = input.candidates.map(
    (candidate) => {
      const baseRows = outcomes.get(JSON.stringify(input.baseline)) ?? []
      const candRows = outcomes.get(JSON.stringify(candidate)) ?? []
      const pairs: PairedReplicate[] = []
      const stride = input.budget.replicates
      for (
        let worldIndex = 0;
        worldIndex < input.worlds.length;
        worldIndex += 1
      ) {
        for (let replicate = 0; replicate < stride; replicate += 1) {
          const index = worldIndex * stride + replicate
          const left = baseRows[index]
          const right = candRows[index]
          if (!left || !right || left.truncated || right.truncated) {
            pairs.push({ worldIndex, replicate, difference: null })
            continue
          }
          const leftWin = left.winner === actorTeam ? 1 : 0
          const rightWin = right.winner === actorTeam ? 1 : 0
          pairs.push({
            worldIndex,
            replicate,
            difference: rightWin - leftWin,
          })
        }
      }
      const estimate = estimateClusteredComparison({
        worlds: input.worlds.length,
        replicates: input.budget.replicates,
        pairs,
        candidateCount: input.candidates.length,
      })
      return {
        candidate,
        baseline: input.baseline,
        pairedFinished: estimate.pairedFinished,
        truncatedPairs: estimate.truncatedPairs,
        meanDifference: estimate.meanDifference,
        interval: estimate.interval,
        conservativeInterval: estimate.conservativeInterval,
        classification: estimate.classification,
        reason: estimate.reason,
        estimatorVersion: estimate.estimatorVersion,
      }
    },
  )

  return {
    status: 'ok',
    reason: null,
    policyId: input.policyId,
    evaluationScope: scope,
    candidateSelection: 'predeclared_authorized',
    estimatorVersion: ESTIMATOR_VERSION,
    worlds: input.worlds.length,
    worldWeight: 1 / input.worlds.length,
    replicates: input.budget.replicates,
    continuations,
    truncated,
    exhaustive: true,
    stochastic: true,
    samplingUncertainty: false,
    declarationPlan: recordedPlan,
    actions: estimates,
    comparisons,
    elapsedMs: Date.now() - started,
  }
}
