/**
 * Restricted information-set counterfactual evaluation.
 *
 * Compatible deals are weighted equally. Exhaustive evaluation of a small
 * enumerated set is not a sample. Heuristic continuations are stochastic, so
 * uncertainty comes from continuation replicates. Truncated rollouts are
 * censored. No action is labelled optimal.
 *
 * Each compared action is a single legal action followed by the recorded
 * continuation policy. A later declaration is completed by that policy, not
 * by a separately searched declaration strategy.
 */
import {
  applyAction,
  getCurrentDeadline,
  getPlayerObservation,
  getPublicState,
  isGameFinished,
} from '@literature/game-engine'
import type { GameState } from '@literature/game-engine'
import type { CardId, PlayerId } from '@literature/game-engine/client'
import { hasLegalAction } from '../agents/legal.ts'
import type { AgentAction, Policy, PolicyMemory } from '../agents/types.ts'
import { candidateSeats } from '../record/actors.ts'
import { projectPrivate, projectPublic } from '../record/project.ts'
import { SEATS } from '../runner/game.ts'
import { policyObservation } from '../runner/observation.ts'
import { createStream } from '../rng/streams.ts'
import type { SampledWorld } from './information.ts'
import { replayAuthorized } from './verify.ts'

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
  readonly classification:
    'supported' | 'harmful' | 'ambiguous' | 'inconclusive'
  readonly reason: string | null
}

export interface CounterfactualReport {
  readonly status: 'ok' | 'unsupported' | 'inconclusive'
  readonly reason: string | null
  readonly policyId: string
  readonly evaluationScope: 'single_action_then_policy'
  readonly worlds: number
  readonly continuations: number
  readonly truncated: number
  readonly exhaustive: boolean
  readonly stochastic: true
  readonly samplingUncertainty: false
  readonly actions: readonly ActionEstimate[]
  readonly comparisons: readonly ComparisonEstimate[]
  readonly elapsedMs: number
}

const MARGIN = 0.02

function teamOf(playerId: PlayerId): 'A' | 'B' {
  return playerId[0] === 'A' ? 'A' : 'B'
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

function meanInterval(
  values: readonly number[],
): readonly [number, number] | null {
  if (values.length < 8) return null
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length
  const variance =
    values.reduce((sum, value) => sum + (value - mean) ** 2, 0) /
    Math.max(1, values.length - 1)
  const half = 1.96 * Math.sqrt(variance / values.length)
  return [mean - half, mean + half]
}

function conservativeBounds(
  diffs: readonly number[],
  truncatedPairs: number,
): readonly [number, number] | null {
  const total = diffs.length + truncatedPairs
  if (total === 0) return null
  const sum = diffs.reduce((value, diff) => value + diff, 0)
  return [(sum - truncatedPairs) / total, (sum + truncatedPairs) / total]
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
}): CounterfactualReport {
  const started = Date.now()
  const empty = (
    status: CounterfactualReport['status'],
    reason: string,
  ): CounterfactualReport => ({
    status,
    reason,
    policyId: input.policyId,
    evaluationScope: 'single_action_then_policy',
    worlds: input.worlds.length,
    continuations: 0,
    truncated: 0,
    exhaustive: false,
    stochastic: true,
    samplingUncertainty: false,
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
        const before = getPublicState(replayed.state)
        const applied = applyAction(
          replayed.state,
          command(
            replayed.state,
            { kind: 'player', playerId: input.actorId },
            action,
            0,
          ),
          {
            nowMs: replayed.state.lastAcceptedAtMs,
            randomWords: [0, 1, 2, 3, 4, 5, 6, 7],
          },
        )
        continuations += 1
        if (!applied.ok) {
          outcomes.get(JSON.stringify(action))?.push({
            winner: null,
            truncated: true,
          })
          truncated += 1
          continue
        }
        const nextMemories = Object.fromEntries(
          Object.entries(memories).map(([seat, memory]) => [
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
        const projected = projectPublic(
          before,
          getPublicState(applied.state),
          applied.state.lastAcceptedAtMs,
        )
        for (const seat of SEATS) {
          nextMemories[seat.playerId].publicEvents.push({
            eventIndex: projected.eventIndex,
            event: projected.event,
            cardCountChanges: projected.cardCountChanges,
          })
        }
        const priv = projectPrivate(before, {
          actionId: 'c0',
          expectedPhaseId: before.phase.phaseId,
          actor: { kind: 'player', playerId: input.actorId },
          action,
        })
        if (priv) {
          nextMemories[input.actorId].ownEvents.push({
            afterEventIndex: applied.state.revision,
            event: priv,
          })
        }
        const result = continueGame({
          state: applied.state,
          memories: nextMemories,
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
    const finished = rows.filter((row) => !row.truncated)
    const wins = finished.filter((row) => row.winner === actorTeam).length
    return {
      action,
      finished: finished.length,
      truncated: rows.length - finished.length,
      wins,
      winRate: finished.length === 0 ? null : wins / finished.length,
    }
  })

  const comparisons: ComparisonEstimate[] = input.candidates.map(
    (candidate) => {
      const baseRows = outcomes.get(JSON.stringify(input.baseline)) ?? []
      const candRows = outcomes.get(JSON.stringify(candidate)) ?? []
      const diffs: number[] = []
      let truncatedPairs = 0
      for (let index = 0; index < baseRows.length; index += 1) {
        const left = baseRows[index]
        const right = candRows[index]
        if (!left || !right || left.truncated || right.truncated) {
          truncatedPairs += 1
          continue
        }
        const leftWin = left.winner === actorTeam ? 1 : 0
        const rightWin = right.winner === actorTeam ? 1 : 0
        diffs.push(rightWin - leftWin)
      }
      const truncationRate = truncatedPairs / Math.max(1, baseRows.length)
      const bounds = conservativeBounds(diffs, truncatedPairs)
      const finishedInterval = meanInterval(diffs)
      const mean =
        diffs.length === 0
          ? null
          : diffs.reduce((sum, value) => sum + value, 0) / diffs.length
      if (diffs.length < 8 || truncationRate > 0.2 || !bounds) {
        return {
          candidate,
          baseline: input.baseline,
          pairedFinished: diffs.length,
          truncatedPairs,
          meanDifference: mean,
          interval: finishedInterval,
          conservativeInterval: bounds,
          classification: 'inconclusive',
          reason:
            truncationRate > 0.2
              ? 'truncation prevents a reliable comparison'
              : 'too few finished paired continuations',
        }
      }
      let classification: ComparisonEstimate['classification'] = 'ambiguous'
      const decisionInterval = truncatedPairs > 0 ? bounds : finishedInterval
      if (!decisionInterval) classification = 'inconclusive'
      else if (decisionInterval[0] > MARGIN) classification = 'supported'
      else if (decisionInterval[1] < -MARGIN) classification = 'harmful'
      return {
        candidate,
        baseline: input.baseline,
        pairedFinished: diffs.length,
        truncatedPairs,
        meanDifference: mean,
        interval: finishedInterval,
        conservativeInterval: bounds,
        classification,
        reason: null,
      }
    },
  )

  return {
    status: 'ok',
    reason: null,
    policyId: input.policyId,
    evaluationScope: 'single_action_then_policy',
    worlds: input.worlds.length,
    continuations,
    truncated,
    exhaustive: true,
    stochastic: true,
    samplingUncertainty: false,
    actions: estimates,
    comparisons,
    elapsedMs: Date.now() - started,
  }
}
