/**
 * Exact branching. The prefix is re-simulated with the parent seeds so clocks,
 * waits and memory match. One legal action is then replaced. Lineage stays
 * outside `literature-dataset/2`, whose parent field remains null.
 */
import {
  getPlayerObservation,
  initializeGame,
  applyAction,
} from '@literature/game-engine'
import type { GameState } from '@literature/game-engine'
import type { PlayerId } from '@literature/game-engine/client'
import { listActions } from '../agents/legal.ts'
import type { AgentAction } from '../agents/types.ts'
import { canonicalJson, sha256Hex } from '../record/canonical.ts'
import type { ReplayRow } from '../record/replay.ts'
import { playGame } from '../runner/game.ts'
import type { GameRequest, GameResult, PlayOptions } from '../runner/game.ts'

export interface BranchLineage {
  readonly parentGameId: string
  readonly childGameId: string
  readonly dealGroupId: string
  readonly stepIndex: number
  readonly actorId: PlayerId
  readonly originalAction: AgentAction
  readonly branchAction: AgentAction
}

export interface BranchResult {
  readonly game: GameResult
  readonly lineage: BranchLineage
}

export function restoreState(replay: ReplayRow, stepIndex: number): GameState {
  const started = initializeGame(
    { gameId: replay.gameId, seats: replay.init.seats },
    { nowMs: replay.init.startTimeMs, randomWords: replay.init.randomWords },
  )
  if (!started.ok) throw new Error(started.error.code)
  let state = started.state
  for (const step of replay.steps.slice(0, stepIndex)) {
    const result = applyAction(state, step.command, {
      nowMs: step.nowMs,
      randomWords: step.randomWords,
    })
    if (!result.ok) throw new Error(result.error.code)
    state = result.state
  }
  return state
}

export function legalAlternatives(
  replay: ReplayRow,
  stepIndex: number,
): AgentAction[] {
  const step = replay.steps[stepIndex]
  if (!step || step.command.actor.kind !== 'player') {
    throw new Error('Only a player decision can branch')
  }
  const state = restoreState(replay, stepIndex)
  const observation = getPlayerObservation(
    state,
    step.command.actor.playerId,
    step.nowMs,
  )
  if (observation.legalActions.kind === 'assignment') {
    return [step.command.action as AgentAction]
  }
  return listActions(observation.legalActions)
}

export function branchGame(
  request: GameRequest,
  parent: ReplayRow,
  stepIndex: number,
  action: AgentAction,
  options: PlayOptions = {},
): BranchResult {
  const step = parent.steps[stepIndex]
  if (!step || step.command.actor.kind !== 'player') {
    throw new Error('Only a player decision can branch')
  }
  const original = step.command.action as AgentAction
  const childGameId = sha256Hex(
    `literature-branch/1|${parent.gameId}|${stepIndex}|${canonicalJson(action)}`,
  ).slice(0, 32)
  const childRequest = {
    ...request,
    config: { ...request.config, corpus: parent.seeds.corpus },
  }
  const game = playGame(childRequest, {
    ...options,
    authored: {
      randomWords: parent.init.randomWords,
      provenance: 'branch',
      dealGroupId: parent.dealGroupId,
      gameId: childGameId,
    },
    branch: {
      stepIndex,
      action,
      gameId: childGameId,
      dealGroupId: parent.dealGroupId,
      parent,
    },
  })
  return {
    game,
    lineage: {
      parentGameId: parent.gameId,
      childGameId,
      dealGroupId: parent.dealGroupId,
      stepIndex,
      actorId: step.command.actor.playerId,
      originalAction: original,
      branchAction: action,
    },
  }
}

export function prefixMatches(
  parent: ReplayRow,
  child: ReplayRow,
  stepIndex: number,
) {
  if (parent.init.randomWords.join() !== child.init.randomWords.join()) {
    return false
  }
  for (let index = 0; index < stepIndex; index += 1) {
    if (
      canonicalJson(parent.steps[index]?.command) !==
      canonicalJson(child.steps[index]?.command)
    ) {
      return false
    }
  }
  return true
}
