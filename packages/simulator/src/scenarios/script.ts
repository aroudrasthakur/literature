/**
 * Scripted prefixes. Every step is applied by the engine. A script that reads
 * hidden cards is marked privileged and is never an actor feature.
 */
import { applyAction, getPlayerObservation } from '@literature/game-engine'
import type { Command, GameState } from '@literature/game-engine'
import type { PlayerId } from '@literature/game-engine/client'
import type { AgentAction } from '../agents/types.ts'

export interface ScriptedAction {
  readonly playerId: PlayerId
  readonly action: AgentAction
  readonly nowMs: number
}

export interface ScriptResult {
  readonly state: GameState
  readonly commands: readonly Command[]
  readonly randomWords: readonly (readonly number[])[]
}

const SCRIPT_WORDS = [0, 1, 2, 3, 4, 5, 6, 7]

export function applyScript(
  start: GameState,
  steps: readonly ScriptedAction[],
): ScriptResult {
  let state = start
  const commands: Command[] = []
  const randomWords: number[][] = []
  for (const [index, step] of steps.entries()) {
    const observation = getPlayerObservation(state, step.playerId, step.nowMs)
    if (observation.legalActions.kind === 'none') {
      throw new Error(`Script step ${index}: ${step.playerId} cannot act`)
    }
    const command: Command = {
      actionId: `s${index}`,
      expectedPhaseId: state.phase.phaseId,
      actor: { kind: 'player', playerId: step.playerId },
      action: step.action,
    }
    const result = applyAction(state, command, {
      nowMs: step.nowMs,
      randomWords: SCRIPT_WORDS,
    })
    if (!result.ok) {
      throw new Error(`Script step ${index}: ${result.error.code}`)
    }
    commands.push(command)
    randomWords.push(SCRIPT_WORDS.slice(0, result.randomWordsConsumed))
    state = result.state
  }
  return { state, commands, randomWords }
}

export function firstLegalRequest(
  state: GameState,
  playerId: PlayerId,
  nowMs: number,
): ScriptedAction {
  const observation = getPlayerObservation(state, playerId, nowMs)
  if (observation.legalActions.kind !== 'question') {
    throw new Error('The opening phase is not a question')
  }
  const request = observation.legalActions.requests[0]
  if (!request) throw new Error('No legal request')
  return {
    playerId,
    action: {
      type: 'REQUEST_CARD',
      cardId: request.cardId,
      targetId: request.targetId,
    },
    nowMs,
  }
}
