import type { Command, GameState, PlayerAction } from '@literature/game-engine'
import type { ScenarioStep } from '../types.ts'

export function commandFromStep(
  state: GameState,
  step: ScenarioStep,
  index: number,
): unknown {
  if (step.command !== undefined) return step.command
  const expectedPhaseId =
    step.expectedPhaseId === 'stale'
      ? state.phase.phaseId + 99
      : step.expectedPhaseId === 'current' || step.expectedPhaseId === undefined
        ? state.phase.phaseId
        : step.expectedPhaseId
  if (step.actorId === 'system') {
    return {
      actionId: `eval-${index}`,
      expectedPhaseId,
      actor: { kind: 'system' },
      action: step.action ?? { type: 'TIMER_EXPIRED' },
    }
  }
  return {
    actionId: `eval-${index}`,
    expectedPhaseId,
    actor: { kind: 'player', playerId: step.actorId },
    action: step.action,
  }
}

export function playerCommand(
  state: GameState,
  playerId: string,
  action: PlayerAction,
  actionId = 'eval',
): Command {
  return {
    actionId,
    expectedPhaseId: state.phase.phaseId,
    actor: { kind: 'player', playerId },
    action,
  }
}
