import { isCardId } from './catalog.ts'
import type { Assignment, Command, EngineError, PlayerAction } from './types.ts'

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function exactKeys(
  value: Record<string, unknown>,
  keys: readonly string[],
): boolean {
  const actual = Object.keys(value)
  if (actual.length !== keys.length) return false
  return keys.every((key) => Object.prototype.hasOwnProperty.call(value, key))
}

function isId(value: unknown): value is string {
  return typeof value === 'string' && value.length > 0 && value.length <= 128
}

function isPhaseId(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0
}

function decodeAssignments(value: unknown): readonly Assignment[] | null {
  if (!Array.isArray(value) || value.length > 6) return null
  const assignments: Assignment[] = []
  for (const entry of value) {
    if (!isRecord(entry) || !exactKeys(entry, ['cardId', 'ownerId'])) {
      return null
    }
    if (typeof entry.cardId !== 'string' || !isCardId(entry.cardId)) return null
    if (!isId(entry.ownerId)) return null
    assignments.push({ cardId: entry.cardId, ownerId: entry.ownerId })
  }
  return assignments
}

function decodeAction(
  value: unknown,
): PlayerAction | { type: 'TIMER_EXPIRED' } | null {
  if (!isRecord(value) || typeof value.type !== 'string') return null
  switch (value.type) {
    case 'REQUEST_CARD':
      if (!exactKeys(value, ['type', 'cardId', 'targetId'])) return null
      if (typeof value.cardId !== 'string' || value.cardId.length === 0)
        return null
      if (!isId(value.targetId)) return null
      return {
        type: 'REQUEST_CARD',
        cardId: value.cardId as PlayerAction extends {
          type: 'REQUEST_CARD'
          cardId: infer C
        }
          ? C
          : never,
        targetId: value.targetId,
      }
    case 'START_DECLARATION':
      if (!exactKeys(value, ['type'])) return null
      return { type: 'START_DECLARATION' }
    case 'SELECT_SET':
      if (!exactKeys(value, ['type', 'setId'])) return null
      if (typeof value.setId !== 'number' || !Number.isInteger(value.setId)) {
        return null
      }
      return { type: 'SELECT_SET', setId: value.setId as 1 }
    case 'SUBMIT_DECLARATION': {
      if (!exactKeys(value, ['type', 'assignments'])) return null
      const assignments = decodeAssignments(value.assignments)
      if (!assignments) return null
      return { type: 'SUBMIT_DECLARATION', assignments }
    }
    case 'SELECT_TEAMMATE':
      if (!exactKeys(value, ['type', 'teammateId'])) return null
      if (!isId(value.teammateId)) return null
      return { type: 'SELECT_TEAMMATE', teammateId: value.teammateId }
    case 'INITIATE_ENDGAME_VOTE':
      if (!exactKeys(value, ['type', 'setId'])) return null
      if (typeof value.setId !== 'number' || !Number.isInteger(value.setId)) {
        return null
      }
      return { type: 'INITIATE_ENDGAME_VOTE', setId: value.setId as 1 }
    case 'VOLUNTEER':
      if (!exactKeys(value, ['type'])) return null
      return { type: 'VOLUNTEER' }
    case 'CAST_VOTE':
      if (!exactKeys(value, ['type', 'candidateId'])) return null
      if (!isId(value.candidateId)) return null
      return { type: 'CAST_VOTE', candidateId: value.candidateId }
    case 'TIMER_EXPIRED':
      if (!exactKeys(value, ['type'])) return null
      return { type: 'TIMER_EXPIRED' }
    default:
      return null
  }
}

export function decodeCommand(
  value: unknown,
): { ok: true; command: Command } | { ok: false; error: EngineError } {
  if (
    !isRecord(value) ||
    !exactKeys(value, ['actionId', 'expectedPhaseId', 'actor', 'action'])
  ) {
    return { ok: false, error: { code: 'INVALID_INPUT' } }
  }
  if (!isId(value.actionId) || !isPhaseId(value.expectedPhaseId)) {
    return { ok: false, error: { code: 'INVALID_INPUT' } }
  }
  if (!isRecord(value.actor) || typeof value.actor.kind !== 'string') {
    return { ok: false, error: { code: 'INVALID_INPUT' } }
  }
  const action = decodeAction(value.action)
  if (!action) {
    return { ok: false, error: { code: 'INVALID_INPUT' } }
  }
  if (value.actor.kind === 'system') {
    if (!exactKeys(value.actor, ['kind'])) {
      return { ok: false, error: { code: 'INVALID_INPUT' } }
    }
    return {
      ok: true,
      command: {
        actionId: value.actionId,
        expectedPhaseId: value.expectedPhaseId,
        actor: { kind: 'system' },
        action: action as Command extends { actor: { kind: 'system' } }
          ? Command['action']
          : never,
      },
    }
  }
  if (
    value.actor.kind !== 'player' ||
    !exactKeys(value.actor, ['kind', 'playerId'])
  ) {
    return { ok: false, error: { code: 'INVALID_INPUT' } }
  }
  if (!isId(value.actor.playerId)) {
    return { ok: false, error: { code: 'INVALID_INPUT' } }
  }
  return {
    ok: true,
    command: {
      actionId: value.actionId,
      expectedPhaseId: value.expectedPhaseId,
      actor: { kind: 'player', playerId: value.actor.playerId },
      action: action as Command extends { actor: { kind: 'player' } }
        ? Command['action']
        : never,
    },
  }
}
