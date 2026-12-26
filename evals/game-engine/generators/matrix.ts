import { evalShouldStop, recordGenerated } from '../helpers/runtime.ts'
import { applyAction, validateAction } from '@literature/game-engine'
import { playerCommand } from '../helpers/commands.ts'
import { resolveFixture } from '../helpers/states.ts'
import type { CaseOutcome } from '../types.ts'

type MatrixAction = {
  readonly type: string
  readonly payload: Record<string, unknown>
  readonly expectedAccepted: boolean
}

const PHASES = [
  {
    phase: 'question',
    fixture: 'question-standard',
    actor: 'A1',
    unauthorized: 'B1',
    timed: true,
    expiresAtMs: 35_000,
    allowed: [
      {
        type: 'REQUEST_CARD',
        payload: { type: 'REQUEST_CARD', cardId: 'S:3', targetId: 'B1' },
        expectedAccepted: true,
      },
      {
        type: 'START_DECLARATION',
        payload: { type: 'START_DECLARATION' },
        expectedAccepted: true,
      },
      {
        type: 'TIMER_EXPIRED',
        payload: { type: 'TIMER_EXPIRED' },
        expectedAccepted: true,
      },
    ],
  },
  {
    phase: 'set_selection',
    fixture: 'selection-standard',
    actor: 'A1',
    unauthorized: 'B1',
    timed: true,
    expiresAtMs: 15_000,
    allowed: [
      {
        type: 'SELECT_SET',
        payload: { type: 'SELECT_SET', setId: 1 },
        expectedAccepted: true,
      },
      {
        type: 'TIMER_EXPIRED',
        payload: { type: 'TIMER_EXPIRED' },
        expectedAccepted: true,
      },
    ],
  },
  {
    phase: 'assignment',
    fixture: 'assignment-set1',
    actor: 'A1',
    unauthorized: 'A2',
    timed: true,
    expiresAtMs: 65_000,
    allowed: [
      {
        type: 'SUBMIT_DECLARATION',
        payload: {
          type: 'SUBMIT_DECLARATION',
          assignments: [
            { cardId: 'S:2', ownerId: 'A1' },
            { cardId: 'S:3', ownerId: 'A2' },
            { cardId: 'S:4', ownerId: 'A1' },
            { cardId: 'S:5', ownerId: 'A2' },
            { cardId: 'S:6', ownerId: 'A2' },
            { cardId: 'S:7', ownerId: 'A3' },
          ],
        },
        expectedAccepted: true,
      },
      {
        type: 'TIMER_EXPIRED',
        payload: { type: 'TIMER_EXPIRED' },
        expectedAccepted: true,
      },
    ],
  },
  {
    phase: 'endgame_assignment',
    fixture: 'endgame-assignment-set1',
    actor: 'A1',
    unauthorized: 'B1',
    timed: true,
    expiresAtMs: 65_000,
    allowed: [
      {
        type: 'SUBMIT_DECLARATION',
        payload: {
          type: 'SUBMIT_DECLARATION',
          assignments: [
            { cardId: 'S:2', ownerId: 'A1' },
            { cardId: 'S:3', ownerId: 'A2' },
            { cardId: 'S:4', ownerId: 'A3' },
            { cardId: 'S:5', ownerId: 'A1' },
            { cardId: 'S:6', ownerId: 'A2' },
            { cardId: 'S:7', ownerId: 'A3' },
          ],
        },
        expectedAccepted: true,
      },
      {
        type: 'TIMER_EXPIRED',
        payload: { type: 'TIMER_EXPIRED' },
        expectedAccepted: true,
      },
    ],
  },
  {
    phase: 'teammate_selection',
    fixture: 'teammate-a1-empty',
    actor: 'A1',
    unauthorized: 'A2',
    timed: true,
    expiresAtMs: 35_000,
    allowed: [
      {
        type: 'SELECT_TEAMMATE',
        payload: { type: 'SELECT_TEAMMATE', teammateId: 'A2' },
        expectedAccepted: true,
      },
      {
        type: 'TIMER_EXPIRED',
        payload: { type: 'TIMER_EXPIRED' },
        expectedAccepted: true,
      },
    ],
  },
  {
    phase: 'turn_vote',
    fixture: 'turn-vote-round-1',
    actor: 'B1',
    unauthorized: 'A1',
    timed: true,
    expiresAtMs: 65_000,
    allowed: [
      {
        type: 'CAST_VOTE',
        payload: { type: 'CAST_VOTE', candidateId: 'B1' },
        expectedAccepted: true,
      },
      {
        type: 'TIMER_EXPIRED',
        payload: { type: 'TIMER_EXPIRED' },
        expectedAccepted: true,
      },
    ],
  },
  {
    phase: 'endgame_idle',
    fixture: 'endgame-idle-a',
    actor: 'A1',
    unauthorized: 'B1',
    timed: true,
    expiresAtMs: 35_000,
    allowed: [
      {
        type: 'INITIATE_ENDGAME_VOTE',
        payload: { type: 'INITIATE_ENDGAME_VOTE', setId: 1 },
        expectedAccepted: true,
      },
      {
        type: 'TIMER_EXPIRED',
        payload: { type: 'TIMER_EXPIRED' },
        expectedAccepted: true,
      },
    ],
  },
  {
    phase: 'endgame_vote',
    fixture: 'endgame-vote-set1',
    actor: 'A1',
    unauthorized: 'B1',
    timed: true,
    expiresAtMs: 65_000,
    allowed: [
      {
        type: 'VOLUNTEER',
        payload: { type: 'VOLUNTEER' },
        expectedAccepted: true,
      },
      {
        type: 'CAST_VOTE',
        payload: { type: 'CAST_VOTE', candidateId: 'A1' },
        expectedAccepted: false,
      },
      {
        type: 'TIMER_EXPIRED',
        payload: { type: 'TIMER_EXPIRED' },
        expectedAccepted: true,
      },
    ],
  },
  {
    phase: 'finished',
    fixture: 'finished-5-0',
    actor: 'A1',
    unauthorized: 'B1',
    timed: false,
    expiresAtMs: 0,
    allowed: [],
  },
] as const

const ALL_ACTIONS: readonly MatrixAction[] = [
  {
    type: 'REQUEST_CARD',
    payload: { type: 'REQUEST_CARD', cardId: 'S:3', targetId: 'B1' },
    expectedAccepted: false,
  },
  {
    type: 'START_DECLARATION',
    payload: { type: 'START_DECLARATION' },
    expectedAccepted: false,
  },
  {
    type: 'SELECT_SET',
    payload: { type: 'SELECT_SET', setId: 1 },
    expectedAccepted: false,
  },
  {
    type: 'SUBMIT_DECLARATION',
    payload: {
      type: 'SUBMIT_DECLARATION',
      assignments: [
        { cardId: 'S:2', ownerId: 'A1' },
        { cardId: 'S:3', ownerId: 'A2' },
        { cardId: 'S:4', ownerId: 'A1' },
        { cardId: 'S:5', ownerId: 'A2' },
        { cardId: 'S:6', ownerId: 'A2' },
        { cardId: 'S:7', ownerId: 'A3' },
      ],
    },
    expectedAccepted: false,
  },
  {
    type: 'SELECT_TEAMMATE',
    payload: { type: 'SELECT_TEAMMATE', teammateId: 'A2' },
    expectedAccepted: false,
  },
  {
    type: 'INITIATE_ENDGAME_VOTE',
    payload: { type: 'INITIATE_ENDGAME_VOTE', setId: 1 },
    expectedAccepted: false,
  },
  {
    type: 'VOLUNTEER',
    payload: { type: 'VOLUNTEER' },
    expectedAccepted: false,
  },
  {
    type: 'CAST_VOTE',
    payload: { type: 'CAST_VOTE', candidateId: 'B1' },
    expectedAccepted: false,
  },
  {
    type: 'TIMER_EXPIRED',
    payload: { type: 'TIMER_EXPIRED' },
    expectedAccepted: false,
  },
]

function commandFor(
  state: ReturnType<typeof resolveFixture>,
  actor: string,
  action: Record<string, unknown>,
  expectedPhaseId = state.phase.phaseId,
) {
  if (action.type === 'TIMER_EXPIRED') {
    return {
      actionId: 'matrix',
      expectedPhaseId,
      actor: { kind: 'system' as const },
      action,
    }
  }
  return {
    ...playerCommand(state, actor, action as never),
    expectedPhaseId,
  }
}

export function runStateActionMatrix(): CaseOutcome[] {
  const outcomes: CaseOutcome[] = []
  for (const phase of PHASES) {
    const state = resolveFixture(phase.fixture)
    const allowedTypes = new Set(phase.allowed.map((entry) => entry.type))
    for (const action of ALL_ACTIONS) {
      if (evalShouldStop()) return outcomes
      const started = Date.now()
      const allowed = phase.allowed.find((entry) => entry.type === action.type)
      const payload = allowed?.payload ?? action.payload
      const expectedAccepted = allowed?.expectedAccepted ?? false
      const nowMs =
        action.type === 'TIMER_EXPIRED'
          ? Math.max(phase.expiresAtMs, 70_000)
          : 5_001
      const command = commandFor(state, phase.actor, payload)
      const validation = validateAction(state, command, nowMs)
      const result = applyAction(state, command, {
        nowMs,
        randomWords: [1, 2, 3, 4],
      })
      const ok =
        validation.ok === expectedAccepted && result.ok === expectedAccepted
      recordGenerated(outcomes, {
        id: `MX-${phase.phase}-${action.type}`,
        category: 'transitions',
        status: ok ? 'passed' : 'failed',
        durationMs: Date.now() - started,
        expected: {
          allowed: allowedTypes.has(
            action.type as (typeof phase.allowed)[number]['type'],
          ),
          expectedAccepted,
        },
        actual: { validation: validation.ok, accepted: result.ok },
        message: ok
          ? undefined
          : 'phase-action classification did not match engine result',
      })
    }

    const unauthorizedStarted = Date.now()
    const unauthorizedAction =
      phase.allowed.find((entry) => entry.type !== 'TIMER_EXPIRED') ??
      ALL_ACTIONS[0]
    const unauthorizedCommand = commandFor(
      state,
      phase.unauthorized,
      unauthorizedAction.payload,
    )
    const unauthorized = applyAction(state, unauthorizedCommand, {
      nowMs: 5_001,
      randomWords: [],
    })
    recordGenerated(outcomes, {
      id: `MX-${phase.phase}-UNAUTHORIZED`,
      category: 'transitions',
      status: unauthorized.ok ? 'failed' : 'passed',
      durationMs: Date.now() - unauthorizedStarted,
      expected: { accepted: false },
      actual: unauthorized.ok ? 'accepted' : unauthorized.error.code,
    })

    const staleStarted = Date.now()
    const staleAction = phase.allowed[0] ?? ALL_ACTIONS[0]
    const stale = applyAction(
      state,
      commandFor(
        state,
        phase.actor,
        staleAction.payload,
        state.phase.phaseId + 99,
      ),
      {
        nowMs: staleAction.type === 'TIMER_EXPIRED' ? 70_000 : 5_001,
        randomWords: [1, 2, 3, 4],
      },
    )
    const staleExpected =
      phase.phase === 'finished' ? 'GAME_FINISHED' : 'STALE_PHASE'
    recordGenerated(outcomes, {
      id: `MX-${phase.phase}-STALE`,
      category: 'transitions',
      status:
        !stale.ok && stale.error.code === staleExpected ? 'passed' : 'failed',
      durationMs: Date.now() - staleStarted,
      expected: staleExpected,
      actual: stale.ok ? 'accepted' : stale.error.code,
    })

    if (phase.timed) {
      const expiredStarted = Date.now()
      const playerAction =
        phase.allowed.find((entry) => entry.type !== 'TIMER_EXPIRED') ??
        ALL_ACTIONS[0]
      const expired = applyAction(
        state,
        commandFor(state, phase.actor, playerAction.payload),
        { nowMs: phase.expiresAtMs, randomWords: [] },
      )
      recordGenerated(outcomes, {
        id: `MX-${phase.phase}-DEADLINE`,
        category: 'transitions',
        status:
          !expired.ok && expired.error.code === 'DEADLINE_EXPIRED'
            ? 'passed'
            : 'failed',
        durationMs: Date.now() - expiredStarted,
        expected: 'DEADLINE_EXPIRED',
        actual: expired.ok ? 'accepted' : expired.error.code,
      })
    }
  }
  return outcomes
}
