import { evalShouldStop, recordGenerated } from '../helpers/runtime.ts'
import {
  applyAction,
  cardsInSet,
  type PlayerId,
  type SetId,
} from '@literature/game-engine'
import { playerCommand } from '../helpers/commands.ts'
import { assignmentStateFor } from '../helpers/states.ts'
import type { CaseOutcome } from '../types.ts'

const DISTRIBUTIONS: Array<{
  name: string
  owners: (setId: SetId) => PlayerId[]
  correctTeam: 'A' | 'B'
}> = [
  {
    name: 'all-declarer',
    owners: () => ['A1', 'A1', 'A1', 'A1', 'A1', 'A1'],
    correctTeam: 'A',
  },
  {
    name: 'two-teammates',
    owners: () => ['A1', 'A2', 'A1', 'A2', 'A1', 'A2'],
    correctTeam: 'A',
  },
  {
    name: 'three-teammates',
    owners: () => ['A1', 'A2', 'A3', 'A1', 'A2', 'A3'],
    correctTeam: 'A',
  },
  {
    name: 'one-opponent',
    owners: () => ['A1', 'A2', 'A3', 'A2', 'A3', 'B1'],
    correctTeam: 'B',
  },
  {
    name: 'unknown-opponents',
    owners: () => ['A1', 'B1', 'B2', 'B3', 'B1', 'B2'],
    correctTeam: 'B',
  },
]

function trueAssignments(state: ReturnType<typeof assignmentStateFor>) {
  return cardsInSet(
    state.phase.kind === 'assignment' ? state.phase.setId : 1,
  ).map((cardId) => {
    const owner = state.hands.find((hand) => hand.cards.includes(cardId))
    return { cardId, ownerId: owner?.playerId ?? 'A1' }
  })
}

function teamSafeAssignments(state: ReturnType<typeof assignmentStateFor>) {
  const setId = state.phase.kind === 'assignment' ? state.phase.setId : 1
  return cardsInSet(setId).map((cardId) => {
    const held = state.hands
      .find((hand) => hand.playerId === 'A1')
      ?.cards.includes(cardId)
    return { cardId, ownerId: held ? 'A1' : 'A2' }
  })
}

export function runDeclarationEvaluations(): CaseOutcome[] {
  const outcomes: CaseOutcome[] = []
  for (const setId of [1, 2, 3, 4, 5, 6, 7, 8, 9] as const) {
    for (const distribution of DISTRIBUTIONS) {
      if (evalShouldStop()) return outcomes
      const started = Date.now()
      const owners = distribution.owners(setId)
      if (!owners.includes('A1')) owners[0] = 'A1'
      let state
      try {
        state = assignmentStateFor(setId, owners)
      } catch (error) {
        recordGenerated(outcomes, {
          id: `DEC-${setId}-${distribution.name}-SETUP`,
          category: 'declarations',
          status: 'failed',
          durationMs: Date.now() - started,
          message: error instanceof Error ? error.message : String(error),
        })
        continue
      }
      const assignments =
        distribution.correctTeam === 'A'
          ? trueAssignments(state)
          : teamSafeAssignments(state)
      const structurallyLegal = assignments.every(
        (entry) =>
          entry.ownerId === 'A1' ||
          entry.ownerId === 'A2' ||
          entry.ownerId === 'A3',
      )
      if (!structurallyLegal) {
        recordGenerated(outcomes, {
          id: `DEC-${setId}-${distribution.name}`,
          category: 'declarations',
          status: 'failed',
          durationMs: Date.now() - started,
          message: 'constructed assignment was not structurally legal',
        })
        continue
      }
      const teammateHasCards = (playerId: PlayerId) =>
        (state.hands.find((hand) => hand.playerId === playerId)?.cards.length ??
          0) > 0
      const safeAssignments = assignments.map((entry) => {
        if (entry.ownerId === 'A1') return entry
        if (teammateHasCards(entry.ownerId as PlayerId)) return entry
        return {
          cardId: entry.cardId,
          ownerId: teammateHasCards('A2') ? 'A2' : 'A3',
        }
      })
      const result = applyAction(
        state,
        playerCommand(state, 'A1', {
          type: 'SUBMIT_DECLARATION',
          assignments: safeAssignments,
        }),
        { nowMs: 5_001, randomWords: [] },
      )
      const expectedTeam =
        distribution.correctTeam === 'A' &&
        safeAssignments.every((entry, index) => {
          const truth = trueAssignments(state)[index]
          return truth?.ownerId === entry.ownerId
        })
          ? 'A'
          : 'B'
      const ok =
        result.ok &&
        result.state.awards.some(
          (award) =>
            award.setId === setId && award.winningTeamId === expectedTeam,
        )
      recordGenerated(outcomes, {
        id: `DEC-${setId}-${distribution.name}`,
        category: 'declarations',
        status: ok ? 'passed' : 'failed',
        durationMs: Date.now() - started,
        expected: { team: expectedTeam },
        actual: result.ok ? result.state.awards.at(-1) : result.error.code,
      })
    }

    const timeoutState = assignmentStateFor(setId, [
      'A1',
      'A2',
      'A1',
      'A2',
      'A3',
      'A3',
    ])
    const timeout = applyAction(
      timeoutState,
      {
        actionId: `timeout-${setId}`,
        expectedPhaseId: timeoutState.phase.phaseId,
        actor: { kind: 'system' },
        action: { type: 'TIMER_EXPIRED' },
      },
      { nowMs: 65_000, randomWords: [] },
    )
    recordGenerated(outcomes, {
      id: `DEC-${setId}-TIMEOUT`,
      category: 'declarations',
      status:
        timeout.ok &&
        timeout.state.awards.some(
          (award) => award.setId === setId && award.winningTeamId === 'B',
        )
          ? 'passed'
          : 'failed',
      durationMs: 0,
      actual: timeout.ok ? timeout.state.awards.at(-1) : timeout.error.code,
    })
  }
  return outcomes
}
