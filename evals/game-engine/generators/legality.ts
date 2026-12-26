import {
  getLegalActions,
  validateAction,
  type GameState,
  type PlayerAction,
} from '@literature/game-engine'
import { playerCommand } from '../helpers/commands.ts'
import { resolveFixture } from '../helpers/states.ts'
import type { CaseOutcome } from '../types.ts'

function expand(
  state: GameState,
  playerId: string,
  nowMs: number,
): PlayerAction[] {
  const legal = getLegalActions(state, playerId, nowMs)
  switch (legal.kind) {
    case 'none':
      return []
    case 'question': {
      const actions: PlayerAction[] = legal.requests.map((request) => ({
        type: 'REQUEST_CARD',
        cardId: request.cardId,
        targetId: request.targetId,
      }))
      if (legal.canStartDeclaration) actions.push({ type: 'START_DECLARATION' })
      return actions
    }
    case 'set_selection':
      return legal.eligibleSetIds.map((setId) => ({
        type: 'SELECT_SET',
        setId,
      }))
    case 'assignment': {
      if (legal.choices.some((choice) => choice.ownerOptions.length === 0)) {
        return []
      }
      const ownerCombos: PlayerAction[] = []
      const owners = legal.choices.map(
        (choice) => choice.ownerOptions[0] ?? playerId,
      )
      ownerCombos.push({
        type: 'SUBMIT_DECLARATION',
        assignments: [
          ...legal.fixedSelfCards.map((cardId) => ({
            cardId,
            ownerId: playerId,
          })),
          ...legal.choices.map((choice, index) => ({
            cardId: choice.cardId,
            ownerId: owners[index] ?? playerId,
          })),
        ],
      })
      return ownerCombos
    }
    case 'teammate_selection':
      return legal.eligibleTeammateIds.map((teammateId) => ({
        type: 'SELECT_TEAMMATE',
        teammateId,
      }))
    case 'endgame_idle':
      return legal.eligibleSetIds.map((setId) => ({
        type: 'INITIATE_ENDGAME_VOTE',
        setId,
      }))
    case 'voting': {
      const actions: PlayerAction[] = []
      if (legal.canVolunteer) actions.push({ type: 'VOLUNTEER' })
      if (legal.canVote) {
        for (const candidateId of legal.candidateIds) {
          actions.push({ type: 'CAST_VOTE', candidateId })
        }
      }
      return actions
    }
  }
}

export function runLegalityEvaluations(): CaseOutcome[] {
  const cases: Array<[string, string]> = [
    ['question-standard', 'A1'],
    ['selection-standard', 'A1'],
    ['teammate-a1-empty', 'A1'],
    ['turn-vote-round-1', 'B1'],
    ['endgame-idle-a', 'A1'],
    ['endgame-vote-set1', 'A1'],
    ['assignment-set1', 'A1'],
    ['assignment-empty-teammate', 'A1'],
    ['endgame-assignment-set1', 'A1'],
  ]
  const outcomes: CaseOutcome[] = []
  for (const [fixture, playerId] of cases) {
    const state = resolveFixture(fixture)
    const started = Date.now()
    const actions = expand(state, playerId, 5_001)
    const unsound = actions.filter(
      (action) =>
        !validateAction(state, playerCommand(state, playerId, action), 5_001)
          .ok,
    )
    outcomes.push({
      id: `LEG-SOUND-${fixture}`,
      category: 'legality',
      status: unsound.length === 0 ? 'passed' : 'failed',
      durationMs: Date.now() - started,
      actual: unsound,
    })

    if (fixture === 'assignment-empty-teammate') {
      const legal = getLegalActions(state, playerId, 5_001)
      const offeredEmpty =
        legal.kind === 'assignment' &&
        legal.choices.some((choice) => choice.ownerOptions.includes('A3'))
      outcomes.push({
        id: 'LEG-A4-EMPTY-OWNER',
        category: 'legality',
        status: offeredEmpty ? 'failed' : 'passed',
        durationMs: 0,
        expected: 'empty-handed teammate omitted from owner options',
        actual: legal,
      })
    }
  }
  return outcomes
}
