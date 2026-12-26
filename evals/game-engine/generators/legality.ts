import {
  canonicalCardIds,
  cardsInSet,
  getLegalActions,
  validateAction,
  type GameState,
  type PlayerAction,
  type PlayerId,
} from '@literature/game-engine'
import { cartesian } from '../helpers/combinatorics.ts'
import { playerCommand } from '../helpers/commands.ts'
import { resolveFixture } from '../helpers/states.ts'
import { PLAYERS } from '../helpers/seats.ts'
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
      const ownerLists = legal.choices.map((choice) => choice.ownerOptions)
      return cartesian(ownerLists).map((owners) => ({
        type: 'SUBMIT_DECLARATION' as const,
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
      }))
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

function actionKey(action: PlayerAction): string {
  return JSON.stringify(action)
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
    const advertised = expand(state, playerId, 5_001)
    const unsound = advertised.filter(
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

  const question = resolveFixture('question-standard')
  const legalQuestion = getLegalActions(question, 'A1', 5_001)
  const acceptedRequests: string[] = []
  for (const cardId of canonicalCardIds()) {
    for (const targetId of PLAYERS) {
      const action = {
        type: 'REQUEST_CARD' as const,
        cardId,
        targetId,
      }
      if (
        validateAction(question, playerCommand(question, 'A1', action), 5_001)
          .ok
      ) {
        acceptedRequests.push(actionKey(action))
      }
    }
  }
  const advertisedRequests =
    legalQuestion.kind === 'question'
      ? legalQuestion.requests.map((request) =>
          actionKey({
            type: 'REQUEST_CARD',
            cardId: request.cardId,
            targetId: request.targetId,
          }),
        )
      : []
  outcomes.push({
    id: 'LEG-COMPLETE-REQUESTS',
    category: 'legality',
    status:
      advertisedRequests.slice().sort().join('|') ===
      acceptedRequests.slice().sort().join('|')
        ? 'passed'
        : 'failed',
    durationMs: 0,
    expected: acceptedRequests.length,
    actual: advertisedRequests.length,
  })

  const assignment = resolveFixture('assignment-set1')
  const view = getLegalActions(assignment, 'A1', 5_001)
  let accepted = 0
  let advertised = 0
  if (view.kind === 'assignment') {
    const set = cardsInSet(1)
    const total = 6 ** 6
    for (let mask = 0; mask < total; mask += 1) {
      let value = mask
      const assignments = set.map((cardId) => {
        const ownerId = PLAYERS[value % 6] as PlayerId
        value = Math.floor(value / 6)
        return { cardId, ownerId }
      })
      const ok = validateAction(
        assignment,
        playerCommand(assignment, 'A1', {
          type: 'SUBMIT_DECLARATION',
          assignments,
        }),
        5_001,
      ).ok
      if (ok) accepted += 1
      const matchesAdvertised = assignments.every((entry) => {
        if (view.fixedSelfCards.includes(entry.cardId)) {
          return entry.ownerId === 'A1'
        }
        const choice = view.choices.find((item) => item.cardId === entry.cardId)
        return choice?.ownerOptions.includes(entry.ownerId) ?? false
      })
      if (matchesAdvertised) advertised += 1
    }
  }
  outcomes.push({
    id: 'LEG-COMPLETE-ASSIGNMENTS',
    category: 'legality',
    status: accepted === advertised && accepted > 0 ? 'passed' : 'failed',
    durationMs: 0,
    expected: accepted,
    actual: advertised,
  })

  return outcomes
}
