import {
  canonicalCardIds,
  cardsInSet,
  getLegalActions,
  validateAction,
  type GameState,
  type PlayerAction,
  type PlayerId,
  type SetId,
} from '@literature/game-engine'
import { cartesian } from '../helpers/combinatorics.ts'
import { playerCommand } from '../helpers/commands.ts'
import {
  assignmentLegalByRules,
  requestLegalByRules,
  selectSetLegalByRules,
  teammateLegalByRules,
  voteLegalByRules,
} from '../helpers/rules-oracle.ts'
import { evalShouldStop, emitOutcome } from '../helpers/runtime.ts'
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
  if (action.type === 'SUBMIT_DECLARATION') {
    return JSON.stringify({
      type: action.type,
      assignments: [...action.assignments].sort((left, right) =>
        left.cardId.localeCompare(right.cardId),
      ),
    })
  }
  return JSON.stringify(action)
}

function duplicates(keys: readonly string[]): string[] {
  const seen = new Set<string>()
  const dupes: string[] = []
  for (const key of keys) {
    if (seen.has(key)) dupes.push(key)
    seen.add(key)
  }
  return dupes
}

function membershipDiff(
  left: readonly string[],
  right: readonly string[],
): { missing: string[]; extra: string[] } {
  const rightSet = new Set(right)
  const leftSet = new Set(left)
  return {
    missing: left.filter((item) => !rightSet.has(item)),
    extra: right.filter((item) => !leftSet.has(item)),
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
    if (evalShouldStop()) break
    const state = resolveFixture(fixture)
    const started = Date.now()
    const advertised = expand(state, playerId, 5_001)
    const advertisedKeys = advertised.map(actionKey)
    const unsound = advertised.filter(
      (action) =>
        !validateAction(state, playerCommand(state, playerId, action), 5_001)
          .ok,
    )
    if (
      !emitOutcome(outcomes, {
        id: `LEG-SOUND-${fixture}`,
        category: 'legality',
        status:
          unsound.length === 0 && duplicates(advertisedKeys).length === 0
            ? 'passed'
            : 'failed',
        durationMs: Date.now() - started,
        expected: 'advertised actions accepted and unique',
        actual: { unsound, duplicates: duplicates(advertisedKeys) },
      })
    ) {
      break
    }

    if (fixture === 'assignment-empty-teammate') {
      const legal = getLegalActions(state, playerId, 5_001)
      const offeredEmpty =
        legal.kind === 'assignment' &&
        legal.choices.some((choice) => choice.ownerOptions.includes('A3'))
      if (
        !emitOutcome(outcomes, {
          id: 'LEG-A4-EMPTY-OWNER',
          category: 'legality',
          status: offeredEmpty ? 'failed' : 'passed',
          durationMs: 0,
          expected: 'empty-handed teammate omitted from owner options',
          actual: legal,
        })
      ) {
        break
      }
    }
  }

  const question = resolveFixture('question-standard')
  const legalQuestion = getLegalActions(question, 'A1', 5_001)
  const acceptedRequests: string[] = []
  const ruleRequests: string[] = []
  for (const cardId of canonicalCardIds()) {
    for (const targetId of PLAYERS) {
      const action = {
        type: 'REQUEST_CARD' as const,
        cardId,
        targetId,
      }
      const key = actionKey(action)
      if (requestLegalByRules(question, 'A1', cardId, targetId, 5_001)) {
        ruleRequests.push(key)
      }
      if (
        validateAction(question, playerCommand(question, 'A1', action), 5_001)
          .ok
      ) {
        acceptedRequests.push(key)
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
  const requestVsRules = membershipDiff(ruleRequests, acceptedRequests)
  const advertisedVsRules = membershipDiff(ruleRequests, advertisedRequests)
  emitOutcome(outcomes, {
    id: 'LEG-COMPLETE-REQUESTS',
    category: 'legality',
    status:
      requestVsRules.missing.length === 0 &&
      requestVsRules.extra.length === 0 &&
      advertisedVsRules.missing.length === 0 &&
      advertisedVsRules.extra.length === 0 &&
      duplicates(advertisedRequests).length === 0
        ? 'passed'
        : 'failed',
    durationMs: 0,
    expected: { ruleRequests: ruleRequests.length },
    actual: {
      acceptedRequests: acceptedRequests.length,
      advertisedRequests: advertisedRequests.length,
      requestVsRules,
      advertisedVsRules,
      duplicates: duplicates(advertisedRequests),
    },
  })

  if (evalShouldStop()) return outcomes

  const selection = resolveFixture('selection-standard')
  const advertisedSets =
    getLegalActions(selection, 'A1', 5_001).kind === 'set_selection'
      ? (
          getLegalActions(selection, 'A1', 5_001) as {
            eligibleSetIds: readonly SetId[]
          }
        ).eligibleSetIds
      : []
  const ruleSets: SetId[] = []
  const acceptedSets: SetId[] = []
  for (const setId of [1, 2, 3, 4, 5, 6, 7, 8, 9] as const) {
    if (selectSetLegalByRules(selection, 'A1', setId, 5_001))
      ruleSets.push(setId)
    if (
      validateAction(
        selection,
        playerCommand(selection, 'A1', { type: 'SELECT_SET', setId }),
        5_001,
      ).ok
    ) {
      acceptedSets.push(setId)
    }
  }
  emitOutcome(outcomes, {
    id: 'LEG-COMPLETE-SETS',
    category: 'legality',
    status:
      JSON.stringify([...ruleSets].sort()) ===
        JSON.stringify([...acceptedSets].sort()) &&
      JSON.stringify([...ruleSets].sort()) ===
        JSON.stringify([...advertisedSets].sort())
        ? 'passed'
        : 'failed',
    durationMs: 0,
    expected: ruleSets,
    actual: { acceptedSets, advertisedSets },
  })

  const assignment = resolveFixture('assignment-set1')
  const view = getLegalActions(assignment, 'A1', 5_001)
  const acceptedKeys: string[] = []
  const advertisedKeys: string[] = []
  const ruleKeys: string[] = []
  const mismatches: unknown[] = []
  if (view.kind === 'assignment') {
    advertisedKeys.push(...expand(assignment, 'A1', 5_001).map(actionKey))
    const set = cardsInSet(1)
    const total = 6 ** 6
    for (let mask = 0; mask < total; mask += 1) {
      let value = mask
      const assignments = set.map((cardId) => {
        const ownerId = PLAYERS[value % 6] as PlayerId
        value = Math.floor(value / 6)
        return { cardId, ownerId }
      })
      const action = {
        type: 'SUBMIT_DECLARATION' as const,
        assignments,
      }
      const key = actionKey(action)
      const accepted = validateAction(
        assignment,
        playerCommand(assignment, 'A1', action),
        5_001,
      ).ok
      const byRules = assignmentLegalByRules(
        assignment,
        'A1',
        assignments,
        5_001,
      )
      const matchesAdvertised = assignments.every((entry) => {
        if (view.fixedSelfCards.includes(entry.cardId)) {
          return entry.ownerId === 'A1'
        }
        const choice = view.choices.find((item) => item.cardId === entry.cardId)
        return choice?.ownerOptions.includes(entry.ownerId) ?? false
      })
      if (accepted) acceptedKeys.push(key)
      if (byRules) ruleKeys.push(key)
      if (accepted !== byRules || matchesAdvertised !== byRules) {
        mismatches.push({
          assignments,
          accepted,
          advertised: matchesAdvertised,
          byRules,
        })
      }
    }
  }
  emitOutcome(outcomes, {
    id: 'LEG-COMPLETE-ASSIGNMENTS',
    category: 'legality',
    status:
      mismatches.length === 0 &&
      membershipDiff(ruleKeys, advertisedKeys).missing.length === 0 &&
      membershipDiff(ruleKeys, advertisedKeys).extra.length === 0 &&
      duplicates(advertisedKeys).length === 0 &&
      ruleKeys.length > 0
        ? 'passed'
        : 'failed',
    durationMs: 0,
    expected: { ruleLegal: ruleKeys.length },
    actual: {
      accepted: acceptedKeys.length,
      advertised: advertisedKeys.length,
      mismatches: mismatches.slice(0, 12),
      mismatchCount: mismatches.length,
      duplicates: duplicates(advertisedKeys),
    },
  })

  const vote = resolveFixture('turn-vote-round-1')
  const advertisedVotes = expand(vote, 'B1', 5_001)
    .filter((action) => action.type === 'CAST_VOTE')
    .map(actionKey)
  const acceptedVotes: string[] = []
  const ruleVotes: string[] = []
  for (const candidateId of PLAYERS) {
    const action = { type: 'CAST_VOTE' as const, candidateId }
    if (voteLegalByRules(vote, 'B1', candidateId, 5_001)) {
      ruleVotes.push(actionKey(action))
    }
    if (validateAction(vote, playerCommand(vote, 'B1', action), 5_001).ok) {
      acceptedVotes.push(actionKey(action))
    }
  }
  const voteVsRules = membershipDiff(ruleVotes, acceptedVotes)
  const advertisedVoteDiff = membershipDiff(ruleVotes, advertisedVotes)
  emitOutcome(outcomes, {
    id: 'LEG-COMPLETE-VOTES',
    category: 'legality',
    status:
      voteVsRules.missing.length === 0 &&
      voteVsRules.extra.length === 0 &&
      advertisedVoteDiff.missing.length === 0 &&
      advertisedVoteDiff.extra.length === 0 &&
      duplicates(advertisedVotes).length === 0
        ? 'passed'
        : 'failed',
    durationMs: 0,
    expected: ruleVotes,
    actual: { advertisedVotes, acceptedVotes, voteVsRules, advertisedVoteDiff },
  })

  const teammate = resolveFixture('teammate-a1-empty')
  const advertisedTeammates = expand(teammate, 'A1', 5_001).map(actionKey)
  const acceptedTeammates: string[] = []
  const ruleTeammates: string[] = []
  for (const teammateId of PLAYERS) {
    const action = { type: 'SELECT_TEAMMATE' as const, teammateId }
    if (teammateLegalByRules(teammate, 'A1', teammateId, 5_001)) {
      ruleTeammates.push(actionKey(action))
    }
    if (
      validateAction(teammate, playerCommand(teammate, 'A1', action), 5_001).ok
    ) {
      acceptedTeammates.push(actionKey(action))
    }
  }
  const teammateVsRules = membershipDiff(ruleTeammates, acceptedTeammates)
  const advertisedTeammateDiff = membershipDiff(
    ruleTeammates,
    advertisedTeammates,
  )
  emitOutcome(outcomes, {
    id: 'LEG-COMPLETE-TEAMMATES',
    category: 'legality',
    status:
      teammateVsRules.missing.length === 0 &&
      teammateVsRules.extra.length === 0 &&
      advertisedTeammateDiff.missing.length === 0 &&
      advertisedTeammateDiff.extra.length === 0 &&
      duplicates(advertisedTeammates).length === 0
        ? 'passed'
        : 'failed',
    durationMs: 0,
    expected: ruleTeammates,
    actual: {
      advertisedTeammates,
      acceptedTeammates,
      teammateVsRules,
      advertisedTeammateDiff,
    },
  })

  return outcomes
}
