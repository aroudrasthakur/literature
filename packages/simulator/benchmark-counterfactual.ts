/**
 * Restricted Stage 5.5 pilot. Estimates are experimental and are not labels.
 *
 * Predeclared budget:
 * - at most 16 supported positions
 * - exhaustive evaluation only when the compatible set has 1 to 64 deals
 * - original action plus at most 2 alternatives
 * - 4 continuation replicates when worlds <= 8, otherwise 2
 * - transition limit 200 from the decision
 * - Balanced on every position, Cautious on the first 4
 * - 2 percentage point margin
 * - truncation above 20 percent, or fewer than 8 finished pairs, is inconclusive
 */
import { writeFileSync } from 'node:fs'
import { getPlayerObservation } from '@literature/game-engine'
import type { PlayerId } from '@literature/game-engine/client'
import { listActions } from './src/agents/legal.ts'
import type { AgentAction, Policy } from './src/agents/types.ts'
import { evaluateCounterfactual } from './src/scenarios/counterfactual.ts'
import { sampleInformationSet } from './src/scenarios/information.ts'
import { decisionMemory, mineReplay } from './src/scenarios/mining.ts'
import { POLICIES } from './src/runner/policies.ts'
import { SEATS } from './src/runner/game.ts'
import { play, TEST_SEED, walk } from './tests/helpers.ts'

const PILOT_BUDGET = {
  maxPositions: 16,
  maxWorlds: 64,
  maxAlternatives: 2,
  transitionLimit: 200,
  cautiousPositions: 4,
  samplerMaxMs: 20_000,
  samplerMaxNodes: 2_000_000,
  masterSeed: TEST_SEED,
  corpus: 'pilot-55',
} as const

interface CandidatePosition {
  readonly policy: string
  readonly gameIndex: number
  readonly stepIndex: number
  readonly actorId: PlayerId
  readonly concepts: readonly string[]
  readonly original: AgentAction
  readonly worlds: number
  readonly samplingMs: number
  readonly validationMs: number
}

function policiesFor(name: string): Record<string, Policy> {
  const policy = POLICIES[name]
  return Object.fromEntries(SEATS.map((seat) => [seat.playerId, policy]))
}

function sameAction(left: AgentAction, right: AgentAction): boolean {
  return JSON.stringify(left) === JSON.stringify(right)
}

function alternativesOf(
  original: AgentAction,
  observation: ReturnType<typeof getPlayerObservation>,
  memory: ReturnType<typeof decisionMemory>,
): AgentAction[] {
  const chosen: AgentAction[] = []
  const push = (action: AgentAction | undefined) => {
    if (!action || sameAction(action, original)) return
    if (chosen.some((entry) => sameAction(entry, action))) return
    if (chosen.length < PILOT_BUDGET.maxAlternatives) chosen.push(action)
  }
  const decided = POLICIES['heuristic-balanced'].decide({
    observation,
    memory,
    random: { int: () => 0 },
    rating: 100,
  })
  push(decided?.action)
  if (observation.legalActions.kind === 'assignment') {
    if (
      original.type === 'SUBMIT_DECLARATION' &&
      original.assignments.length >= 2
    ) {
      const left = original.assignments[0]
      const right = original.assignments[1]
      const leftChoice = observation.legalActions.choices.find(
        (choice) => choice.cardId === left.cardId,
      )
      const rightChoice = observation.legalActions.choices.find(
        (choice) => choice.cardId === right.cardId,
      )
      if (
        leftChoice?.ownerOptions.includes(right.ownerId) &&
        rightChoice?.ownerOptions.includes(left.ownerId)
      ) {
        const swapped = original.assignments.map((entry, index) =>
          index === 0
            ? { ...entry, ownerId: right.ownerId }
            : index === 1
              ? { ...entry, ownerId: left.ownerId }
              : entry,
        )
        push({ type: 'SUBMIT_DECLARATION', assignments: swapped })
      }
    }
    return chosen
  }
  const legal = listActions(observation.legalActions)
  push(legal.find((action) => action.type === 'START_DECLARATION'))
  push(
    legal.find(
      (action) =>
        action.type === 'REQUEST_CARD' &&
        action.targetId[0] !== observation.playerId[0],
    ),
  )
  push(legal.find((action) => !sameAction(action, original)))
  return chosen
}

function conceptTags(
  hits: readonly { concept: string; polarity: string }[],
  observation: ReturnType<typeof getPlayerObservation>,
  original: AgentAction,
): string[] {
  const tags = hits
    .filter((hit) => hit.polarity === 'positive')
    .map((hit) => hit.concept)
  if (original.type === 'REQUEST_CARD') tags.push('ordinary_request')
  if (
    original.type === 'REQUEST_CARD' &&
    original.targetId[0] !== observation.playerId[0]
  ) {
    tags.push('opponent_request')
  }
  const scores = observation.public.scores
  const team = observation.playerId[0] === 'A' ? 'A' : 'B'
  const opponent = team === 'A' ? 'B' : 'A'
  if (
    (original.type === 'START_DECLARATION' ||
      original.type === 'SUBMIT_DECLARATION') &&
    scores[team] === 4
  ) {
    tags.push('game_winning_declaration')
  }
  if (
    (original.type === 'START_DECLARATION' ||
      original.type === 'SUBMIT_DECLARATION') &&
    scores[opponent] === 4
  ) {
    tags.push('immediately_losing_declaration')
  }
  return [...new Set(tags)]
}

const wanted = [
  'ordinary_request',
  'opponent_threat',
  'teammate_opportunity',
  'possible_sacrifice',
  'game_winning_declaration',
  'immediately_losing_declaration',
] as const

const found: CandidatePosition[] = []
const scanStarted = Date.now()
console.log('scanning restricted pilot positions')
for (const policy of ['heuristic-balanced', 'heuristic-cautious'] as const) {
  for (let gameIndex = 0; gameIndex < 12; gameIndex += 1) {
    const { replay } = play(gameIndex, {
      rosterMix: [{ weight: 1, seats: [policy] }],
    })
    const mined = mineReplay(replay)
    console.log('scanned', policy, gameIndex, 'supported', found.length)
    const late = mined.slice(Math.max(0, mined.length - 6))
    for (const decision of late) {
      if (found.length >= 80) break
      const step = replay.steps[decision.stepIndex]
      if (!step || step.command.actor.kind !== 'player') continue
      const memory = decisionMemory(
        replay,
        decision.stepIndex,
        decision.actorId,
      )
      const walked = [...walk(replay)][decision.stepIndex]
      const observation = getPlayerObservation(
        walked.state,
        decision.actorId,
        step.nowMs,
      )
      const sampled = sampleInformationSet({
        rating: 100,
        actorId: decision.actorId,
        memory,
        observation,
        gameId: replay.gameId,
        startTimeMs: replay.init.startTimeMs,
        budget: {
          samples: 8,
          masterSeed: TEST_SEED,
          corpus: 'pilot-55',
          maxMs: PILOT_BUDGET.samplerMaxMs,
          maxNodes: PILOT_BUDGET.samplerMaxNodes,
        },
      })
      if (
        sampled.status !== 'ok' ||
        !sampled.continuationSupported ||
        sampled.worlds.length === 0 ||
        sampled.worlds.length > PILOT_BUDGET.maxWorlds
      ) {
        continue
      }
      found.push({
        policy,
        gameIndex,
        stepIndex: decision.stepIndex,
        actorId: decision.actorId,
        concepts: conceptTags(
          decision.hits,
          observation,
          step.command.action as AgentAction,
        ),
        original: step.command.action as AgentAction,
        worlds: sampled.worlds.length,
        samplingMs: sampled.searchMs + sampled.compileMs,
        validationMs: sampled.verifyMs,
      })
    }
  }
}

const selected: CandidatePosition[] = []
const usedGames = new Set<string>()
const gameKey = (position: CandidatePosition) =>
  `${position.policy}:${position.gameIndex}`
for (const concept of wanted) {
  const match =
    found.find(
      (position) =>
        position.concepts.includes(concept) &&
        !selected.includes(position) &&
        !usedGames.has(gameKey(position)) &&
        position.original.type !== 'SUBMIT_DECLARATION',
    ) ??
    found.find(
      (position) =>
        position.concepts.includes(concept) &&
        !selected.includes(position) &&
        !usedGames.has(gameKey(position)),
    )
  if (match) {
    selected.push(match)
    usedGames.add(gameKey(match))
  }
}
for (const position of found) {
  if (selected.length >= PILOT_BUDGET.maxPositions) break
  if (selected.includes(position) || usedGames.has(gameKey(position))) continue
  selected.push(position)
  usedGames.add(gameKey(position))
}
for (const position of found) {
  if (selected.length >= PILOT_BUDGET.maxPositions) break
  if (!selected.includes(position)) selected.push(position)
}

const scanMs = Date.now() - scanStarted
const evaluations = []
const evalStarted = Date.now()
for (const [index, position] of selected.entries()) {
  const { replay } = play(position.gameIndex, {
    rosterMix: [{ weight: 1, seats: [position.policy] }],
  })
  const memory = decisionMemory(replay, position.stepIndex, position.actorId)
  const walked = [...walk(replay)][position.stepIndex]
  const observation = getPlayerObservation(
    walked.state,
    position.actorId,
    replay.steps[position.stepIndex].nowMs,
  )
  const sampled = sampleInformationSet({
    rating: 100,
    actorId: position.actorId,
    memory,
    observation,
    gameId: replay.gameId,
    startTimeMs: replay.init.startTimeMs,
    budget: {
      samples: 8,
      masterSeed: TEST_SEED,
      corpus: 'pilot-55',
      maxMs: PILOT_BUDGET.samplerMaxMs,
      maxNodes: PILOT_BUDGET.samplerMaxNodes,
    },
  })
  const candidates = alternativesOf(position.original, observation, memory)
  const replicates = sampled.worlds.length <= 8 ? 4 : 2
  const balanced = evaluateCounterfactual({
    actorId: position.actorId,
    memory,
    ownHand: observation.ownHand,
    gameId: replay.gameId,
    startTimeMs: replay.init.startTimeMs,
    worlds: sampled.worlds,
    baseline: position.original,
    candidates,
    policies: policiesFor('heuristic-balanced'),
    policyId: POLICIES['heuristic-balanced'].id,
    budget: {
      masterSeed: TEST_SEED,
      corpus: 'pilot-55',
      replicates,
      transitionLimit: PILOT_BUDGET.transitionLimit,
      maxWorlds: PILOT_BUDGET.maxWorlds,
    },
  })
  const cautious =
    index < PILOT_BUDGET.cautiousPositions
      ? evaluateCounterfactual({
          actorId: position.actorId,
          memory,
          ownHand: observation.ownHand,
          gameId: replay.gameId,
          startTimeMs: replay.init.startTimeMs,
          worlds: sampled.worlds,
          baseline: position.original,
          candidates,
          policies: policiesFor('heuristic-cautious'),
          policyId: POLICIES['heuristic-cautious'].id,
          budget: {
            masterSeed: TEST_SEED,
            corpus: 'pilot-55',
            replicates,
            transitionLimit: PILOT_BUDGET.transitionLimit,
            maxWorlds: PILOT_BUDGET.maxWorlds,
          },
        })
      : null
  evaluations.push({
    position,
    candidates,
    replicates,
    balanced,
    cautious,
  })
  console.log(
    'evaluated',
    index + 1,
    position.policy,
    position.gameIndex,
    position.stepIndex,
    balanced.status,
    balanced.elapsedMs,
  )
}

const coverage = Object.fromEntries(
  wanted.map((concept) => [
    concept,
    selected.some((position) => position.concepts.includes(concept)),
  ]),
)

const report = {
  budget: PILOT_BUDGET,
  scanMs,
  evaluationMs: Date.now() - evalStarted,
  scannedSupported: found.length,
  scannedConcepts: Object.fromEntries(
    wanted.map((concept) => [
      concept,
      found.some((position) => position.concepts.includes(concept)),
    ]),
  ),
  selected: selected.length,
  coverage,
  evaluations,
}
writeFileSync(
  'benchmark/phase-5-stage-5.5-pilot.json',
  `${JSON.stringify(report, null, 2)}\n`,
)
console.log(JSON.stringify({ selected: selected.length, coverage }, null, 2))
