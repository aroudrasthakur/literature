/**
 * Bounded tactical evaluation. This is not production annotation.
 */
import {
  applyAction,
  getPlayerObservation,
  initializeGame,
} from '@literature/game-engine'
import {
  branchGame,
  checkEstimateRow,
  cheapAuthorizedFilter,
  collectVersions,
  dealFingerprint,
  deriveTables,
  evaluateCounterfactual,
  holdoutIsolationFailures,
  HOLDOUT_CORPUS,
  InformationSetCache,
  legalAlternatives,
  mineReplay,
  playGame,
  playHoldoutGame,
  POLICIES,
  resolveConfig,
  SEATS,
  TACTICAL_SCHEMA,
} from '@literature/simulator'
import type { AgentAction, ReplayRow } from '@literature/simulator'
import { decisionMemory } from '@literature/simulator'

export interface TacticalBudget {
  readonly games: number
  readonly positions: number
  readonly maxWorlds: number
  readonly replicates: number
  readonly transitionLimit: number
}

export const TACTICAL_BUDGETS = {
  smoke: {
    games: 4,
    positions: 4,
    maxWorlds: 64,
    replicates: 2,
    transitionLimit: 60,
  },
  standard: {
    games: 8,
    positions: 8,
    maxWorlds: 64,
    replicates: 2,
    transitionLimit: 80,
  },
} as const

export const EXTENDED_TACTICAL_DESIGN = {
  games: 40,
  positions: 40,
  maxWorlds: 64,
  replicates: 4,
  note: 'Designed only. Not executed as a release-scale workload.',
} as const

const EVALUABLE = new Set(['REQUEST_CARD', 'START_DECLARATION'])

function observationAt(
  replay: ReplayRow,
  stepIndex: number,
  actorId: ReplayRow['roster'][number]['seatId'],
) {
  const started = initializeGame(
    { gameId: replay.gameId, seats: replay.init.seats },
    {
      nowMs: replay.init.startTimeMs,
      randomWords: replay.init.randomWords,
    },
  )
  if (!started.ok) throw new Error(started.error.code)
  let state = started.state
  for (let index = 0; index < stepIndex; index += 1) {
    const step = replay.steps[index]
    const applied = applyAction(state, step.command, {
      nowMs: step.nowMs,
      randomWords: step.randomWords,
    })
    if (!applied.ok) throw new Error(applied.error.code)
    state = applied.state
  }
  return getPlayerObservation(
    state,
    actorId,
    replay.steps[stepIndex]?.nowMs ?? state.lastAcceptedAtMs,
  )
}

export function runTacticalProfile(
  profile: 'smoke' | 'standard',
  masterSeed: string,
) {
  const budget = TACTICAL_BUDGETS[profile]
  const cache = new InformationSetCache()
  const classifications: Record<string, number> = {
    supported: 0,
    harmful: 0,
    ambiguous: 0,
    inconclusive: 0,
    unsupported: 0,
  }
  const unsupportedReasons: Record<string, number> = {}
  const concepts = new Set<string>()
  let compileMs = 0
  let sampled = 0
  let reused = 0
  let skippedCheap = 0
  const started = Date.now()
  const rows = []
  const versions = collectVersions()
  const seenGames = new Set<string>()

  const noteUnsupported = (reason: string) => {
    classifications.unsupported += 1
    unsupportedReasons[reason] = (unsupportedReasons[reason] ?? 0) + 1
  }

  for (let gameIndex = 0; gameIndex < budget.games; gameIndex += 1) {
    const { replay } = playGame({
      masterSeed,
      config: resolveConfig({
        corpus: 'test',
        games: budget.games,
        rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }],
        waitPerMille: {
          question: 0,
          set_selection: 0,
          assignment: 0,
          teammate_selection: 0,
          turn_vote: 0,
          endgame_idle: 0,
          endgame_vote: 0,
        },
        overrunPerMille: 0,
      }),
      gameIndex,
      versions,
    })
    const late = [...mineReplay(replay)].reverse().filter((decision) => {
      const action = replay.steps[decision.stepIndex]?.command.action as
        AgentAction | undefined
      return action !== undefined && EVALUABLE.has(action.type)
    })
    let attempts = 0
    const attemptLimit = profile === 'smoke' ? 6 : 8
    for (const decision of late) {
      if (rows.length >= budget.positions) break
      if (seenGames.has(replay.gameId)) break
      if (attempts >= attemptLimit) break
      const memory = decisionMemory(
        replay,
        decision.stepIndex,
        decision.actorId,
      )
      const step = replay.steps[decision.stepIndex]
      if (!step || step.command.actor.kind !== 'player') continue
      const observation = observationAt(
        replay,
        decision.stepIndex,
        decision.actorId as ReplayRow['roster'][number]['seatId'],
      )
      let filter
      try {
        filter = cheapAuthorizedFilter({
          rating: 100,
          actorId: decision.actorId,
          memory,
          observation,
        })
      } catch {
        skippedCheap += 1
        noteUnsupported('compile failed')
        continue
      }
      compileMs += filter.compileMs
      if (!filter.enumerate) {
        skippedCheap += 1
        noteUnsupported(filter.reason ?? 'cheap filter skipped enumeration')
        continue
      }
      attempts += 1
      const beforeHits = cache.hits
      const sampledSet = cache.sample({
        rating: 100,
        actorId: decision.actorId,
        memory,
        observation,
        gameId: replay.gameId,
        startTimeMs: replay.init.startTimeMs,
        budget: {
          samples: 8,
          masterSeed,
          corpus: 'pilot-55',
          maxMs: 20_000,
          maxNodes: 2_000_000,
        },
      })
      if (cache.hits > beforeHits) reused += 1
      else sampled += 1
      for (const hit of decision.hits) {
        if (hit.polarity === 'positive') concepts.add(hit.concept)
      }
      if (sampledSet.status !== 'ok' || !sampledSet.continuationSupported) {
        noteUnsupported(sampledSet.reason ?? 'continuation unsupported')
        continue
      }
      if (sampledSet.worlds.length === 0) {
        noteUnsupported('compatible deals exceed the exhaustive retain limit')
        continue
      }
      if (sampledSet.worlds.length > budget.maxWorlds) {
        noteUnsupported('world set above the world budget')
        continue
      }
      const original = step.command.action as AgentAction
      const legalRequest =
        observation.legalActions.kind === 'question'
          ? observation.legalActions.requests[0]
          : undefined
      const candidate: AgentAction | undefined =
        original.type === 'START_DECLARATION'
          ? legalRequest
            ? {
                type: 'REQUEST_CARD',
                cardId: legalRequest.cardId,
                targetId: legalRequest.targetId,
              }
            : undefined
          : { type: 'START_DECLARATION' }
      if (!candidate) {
        noteUnsupported('no authorized alternative action')
        continue
      }
      const report = evaluateCounterfactual({
        actorId: decision.actorId,
        memory,
        ownHand: observation.ownHand,
        gameId: replay.gameId,
        startTimeMs: replay.init.startTimeMs,
        worlds: sampledSet.worlds,
        baseline: original,
        candidates: [candidate],
        policies: Object.fromEntries(
          SEATS.map((seat) => [seat.playerId, POLICIES['heuristic-balanced']]),
        ),
        policyId: POLICIES['heuristic-balanced'].id,
        evaluationScope:
          candidate.type === 'START_DECLARATION' ||
          original.type === 'START_DECLARATION'
            ? 'declaration_plan_then_policy'
            : 'single_action_then_policy',
        budget: {
          masterSeed,
          corpus: 'pilot-55',
          replicates: budget.replicates,
          transitionLimit: budget.transitionLimit,
          maxWorlds: budget.maxWorlds,
        },
      })
      const comparison = report.comparisons[0]
      const classification = comparison?.classification ?? 'unsupported'
      classifications[classification] =
        (classifications[classification] ?? 0) + 1
      seenGames.add(replay.gameId)
      if (comparison) {
        rows.push(
          checkEstimateRow({
            schemaVersion: TACTICAL_SCHEMA,
            estimateId: estimateIdSafe(replay.gameId, decision.stepIndex),
            gameId: replay.gameId,
            decisionId: decisionIdSafe(replay.gameId, decision.stepIndex),
            stepIndex: decision.stepIndex,
            actorId: decision.actorId,
            concept: decision.hits[0]?.concept ?? 'ordinary_request',
            baseline: comparison.baseline,
            candidate: comparison.candidate,
            evaluationScope: report.evaluationScope,
            conditioning: 'information_set',
            worlds: report.worlds,
            worldWeight: report.worldWeight,
            continuationPolicyId: report.policyId,
            replicates: report.replicates,
            meanDifference: comparison.meanDifference,
            interval: comparison.interval,
            conservativeInterval: comparison.conservativeInterval,
            truncatedPairs: comparison.truncatedPairs,
            pairedFinished: comparison.pairedFinished,
            classification: comparison.classification,
            estimatorVersion: report.estimatorVersion,
            experimental: true,
            policyTarget: false,
            provenance: replay.provenance,
            dealGroupId: replay.dealGroupId,
          }),
        )
      } else {
        rows.push({
          gameId: replay.gameId,
          stepIndex: decision.stepIndex,
          classification: 'unsupported',
          experimental: true,
          policyTarget: false,
        })
      }
    }
  }

  const holdout = [
    playHoldoutGame({ masterSeed, index: 0 }),
    playHoldoutGame({ masterSeed, index: 1 }),
  ]
  const natural = playGame({
    masterSeed,
    config: resolveConfig({
      corpus: `tactical-${profile}-natural`,
      games: 1,
      rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }],
    }),
    gameIndex: 0,
    versions,
  })
  const naturalTables = deriveTables(natural.replay, 'eval')
  const holdoutTables = deriveTables(holdout[0].replay, 'eval')
  const failures: string[] = []
  if (holdoutTables.games[0]?.split !== 'tactical_holdout') {
    failures.push('holdout split was not assigned')
  }
  if (holdout[0].replay.seeds.corpus !== HOLDOUT_CORPUS) {
    failures.push('holdout corpus namespace missing')
  }
  failures.push(
    ...holdoutIsolationFailures(holdout, [
      {
        fingerprint: dealFingerprint(
          naturalTables.labels[0].owners.map((owner) => {
            if (owner === null) throw new Error('initial owners missing')
            return owner
          }),
        ),
        dealGroupId: natural.replay.dealGroupId,
        split: naturalTables.games[0]?.split ?? 'train',
      },
    ]),
  )
  const parent = holdout[1]
  const stepIndex = parent.replay.steps.findIndex(
    (step) => step.command.actor.kind === 'player',
  )
  const alternatives = legalAlternatives(parent.replay, stepIndex)
  const original = parent.replay.steps[stepIndex]?.command.action
  const branchAction =
    alternatives.find(
      (candidate) => JSON.stringify(candidate) !== JSON.stringify(original),
    ) ?? alternatives[0]
  if (!branchAction) {
    failures.push('holdout branch had no legal action')
  } else {
    const child = branchGame(
      {
        masterSeed,
        config: resolveConfig({ corpus: 'tactical-branch-leak' }),
        gameIndex: 1,
        versions,
      },
      parent.replay,
      stepIndex,
      branchAction,
    )
    if (child.game.replay.seeds.corpus !== HOLDOUT_CORPUS) {
      failures.push('holdout branch left the holdout corpus')
    }
    if (
      deriveTables(child.game.replay, 'eval').games[0]?.split !==
      'tactical_holdout'
    ) {
      failures.push('holdout branch left the holdout split')
    }
    if (child.game.replay.dealGroupId !== parent.replay.dealGroupId) {
      failures.push('holdout branch left the parent deal group')
    }
  }

  return {
    failures,
    detail: {
      budget,
      classifications,
      unsupportedReasons,
      concepts: [...concepts],
      compileMs,
      sampled,
      reused,
      skippedCheap,
      cacheHits: cache.hits,
      cacheMisses: cache.misses,
      rows: rows.length,
      experimentalRows: rows,
      holdoutSplit: holdoutTables.games[0]?.split,
      elapsedMs: Date.now() - started,
      extended: EXTENDED_TACTICAL_DESIGN,
    },
  }
}

function decisionIdSafe(gameId: string, stepIndex: number): string {
  return `${gameId.slice(0, 24)}${stepIndex.toString(16).padStart(8, '0')}`
}

function estimateIdSafe(gameId: string, stepIndex: number): string {
  return `${gameId.slice(0, 16)}${stepIndex.toString(16).padStart(16, '0')}`
}
