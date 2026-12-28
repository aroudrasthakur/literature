/**
 * Bounded Phase 5 measurements. This does not repeat the 19-minute pilot scan.
 */
import { writeFileSync } from 'node:fs'
import { getPlayerObservation } from '@literature/game-engine'
import type { PlayerId } from '@literature/game-engine/client'
import type { AgentAction } from './src/agents/types.ts'
import {
  cheapAuthorizedFilter,
  InformationSetCache,
} from './src/scenarios/cache.ts'
import { evaluateCounterfactual } from './src/scenarios/counterfactual.ts'
import { decisionMemory, mineReplay } from './src/scenarios/mining.ts'
import { POLICIES } from './src/runner/policies.ts'
import { SEATS } from './src/runner/game.ts'
import { play, TEST_SEED, walk } from './tests/helpers.ts'
import { readFileSync } from 'node:fs'

function policies() {
  return Object.fromEntries(
    SEATS.map((seat) => [seat.playerId, POLICIES['heuristic-balanced']]),
  )
}

const cache = new InformationSetCache()
const measureStarted = Date.now()
let compileMs = 0
let enumerateMs = 0
let positions = 0
let skippedRating = 0
for (const gameIndex of [0, 1]) {
  const { replay } = play(gameIndex, {
    rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }],
  })
  const mined = mineReplay(replay)
  for (const decision of mined.slice(-4)) {
    const memory = decisionMemory(replay, decision.stepIndex, decision.actorId)
    const walked = [...walk(replay)][decision.stepIndex]
    const observation = getPlayerObservation(
      walked.state,
      decision.actorId,
      replay.steps[decision.stepIndex].nowMs,
    )
    const filter = cheapAuthorizedFilter({
      rating: 100,
      actorId: decision.actorId,
      memory,
      observation,
    })
    compileMs += filter.compileMs
    const low = cheapAuthorizedFilter({
      rating: 40,
      actorId: decision.actorId,
      memory,
      observation,
    })
    if (!low.enumerate) skippedRating += 1
    const started = Date.now()
    cache.sample({
      rating: 100,
      actorId: decision.actorId,
      memory,
      observation,
      gameId: replay.gameId,
      startTimeMs: replay.init.startTimeMs,
      budget: {
        samples: 8,
        masterSeed: TEST_SEED,
        corpus: 'tactical-measure',
        maxMs: 4_000,
      },
    })
    cache.sample({
      rating: 100,
      actorId: decision.actorId,
      memory,
      observation,
      gameId: replay.gameId,
      startTimeMs: replay.init.startTimeMs,
      budget: {
        samples: 8,
        masterSeed: TEST_SEED,
        corpus: 'tactical-measure',
        maxMs: 4_000,
      },
    })
    enumerateMs += Date.now() - started
    positions += 1
  }
}

const pilot = JSON.parse(
  readFileSync('benchmark/phase-5-stage-5.5-pilot.json', 'utf8'),
) as {
  evaluations: {
    position: {
      policy: string
      gameIndex: number
      stepIndex: number
      actorId: PlayerId
      original: AgentAction
    }
    candidates: AgentAction[]
    replicates: number
  }[]
}

const reevaluated = []
const evalStarted = Date.now()
for (const entry of pilot.evaluations) {
  const { replay } = play(entry.position.gameIndex, {
    rosterMix: [{ weight: 1, seats: [entry.position.policy] }],
  })
  const memory = decisionMemory(
    replay,
    entry.position.stepIndex,
    entry.position.actorId,
  )
  const walked = [...walk(replay)][entry.position.stepIndex]
  const observation = getPlayerObservation(
    walked.state,
    entry.position.actorId,
    replay.steps[entry.position.stepIndex].nowMs,
  )
  const sampled = cache.sample({
    rating: 100,
    actorId: entry.position.actorId,
    memory,
    observation,
    gameId: replay.gameId,
    startTimeMs: replay.init.startTimeMs,
    budget: {
      samples: 8,
      masterSeed: TEST_SEED,
      corpus: 'pilot-55',
      maxMs: 20_000,
      maxNodes: 2_000_000,
    },
  })
  const report = evaluateCounterfactual({
    actorId: entry.position.actorId,
    memory,
    ownHand: observation.ownHand,
    gameId: replay.gameId,
    startTimeMs: replay.init.startTimeMs,
    worlds: sampled.worlds,
    baseline: entry.position.original,
    candidates: entry.candidates,
    policies: policies(),
    policyId: POLICIES['heuristic-balanced'].id,
    budget: {
      masterSeed: TEST_SEED,
      corpus: 'pilot-55',
      replicates: entry.replicates,
      transitionLimit: 200,
      maxWorlds: 64,
    },
  })
  reevaluated.push({
    position: entry.position,
    status: report.status,
    worlds: report.worlds,
    comparisons: report.comparisons.map((comparison) => ({
      classification: comparison.classification,
      meanDifference: comparison.meanDifference,
      interval: comparison.interval,
      reason: comparison.reason,
    })),
  })
  console.log(
    'reevaluated',
    entry.position.policy,
    entry.position.gameIndex,
    entry.position.stepIndex,
    report.status,
  )
}

const report = {
  measure: {
    positions,
    compileMs,
    enumerateAndReuseMs: enumerateMs,
    skippedRating,
    cacheHits: cache.hits,
    cacheMisses: cache.misses,
    elapsedMs: Date.now() - measureStarted,
  },
  pilotReevaluation: {
    note: 'Selected pilot positions only. The 19-minute scan was not repeated. Classifications use clustered-paired/1.',
    evaluationMs: Date.now() - evalStarted,
    positions: reevaluated,
  },
}
writeFileSync(
  'benchmark/phase-5-tactical-corrections.json',
  `${JSON.stringify(report, null, 2)}\n`,
)
console.log(JSON.stringify(report.measure, null, 2))
