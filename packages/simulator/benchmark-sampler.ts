import { getPlayerObservation } from '@literature/game-engine'
import { detectAll } from './src/scenarios/detectors.ts'
import { sampleInformationSet } from './src/scenarios/information.ts'
import { decisionMemory, mineReplay } from './src/scenarios/mining.ts'
import { play, TEST_SEED, walk } from './tests/helpers.ts'

const policies = ['heuristic-balanced', 'heuristic-cautious'] as const
const rows: Record<string, unknown>[] = []
let peakHeap = 0

function stageOf(step: number, last: number) {
  if (step === 0) return 'opening'
  if (step <= 8) return 'early'
  if (step >= last - 2) return 'late'
  return 'middle'
}

for (const policy of policies) {
  for (const gameIndex of [0, 1, 2, 3, 4, 5]) {
    const { replay } = play(gameIndex, {
      rosterMix: [{ weight: 1, seats: [policy] }],
    })
    const mined = mineReplay(replay)
    const picks = new Set<number>([
      0,
      Math.min(1, mined.length - 1),
      Math.floor(mined.length / 2),
      mined.length - 1,
    ])
    for (const minedIndex of picks) {
      const decision = mined[minedIndex]
      const memory = decisionMemory(
        replay,
        decision.stepIndex,
        decision.actorId,
      )
      const walked = [...walk(replay)][decision.stepIndex]
      const observation = getPlayerObservation(
        walked.state,
        decision.actorId,
        replay.steps[decision.stepIndex].nowMs,
      )
      const before = process.memoryUsage().heapUsed
      const report = sampleInformationSet({
        rating: 100,
        actorId: decision.actorId,
        memory,
        observation,
        gameId: replay.gameId,
        startTimeMs: replay.init.startTimeMs,
        budget: {
          samples: 8,
          masterSeed: TEST_SEED,
          corpus: 'coverage',
          maxMs: 8_000,
          maxNodes: 1_000_000,
        },
      })
      peakHeap = Math.max(peakHeap, process.memoryUsage().heapUsed, before)
      const hits = detectAll({
        observation,
        memory,
        legalActions: observation.legalActions,
        rating: 100,
        actorId: decision.actorId,
      })
      rows.push({
        policy,
        gameIndex,
        stage: stageOf(decision.stepIndex, replay.steps.length),
        step: decision.stepIndex,
        phase: walked.state.phase.kind,
        unknown: report.unknownInitialCards,
        status: report.status,
        reason: report.reason,
        deals: report.compatibleDealCount,
        privateHistory: report.privateHistory,
        continuationSupported: report.continuationSupported,
        compileMs: report.compileMs,
        searchMs: report.searchMs,
        verifyMs: report.verifyMs,
        nodes: report.searchNodes,
        concepts: hits
          .filter((hit) => hit.polarity === 'positive')
          .map((hit) => hit.concept),
      })
    }
  }
}

const openingFreq: number[] = []
for (let seed = 1; seed <= 5; seed += 1) {
  const { replay } = play(1, {
    rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }],
  })
  const mined = mineReplay(replay)[0]
  const memory = decisionMemory(replay, mined.stepIndex, mined.actorId)
  const walked = [...walk(replay)][mined.stepIndex]
  const observation = getPlayerObservation(
    walked.state,
    mined.actorId,
    replay.steps[mined.stepIndex].nowMs,
  )
  const report = sampleInformationSet({
    rating: 100,
    actorId: mined.actorId,
    memory,
    observation,
    gameId: replay.gameId,
    startTimeMs: replay.init.startTimeMs,
    budget: {
      samples: 400,
      masterSeed: `${'0'.repeat(63)}${seed}`,
      corpus: 'opening-stats',
    },
  })
  const card = observation.ownHand.length
    ? [...(observation.public.players ? [] : [])].length
    : 0
  void card
  const probe = report.samples[0]
    ? Object.values(report.samples[0].hands)
        .flat()
        .find((cardId) => !observation.ownHand.includes(cardId))
    : null
  const seat = replay.init.seats.find(
    (entry) => entry.playerId !== mined.actorId,
  )
  const freq =
    probe && seat
      ? report.samples.filter((world) =>
          world.hands[seat.playerId]?.includes(probe),
        ).length / report.samples.length
      : 0
  openingFreq.push(freq)
}

console.log(JSON.stringify({ peakHeap, openingFreq, rows }, null, 2))
