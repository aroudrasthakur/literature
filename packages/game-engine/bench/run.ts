import {
  getLegalActions,
  getPlayerObservation,
  initializeGame,
  validateAction,
} from '../src/index.ts'
import { runGame } from '../sim/runner.ts'
import { tapeFromSeed } from '../sim/prng.ts'

const seats = [
  { playerId: 'A1', teamId: 'A' as const, seatIndex: 0 as const },
  { playerId: 'B1', teamId: 'B' as const, seatIndex: 1 as const },
  { playerId: 'A2', teamId: 'A' as const, seatIndex: 2 as const },
  { playerId: 'B2', teamId: 'B' as const, seatIndex: 3 as const },
  { playerId: 'A3', teamId: 'A' as const, seatIndex: 4 as const },
  { playerId: 'B3', teamId: 'B' as const, seatIndex: 5 as const },
]

const started = Date.now()
let transitions = 0
let completed = 0
let truncated = 0
for (let seed = 1; seed <= 20; seed += 1) {
  const result = runGame(seed, 400)
  transitions += result.transitions
  if (result.status === 'completed') completed += 1
  else truncated += 1
}
const elapsedMs = Date.now() - started

const initStarted = Date.now()
for (let seed = 1; seed <= 50; seed += 1) {
  initializeGame(
    { gameId: `bench-${seed}`, seats },
    { nowMs: 0, randomWords: tapeFromSeed(seed, 80) },
  )
}
const initMs = Date.now() - initStarted

const sample = initializeGame(
  { gameId: 'bench', seats },
  { nowMs: 0, randomWords: tapeFromSeed(1, 80) },
)
let observeMs = 0
let legalMs = 0
let validateMs = 0
if (sample.ok) {
  const observeStarted = Date.now()
  for (let index = 0; index < 200; index += 1) {
    getPlayerObservation(sample.state, 'A1', 0)
  }
  observeMs = Date.now() - observeStarted
  const legalStarted = Date.now()
  for (let index = 0; index < 200; index += 1) {
    getLegalActions(
      sample.state,
      sample.state.phase.kind === 'question'
        ? sample.state.phase.activePlayerId
        : 'A1',
      0,
    )
  }
  legalMs = Date.now() - legalStarted
  const validateStarted = Date.now()
  for (let index = 0; index < 200; index += 1) {
    validateAction(
      sample.state,
      {
        actionId: 'bench',
        expectedPhaseId: sample.state.phase.phaseId,
        actor: { kind: 'player', playerId: 'A1' },
        action: { type: 'START_DECLARATION' },
      },
      0,
    )
  }
  validateMs = Date.now() - validateStarted
}

const heap = process.memoryUsage().heapUsed
console.log(
  JSON.stringify({
    node: process.version,
    games: 20,
    seedRange: [1, 20],
    strategy: 'random',
    transitions,
    completed,
    truncated,
    elapsedMs,
    averageTransitionsPerGame: transitions / 20,
    transitionsPerSecond: Math.round(
      (transitions / Math.max(elapsedMs, 1)) * 1000,
    ),
    initMs,
    observeMs,
    legalMs,
    validateMs,
    heapUsed: heap,
  }),
)
