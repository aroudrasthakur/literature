/**
 * Shows that thinking times carry nothing but public facts.
 *
 * First, every recorded time is recomputed from the `public_events` rows and
 * the seat's timing stream. Then the times are tested for any relation to what
 * a seat held, chose and later achieved.
 */
import { setIdOf } from '@literature/game-engine/client'
import { createStream, scheduleSeats, SEAT_IDS } from '@literature/simulator'
import type { GenerationConfig } from '@literature/simulator'
import type { Game } from './isolation.ts'

/**
 * Phases in which one seat alone may act. Elsewhere the first seat to be ready
 * acts, so recorded times are early by selection; recomputing covers those.
 */
const SOLO = new Set([
  'question',
  'set_selection',
  'assignment',
  'teammate_selection',
])
/** Two-sided, for about a hundred tests at once at the 1% level. */
const LIMIT = 4
const SMALLEST_SAMPLE = 100

interface Sample {
  readonly phase: string
  readonly delay: number
  readonly traits: Readonly<Record<string, number>>
}

export interface TimingReport {
  readonly recomputed: number
  readonly tests: number
  readonly samples: number
  readonly largestZ: number
  readonly failures: string[]
}

/**
 * Compares two lists under random pairing. The mean and variance of the sum of
 * products over all permutations are known exactly, so none need be drawn.
 */
export function permutationZ(
  left: readonly number[],
  right: readonly number[],
): number {
  const n = left.length
  const centre = (values: readonly number[]) => {
    const mean = values.reduce((sum, value) => sum + value, 0) / n
    return values.map((value) => value - mean)
  }
  const a = centre(left)
  const b = centre(right)
  const square = (values: number[]) => values.reduce((s, v) => s + v * v, 0)
  const spread = square(a) * square(b)
  if (spread === 0) return 0
  const sum = a.reduce((total, value, index) => total + value * b[index], 0)
  return (sum * Math.sqrt(n - 1)) / Math.sqrt(spread)
}

export function timingReport(
  games: readonly Game[],
  masterSeed: string,
  config: GenerationConfig,
  /** Planted in tests: a delay that depends on something it should not. */
  distort: (delay: number, traits: Sample['traits']) => number = (delay) =>
    delay,
): TimingReport {
  const failures = new Set<string>()
  const samples: Sample[] = []
  let recomputed = 0

  for (const { replay, tables } of games) {
    const address = {
      masterSeed,
      corpus: config.corpus,
      scope: 'game',
      index: replay.seeds.gameIndex,
    } as const
    const timing = SEAT_IDS.map((_, seat) =>
      createStream({ ...address, stream: 'timing', seat }),
    )
    const order = createStream({ ...address, stream: 'order' })
    const [game] = tables.games
    const inputs = new Map(
      tables.actor_inputs.map((row) => [
        `${row.eventCursor}/${row.seatId}`,
        row,
      ]),
    )

    replay.steps.forEach((step, cursor) => {
      const { view, atMs: nowMs } = tables.public_events[cursor]
      const { phase, phaseRemainingMs } = view
      if (phase.kind === 'finished' || phaseRemainingMs === null) return
      // Built from the stored public row, so nothing else can be used.
      const schedule = scheduleSeats({
        view: {
          revision: cursor,
          phase,
          players: SEAT_IDS.map((playerId, seatIndex) => ({
            playerId,
            seatIndex,
            teamId: playerId[0],
            cardCount: view.cardCounts[seatIndex],
          })),
        } as unknown as Parameters<typeof scheduleSeats>[0]['view'],
        nowMs,
        deadlineMs: nowMs + phaseRemainingMs,
        config,
        timing,
        order,
      })
      const { actor, action } = step.command
      const recorded = [
        ...step.turns.flatMap(({ seatId, disposition, atMs }) =>
          disposition === 'WAIT' || disposition === 'OVERRUN'
            ? [{ seatId, atMs }]
            : [],
        ),
        ...(actor.kind === 'player'
          ? [{ seatId: actor.playerId, atMs: step.nowMs }]
          : []),
      ]
      for (const { seatId, atMs } of recorded) {
        recomputed += 1
        const ready = schedule.find(({ playerId }) => playerId === seatId)
        if (!ready || ready.atMs !== atMs) {
          failures.add('a time does not follow from public facts')
        }
      }

      for (const { playerId, seatIndex, atMs } of schedule) {
        const input = inputs.get(`${cursor}/${playerId}`)
        // A scaled range is another distribution, so only full phases compare.
        const full = config.thinkingTimeMs[phase.kind].maxMs < phaseRemainingMs
        if (atMs === null || !input || !full || !SOLO.has(phase.kind)) continue
        const { legalActions, ownHand } = input
        const result = tables.public_events[cursor + 1].event
        const acted = actor.kind === 'player'
        const traits: Record<string, number> = {
          'the cards held': ownHand.length,
          'the sets held': new Set(ownHand.map(setIdOf)).size,
          'a full set held': Number(
            [1, 2, 3, 4, 5, 6, 7, 8, 9].some(
              (setId) =>
                ownHand.filter((card) => setIdOf(card) === setId).length === 6,
            ),
          ),
          'the policy': Number(
            replay.roster[seatIndex].policyId.startsWith('random'),
          ),
          'the final result': Number(game.winner === playerId[0]),
          'acting or waiting': Number(acted),
        }
        if (legalActions.kind === 'question') {
          traits['the legal requests'] = legalActions.requests.length
        }
        if (acted) {
          if (legalActions.kind === 'question') {
            traits['the chosen action'] = Number(action.type === 'REQUEST_CARD')
            if (result.kind === 'request_resolved') {
              traits['the request result'] = Number(
                result.outcome === 'success',
              )
            }
          }
          if (result.kind === 'declaration_result') {
            traits['the declaration result'] = Number(
              result.outcome === 'correct',
            )
          }
        }
        samples.push({
          phase: phase.kind,
          delay: distort(atMs - nowMs, traits),
          traits,
        })
      }
    })
  }

  let tests = 0
  let largestZ = 0
  const names = new Set(samples.flatMap(({ traits }) => Object.keys(traits)))
  for (const phase of new Set(samples.map((sample) => sample.phase))) {
    for (const name of names) {
      const chosen = samples.filter(
        (sample) => sample.phase === phase && name in sample.traits,
      )
      const values = chosen.map(({ traits }) => traits[name])
      if (chosen.length < SMALLEST_SAMPLE || new Set(values).size < 2) continue
      tests += 1
      const z = permutationZ(
        chosen.map(({ delay }) => delay),
        values,
      )
      largestZ = Math.max(largestZ, Math.abs(z))
      if (Math.abs(z) > LIMIT) {
        failures.add(`time in ${phase} is related to ${name}`)
      }
    }
  }
  if (recomputed === 0 || tests === 0) failures.add('no times were compared')
  return {
    recomputed,
    tests,
    samples: samples.length,
    largestZ: Number(largestZ.toFixed(2)),
    failures: [...failures],
  }
}
