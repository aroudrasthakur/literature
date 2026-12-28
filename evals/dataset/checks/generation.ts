/** Checks on generated games: determinism, coverage and policy isolation. */
import { readdirSync, readFileSync } from 'node:fs'
import { join, relative, sep } from 'node:path'
import {
  applyAction,
  getPlayerObservation,
  initializeGame,
} from '@literature/game-engine'
import {
  AUTOMATIC_RESULTS,
  canonicalJson,
  collectVersions,
  createStats,
  createStream,
  deriveTables,
  playGame,
  POLICIES,
  policyObservation,
  randomPolicy,
  SEAT_IDS,
} from '@literature/simulator'
import type {
  GenerationConfig,
  GenerationStats,
  PolicyInput,
} from '@literature/simulator'

function listFiles(directory: string): string[] {
  return readdirSync(directory, { recursive: true, withFileTypes: true })
    .filter((entry) => entry.isFile())
    .map((entry) =>
      relative(directory, join(entry.parentPath, entry.name))
        .split(sep)
        .join('/'),
    )
    .sort()
}

/** Byte-for-byte comparison of two dataset directories. */
export function directoryDifferences(left: string, right: string): string[] {
  const names = listFiles(left)
  if (names.join() !== listFiles(right).join()) return ['file lists differ']
  if (names.length === 0) return ['no files to compare']
  return names.filter(
    (name) =>
      !readFileSync(join(left, name)).equals(readFileSync(join(right, name))),
  )
}

export const ACTIVE_PHASES = [
  'question',
  'set_selection',
  'assignment',
  'teammate_selection',
  'turn_vote',
  'endgame_idle',
  'endgame_vote',
] as const

export const EXPECTED_EVENTS = [
  'ASSIGNMENT_STARTED',
  'CARD_REQUEST_RESOLVED',
  'DECLARATION_RESOLVED:assignment_timeout',
  'DECLARATION_RESOLVED:correct',
  'DECLARATION_RESOLVED:incorrect',
  'ENDGAME_STARTED',
  'GAME_FINISHED',
  'GAME_INITIALIZED',
  'QUESTION_TIMED_OUT',
  'SCORE_UPDATED',
  'SET_AWARDED',
  'SET_LOCKED',
  'SET_SELECTION_CANCELLED',
  'SET_SELECTION_STARTED',
  'TEAMMATE_SELECTED:choice',
  'TEAMMATE_SELECTED:random',
  'TEAMMATE_SELECTION_REQUIRED',
  'TURN_STARTED',
  'VOLUNTEER_REGISTERED',
  'VOTE_CAST',
  'VOTE_RESOLVED:majority',
  'VOTE_RESOLVED:random',
  'VOTE_ROUND_FAILED',
  'VOTE_ROUND_STARTED',
] as const

export const DISPOSITIONS = [
  'ACT',
  'WAIT',
  'NO_LEGAL_ACTION',
  'SUPERSEDED',
  'OVERRUN',
] as const
export const EXPIRY_CAUSES = [
  'wait',
  'overrun',
  'no_legal_action',
  'mixed',
] as const

/** Outcomes of turns and deadlines that no batch produced. */
export function turnGaps(batches: readonly GenerationStats[]): string[] {
  const missing = (
    label: string,
    names: readonly string[],
    pick: (stats: GenerationStats) => Readonly<Record<string, number>>,
  ) =>
    names
      .filter((name) => !batches.some((stats) => (pick(stats)[name] ?? 0) > 0))
      .map((name) => `${label} ${name}`)
  return [
    ...missing('disposition', DISPOSITIONS, (stats) => stats.dispositions),
    ...missing('cause', EXPIRY_CAUSES, (stats) => stats.expiryCauses),
    ...missing('result', AUTOMATIC_RESULTS, (stats) => stats.automaticResults),
    // Each deadline has one cause and one result.
    ...batches.flatMap((stats, index) => {
      const total = (counts: Readonly<Record<string, number>>) =>
        Object.values(counts).reduce((sum, count) => sum + count, 0)
      return total(stats.expiryCauses) === stats.timeouts &&
        total(stats.automaticResults) === stats.timeouts
        ? []
        : [`batch ${index}: a deadline without a cause or result`]
    }),
  ]
}

/** Phases, deadline expiries and events that no batch reached. */
export function coverageGaps(batches: readonly GenerationStats[]): string[] {
  const reached = (
    pick: (stats: GenerationStats) => Readonly<Record<string, number>>,
    key: string,
  ) => batches.some((stats) => (pick(stats)[key] ?? 0) > 0)
  return [
    ...ACTIVE_PHASES.filter(
      (phase) => !reached((s) => s.gamesByPhase, phase),
    ).map((phase) => `phase ${phase}`),
    ...ACTIVE_PHASES.filter(
      (phase) => !reached((s) => s.gamesByExpiry, phase),
    ).map((phase) => `deadline in ${phase}`),
    ...EXPECTED_EVENTS.filter(
      (event) => !reached((s) => s.gamesByEvent, event),
    ).map((event) => `event ${event}`),
  ]
}

/**
 * Random idling almost never silences all three seats at once in an endgame,
 * so this policy stays silent only there, forcing the automatic endgame lock.
 */
export function silentEndgameStats(
  masterSeed: string,
  config: GenerationConfig,
): GenerationStats {
  const versions = collectVersions()
  const { stats, add } = createStats()
  for (let gameIndex = 0; gameIndex < config.games; gameIndex += 1) {
    const { summary } = playGame(
      { masterSeed, config, gameIndex, versions },
      {
        policyFor: () => ({
          id: 'silent-endgame-idle',
          decide: (input) =>
            input.observation.legalActions.kind === 'endgame_idle'
              ? null
              : randomPolicy.decide(input),
        }),
      },
    )
    add(summary)
  }
  return stats
}

const INPUT_KEYS =
  'confidenceCap,confidenceHalfLife,memory,observation,pacing,random,rating'
const OBSERVATION_KEYS = 'legalActions,ownHand,playerId,public'
const keys = (value: object) => Object.keys(value).sort().join()

function missingLater(
  eventIndex: number,
  retained: ReadonlySet<number>,
  cursor: number,
): number {
  let missing = 0
  for (let index = eventIndex + 1; index <= cursor; index += 1) {
    if (!retained.has(index)) missing += 1
  }
  return missing
}

function contextOf(
  event: { readonly kind: string },
  phase: {
    readonly kind: string
    readonly setId?: number
    readonly round?: number
  },
  privateEvent?: {
    readonly kind: string
    readonly purpose?: string
    readonly round?: number
    readonly setId?: number
  },
): Readonly<Record<string, string | number>> | undefined {
  if (privateEvent) {
    if (privateEvent.kind === 'own_ballot') {
      return {
        purpose: privateEvent.purpose as string,
        round: privateEvent.round as number,
      }
    }
    if (privateEvent.kind === 'own_declaration') {
      return { setId: privateEvent.setId as number }
    }
    return undefined
  }
  if (event.kind === 'volunteered' && phase.setId !== undefined) {
    return { setId: phase.setId }
  }
  if (event.kind === 'ballot_counted') {
    if (phase.kind === 'turn_vote' && phase.round !== undefined) {
      return { purpose: 'turn', round: phase.round }
    }
    if (
      phase.kind === 'endgame_vote' &&
      phase.round !== undefined &&
      phase.setId !== undefined
    ) {
      return { purpose: 'endgame', round: phase.round, setId: phase.setId }
    }
  }
  if (event.kind === 'vote_result') {
    if (phase.kind === 'turn_vote') return { purpose: 'turn' }
    if (phase.kind === 'endgame_vote') return { purpose: 'endgame' }
  }
  return undefined
}

/** Every policy takes part, at a different seat in each game. */
const MIXED = Object.values(POLICIES)

/**
 * Plays games while recording what each policy receives. Each input is compared
 * with what the engine and the dataset give that seat. The policy is then asked
 * again with an input built from those two sources alone: it must decide the
 * same, so nothing else can have influenced it.
 */
export function isolationCheck(
  masterSeed: string,
  config: GenerationConfig,
): { readonly decisions: number; readonly failures: string[] } {
  const versions = collectVersions()
  const failures: string[] = []
  let decisions = 0

  for (let gameIndex = 0; gameIndex < config.games; gameIndex += 1) {
    const calls: { input: PolicyInput; decision: unknown }[] = []
    const policyAt = (seatId: string) =>
      MIXED[(SEAT_IDS.indexOf(seatId as never) + gameIndex) % MIXED.length]
    const { replay } = playGame(
      { masterSeed, config, gameIndex, versions },
      {
        policyFor: (seatId) => ({
          id: policyAt(seatId).id,
          decide: (input) => {
            const decision = policyAt(seatId).decide(input)
            calls.push({ input, decision })
            return decision
          },
        }),
      },
    )
    const tables = deriveTables(replay, 'isolation')
    const fail = (detail: string) =>
      failures.push(`game ${gameIndex}: ${detail}`)

    const started = initializeGame(
      { gameId: replay.gameId, seats: replay.init.seats },
      { nowMs: replay.init.startTimeMs, randomWords: replay.init.randomWords },
    )
    if (!started.ok) {
      fail('could not replay')
      continue
    }
    let state = started.state
    let next = 0
    const asked = new Map<string, number>()
    for (const step of replay.steps) {
      const { actor } = step.command
      const turns = [
        ...step.turns.flatMap(({ seatId, atMs }) =>
          atMs === null ? [] : [{ seatId, atMs }],
        ),
        ...(actor.kind === 'player'
          ? [{ seatId: actor.playerId, atMs: step.nowMs }]
          : []),
      ]
      for (const { seatId, atMs } of turns) {
        const call = calls[next]
        const row = tables.actor_inputs[next]
        next += 1
        decisions += 1
        if (!call || row.seatId !== seatId) {
          fail('a decision has no matching policy input')
          continue
        }
        const { input } = call
        const observation = policyObservation(
          getPlayerObservation(state, seatId, atMs),
          atMs,
        )
        const publicKept =
          row.retainedEvents === 'all'
            ? tables.public_events.slice(0, row.eventCursor + 1)
            : row.retainedEvents.map((index) => tables.public_events[index])
        const ownKept =
          row.retainedSeatEvents === 'all'
            ? tables.seat_events.filter(
                (entry) =>
                  entry.seatId === seatId &&
                  entry.afterEventIndex <= row.eventCursor,
              )
            : row.retainedSeatEvents.map(
                (index) =>
                  tables.seat_events.filter((entry) => entry.seatId === seatId)[
                    index
                  ],
              )
        const retained = new Set(publicKept.map(({ eventIndex }) => eventIndex))
        const requestsAgo = (eventIndex: number) => {
          if (missingLater(eventIndex, retained, row.eventCursor) > 0) {
            return undefined
          }
          return publicKept.filter(
            (entry) =>
              entry.eventIndex > eventIndex &&
              entry.event.kind === 'request_resolved',
          ).length
        }
        const memory = {
          publicEvents: publicKept.map((entry) => {
            const missing = missingLater(
              entry.eventIndex,
              retained,
              row.eventCursor,
            )
            const ago = requestsAgo(entry.eventIndex)
            const context = contextOf(entry.event, entry.view.phase)
            return {
              eventIndex: entry.eventIndex,
              event: entry.event,
              cardCountChanges: entry.cardCountChanges,
              eventsAgo: row.eventCursor - entry.eventIndex,
              missingLater: missing,
              ...(ago === undefined ? {} : { requestsAgo: ago }),
              ...(context === undefined ? {} : { context }),
            }
          }),
          ownEvents: ownKept.map((entry) => {
            const missing = missingLater(
              entry.afterEventIndex,
              retained,
              row.eventCursor,
            )
            const ago = requestsAgo(entry.afterEventIndex)
            const context = contextOf(
              entry.event,
              { kind: 'none' },
              entry.event,
            )
            return {
              afterEventIndex: entry.afterEventIndex,
              event: entry.event,
              seatEventIndex: entry.seatEventIndex,
              eventsAgo: row.eventCursor - entry.afterEventIndex,
              missingLater: missing,
              ...(ago === undefined ? {} : { requestsAgo: ago }),
              ...(context === undefined ? {} : { context }),
            }
          }),
        }
        if (keys(input) !== INPUT_KEYS) fail('unexpected input fields')
        if (keys(input.random) !== 'int') fail('unexpected random fields')
        if (keys(input.memory) !== 'ownEvents,publicEvents') {
          fail('unexpected memory fields')
        }
        if (keys(input.observation) !== OBSERVATION_KEYS) {
          fail('unexpected observation fields')
        }
        if (canonicalJson(input.observation) !== canonicalJson(observation)) {
          fail('observation differs from the authorized view')
        }
        if (canonicalJson(input.memory) !== canonicalJson(memory)) {
          fail('memory differs from the seat’s recorded events')
        }
        if (input.observation.public.finalHands !== null) {
          fail('final hands were visible')
        }
        const seen = JSON.stringify(input.observation)
        if (
          seen.includes(replay.gameId) ||
          seen.includes('"revision"') ||
          seen.includes('"gameId"') ||
          seen.includes('"deadline"') ||
          seen.includes('"expiresAtMs"')
        ) {
          fail('an identifier or absolute deadline reached the policy')
        }
        if (
          !Object.isFrozen(input.observation) ||
          !Object.isFrozen(input.memory)
        )
          fail('the input is mutable')
        if (
          JSON.stringify([input.observation, input.memory]).includes(masterSeed)
        )
          fail('the seed is visible')

        const count = asked.get(seatId) ?? 0
        asked.set(seatId, count + 1)
        const random = createStream({
          masterSeed,
          corpus: config.corpus,
          scope: 'game',
          index: gameIndex,
          stream: 'policy',
          seat: SEAT_IDS.indexOf(seatId as never),
        }).source(count)
        const again = policyAt(seatId).decide({
          observation,
          memory,
          random,
          rating: input.rating,
          pacing: input.pacing,
          confidenceHalfLife: input.confidenceHalfLife,
          confidenceCap: input.confidenceCap,
        })
        if (canonicalJson(again) !== canonicalJson(call.decision)) {
          fail('a decision does not follow from its authorized input')
        }
      }
      const result = applyAction(state, step.command, {
        nowMs: step.nowMs,
        randomWords: step.randomWords,
      })
      if (!result.ok) {
        fail('could not replay')
        break
      }
      state = result.state
    }
    if (next !== calls.length) fail('a policy input has no matching decision')
    if (!/^[0-9a-f]{32}$/.test(replay.gameId)) fail('game ID is not opaque')
  }
  return { decisions, failures }
}
