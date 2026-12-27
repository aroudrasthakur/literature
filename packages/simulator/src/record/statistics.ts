/** How the games of a dataset went, overall and for each policy. */
import { gameReader, shardCountOf } from '../loader/read.ts'

type Counts = Record<string, number>

export interface PolicyStatistics {
  /** Games in which the policy had at least one seat. */
  readonly games: number
  readonly truncatedGames: number
  /** Seats in finished games, and how many of those were on the winning side. */
  readonly seats: number
  readonly winningSeats: number
  readonly dispositions: Counts
  readonly actions: Counts
  readonly requests: number
  readonly successfulRequests: number
  /** Declarations by outcome, including those that ran out of time. */
  readonly declarations: Counts
}

export interface DatasetStatistics {
  readonly games: number
  readonly finished: number
  readonly truncated: number
  readonly transitions: number
  readonly minTransitions: number
  readonly medianTransitions: number
  readonly maxTransitions: number
  /** Median length of a game on the logical clock. */
  readonly medianMinutes: number
  readonly winsByTeam: Counts
  /** Finished games won by the team that started. */
  readonly startersWon: number
  /** Deadlines by phase, and turns that ended without an action. */
  readonly expiriesByPhase: Counts
  readonly byPolicy: Readonly<Record<string, PolicyStatistics>>
}

const add = (counts: Counts, key: string, by = 1) => {
  counts[key] = (counts[key] ?? 0) + by
}
const median = (values: number[]) =>
  values.sort((a, b) => a - b)[Math.floor(values.length / 2)]

export async function datasetStatistics(
  directory: string,
): Promise<DatasetStatistics> {
  const lengths: number[] = []
  const durations: number[] = []
  const winsByTeam: Counts = {}
  const expiriesByPhase: Counts = {}
  let finished = 0
  let startersWon = 0
  const policies = new Map<
    string,
    { -readonly [K in keyof PolicyStatistics]: PolicyStatistics[K] }
  >()
  const policy = (id: string) => {
    const known = policies.get(id)
    if (known) return known
    const fresh = {
      games: 0,
      truncatedGames: 0,
      seats: 0,
      winningSeats: 0,
      dispositions: {},
      actions: {},
      requests: 0,
      successfulRequests: 0,
      declarations: {},
    }
    policies.set(id, fresh)
    return fresh
  }

  for (let shard = 0; shard < shardCountOf(directory); shard += 1) {
    const games = gameReader(directory, 'games', shard)
    const behaviors = gameReader(directory, 'behavior', shard)
    const events = gameReader(directory, 'public_events', shard)
    try {
      for (;;) {
        const gameId = await games.nextGameId()
        if (gameId === null) break
        const [game] = await games.take(gameId)
        const turns = await behaviors.take(gameId)
        const history = await events.take(gameId)
        const last = history[history.length - 1]
        lengths.push(history.length - 1)
        durations.push(last.atMs - history[0].atMs)
        if (game.winner) {
          finished += 1
          add(winsByTeam, game.winner)
          const [{ event }] = history
          if (
            event.kind === 'game_started' &&
            event.activePlayerId[0] === game.winner
          ) {
            startersWon += 1
          }
        }
        const policyOf = new Map<string, string>(
          game.roster.map((seat) => [seat.seatId, seat.policyId]),
        )
        for (const id of new Set(policyOf.values())) {
          policy(id).games += 1
          if (!game.winner) policy(id).truncatedGames += 1
        }
        for (const { seatId, policyId } of game.roster) {
          if (!game.winner) continue
          policy(policyId).seats += 1
          if (seatId[0] === game.winner) policy(policyId).winningSeats += 1
        }
        for (const { declarerId, outcome } of game.scoreEvents) {
          const id = policyOf.get(declarerId) as string
          add(policy(id).declarations, outcome)
        }
        const acted = new Set<number>()
        for (const turn of turns) {
          const entry = policy(turn.policyId)
          add(entry.dispositions, turn.disposition)
          if (turn.disposition !== 'ACT') continue
          acted.add(turn.resultEventIndex)
          add(entry.actions, turn.action.type)
          const { event } = history[turn.resultEventIndex]
          if (event.kind !== 'request_resolved') continue
          entry.requests += 1
          if (event.outcome === 'success') entry.successfulRequests += 1
        }
        for (let index = 1; index < history.length; index += 1) {
          if (acted.has(index)) continue
          add(expiriesByPhase, history[index - 1].view.phase.kind)
        }
      }
    } finally {
      await Promise.all([games.close(), behaviors.close(), events.close()])
    }
  }
  const total = lengths.reduce((sum, length) => sum + length, 0)
  const medianTransitions = median(lengths)
  return {
    games: lengths.length,
    finished,
    truncated: lengths.length - finished,
    transitions: total,
    minTransitions: lengths[0],
    medianTransitions,
    maxTransitions: lengths[lengths.length - 1],
    medianMinutes: Number((median(durations) / 60_000).toFixed(1)),
    winsByTeam,
    startersWon,
    expiriesByPhase,
    byPolicy: Object.fromEntries(
      [...policies].sort(([a], [b]) => (a < b ? -1 : 1)),
    ),
  }
}
