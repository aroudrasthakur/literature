/**
 * Which seats have a turn to act, and what became of each turn. Who may do
 * what is always decided by the engine.
 */
import { getLegalActions, getPublicState } from '@literature/game-engine'
import type { DomainEvent, GameState } from '@literature/game-engine'
import type {
  PlayerId,
  PublicGameView,
  TeamId,
} from '@literature/game-engine/client'
import { hasLegalAction } from '../agents/legal.ts'
import type { ReplayStep } from './replay.ts'

export function candidateSeats(view: PublicGameView): PlayerId[] {
  const team = (teamId: TeamId) =>
    view.players
      .filter((player) => player.teamId === teamId)
      .map((player) => player.playerId)
  const phase = view.phase
  switch (phase.kind) {
    case 'question':
      return [phase.activePlayerId]
    case 'set_selection':
    case 'assignment':
      return [phase.declarerId]
    case 'teammate_selection':
      return [phase.outgoingPlayerId]
    case 'turn_vote':
      return team(phase.votingTeamId)
    case 'endgame_idle':
    case 'endgame_vote':
      return team(phase.remainingTeamId)
    case 'finished':
      return []
  }
}

/** A turn that ended without an accepted action. */
export interface OtherTurn {
  readonly seatId: PlayerId
  readonly disposition: 'WAIT' | 'NO_LEGAL_ACTION' | 'SUPERSEDED' | 'OVERRUN'
  /** When the policy was asked and chose to wait, otherwise null. */
  readonly atMs: number | null
  /** Chance of waiting, or null when the policy was not asked. */
  readonly probability: number | null
  /** Decision-time retention. Null when the policy was not asked. */
  readonly memory: {
    readonly public: 'all' | readonly number[]
    readonly own: 'all' | readonly number[]
  } | null
}

export type ExpiryCause = 'wait' | 'overrun' | 'no_legal_action' | 'mixed'

/**
 * Why nobody acted. A seat with nothing to submit, such as one that has voted,
 * is a cause only when no seat could have acted.
 */
export function expiryCauseOf(turns: readonly OtherTurn[]): ExpiryCause {
  const waited = turns.some((turn) => turn.disposition === 'WAIT')
  const overran = turns.some((turn) => turn.disposition === 'OVERRUN')
  if (waited && overran) return 'mixed'
  if (waited) return 'wait'
  return overran ? 'overrun' : 'no_legal_action'
}

export const AUTOMATIC_RESULTS = [
  'turn_vote',
  'selection_cancelled',
  'assignment_timeout',
  'random_teammate',
  'vote_round',
  'random_vote_winner',
  'endgame_set_locked',
] as const
export type AutomaticResult = (typeof AUTOMATIC_RESULTS)[number]

/** What the engine did when a deadline passed, read from its own events. */
export function automaticResultOf(
  events: readonly DomainEvent[],
): AutomaticResult {
  const has = (type: DomainEvent['type']) =>
    events.some((event) => event.type === type)
  // A cancelled selection that used up the question time also starts a vote.
  if (has('QUESTION_TIMED_OUT')) return 'turn_vote'
  if (has('SET_SELECTION_CANCELLED')) return 'selection_cancelled'
  if (has('DECLARATION_RESOLVED')) return 'assignment_timeout'
  if (has('TEAMMATE_SELECTED')) return 'random_teammate'
  if (has('VOTE_RESOLVED')) return 'random_vote_winner'
  if (has('VOTE_ROUND_FAILED')) return 'vote_round'
  if (has('SET_LOCKED')) return 'endgame_set_locked'
  throw new Error('A deadline had no known result')
}

/**
 * Compares the recorded turns of one step with the engine's state before it.
 * Returns the first problem, or null.
 */
export function turnProblem(state: GameState, step: ReplayStep): string | null {
  const { turns, command, nowMs, trigger } = step
  const acting = command.actor.kind === 'player' ? [command.actor.playerId] : []
  const seats = [...turns.map((turn) => turn.seatId), ...acting].sort()
  const expected = candidateSeats(getPublicState(state)).sort()
  if (seats.join() !== expected.join()) return 'turns do not cover the seats'

  let previous = state.lastAcceptedAtMs
  for (const { seatId, disposition, atMs, probability } of turns) {
    const waited = disposition === 'WAIT'
    if (waited !== (atMs !== null) || waited !== (probability !== null)) {
      return 'only a wait has a time and a probability'
    }
    if (atMs !== null) {
      if (atMs < previous || atMs > nowMs) return 'a wait is out of order'
      if (trigger === 'deadline' && atMs === nowMs) return 'a wait is too late'
      previous = atMs
    }
    const legal = getLegalActions(state, seatId, state.lastAcceptedAtMs)
    if (hasLegalAction(legal) === (disposition === 'NO_LEGAL_ACTION')) {
      return `${disposition} does not match the legal actions`
    }
    // An overrun is only known once the deadline has passed.
    if (disposition === 'SUPERSEDED' && trigger !== 'player') {
      return 'a turn was superseded without an action'
    }
    if (disposition === 'OVERRUN' && trigger !== 'deadline') {
      return 'a turn overran without a deadline'
    }
  }
  const cause = trigger === 'deadline' ? expiryCauseOf(turns) : null
  if (step.expiryCause !== cause) return 'the expiry cause is wrong'
  return null
}
