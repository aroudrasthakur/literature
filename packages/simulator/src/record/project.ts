/** Builds `public_events` content from the engine's public view only. */
import type { Command } from '@literature/game-engine'
import type { PublicGameView } from '@literature/game-engine/client'

function tallyOf(view: PublicGameView): ReadonlyMap<string, number> {
  const { phase } = view
  return phase.kind === 'turn_vote' || phase.kind === 'endgame_vote'
    ? new Map(phase.tally.map((entry) => [entry.candidateId, entry.votes]))
    : new Map()
}

function publicEvent(before: PublicGameView | null, after: PublicGameView) {
  const { phase, currentPublicEvent: event, latestRequest } = after
  if (!before) {
    if (phase.kind !== 'question') throw new Error('Unexpected first phase')
    return {
      kind: 'game_started',
      activePlayerId: phase.activePlayerId,
    } as const
  }
  if (event?.kind === 'turn_started' || event?.kind === 'endgame_started') {
    // The engine shows either of these alone only after a resolved request.
    // Reading it here also keeps a repeated identical request as a new event.
    if (!latestRequest) throw new Error('A request result has no request')
    return { kind: 'request_resolved', ...latestRequest } as const
  }
  // A required selection is always shown as the declaration that caused it.
  if (event && event.kind !== 'teammate_selection_required') return event
  if (phase.kind === 'endgame_vote' && before.phase.kind === 'endgame_vote') {
    const known = before.phase.volunteerIds
    const added = phase.volunteerIds.find((id) => !known.includes(id))
    if (added) return { kind: 'volunteered', playerId: added } as const
  }
  const old = tallyOf(before)
  for (const [candidateId, votes] of tallyOf(after)) {
    if (votes > (old.get(candidateId) ?? 0)) {
      // The voter is not public.
      return { kind: 'ballot_counted', candidateId } as const
    }
  }
  throw new Error(`Unexplained public transition to revision ${after.revision}`)
}

/**
 * Names every field it copies. In particular `finalHands`, which the engine
 * adds when a game ends, is never read.
 */
export function projectPublic(
  before: PublicGameView | null,
  after: PublicGameView,
  atMs: number,
) {
  const counts = after.players.map((player) => player.cardCount)
  const { phase } = after
  return {
    eventIndex: after.revision,
    atMs,
    event: publicEvent(before, after),
    cardCountChanges: counts.map((count, seat) =>
      before ? count - before.players[seat].cardCount : 0,
    ),
    view: {
      phase,
      phaseRemainingMs:
        phase.kind === 'finished' ? null : phase.deadline.expiresAtMs - atMs,
      cardCounts: counts,
      scores: after.scores,
      awardedSets: after.awardedSets,
      latestRequest: after.latestRequest,
    },
  }
}

/** What the acting seat alone learns from its own action, or null. */
export function projectPrivate(before: PublicGameView, command: Command) {
  if (command.actor.kind !== 'player') return null
  const { action } = command
  const { phase } = before
  if (action.type === 'CAST_VOTE') {
    if (phase.kind !== 'turn_vote' && phase.kind !== 'endgame_vote') {
      throw new Error('ballot outside a vote')
    }
    // Kept privately even when the ballot closed a round and was never shown.
    return {
      kind: 'own_ballot',
      purpose: phase.kind === 'turn_vote' ? 'turn' : 'endgame',
      round: phase.round,
      candidateId: action.candidateId,
    } as const
  }
  if (action.type === 'SUBMIT_DECLARATION' && phase.kind === 'assignment') {
    return {
      kind: 'own_declaration',
      setId: phase.setId,
      assignments: action.assignments,
    } as const
  }
  return null
}
