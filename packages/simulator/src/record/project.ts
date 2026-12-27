/** Builds `public_events` content from the engine's public view only. */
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
    return { kind: 'game_started', activePlayerId: phase.activePlayerId }
  }
  if (event?.kind === 'turn_started' || event?.kind === 'endgame_started') {
    // The engine shows either of these alone only after a resolved request.
    // Reading it here also keeps a repeated identical request as a new event.
    if (!latestRequest) throw new Error('A request result has no request')
    return { kind: 'request_resolved', ...latestRequest }
  }
  if (event) return event
  if (phase.kind === 'endgame_vote' && before.phase.kind === 'endgame_vote') {
    const known = before.phase.volunteerIds
    const added = phase.volunteerIds.find((id) => !known.includes(id))
    if (added) return { kind: 'volunteered', playerId: added }
  }
  const old = tallyOf(before)
  for (const [candidateId, votes] of tallyOf(after)) {
    if (votes > (old.get(candidateId) ?? 0)) {
      // The voter is not public.
      return { kind: 'ballot_counted', candidateId }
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
