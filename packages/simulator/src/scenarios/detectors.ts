/**
 * Tactical detectors. Observable detectors read only the actor observation and
 * retained memory. Privileged detectors may read hidden hands and must never
 * become actor features.
 */
import { cardsInSet, setIdOf, SET_IDS } from '@literature/game-engine/client'
import type { CardId, PlayerId, SetId } from '@literature/game-engine/client'
import { cardIndex, deduce } from '../agents/beliefs.ts'
import { publicEvidence } from '../memory/evidence.ts'
import { controlOf } from '../memory/control.ts'
import type { ObservationFacts } from '../memory/types.ts'
import type {
  DetectorHit,
  DetectorInput,
  DetectorPolarity,
  PrivilegedView,
} from './types.ts'

function teamOf(playerId: PlayerId): 'A' | 'B' {
  return playerId[0] as 'A' | 'B'
}

function requests(input: DetectorInput) {
  return input.memory.publicEvents.flatMap((entry) =>
    entry.event.kind === 'request_resolved'
      ? [{ ...entry.event, missingLater: entry.missingLater ?? 0 }]
      : [],
  )
}

function polarityFromScore(
  score: number,
  positiveAt: number,
  nearAt: number,
): DetectorPolarity {
  if (score >= positiveAt) return 'positive'
  if (score >= nearAt) return 'near_boundary'
  if (score > 0) return 'ambiguous'
  return 'negative'
}

function hit(
  concept: DetectorHit['concept'],
  polarity: DetectorPolarity,
  evidenceRegime: DetectorHit['evidenceRegime'],
  score: number,
  detail: string,
): DetectorHit {
  return { concept, polarity, evidenceRegime, score, detail }
}

function cursorOf(input: DetectorInput): number {
  return input.memory.publicEvents.reduce(
    (cursor, entry) =>
      Math.max(cursor, entry.eventIndex + (entry.eventsAgo ?? 0)),
    0,
  )
}

function factsOf(input: DetectorInput): ObservationFacts {
  const self =
    input.observation.public.players.find(
      (player) => player.playerId === input.actorId,
    )?.seatIndex ?? 0
  const { phase } = input.observation.public
  const lockedSet =
    phase.kind === 'assignment' || phase.kind === 'endgame_vote'
      ? phase.setId
      : null
  return {
    self,
    hand: input.observation.ownHand,
    cardCounts: input.observation.public.players.map(
      (player) => player.cardCount,
    ),
    awardedSets: input.observation.public.awardedSets.map((set) => set.setId),
    scores: input.observation.public.scores,
    lockedSet,
  }
}

export function detectCollection(input: DetectorInput): DetectorHit {
  const self = input.actorId
  const seen = requests(input)
  let best = 0
  let detail = 'no repeated opponent requests in one set'
  for (const opponent of input.observation.public.players) {
    if (teamOf(opponent.playerId) === teamOf(self)) continue
    for (const setId of SET_IDS) {
      const related = seen.filter(
        (event) =>
          event.requesterId === opponent.playerId &&
          setIdOf(event.cardId) === setId,
      )
      if (related.length === 0) continue
      const successes = related.filter((event) => event.outcome === 'success')
      const fresh = related.filter((event) => event.missingLater === 0)
      const score =
        Math.min(1, (related.length - 1) / 3) * 0.5 +
        Math.min(1, successes.length / 2) * 0.3 +
        Math.min(1, fresh.length / 2) * 0.2
      if (related.length === 1) {
        if (score > best) {
          best = Math.min(score, 0.2)
          detail = `${opponent.playerId} asked once in set ${setId}`
        }
        continue
      }
      if (score > best) {
        best = score
        detail = `${opponent.playerId} made ${related.length} requests in set ${setId}`
      }
    }
  }
  return hit(
    'opponent_collection',
    polarityFromScore(best, 0.55, 0.3),
    'observable',
    best,
    detail,
  )
}

export function detectThreat(input: DetectorInput): DetectorHit {
  if (input.legalActions.kind !== 'question') {
    return hit('opponent_threat', 'negative', 'observable', 0, 'not a question')
  }
  const beliefs = deduce(input.observation, input.memory, 'full', input.rating)
  let best = 0
  let detail = 'no dangerous opponent request'
  for (const request of input.legalActions.requests) {
    const target = input.observation.public.players.find(
      (player) => player.playerId === request.targetId,
    )
    if (!target || teamOf(target.playerId) === teamOf(input.actorId)) continue
    const cards = cardsInSet(setIdOf(request.cardId))
    const knownThere = cards.filter(
      (id) => beliefs.known[cardIndex(id)] === target.seatIndex,
    ).length
    const failChance =
      1 - beliefs.chance[cardIndex(request.cardId)][target.seatIndex]
    const score = Math.min(1, knownThere / 3) * 0.6 + failChance * 0.4
    if (score > best) {
      best = score
      detail = `${request.targetId} holds ${knownThere} known cards of the set`
    }
  }
  return hit(
    'opponent_threat',
    polarityFromScore(best, 0.6, 0.35),
    'observable',
    best,
    detail,
  )
}

export function detectTeammate(input: DetectorInput): DetectorHit {
  const teammates = input.observation.public.players.filter(
    (player) =>
      teamOf(player.playerId) === teamOf(input.actorId) &&
      player.playerId !== input.actorId,
  )
  const eligible = teammates.filter((player) => player.cardCount > 0)
  if (eligible.length === 0) {
    return hit(
      'teammate_opportunity',
      'negative',
      'observable',
      0,
      'no eligible teammate',
    )
  }
  const beliefs = deduce(input.observation, input.memory, 'full', input.rating)
  let best = 0
  let detail = 'teammates have no known useful cards'
  for (const teammate of eligible) {
    for (const setId of SET_IDS) {
      if (
        input.observation.public.awardedSets.some((set) => set.setId === setId)
      ) {
        continue
      }
      const known = cardsInSet(setId).filter(
        (card) => beliefs.known[cardIndex(card)] === teammate.seatIndex,
      ).length
      const score = Math.min(1, known / 3)
      if (score > best) {
        best = score
        detail = `${teammate.playerId} is known to hold ${known} cards of set ${setId}`
      }
    }
  }
  if (input.legalActions.kind === 'teammate_selection') {
    best = Math.max(best, 0.4)
    detail = 'teammate selection is required'
  }
  return hit(
    'teammate_opportunity',
    polarityFromScore(best, 0.6, 0.3),
    'observable',
    best,
    detail,
  )
}

export function detectSacrifice(input: DetectorInput): DetectorHit {
  const canDeclare =
    input.legalActions.kind === 'question' &&
    input.legalActions.canStartDeclaration
  const opponent = teamOf(input.actorId) === 'A' ? 'B' : 'A'
  const opponentScore = input.observation.public.scores[opponent]
  if (!canDeclare) {
    return hit(
      'possible_sacrifice',
      'negative',
      'observable',
      0,
      'declaration is not legal',
    )
  }
  if (opponentScore >= 4) {
    return hit(
      'possible_sacrifice',
      'negative',
      'observable',
      0,
      'an incorrect declaration would give the opponents a fifth point',
    )
  }
  const remaining = input.observation.ownHand.length
  if (remaining <= 3) {
    return hit(
      'possible_sacrifice',
      'near_boundary',
      'observable',
      0.45,
      'a declaration is legal and the actor has few cards left',
    )
  }
  const score = opponentScore === 3 ? 0.7 : 0.55
  return hit(
    'possible_sacrifice',
    score >= 0.55 ? 'positive' : 'ambiguous',
    'observable',
    score,
    'a declaration is legal and the opponents have fewer than four points',
  )
}

export function detectControl(input: DetectorInput): DetectorHit {
  const facts = factsOf(input)
  const entries = input.memory.publicEvents.map((entry) =>
    publicEvidence(
      entry.eventIndex,
      entry.event,
      entry.cardCountChanges,
      0,
      entry.context,
    ),
  )
  let best: DetectorPolarity = 'negative'
  let score = 0
  let detail = 'no opponent-controlled set'
  const cursor = cursorOf(input)
  for (const setId of SET_IDS) {
    if (facts.awardedSets.includes(setId)) continue
    const control = controlOf(setId, entries, facts, cursor, input.rating)
    if (control.kind === 'proven') {
      return hit(
        'opponent_control',
        'positive',
        'observable',
        1,
        `set ${setId} is proven opponent-controlled`,
      )
    }
    if (control.kind === 'suspected' && score < 0.7) {
      best = 'ambiguous'
      score = 0.7
      detail = `set ${setId} is suspected opponent-controlled`
    } else if (control.covered === 5 && score < 0.4) {
      best = 'near_boundary'
      score = 0.4
      detail = `set ${setId} has five opponent-covered cards`
    }
  }
  return hit('opponent_control', best, 'observable', score, detail)
}

export function detectMemoryGap(input: DetectorInput): DetectorHit {
  if (input.rating === 100) {
    return hit(
      'memory_gap',
      'negative',
      'observable',
      0,
      'rating 100 retains the authorized history',
    )
  }
  const missing = input.memory.publicEvents.filter(
    (entry) => (entry.missingLater ?? 0) > 0,
  ).length
  const latest = input.observation.public.latestRequest
  const rememberedLatest =
    latest === null ||
    input.memory.publicEvents.some(
      (entry) =>
        entry.event.kind === 'request_resolved' &&
        entry.event.cardId === latest.cardId &&
        entry.event.requesterId === latest.requesterId,
    )
  if (!rememberedLatest) {
    return hit(
      'memory_gap',
      'positive',
      'observable',
      0.8,
      'the visible latest request is absent from retained memory',
    )
  }
  if (missing === 0) {
    return hit(
      'memory_gap',
      'negative',
      'observable',
      0,
      'retained public events have no later gaps',
    )
  }
  return hit(
    'memory_gap',
    missing >= 3 ? 'positive' : 'ambiguous',
    'observable',
    Math.min(1, missing / 6),
    `${missing} retained events have later gaps`,
  )
}

export function detectEndgame(input: DetectorInput): DetectorHit {
  const phase = input.observation.public.phase.kind
  const empty = input.observation.public.players.filter(
    (player) => player.cardCount === 0,
  ).length
  if (
    phase === 'endgame_idle' ||
    phase === 'endgame_vote' ||
    phase === 'teammate_selection' ||
    phase === 'turn_vote'
  ) {
    return hit('endgame_admin', 'positive', 'observable', 1, `phase ${phase}`)
  }
  if (empty > 0) {
    return hit(
      'endgame_admin',
      'near_boundary',
      'observable',
      0.5,
      `${empty} seats are empty-handed`,
    )
  }
  return hit('endgame_admin', 'negative', 'observable', 0, 'ordinary play')
}

export function detectPrivilegedSacrifice(
  input: DetectorInput,
  hidden: PrivilegedView,
): DetectorHit {
  const observable = detectSacrifice(input)
  if (observable.polarity === 'negative') {
    return { ...observable, evidenceRegime: 'privileged' }
  }
  const own = new Set(input.observation.ownHand)
  const team = teamOf(input.actorId)
  const teamCards = new Set(
    hidden.hands
      .filter((hand) => teamOf(hand.playerId) === team)
      .flatMap((hand) => hand.cards),
  )
  const canMisdeclare = SET_IDS.some((setId) => {
    const cards = cardsInSet(setId)
    if (!cards.some((card) => own.has(card))) return false
    return cards.some((card) => !teamCards.has(card))
  })
  if (!canMisdeclare) {
    return hit(
      'possible_sacrifice',
      'negative',
      'privileged',
      0,
      'every eligible set is held by the team',
    )
  }
  return {
    ...observable,
    evidenceRegime: 'privileged',
    detail: 'an eligible set is not held entirely by the team',
  }
}

export function detectAll(
  input: DetectorInput,
  hidden?: PrivilegedView,
): DetectorHit[] {
  const hits = [
    detectCollection(input),
    detectThreat(input),
    detectTeammate(input),
    detectSacrifice(input),
    detectControl(input),
    detectMemoryGap(input),
    detectEndgame(input),
  ]
  if (hidden) hits.push(detectPrivilegedSacrifice(input, hidden))
  return hits
}

export type { CardId, SetId }
