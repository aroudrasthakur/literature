/**
 * Rule-based policies. They look only at the beliefs a seat can form for
 * itself. Weights are starting values, tuned by play against each other.
 */
import type {
  LegalActionsView,
  PlayerId,
  PlayerObservation,
  SetId,
} from '@literature/game-engine/client'
import {
  bestAssignment,
  cardIndex,
  CARDS,
  cardsOfSet,
  deduce,
} from './beliefs.ts'
import type { Assignment, Beliefs, Depth } from './beliefs.ts'
import { hasLegalAction } from './legal.ts'
import type {
  AgentAction,
  Policy,
  PolicyDecision,
  PolicyInput,
  PolicyRandom,
} from './types.ts'

export interface HeuristicSettings {
  readonly depth: Depth
  /** Declares a set at this estimated chance of being right. */
  readonly declareAt: number
  /** The bar falls to this while no set is settled, so games always end. */
  readonly declareFloor: number
  /** Events since the last settled set: the bar starts and stops falling. */
  readonly patience: readonly [number, number]
  /** Value of a card in a set the team already nearly holds. */
  readonly completion: number
  /** Cost of handing over the turn, and of handing it to a seat with targets. */
  readonly turnCost: number
  readonly danger: number
  /** Requests within this much of the best one may be chosen. */
  readonly spread: number
  /**
   * Used only by bounded experiments. Production policies keep `hold`.
   * `floor` declares at the floor when the last settlement is forgotten.
   * `lower-bound` uses a remembered-event lower bound on the wait.
   */
  readonly unknownPacing?: 'hold' | 'floor' | 'lower-bound'
}

const BALANCED: HeuristicSettings = {
  depth: 'full',
  declareAt: 0.85,
  declareFloor: 0.4,
  patience: [30, 90],
  completion: 1,
  turnCost: 0.3,
  danger: 0.5,
  spread: 0.05,
}

export const HEURISTICS = {
  /** Remembers results but draws no further conclusions from them. */
  'heuristic-basic': { ...BALANCED, depth: 'facts', spread: 0.2 },
  /** Declares only when nearly certain, and guards the turn. */
  'heuristic-cautious': {
    ...BALANCED,
    declareAt: 0.98,
    declareFloor: 0.5,
    patience: [50, 130],
    turnCost: 0.9,
    danger: 1.2,
  },
  /** Declares on a guess, and asks without minding who gets the turn. */
  'heuristic-bold': {
    ...BALANCED,
    declareAt: 0.5,
    declareFloor: 0.25,
    patience: [10, 50],
    turnCost: 0.1,
    danger: 0,
  },
  'heuristic-balanced': BALANCED,
} as const satisfies Record<string, HeuristicSettings>

const WEIGHT_RANGE = 1_000_000

const teamOf = (beliefs: Beliefs, seat: number) => beliefs.players[seat].teamId

/** Best way for this seat to declare the set, and its chance to be right. */
function declaration(beliefs: Beliefs, setId: SetId): Assignment {
  const { self, players } = beliefs
  const others = cardsOfSet(setId).filter(
    (card) => beliefs.known[card] !== self,
  )
  const teammates = players.flatMap((player) =>
    player.seatIndex !== self &&
    player.teamId === teamOf(beliefs, self) &&
    player.cardCount > 0
      ? [player.seatIndex as number]
      : [],
  )
  if (others.length > 0 && teammates.length === 0)
    return { chance: 0, best: [] }
  return bestAssignment(
    beliefs,
    others,
    others.map(() => teammates),
  )
}

/** Falls as events pass without a settled set. Uses public facts only. */
function rememberedWaitLowerBound(memory: PolicyInput['memory']): number {
  let bound = 0
  for (const entry of memory.publicEvents) {
    const missing = entry.missingLater ?? 0
    if (missing > bound) bound = missing
  }
  return bound
}

function declarationBar(
  settings: HeuristicSettings,
  observation: PlayerObservation,
  beliefs: Beliefs,
  pacing?: PolicyInput['pacing'],
  memory?: PolicyInput['memory'],
): number {
  const { declareAt, declareFloor, patience } = settings
  const unknownMode = settings.unknownPacing ?? 'hold'
  if (pacing && !pacing.known) {
    if (unknownMode === 'hold') return declareAt
    if (unknownMode === 'floor') return declareFloor
    const opponent = teamOf(beliefs, beliefs.self) === 'A' ? 'B' : 'A'
    const pace = observation.public.scores[opponent] >= 4 ? 2 : 1
    const waitedCount = memory ? rememberedWaitLowerBound(memory) : 0
    const waited = waitedCount / pace - patience[0]
    const share = Math.min(1, Math.max(0, waited / (patience[1] - patience[0])))
    return declareAt - (declareAt - declareFloor) * share
  }
  const opponent = teamOf(beliefs, beliefs.self) === 'A' ? 'B' : 'A'
  // At four points a wrong declaration loses the game, so wait longer.
  const pace = observation.public.scores[opponent] >= 4 ? 2 : 1
  const waitedCount = pacing?.known ? pacing.events : beliefs.eventsSinceSettled
  const waited = waitedCount / pace - patience[0]
  const share = Math.min(1, Math.max(0, waited / (patience[1] - patience[0])))
  return declareAt - (declareAt - declareFloor) * share
}

/** Chance that a seat holds at least one card of a set. */
function holdsSet(beliefs: Beliefs, seat: number, setId: SetId): number {
  let none = 1
  for (const card of cardsOfSet(setId)) none *= 1 - beliefs.chance[card][seat]
  return 1 - none
}

/**
 * Cards this seat could take at once if it had the turn: cards at a place this
 * seat's side knows of, in a set where the seat holds something.
 */
function prospects(
  beliefs: Beliefs,
  seat: number,
  placed: (card: number) => number,
): number {
  let total = 0
  const liveSets = new Map<SetId, number>()
  for (let set = 1; set <= 9; set += 1) {
    const setId = set as SetId
    for (const card of cardsOfSet(setId)) {
      const chance = placed(card)
      if (chance <= 0) continue
      const holds = liveSets.get(setId) ?? holdsSet(beliefs, seat, setId)
      liveSets.set(setId, holds)
      total += chance * holds
    }
  }
  return total
}

/** What an opponent could take from this seat's team with the turn. */
function threatOf(beliefs: Beliefs, opponent: number): number {
  return prospects(beliefs, opponent, (card) => {
    const seat = beliefs.shown[card]
    return seat >= 0 && teamOf(beliefs, seat) !== teamOf(beliefs, opponent)
      ? 1
      : 0
  })
}

/** What a teammate, or the seat itself, could take from the opponents. */
function promiseOf(beliefs: Beliefs, seat: number): number {
  return prospects(beliefs, seat, (card) => {
    let best = 0
    for (const player of beliefs.players) {
      if (player.teamId === teamOf(beliefs, seat)) continue
      best = Math.max(best, beliefs.chance[card][player.seatIndex])
    }
    // Only near certainties are worth handing over the turn for.
    return best >= 0.8 ? best : best * 0.25
  })
}

/** Draws one option by weight, and reports the exact chance it had. */
function draw(
  options: readonly { readonly action: AgentAction; readonly value: number }[],
  spread: number,
  random: PolicyRandom,
): PolicyDecision {
  const best = options.reduce((top, { value }) => Math.max(top, value), -1e9)
  const weights = options.map(({ value }) => {
    const share = Math.max(0, 1 - (best - value) / spread)
    return Math.floor(WEIGHT_RANGE * share * share)
  })
  const total = weights.reduce((sum, weight) => sum + weight, 0)
  let left = random.int(total)
  const index = weights.findIndex((weight) => {
    left -= weight
    return left < 0
  })
  return { action: options[index].action, probability: weights[index] / total }
}

function question(
  settings: HeuristicSettings,
  observation: PlayerObservation,
  legal: Extract<LegalActionsView, { kind: 'question' }>,
  beliefs: Beliefs,
  random: PolicyRandom,
  pacing?: PolicyInput['pacing'],
  memory?: PolicyInput['memory'],
): PolicyDecision {
  if (legal.canStartDeclaration) {
    const sure = bestSets(beliefs, heldSets(observation, beliefs)).chance
    if (
      legal.requests.length === 0 ||
      sure >= declarationBar(settings, observation, beliefs, pacing, memory)
    ) {
      return { action: { type: 'START_DECLARATION' }, probability: 1 }
    }
  }
  const { self } = beliefs
  const shares = new Map<number, number>()
  const teamShare = (cards: readonly number[]) => {
    const cached = shares.get(cards[0])
    if (cached !== undefined) return cached
    let held = 0
    for (const card of cards) {
      for (const player of beliefs.players) {
        if (player.teamId === teamOf(beliefs, self)) {
          held += beliefs.chance[card][player.seatIndex]
        }
      }
    }
    shares.set(cards[0], held / cards.length)
    return held / cards.length
  }
  const threats = beliefs.players.map((player) =>
    player.teamId === teamOf(beliefs, self)
      ? 0
      : Math.min(1, threatOf(beliefs, player.seatIndex) / 3),
  )
  const options = legal.requests.map(({ cardId, targetId }) => {
    const card = cardIndex(cardId)
    const target = beliefs.seatOf(targetId)
    const success = beliefs.chance[card][target]
    const share = teamShare(setCards(card))
    return {
      action: { type: 'REQUEST_CARD', cardId, targetId } as const,
      value:
        success * (1 + settings.completion * share) -
        (1 - success) * (settings.turnCost + settings.danger * threats[target]),
    }
  })
  return draw(options, settings.spread, random)
}

const SET_CARDS = CARDS.map((_, card) =>
  ([1, 2, 3, 4, 5, 6, 7, 8, 9] as const)
    .map(cardsOfSet)
    .find((cards) => cards.includes(card)),
) as readonly (readonly number[])[]
const setCards = (card: number) => SET_CARDS[card]

function heldSets(observation: PlayerObservation, beliefs: Beliefs): SetId[] {
  const settled = observation.public.awardedSets.map(({ setId }) => setId)
  return ([1, 2, 3, 4, 5, 6, 7, 8, 9] as const).filter(
    (setId) =>
      !settled.includes(setId) &&
      cardsOfSet(setId).some((card) => beliefs.known[card] === beliefs.self),
  )
}

function bestSets(beliefs: Beliefs, setIds: readonly SetId[]) {
  const plans = setIds.map((setId) => ({
    setId,
    chance: declaration(beliefs, setId).chance,
  }))
  const chance = plans.reduce((top, plan) => Math.max(top, plan.chance), 0)
  return {
    chance,
    setIds: plans
      .filter((plan) => plan.chance === chance)
      .map((plan) => plan.setId),
  }
}

/** Uniform among equally good choices. */
function oneOf(
  actions: readonly AgentAction[],
  random: PolicyRandom,
): PolicyDecision {
  return {
    action: actions[random.int(actions.length)],
    probability: 1 / actions.length,
  }
}

function bestSeats(
  playerIds: readonly PlayerId[],
  value: (playerId: PlayerId) => number,
): PlayerId[] {
  const values = playerIds.map(value)
  const top = values.reduce((best, entry) => Math.max(best, entry), -1e9)
  return playerIds.filter((_, index) => values[index] === top)
}

function vote(
  observation: PlayerObservation,
  legal: Extract<LegalActionsView, { kind: 'voting' }>,
  beliefs: Beliefs,
  random: PolicyRandom,
): PolicyDecision | null {
  const { phase } = observation.public
  if (phase.kind !== 'turn_vote' && phase.kind !== 'endgame_vote') return null
  if (legal.canVolunteer && phase.kind === 'endgame_vote') {
    const mine = declaration(beliefs, phase.setId).chance
    if (phase.volunteerIds.length === 0 || mine >= 0.9) {
      return { action: { type: 'VOLUNTEER' }, probability: 1 }
    }
  }
  if (!legal.canVote) return null

  // Joining a counted vote settles the matter; a split wastes a round.
  const votes = new Map(
    phase.tally.map((entry) => [entry.candidateId, entry.votes]),
  )
  const leaders = bestSeats(legal.candidateIds, (id) => votes.get(id) ?? 0)
  const started = phase.tally.some((entry) => entry.votes > 0)
  const candidates = started ? leaders : legal.candidateIds
  const chosen =
    phase.kind === 'turn_vote'
      ? bestSeats(candidates, (id) => promiseOf(beliefs, beliefs.seatOf(id)))
      : bestSeats(candidates, (id) => {
          const seat = beliefs.seatOf(id)
          let held = 0
          for (const card of cardsOfSet(phase.setId)) {
            held += beliefs.chance[card][seat]
          }
          return held
        })
  return oneOf(
    chosen.map((candidateId) => ({ type: 'CAST_VOTE', candidateId })),
    random,
  )
}

function assign(
  observation: PlayerObservation,
  legal: Extract<LegalActionsView, { kind: 'assignment' }>,
  beliefs: Beliefs,
  random: PolicyRandom,
): PolicyDecision {
  const { best } = bestAssignment(
    beliefs,
    legal.choices.map(({ cardId }) => cardIndex(cardId)),
    legal.choices.map(({ ownerOptions }) => ownerOptions.map(beliefs.seatOf)),
  )
  return oneOf(
    best.map((seats) => ({
      type: 'SUBMIT_DECLARATION',
      assignments: [
        ...legal.fixedSelfCards.map((cardId) => ({
          cardId,
          ownerId: observation.playerId,
        })),
        ...legal.choices.map(({ cardId }, index) => ({
          cardId,
          ownerId: beliefs.players[seats[index]].playerId,
        })),
      ],
    })),
    random,
  )
}

export function heuristicPolicy(
  id: string,
  settings: HeuristicSettings,
): Policy {
  return Object.freeze({
    id,
    decide: ({
      observation,
      memory,
      random,
      pacing,
      rating,
      confidenceHalfLife,
      confidenceCap,
    }) => {
      const legal = observation.legalActions
      if (!hasLegalAction(legal)) return null
      const beliefs = deduce(
        observation,
        memory,
        settings.depth,
        rating ?? 100,
        { confidenceHalfLife, confidenceCap },
      )
      switch (legal.kind) {
        case 'none':
          return null
        case 'question':
          return question(
            settings,
            observation,
            legal,
            beliefs,
            random,
            pacing,
            memory,
          )
        case 'set_selection':
          return oneOf(
            bestSets(beliefs, legal.eligibleSetIds).setIds.map((setId) => ({
              type: 'SELECT_SET',
              setId,
            })),
            random,
          )
        case 'endgame_idle':
          return oneOf(
            bestSets(beliefs, legal.eligibleSetIds).setIds.map((setId) => ({
              type: 'INITIATE_ENDGAME_VOTE',
              setId,
            })),
            random,
          )
        case 'assignment':
          return assign(observation, legal, beliefs, random)
        case 'teammate_selection':
          return oneOf(
            bestSeats(legal.eligibleTeammateIds, (teammateId) =>
              promiseOf(beliefs, beliefs.seatOf(teammateId)),
            ).map((teammateId) => ({ type: 'SELECT_TEAMMATE', teammateId })),
            random,
          )
        case 'voting':
          return vote(observation, legal, beliefs, random)
      }
    },
  } satisfies Policy)
}
