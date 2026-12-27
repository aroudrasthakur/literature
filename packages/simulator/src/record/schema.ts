/**
 * Strict row schemas for `literature-dataset/2`. Unknown fields, missing fields
 * and unknown versions are errors. Rows are checked when written and when read.
 *
 * This file must not import the engine host entry: the actor loader uses it.
 */
import { isCardId, isSetId } from '@literature/game-engine/client'
import type { CardId, SetId } from '@literature/game-engine/client'

export const DATASET_SCHEMA = 'literature-dataset/2'

export const SEAT_IDS = ['A1', 'B1', 'A2', 'B2', 'A3', 'B3'] as const
export type SeatId = (typeof SEAT_IDS)[number]

/** Returns the value with its type, or throws naming the field. */
export type Check<T> = (value: unknown, path: string) => T
type Checked<C> = C extends Check<infer T> ? T : never
type Shape = Readonly<Record<string, Check<unknown>>>
type Fields<S extends Shape> = { readonly [K in keyof S]: Checked<S[K]> }

export class SchemaError extends Error {}

function reject(path: string, expected: string): never {
  // The value is left out: it may be private.
  throw new SchemaError(`${path}: expected ${expected}`)
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

export function integer(min = 0, max = Number.MAX_SAFE_INTEGER) {
  return (value: unknown, path: string): number =>
    typeof value === 'number' &&
    Number.isInteger(value) &&
    value >= min &&
    value <= max
      ? value
      : reject(path, `an integer from ${min} to ${max}`)
}

function text(pattern: RegExp): Check<string> {
  return (value, path) =>
    typeof value === 'string' && pattern.test(value)
      ? value
      : reject(path, String(pattern))
}

function literal<const T extends string | boolean | null>(
  ...allowed: readonly T[]
): Check<T> {
  return (value, path) =>
    allowed.includes(value as T)
      ? (value as T)
      : reject(path, allowed.map(String).join(' or '))
}

function nullable<T>(check: Check<T>): Check<T | null> {
  return (value, path) => (value === null ? null : check(value, path))
}

function list<T>(check: Check<T>, length?: number): Check<readonly T[]> {
  return (value, path) => {
    if (!Array.isArray(value)) return reject(path, 'a list')
    if (length !== undefined && value.length !== length) {
      return reject(path, `${length} entries`)
    }
    value.forEach((entry, index) => check(entry, `${path}[${index}]`))
    return value as T[]
  }
}

function object<S extends Shape>(shape: S): Check<Fields<S>> {
  return (value, path) => {
    if (!isRecord(value)) return reject(path, 'an object')
    for (const key of Object.keys(value)) {
      if (!Object.hasOwn(shape, key)) reject(`${path}.${key}`, 'no such field')
    }
    for (const [key, check] of Object.entries(shape)) {
      if (!Object.hasOwn(value, key)) reject(`${path}.${key}`, 'a value')
      check(value[key], `${path}.${key}`)
    }
    return value as Fields<S>
  }
}

/** Objects told apart by a `kind` or `type` field. */
function tagged<Tag extends string, V extends Readonly<Record<string, Shape>>>(
  tag: Tag,
  variants: V,
): Check<
  { [K in keyof V]: { readonly [T in Tag]: K } & Fields<V[K]> }[keyof V]
> {
  const checks = new Map(
    Object.entries(variants).map(([name, shape]) => [
      name,
      object({ [tag]: literal(name), ...shape } as Shape),
    ]),
  )
  return (value, path) => {
    const name = isRecord(value) ? value[tag] : undefined
    const check = typeof name === 'string' ? checks.get(name) : undefined
    if (!check) return reject(`${path}.${tag}`, 'a known variant')
    return check(value, path) as never
  }
}

const seat = literal(...SEAT_IDS)
const team = literal('A', 'B')
const count = integer()
const millis = integer()
const flag = literal(true, false)
const card: Check<CardId> = (value, path) =>
  typeof value === 'string' && isCardId(value) ? value : reject(path, 'a card')
const set: Check<SetId> = (value, path) =>
  typeof value === 'number' && isSetId(value) ? value : reject(path, 'a set')
const round = literalNumber(1, 2, 3)
const opaqueId = text(/^[0-9a-f]{32}$/)
const hash = text(/^[0-9a-f]{64}$/)
const name = text(/^[a-z0-9][a-z0-9./-]{0,127}$/)
const purpose = literal('turn', 'endgame')
const outcome = literal('correct', 'incorrect', 'assignment_timeout')
const perSeat = <T>(check: Check<T>) => list(check, 6)
const assignments = list(object({ cardId: card, ownerId: seat }), 6)
const deadline = object({ startsAtMs: millis, expiresAtMs: millis })

function literalNumber<const T extends number>(
  ...allowed: readonly T[]
): Check<T> {
  return (value, path) =>
    allowed.includes(value as T)
      ? (value as T)
      : reject(path, allowed.join(' or '))
}

const rowBase = { schemaVersion: literal(DATASET_SCHEMA), gameId: opaqueId }

const request = {
  requesterId: seat,
  targetId: seat,
  cardId: card,
  outcome: literal('success', 'failure'),
}
const declaration = {
  declarerId: seat,
  setId: set,
  outcome,
  winningTeamId: team,
}
const tally = list(object({ candidateId: seat, votes: integer(0, 3) }))

/** `request_resolved`, `volunteered` and `ballot_counted` are derived here. */
const publicEvent = tagged('kind', {
  game_started: { activePlayerId: seat },
  request_resolved: request,
  volunteered: { playerId: seat },
  ballot_counted: { candidateId: seat },
  selection_opened: { declarerId: seat, expiresAtMs: millis },
  selection_cancelled: { declarerId: seat, remainingQuestionMs: millis },
  set_locked: { setId: set, mode: literal('normal', 'endgame') },
  assignment_started: { declarerId: seat, setId: set, expiresAtMs: millis },
  declaration_result: declaration,
  teammate_selected: {
    teammateId: seat,
    method: literal('choice', 'random'),
  },
  vote_result: {
    selectedPlayerId: seat,
    method: literal('majority', 'random'),
  },
  voting_status: { purpose, round, expiresAtMs: millis },
  game_finished: {
    winningTeamId: team,
    lastDeclaration: nullable(object(declaration)),
  },
})

const phase = tagged('kind', {
  question: { phaseId: count, activePlayerId: seat, deadline },
  set_selection: { phaseId: count, declarerId: seat, deadline },
  assignment: {
    phaseId: count,
    mode: literal('normal', 'endgame'),
    declarerId: seat,
    setId: set,
    deadline,
  },
  teammate_selection: { phaseId: count, outgoingPlayerId: seat, deadline },
  turn_vote: {
    phaseId: count,
    votingTeamId: team,
    round,
    deadline,
    candidateIds: list(seat),
    tally,
  },
  endgame_idle: { phaseId: count, remainingTeamId: team, deadline },
  endgame_vote: {
    phaseId: count,
    remainingTeamId: team,
    setId: set,
    round,
    deadline,
    volunteerIds: list(seat),
    tally,
  },
  finished: { phaseId: count, winningTeamId: team },
})

const legalActions = tagged('kind', {
  question: {
    requests: list(object({ cardId: card, targetId: seat })),
    canStartDeclaration: flag,
  },
  set_selection: { eligibleSetIds: list(set) },
  assignment: {
    setId: set,
    fixedSelfCards: list(card),
    choices: list(object({ cardId: card, ownerOptions: list(seat) })),
  },
  teammate_selection: { eligibleTeammateIds: list(seat) },
  endgame_idle: { eligibleSetIds: list(set) },
  voting: {
    round,
    canVote: flag,
    candidateIds: list(seat),
    ownBallot: nullable(seat),
    canVolunteer: flag,
  },
})

const playerAction = tagged('type', {
  REQUEST_CARD: { cardId: card, targetId: seat },
  START_DECLARATION: {},
  SELECT_SET: { setId: set },
  SUBMIT_DECLARATION: { assignments },
  SELECT_TEAMMATE: { teammateId: seat },
  INITIATE_ENDGAME_VOTE: { setId: set },
  VOLUNTEER: {},
  CAST_VOTE: { candidateId: seat },
})

export const publicEventRow = object({
  ...rowBase,
  eventIndex: count,
  atMs: millis,
  event: publicEvent,
  /** Change in each seat's card count caused by this event. */
  cardCountChanges: perSeat(integer(-6, 1)),
  view: object({
    phase,
    phaseRemainingMs: nullable(millis),
    cardCounts: perSeat(integer(0, 54)),
    scores: object({ A: integer(0, 9), B: integer(0, 9) }),
    awardedSets: list(object({ setId: set, winningTeamId: team })),
    latestRequest: nullable(object(request)),
  }),
})

export const seatEventRow = object({
  ...rowBase,
  seatId: seat,
  seatEventIndex: count,
  /** Known to the seat once this public event has happened. */
  afterEventIndex: count,
  event: tagged('kind', {
    initial_hand: { cards: list(card, 9) },
    own_ballot: { purpose, round, candidateId: seat },
    own_declaration: { setId: set, assignments },
  }),
})

const retained: Check<'all' | readonly number[]> = (value, path) =>
  value === 'all' ? 'all' : list(count)(value, path)

export const actorInputRow = object({
  ...rowBase,
  decisionId: opaqueId,
  seatId: seat,
  eventCursor: count,
  seatEventCursor: count,
  ownHand: list(card),
  legalActions,
  remainingMs: integer(1),
  difficulty: integer(0, 100),
  memoryConfigId: name,
  retainedEvents: retained,
  retainedSeatEvents: retained,
})

const informationRegime = literal('authorized', 'privileged')

const probability: Check<number | null> = (value, path) =>
  value === null || (typeof value === 'number' && value > 0 && value <= 1)
    ? value
    : reject(path, 'a probability or null')

/** One row per turn. What is null depends on the disposition. */
const turn = {
  ...rowBase,
  seatId: seat,
  policyId: name,
  informationRegime,
}
const nothing = literal(null)
const notAsked = {
  ...turn,
  decisionId: nothing,
  action: nothing,
  actionProbability: nothing,
  resultEventIndex: nothing,
}
export const behaviorRow = tagged('disposition', {
  ACT: {
    ...turn,
    decisionId: opaqueId,
    action: playerAction,
    actionProbability: probability,
    resultEventIndex: integer(1),
  },
  WAIT: {
    ...turn,
    decisionId: opaqueId,
    action: nothing,
    actionProbability: probability,
    resultEventIndex: nothing,
  },
  NO_LEGAL_ACTION: notAsked,
  SUPERSEDED: notAsked,
  OVERRUN: notAsked,
})

export const labelRow = object({
  ...rowBase,
  decisionId: opaqueId,
  /** Seat index per card in catalog order, or null once resolved. */
  owners: list(nullable(integer(0, 5)), 54),
  unknownMask: list(flag, 54),
})

const provenance = literal('natural', 'authored_deal', 'branch', 'scripted')
const termination = literal('finished', 'truncated')
const truncation = nullable(
  object({ reason: literal('transition_limit'), transitions: count }),
)
const roster = perSeat(
  object({
    seatId: seat,
    policyId: name,
    informationRegime,
    difficulty: integer(0, 100),
    memoryConfigId: name,
    capacity: nullable(integer(1, 256)),
  }),
)

export const gameRow = object({
  ...rowBase,
  dealGroupId: opaqueId,
  split: literal('train', 'validation', 'test', 'tactical_holdout'),
  provenance,
  tags: list(name),
  roster,
  scoreEvents: list(object({ eventIndex: integer(1), ...declaration })),
  termination,
  truncation,
  winner: nullable(team),
  scoresAtEnd: object({ A: integer(0, 9), B: integer(0, 9) }),
  finalHands: nullable(perSeat(list(card))),
})

const word = integer(0, 0xffff_ffff)
const waitDisposition = literal(
  'WAIT',
  'NO_LEGAL_ACTION',
  'SUPERSEDED',
  'OVERRUN',
)
const command = (value: unknown, path: string) => {
  // The engine decodes commands strictly itself; this checks the envelope.
  const actor = isRecord(value) ? value.actor : null
  const system = isRecord(actor) && actor.kind === 'system'
  return object({
    actionId: text(/^a\d+$/),
    expectedPhaseId: count,
    actor: system
      ? object({ kind: literal('system') })
      : object({ kind: literal('player'), playerId: seat }),
    action: system ? tagged('type', { TIMER_EXPIRED: {} }) : playerAction,
  } as const)(value, path)
}

export const replayRow = object({
  ...rowBase,
  versions: object({
    engineCommit: nullable(text(/^[0-9a-f]{40}$/)),
    engineSourceHash: hash,
    rulesetId: text(/./),
    rulesetVersion: text(/./),
    generatorVersion: text(/./),
    generatorSourceHash: hash,
    streamVersion: text(/./),
    nodeVersion: text(/./),
    memoryVersion: text(/./),
    beliefProvider: text(/./),
  }),
  seeds: object({
    corpus: name,
    dealIndex: count,
    gameIndex: count,
    streamVersion: text(/./),
  }),
  dealGroupId: opaqueId,
  provenance,
  tags: list(name),
  roster,
  init: object({
    seats: perSeat(
      object({ playerId: seat, teamId: team, seatIndex: integer(0, 5) }),
    ),
    startTimeMs: millis,
    randomWords: list(word),
  }),
  steps: list(
    object({
      command,
      nowMs: millis,
      randomWords: list(word),
      trigger: literal('player', 'deadline'),
      actionProbability: probability,
      actorMemory: nullable(
        object({
          public: retained,
          own: retained,
        }),
      ),
      turns: list(
        object({
          seatId: seat,
          disposition: waitDisposition,
          atMs: nullable(millis),
          probability,
          memory: nullable(
            object({
              public: retained,
              own: retained,
            }),
          ),
        }),
      ),
      expiryCause: nullable(
        literal('wait', 'overrun', 'no_legal_action', 'mixed'),
      ),
      automaticResult: nullable(
        literal(
          'turn_vote',
          'selection_cancelled',
          'assignment_timeout',
          'random_teammate',
          'vote_round',
          'random_vote_winner',
          'endgame_set_locked',
        ),
      ),
    }),
  ),
  termination,
  truncation,
  finalHash: hash,
  parent: literal(null),
})

export type PublicEventRow = Checked<typeof publicEventRow>
export type SeatEventRow = Checked<typeof seatEventRow>
export type ActorInputRow = Checked<typeof actorInputRow>
export type BehaviorRow = Checked<typeof behaviorRow>
export type LabelRow = Checked<typeof labelRow>
export type GameRow = Checked<typeof gameRow>
export type RosterEntry = GameRow['roster'][number]

/** Table name to folder and schema. */
export const TABLES = {
  replays: { folder: 'restricted/replays', check: replayRow },
  public_events: { folder: 'actor/public_events', check: publicEventRow },
  seat_events: { folder: 'actor/seat_events', check: seatEventRow },
  actor_inputs: { folder: 'actor/actor_inputs', check: actorInputRow },
  behavior: { folder: 'restricted/behavior', check: behaviorRow },
  labels: { folder: 'restricted/labels', check: labelRow },
  games: { folder: 'restricted/games', check: gameRow },
} as const satisfies Record<
  string,
  { readonly folder: string; readonly check: Check<unknown> }
>
export type TableName = keyof typeof TABLES
export type TableRow<T extends TableName> = Checked<(typeof TABLES)[T]['check']>
export const TABLE_NAMES = Object.keys(TABLES) as TableName[]
