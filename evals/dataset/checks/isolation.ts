/**
 * Checks that nothing hidden reaches an actor input.
 *
 * Each check takes the function that builds actor inputs, so a faulty one can be
 * passed in to prove that the check would notice it.
 */
import { canonicalCardIds, getPlayerObservation } from '@literature/game-engine'
import { applyAction, initializeGame } from '@literature/game-engine'
import type { GameState } from '@literature/game-engine'
import {
  buildActorInput,
  canonicalJson,
  createStream,
  deriveTables,
  playGame,
  SEAT_IDS,
  TABLES,
} from '@literature/simulator'
import type {
  DerivedTables,
  GenerationConfig,
  ReplayRow,
  TableRow,
  Versions,
} from '@literature/simulator'

type InputRow = TableRow<'actor_inputs'>
type PublicRow = TableRow<'public_events'>
type SeatRow = TableRow<'seat_events'>
export type BuildInput = (
  input: InputRow,
  publicEvents: readonly PublicRow[],
  seatEvents: readonly SeatRow[],
) => unknown

const SALT = 'evaluation'
const CARDS: readonly string[] = canonicalCardIds()
const CATALOG = new Set(CARDS)
const setOf = (card: string) => Math.floor(CARDS.indexOf(card) / 6)

export interface Game {
  readonly replay: ReplayRow
  readonly tables: DerivedTables
}

export function sampleGames(
  masterSeed: string,
  config: GenerationConfig,
  versions: Versions,
  gameIndices: readonly number[] = Array.from(
    { length: config.games },
    (_, index) => index,
  ),
): Game[] {
  return gameIndices.map((gameIndex) => {
    const { replay } = playGame({ masterSeed, config, gameIndex, versions })
    return { replay, tables: deriveTables(replay, SALT) }
  })
}

/** Every field an actor input may contain, at any depth. */
const ALLOWED_FIELDS = new Set([
  ...['difficulty', 'remainingMs', 'ownHand', 'legalActions', 'table'],
  ...['history', 'privateHistory', 'phase', 'cardCounts', 'scores'],
  ...['awardedSets', 'latestRequest', 'own', 'opponent', 'eventsAgo', 'msAgo'],
  ...['event', 'cardCountChanges', 'kind', 'cardId', 'cards', 'setId'],
  ...['eligibleSetIds', 'fixedSelfCards', 'outcome', 'mode', 'method'],
  ...['purpose', 'round', 'votes', 'remainingQuestionMs', 'canVote'],
  ...['canStartDeclaration', 'canVolunteer', 'seat', 'activeSeat'],
  ...['requester', 'target', 'declarer', 'outgoingSeat', 'teammate'],
  ...['selectedSeat', 'candidate', 'owner', 'ownBallot', 'candidates'],
  ...['eligibleTeammates', 'ownerOptions', 'volunteers', 'winningTeam'],
  ...['votingTeam', 'remainingTeam', 'lastDeclaration', 'tally', 'requests'],
  ...['choices', 'assignments'],
])
const ALLOWED_TEXT = new Set([
  ...['own', 'opponent', 'success', 'failure', 'correct', 'incorrect'],
  ...['assignment_timeout', 'normal', 'endgame', 'choice', 'random'],
  ...['majority', 'turn', 'game_started', 'request_resolved', 'volunteered'],
  ...['ballot_counted', 'selection_opened', 'selection_cancelled'],
  ...['set_locked', 'assignment_started', 'declaration_result'],
  ...['teammate_selected', 'vote_result', 'voting_status', 'initial_hand'],
  ...['own_ballot', 'own_declaration', 'question', 'set_selection'],
  ...['assignment', 'teammate_selection', 'turn_vote', 'endgame_idle'],
  ...['endgame_vote', 'voting'],
])

/** Names, IDs and seeds cannot pass: only listed fields and words can. */
export function allowlistFailures(input: unknown): string[] {
  const failures = new Set<string>()
  const visit = (value: unknown): void => {
    if (typeof value === 'string') {
      if (!ALLOWED_TEXT.has(value) && !CATALOG.has(value)) {
        failures.add('text outside the allowlist')
      }
    } else if (Array.isArray(value)) value.forEach(visit)
    else if (typeof value === 'object' && value !== null) {
      for (const [field, content] of Object.entries(value)) {
        if (!ALLOWED_FIELDS.has(field)) failures.add(`field ${field}`)
        visit(content)
      }
    }
  }
  visit(input)
  return [...failures]
}

/** Checks the stored actor rows of one game. */
export function rowFailures(game: Game, masterSeed: string): string[] {
  const { public_events, seat_events, actor_inputs, behavior, labels } =
    game.tables
  const failures = new Set<string>()
  const actorTables = { public_events, seat_events, actor_inputs }
  for (const [table, rows] of Object.entries(actorTables)) {
    for (const row of rows) {
      try {
        TABLES[table as keyof typeof actorTables].check(row, table)
      } catch (error) {
        failures.add((error as Error).message)
      }
    }
    const text = canonicalJson(rows)
    for (let at = 0; at + 16 <= masterSeed.length; at += 1) {
      if (text.includes(masterSeed.slice(at, at + 16))) {
        failures.add(`${table}: contains part of the master seed`)
      }
    }
  }

  // A counted ballot must be one that the public tally showed.
  public_events.forEach((row, index) => {
    if (row.eventIndex !== index) failures.add('events are not consecutive')
    if (index > 0 && row.atMs < public_events[index - 1].atMs) {
      failures.add('events go back in time')
    }
    if (row.event.kind !== 'ballot_counted') return
    const { candidateId } = row.event
    const votes = ({ view }: PublicRow) =>
      'tally' in view.phase
        ? (view.phase.tally.find((entry) => entry.candidateId === candidateId)
            ?.votes ?? 0)
        : 0
    const before = public_events[index - 1]
    if (
      row.view.phase.phaseId !== before.view.phase.phaseId ||
      votes(row) !== votes(before) + 1
    ) {
      failures.add('a ballot event has no public tally change')
    }
  })

  // Each decision must see exactly the events before its own result.
  if (
    behavior.length !== actor_inputs.length ||
    labels.length !== actor_inputs.length
  ) {
    failures.add('tables cover different decisions')
  } else {
    actor_inputs.forEach((row, index) => {
      if (
        behavior[index].decisionId !== row.decisionId ||
        labels[index].decisionId !== row.decisionId ||
        behavior[index].seatId !== row.seatId
      ) {
        failures.add('decision rows do not line up')
      }
      if (behavior[index].resultEventIndex !== row.eventCursor + 1) {
        failures.add('the event cursor is not just before the action')
      }
    })
  }

  // Private events must be the seat's own actions.
  const ballots = new Set(
    behavior
      .filter((row) => row.action.type === 'CAST_VOTE')
      .map((row) => `${row.seatId}/${row.resultEventIndex}`),
  )
  const declarations = new Set(
    behavior
      .filter((row) => row.action.type === 'SUBMIT_DECLARATION')
      .map((row) => `${row.seatId}/${row.resultEventIndex}`),
  )
  for (const row of seat_events) {
    const key = `${row.seatId}/${row.afterEventIndex}`
    if (
      (row.event.kind === 'own_ballot' && !ballots.has(key)) ||
      (row.event.kind === 'own_declaration' && !declarations.has(key)) ||
      (row.event.kind === 'initial_hand' && row.seatEventIndex !== 0)
    ) {
      failures.add('a private event belongs to another seat')
    }
  }
  return [...failures]
}

/**
 * Follows cards from the initial hands through public events alone, and
 * compares the result with every recorded hand and ownership label.
 */
export function reconstructionFailures({ tables }: Game): string[] {
  const failures = new Set<string>()
  const owners = new Map<string, string>()
  for (const { event, seatId } of tables.seat_events) {
    if (event.kind !== 'initial_hand') continue
    for (const card of event.cards) owners.set(card, seatId)
  }
  if (owners.size !== 54) failures.add('initial hands are incomplete')
  let next = 0
  for (const { eventIndex, event, view } of tables.public_events) {
    if (event.kind === 'request_resolved' && event.outcome === 'success') {
      if (owners.get(event.cardId) !== event.targetId) {
        failures.add('a card moved from a seat that did not hold it')
      }
      owners.set(event.cardId, event.requesterId)
    }
    for (const { setId } of view.awardedSets) {
      for (const card of CARDS)
        if (setOf(card) === setId - 1) owners.delete(card)
    }
    const held = (seatId: string) =>
      CARDS.filter((card) => owners.get(card) === seatId)
    SEAT_IDS.forEach((seatId, seat) => {
      if (held(seatId).length !== view.cardCounts[seat]) {
        failures.add('card counts differ')
      }
    })
    const input = tables.actor_inputs[next]
    if (input?.eventCursor !== eventIndex) continue
    const label = tables.labels[next]
    next += 1
    if (held(input.seatId).join() !== [...input.ownHand].sort(byCard).join()) {
      failures.add('a recorded hand differs')
    }
    CARDS.forEach((card, index) => {
      const owner = owners.get(card)
      const seat = owner ? SEAT_IDS.indexOf(owner as never) : null
      if (label.owners[index] !== seat) failures.add('an owner label differs')
      const hidden = seat !== null && owner !== input.seatId
      if (label.unknownMask[index] !== hidden) failures.add('a mask differs')
    })
  }
  if (next !== tables.actor_inputs.length) failures.add('decisions left over')
  return [...failures]
}
const byCard = (a: string, b: string) => CARDS.indexOf(a) - CARDS.indexOf(b)

export function buildAt(build: BuildInput, tables: DerivedTables, at: number) {
  return canonicalJson(
    build(tables.actor_inputs[at], tables.public_events, tables.seat_events),
  )
}

function cutAfter(replay: ReplayRow, steps: number): ReplayRow {
  return {
    ...replay,
    steps: replay.steps.slice(0, steps),
    termination: 'truncated',
    truncation: { reason: 'transition_limit', transitions: steps },
  }
}

/** A game that stops right after a decision must give the same input. */
export function futureFailures(
  { replay, tables }: Game,
  at: number,
  build: BuildInput = buildActorInput,
): string[] {
  const cursor = tables.actor_inputs[at].eventCursor
  const cut = deriveTables(cutAfter(replay, cursor + 1), SALT)
  // The decision's own result is removed too.
  const past = {
    ...cut,
    public_events: cut.public_events.filter((row) => row.eventIndex <= cursor),
    seat_events: cut.seat_events.filter((row) => row.afterEventIndex <= cursor),
  }
  return buildAt(build, past, at) === buildAt(build, tables, at)
    ? []
    : ['the input depends on later events']
}

/** Metadata may change only the restricted tables. */
export function metadataFailures(
  { replay, tables }: Game,
  derive: typeof deriveTables = deriveTables,
): string[] {
  const changed = derive(
    {
      ...replay,
      seeds: { ...replay.seeds, corpus: 'other', dealIndex: 7, gameIndex: 9 },
      dealGroupId: 'f'.repeat(32),
      provenance: 'scripted',
      tags: ['trap'],
      roster: replay.roster.map((seat) => ({
        ...seat,
        policyId: 'other/9',
        informationRegime: 'privileged',
      })),
      steps: replay.steps.map((step) => ({ ...step, actionProbability: null })),
    },
    'another salt',
  )
  return (['public_events', 'seat_events', 'actor_inputs'] as const)
    .filter(
      (table) => canonicalJson(changed[table]) !== canonicalJson(tables[table]),
    )
    .map((table) => `${table} depends on restricted metadata`)
}

/** The content of a forgotten event must not affect the input. */
export function forgettingFailures(
  { tables }: Game,
  at: number,
  build: BuildInput = buildActorInput,
): string[] {
  const row = tables.actor_inputs[at]
  const forgotten = Math.floor(row.eventCursor / 2)
  if (row.eventCursor < 2) return []
  const retainedEvents = Array.from(
    { length: row.eventCursor + 1 },
    (_, index) => index,
  ).filter((index) => index !== forgotten)
  const input = { ...row, retainedEvents }
  // Another event's content is put in the forgotten position.
  const events = tables.public_events.map((entry, index) =>
    index === forgotten
      ? {
          ...entry,
          event: { kind: 'volunteered', playerId: row.seatId } as const,
          cardCountChanges: [-1, -1, -1, -1, -1, -1],
          view: tables.public_events[0].view,
        }
      : entry,
  )
  return canonicalJson(build(input, events, tables.seat_events)) ===
    canonicalJson(build(input, tables.public_events, tables.seat_events))
    ? []
    : ['the input depends on a forgotten event']
}

/** Random words that make the engine deal these hands. */
export function wordsForDeal(
  hands: readonly (readonly string[])[],
  starter: number,
): number[] {
  const target = Array<string>(54)
  hands.forEach((hand, seat) =>
    hand.forEach((card, round) => (target[round * 6 + seat] = card)),
  )
  const deck = CARDS.slice()
  const words: number[] = []
  for (let index = 53; index >= 1; index -= 1) {
    const from = deck.indexOf(target[index])
    words.push(from)
    ;[deck[index], deck[from]] = [deck[from], deck[index]]
  }
  return [...words, starter]
}

/** What the engine shows a seat after each step, or null if a step fails. */
function* observationsOf(
  replay: ReplayRow,
  seatId: string,
  steps: number,
): Generator<string | null> {
  const started = initializeGame(
    { gameId: replay.gameId, seats: replay.init.seats },
    { nowMs: replay.init.startTimeMs, randomWords: replay.init.randomWords },
  )
  if (!started.ok) return yield null
  let state: GameState = started.state
  const see = (nowMs: number) =>
    canonicalJson(getPlayerObservation(state, seatId, nowMs))
  yield see(replay.init.startTimeMs)
  for (const step of replay.steps.slice(0, steps)) {
    const result = applyAction(state, step.command, {
      nowMs: step.nowMs,
      randomWords: step.randomWords,
    })
    if (!result.ok) return yield null
    state = result.state
    yield see(step.nowMs)
  }
}

/**
 * Swaps two cards between two other seats in the deal. When the engine shows
 * the acting seat the same thing at every step, the seat cannot tell the two
 * games apart, so its input must have the same bytes. Other swaps do not count.
 */
export function hiddenSwap(
  { replay, tables }: Game,
  at: number,
  pick: (bound: number) => number,
  build: BuildInput = buildActorInput,
): 'diverged' | 'same' | 'leak' {
  const row = tables.actor_inputs[at]
  const seat = SEAT_IDS.indexOf(row.seatId)
  const hands = tables.seat_events.flatMap(({ event }) =>
    event.kind === 'initial_hand' ? [[...event.cards] as string[]] : [],
  )
  const others = [0, 1, 2, 3, 4, 5].filter((index) => index !== seat)
  const [first] = others.splice(pick(others.length), 1)
  const second = others[pick(others.length)]
  const a = pick(9)
  const b = pick(9)
  ;[hands[first][a], hands[second][b]] = [hands[second][b], hands[first][a]]
  const starter = tables.public_events[0].event
  if (starter.kind !== 'game_started') throw new Error('no starting seat')

  const steps = row.eventCursor
  const swapped: ReplayRow = {
    ...replay,
    init: {
      ...replay.init,
      randomWords: wordsForDeal(
        hands,
        SEAT_IDS.indexOf(starter.activePlayerId),
      ),
    },
  }
  // Stops at the first difference, which usually comes early.
  const original = observationsOf(replay, row.seatId, steps)
  for (const seen of observationsOf(swapped, row.seatId, steps)) {
    if (seen === null || seen !== original.next().value) return 'diverged'
  }

  // The decision itself must also be possible to reach the same row.
  let other: DerivedTables
  try {
    other = deriveTables(cutAfter(swapped, steps + 1), SALT)
  } catch {
    return 'diverged'
  }
  if (
    canonicalJson(other.labels[at].owners) ===
    canonicalJson(tables.labels[at].owners)
  ) {
    // Both cards are resolved already, so nothing hidden differs now.
    return 'diverged'
  }
  return canonicalJson(other.actor_inputs[at]) === canonicalJson(row) &&
    buildAt(build, other, at) === buildAt(build, tables, at)
    ? 'same'
    : 'leak'
}

/** Renames seats by turning the table. The seat's own view must not change. */
export function rotationFailures(
  { tables }: Game,
  at: number,
  turn: number,
): string[] {
  const swapTeams = turn % 2 === 1
  const names = new Map<string, string>(
    SEAT_IDS.map((seatId, seat) => [seatId, SEAT_IDS[(seat + turn) % 6]]),
  )
  const PER_SEAT = new Set(['cardCounts', 'cardCountChanges'])
  const rotate = (value: unknown, field = ''): unknown => {
    if (typeof value === 'string') {
      if (swapTeams && (value === 'A' || value === 'B')) {
        return value === 'A' ? 'B' : 'A'
      }
      return names.get(value) ?? value
    }
    if (Array.isArray(value)) {
      const list = value.map((entry) => rotate(entry))
      return PER_SEAT.has(field)
        ? list.map((_, seat) => list[(seat - turn + 6) % 6])
        : list
    }
    if (typeof value !== 'object' || value === null) return value
    return Object.fromEntries(
      Object.entries(value).map(([key, content]) => [
        swapTeams && field === 'scores' ? (key === 'A' ? 'B' : 'A') : key,
        rotate(content, key),
      ]),
    )
  }
  const rotated = rotate(tables) as DerivedTables
  return buildAt(buildActorInput, rotated, at) ===
    buildAt(buildActorInput, tables, at)
    ? []
    : ['the input depends on the absolute seat']
}

/** Without an accepted swap the test proved nothing. */
const NO_SWAPS = 'no hidden-card swap was accepted'

export interface IsolationReport {
  readonly games: number
  readonly decisions: number
  readonly probed: number
  readonly swapsTried: number
  readonly swapsAccepted: number
  /** Accepted swaps per phase of the decision. */
  readonly acceptedByPhase: Readonly<Record<string, number>>
  readonly failures: string[]
}

/** Runs every check. The costly ones run on evenly spaced decisions. */
export function auditGames(
  games: readonly Game[],
  masterSeed: string,
  probesPerGame: number,
  build: BuildInput = buildActorInput,
): IsolationReport {
  const failures = new Set<string>()
  const acceptedByPhase: Record<string, number> = {}
  let decisions = 0
  let probed = 0
  let swapsTried = 0
  let swapsAccepted = 0
  for (const game of games) {
    const { tables, replay } = game
    const add = (found: readonly string[]) =>
      found.forEach((text) => failures.add(text))
    add(rowFailures(game, masterSeed))
    add(reconstructionFailures(game))
    add(metadataFailures(game))
    const total = tables.actor_inputs.length
    decisions += total
    for (let at = 0; at < total; at += 1) {
      add(
        allowlistFailures(
          build(
            tables.actor_inputs[at],
            tables.public_events,
            tables.seat_events,
          ),
        ),
      )
    }
    const { int } = createStream({
      masterSeed,
      corpus: 'isolation',
      scope: 'game',
      index: replay.seeds.gameIndex,
      stream: 'policy',
    }).source(0)
    for (let probe = 0; probe < probesPerGame; probe += 1) {
      const at = Math.floor(((probe + 0.5) * total) / probesPerGame)
      probed += 1
      add(futureFailures(game, at, build))
      add(forgettingFailures(game, at, build))
      add(rotationFailures(game, at, 1 + int(5)))
      // Later decisions rule out more swaps, so several are tried.
      for (let attempt = 0; attempt < 12; attempt += 1) {
        swapsTried += 1
        const result = hiddenSwap(game, at, int, build)
        if (result === 'leak') failures.add('the input depends on hidden cards')
        if (result !== 'diverged') {
          swapsAccepted += 1
          const { kind } = tables.actor_inputs[at].legalActions
          acceptedByPhase[kind] = (acceptedByPhase[kind] ?? 0) + 1
        }
      }
    }
  }
  if (swapsAccepted === 0) failures.add(NO_SWAPS)
  return {
    games: games.length,
    decisions,
    probed,
    swapsTried,
    swapsAccepted,
    acceptedByPhase,
    failures: [...failures],
  }
}

export function mergeReports(
  reports: readonly IsolationReport[],
): IsolationReport {
  const sum = (pick: (report: IsolationReport) => number) =>
    reports.reduce((total, report) => total + pick(report), 0)
  const acceptedByPhase: Record<string, number> = {}
  for (const report of reports) {
    for (const [phase, count] of Object.entries(report.acceptedByPhase)) {
      acceptedByPhase[phase] = (acceptedByPhase[phase] ?? 0) + count
    }
  }
  const swapsAccepted = sum((report) => report.swapsAccepted)
  const failures = new Set(reports.flatMap((report) => report.failures))
  // One part may find no swap; all of them together may not.
  if (swapsAccepted > 0) failures.delete(NO_SWAPS)
  else failures.add(NO_SWAPS)
  return {
    games: sum((report) => report.games),
    decisions: sum((report) => report.decisions),
    probed: sum((report) => report.probed),
    swapsTried: sum((report) => report.swapsTried),
    swapsAccepted,
    acceptedByPhase,
    failures: [...failures],
  }
}
