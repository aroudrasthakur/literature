/**
 * Independent engine check for a candidate deal.
 *
 * Public events come from the actor's authorized memory. Other players'
 * private commands are not taken from the original game. A candidate is
 * accepted when some legal private history reproduces those public events.
 * Finding one such history proves feasibility only.
 */
import {
  applyAction,
  getCurrentDeadline,
  getPlayerObservation,
  getPublicState,
  initializeGame,
} from '@literature/game-engine'
import type {
  Command,
  GameState,
  PlayerAction,
  SystemAction,
} from '@literature/game-engine'
import type { CardId, PlayerId, SetId } from '@literature/game-engine/client'
import type { PolicyMemory } from '../agents/types.ts'
import { canonicalJson } from '../record/canonical.ts'
import { projectPrivate, projectPublic } from '../record/project.ts'
import { SEATS } from '../runner/game.ts'
import { wordsForHands } from './deal.ts'
import type { SampledWorld } from './information.ts'

export interface VerifyResult {
  readonly ok: boolean
  readonly reason: string | null
  readonly privateHistory: 'none' | 'determined' | 'ambiguous'
}

interface PrivateStep {
  readonly alternatives: number
}

function commandOf(
  state: GameState,
  actor: Command['actor'],
  action: PlayerAction | SystemAction,
  step: number,
): Command {
  if (actor.kind === 'system') {
    return {
      actionId: `v${step}`,
      expectedPhaseId: state.phase.phaseId,
      actor,
      action: { type: 'TIMER_EXPIRED' },
    }
  }
  if (action.type === 'TIMER_EXPIRED') {
    throw new Error('Player command cannot expire a timer')
  }
  return {
    actionId: `v${step}`,
    expectedPhaseId: state.phase.phaseId,
    actor,
    action,
  }
}

function actionTime(state: GameState, timer: boolean): number {
  if (!timer) return state.lastAcceptedAtMs
  const deadline = getCurrentDeadline(state)
  if (!deadline) throw new Error('Timer action has no deadline')
  return deadline.expiresAtMs
}

function withoutClock(event: PolicyMemory['publicEvents'][number]['event']) {
  if (
    event.kind === 'selection_opened' ||
    event.kind === 'assignment_started' ||
    event.kind === 'voting_status'
  ) {
    return { ...event, expiresAtMs: 0 }
  }
  if (event.kind === 'selection_cancelled') {
    return { ...event, remainingQuestionMs: 0 }
  }
  return event
}

function matches(
  before: ReturnType<typeof getPublicState>,
  state: GameState,
  nowMs: number,
  expected: PolicyMemory['publicEvents'][number],
): boolean {
  const projected = projectPublic(before, getPublicState(state), nowMs)
  return (
    canonicalJson(withoutClock(projected.event)) ===
      canonicalJson(withoutClock(expected.event)) &&
    canonicalJson(projected.cardCountChanges) ===
      canonicalJson(expected.cardCountChanges)
  )
}

function tryAction(
  state: GameState,
  actor: Command['actor'],
  action: PlayerAction | SystemAction,
  step: number,
  words: readonly number[],
  expected: PolicyMemory['publicEvents'][number],
): {
  state: GameState
  seatId: PlayerId | null
  event: ReturnType<typeof projectPrivate>
} | null {
  const timer = action.type === 'TIMER_EXPIRED'
  const nowMs = actionTime(state, timer)
  const before = getPublicState(state)
  const command = commandOf(state, actor, action, step)
  const result = applyAction(state, command, {
    nowMs,
    randomWords: words,
  })
  if (!result.ok) return null
  if (!matches(before, result.state, nowMs, expected)) return null
  return {
    state: result.state,
    seatId: actor.kind === 'player' ? actor.playerId : null,
    event: projectPrivate(before, command),
  }
}

function votingTeam(state: GameState): readonly PlayerId[] {
  const phase = state.phase
  const team =
    phase.kind === 'turn_vote'
      ? phase.votingTeamId
      : phase.kind === 'endgame_vote'
        ? phase.remainingTeamId
        : null
  if (!team) return []
  return SEATS.filter((seat) => seat.teamId === team).map(
    (seat) => seat.playerId,
  )
}

function legalAssignments(
  state: GameState,
  declarerId: PlayerId,
  nowMs: number,
): PlayerAction[] {
  const observation = getPlayerObservation(state, declarerId, nowMs)
  if (observation.legalActions.kind !== 'assignment') return []
  const legal = observation.legalActions
  const choices = legal.choices.filter(
    (choice) => !legal.fixedSelfCards.includes(choice.cardId),
  )
  const found: PlayerAction[] = []
  const assignments: { cardId: CardId; ownerId: PlayerId }[] = []
  const walk = (offset: number) => {
    if (found.length > 800) return
    if (offset === choices.length) {
      found.push({
        type: 'SUBMIT_DECLARATION',
        assignments: [
          ...legal.fixedSelfCards.map((cardId) => ({
            cardId,
            ownerId: declarerId,
          })),
          ...assignments,
        ],
      })
      return
    }
    const choice = choices[offset]
    for (const ownerId of choice.ownerOptions) {
      assignments.push({ cardId: choice.cardId, ownerId })
      walk(offset + 1)
      assignments.pop()
    }
  }
  walk(0)
  return found
}

function actorDeclaration(
  memory: PolicyMemory,
  setId: SetId,
): PlayerAction | null {
  const found = memory.ownEvents.find(
    (entry) =>
      entry.event.kind === 'own_declaration' && entry.event.setId === setId,
  )
  if (!found || found.event.kind !== 'own_declaration') return null
  return {
    type: 'SUBMIT_DECLARATION',
    assignments: found.event.assignments,
  }
}

function actorBallot(
  memory: PolicyMemory,
  purpose: 'turn' | 'endgame',
  round: number,
): PlayerId | null {
  const found = [...memory.ownEvents]
    .reverse()
    .find(
      (entry) =>
        entry.event.kind === 'own_ballot' &&
        entry.event.purpose === purpose &&
        entry.event.round === round,
    )
  if (!found || found.event.kind !== 'own_ballot') return null
  return found.event.candidateId
}

function randomWordsFor(): number[][] {
  const words: number[][] = [[]]
  for (let word = 0; word < 16; word += 1) words.push([word])
  return words
}

export function verifyDeal(
  world: SampledWorld,
  actorId: PlayerId,
  memory: PolicyMemory,
  ownHand: readonly CardId[],
  gameId: string,
  startTimeMs: number,
): VerifyResult {
  const ordered = SEATS.map((seat) => world.hands[seat.playerId] ?? [])
  const starter = SEATS.findIndex((seat) => seat.playerId === world.starter)
  let words: number[]
  try {
    words = wordsForHands(ordered, starter)
  } catch {
    return {
      ok: false,
      reason: 'deal cannot be initialized',
      privateHistory: 'none',
    }
  }
  const started = initializeGame(
    { gameId, seats: SEATS },
    { nowMs: startTimeMs, randomWords: words },
  )
  if (!started.ok) {
    return { ok: false, reason: started.error.code, privateHistory: 'none' }
  }
  const actorHand = started.state.hands.find(
    (hand) => hand.playerId === actorId,
  )
  const initial = memory.ownEvents.find(
    (entry) => entry.event.kind === 'initial_hand',
  )
  if (
    !actorHand ||
    !initial ||
    initial.event.kind !== 'initial_hand' ||
    canonicalJson([...actorHand.cards].sort()) !==
      canonicalJson([...initial.event.cards].sort())
  ) {
    return {
      ok: false,
      reason: 'actor initial hand mismatch',
      privateHistory: 'none',
    }
  }
  const first = projectPublic(null, getPublicState(started.state), startTimeMs)
  if (
    canonicalJson(first.event) !== canonicalJson(memory.publicEvents[0]?.event)
  ) {
    return {
      ok: false,
      reason: 'public start mismatch',
      privateHistory: 'none',
    }
  }

  let state = started.state
  const privateSteps: PrivateStep[] = []
  for (let index = 1; index < memory.publicEvents.length; index += 1) {
    const expected = memory.publicEvents[index]
    const advanced = advance(state, expected, memory, actorId, index)
    if (!advanced) {
      return {
        ok: false,
        reason: `no feasible history for public event ${index}`,
        privateHistory: 'none',
      }
    }
    state = advanced.state
    if (advanced.alternatives > 0) {
      privateSteps.push({ alternatives: advanced.alternatives })
    }
  }

  const observation = getPlayerObservation(
    state,
    actorId,
    state.lastAcceptedAtMs,
  )
  if (
    canonicalJson([...observation.ownHand].sort()) !==
    canonicalJson([...ownHand].sort())
  ) {
    return { ok: false, reason: 'actor hand mismatch', privateHistory: 'none' }
  }

  const sawPrivate = privateSteps.length > 0
  const ambiguous = privateSteps.some((step) => step.alternatives > 1)
  return {
    ok: true,
    reason: null,
    privateHistory: !sawPrivate
      ? 'none'
      : ambiguous
        ? 'ambiguous'
        : 'determined',
  }
}

export interface AuthorizedReplay {
  readonly ok: boolean
  readonly reason: string | null
  readonly state: GameState | null
  readonly privateHistory: VerifyResult['privateHistory']
  readonly ownEvents: Readonly<
    Record<string, PolicyMemory['ownEvents'][number][]>
  >
}

/** Replay a feasible public history. Unique private events are recorded. Ambiguous ones are not. */
export function replayAuthorized(
  world: SampledWorld,
  actorId: PlayerId,
  memory: PolicyMemory,
  ownHand: readonly CardId[],
  gameId: string,
  startTimeMs: number,
): AuthorizedReplay {
  const checked = verifyDeal(
    world,
    actorId,
    memory,
    ownHand,
    gameId,
    startTimeMs,
  )
  if (!checked.ok) {
    return {
      ok: false,
      reason: checked.reason,
      state: null,
      privateHistory: checked.privateHistory,
      ownEvents: {},
    }
  }
  const ordered = SEATS.map((seat) => world.hands[seat.playerId] ?? [])
  const starter = SEATS.findIndex((seat) => seat.playerId === world.starter)
  const started = initializeGame(
    { gameId, seats: SEATS },
    { nowMs: startTimeMs, randomWords: wordsForHands(ordered, starter) },
  )
  if (!started.ok) {
    return {
      ok: false,
      reason: started.error.code,
      state: null,
      privateHistory: 'none',
      ownEvents: {},
    }
  }
  const ownEvents: Record<string, PolicyMemory['ownEvents'][number][]> = {}
  for (const seat of SEATS) {
    ownEvents[seat.playerId] = [
      {
        afterEventIndex: 0,
        event: {
          kind: 'initial_hand',
          cards: world.hands[seat.playerId] ?? [],
        },
      },
    ]
  }
  let state = started.state
  let ambiguous = false
  let sawPrivate = false
  for (let index = 1; index < memory.publicEvents.length; index += 1) {
    const advanced = advance(
      state,
      memory.publicEvents[index],
      memory,
      actorId,
      index,
    )
    if (!advanced) {
      return {
        ok: false,
        reason: `no feasible history for public event ${index}`,
        state: null,
        privateHistory: 'none',
        ownEvents: {},
      }
    }
    state = advanced.state
    if (advanced.alternatives > 0) sawPrivate = true
    if (advanced.alternatives > 1) ambiguous = true
    if (
      advanced.alternatives === 1 &&
      advanced.seatId &&
      advanced.event &&
      advanced.seatId !== actorId
    ) {
      ownEvents[advanced.seatId].push({
        afterEventIndex: state.revision,
        event: advanced.event,
      })
    }
  }
  if (actorId in ownEvents) {
    ownEvents[actorId] = memory.ownEvents.map((entry) => ({ ...entry }))
  }
  return {
    ok: true,
    reason: null,
    state,
    privateHistory: !sawPrivate
      ? 'none'
      : ambiguous
        ? 'ambiguous'
        : 'determined',
    ownEvents,
  }
}

function advance(
  state: GameState,
  expected: PolicyMemory['publicEvents'][number],
  memory: PolicyMemory,
  actorId: PlayerId,
  step: number,
): {
  state: GameState
  alternatives: number
  seatId: PlayerId | null
  event: ReturnType<typeof projectPrivate>
} | null {
  const event = expected.event
  const phase = state.phase
  const candidates: {
    actor: Command['actor']
    action: PlayerAction | SystemAction
    words: readonly number[]
  }[] = []

  if (event.kind === 'request_resolved' && phase.kind === 'question') {
    candidates.push({
      actor: { kind: 'player', playerId: event.requesterId },
      action: {
        type: 'REQUEST_CARD',
        cardId: event.cardId,
        targetId: event.targetId,
      },
      words: [],
    })
  } else if (event.kind === 'selection_opened' && phase.kind === 'question') {
    candidates.push({
      actor: { kind: 'player', playerId: event.declarerId },
      action: { type: 'START_DECLARATION' },
      words: [],
    })
  } else if (event.kind === 'selection_cancelled') {
    candidates.push({
      actor: { kind: 'system' },
      action: { type: 'TIMER_EXPIRED' },
      words: [],
    })
  } else if (
    event.kind === 'assignment_started' &&
    phase.kind === 'set_selection'
  ) {
    candidates.push({
      actor: { kind: 'player', playerId: event.declarerId },
      action: { type: 'SELECT_SET', setId: event.setId },
      words: [],
    })
  } else if (
    event.kind === 'declaration_result' &&
    phase.kind === 'assignment'
  ) {
    return advanceDeclaration(state, expected, event, memory, actorId, step)
  } else if (event.kind === 'ballot_counted') {
    const purpose = phase.kind === 'endgame_vote' ? 'endgame' : 'turn'
    const round =
      phase.kind === 'turn_vote' || phase.kind === 'endgame_vote'
        ? phase.vote.round
        : 0
    for (const voter of votingTeam(state)) {
      if (
        (phase.kind === 'turn_vote' || phase.kind === 'endgame_vote') &&
        phase.vote.ballots.some((ballot) => ballot.voterId === voter)
      ) {
        continue
      }
      if (voter === actorId) {
        const ballot = actorBallot(memory, purpose, round)
        if (ballot !== event.candidateId) continue
      }
      candidates.push({
        actor: { kind: 'player', playerId: voter },
        action: { type: 'CAST_VOTE', candidateId: event.candidateId },
        words: [],
      })
    }
  } else if (event.kind === 'volunteered' && phase.kind === 'endgame_vote') {
    candidates.push({
      actor: { kind: 'player', playerId: event.playerId },
      action: { type: 'VOLUNTEER' },
      words: [],
    })
  } else if (event.kind === 'set_locked' && phase.kind === 'endgame_idle') {
    for (const seat of SEATS) {
      if (seat.teamId !== phase.remainingTeamId) continue
      candidates.push({
        actor: { kind: 'player', playerId: seat.playerId },
        action: { type: 'INITIATE_ENDGAME_VOTE', setId: event.setId },
        words: [],
      })
    }
    candidates.push({
      actor: { kind: 'system' },
      action: { type: 'TIMER_EXPIRED' },
      words: [],
    })
  } else if (
    event.kind === 'teammate_selected' &&
    phase.kind === 'teammate_selection'
  ) {
    if (event.method === 'choice') {
      candidates.push({
        actor: { kind: 'player', playerId: phase.outgoingPlayerId },
        action: { type: 'SELECT_TEAMMATE', teammateId: event.teammateId },
        words: [],
      })
    } else {
      for (const words of randomWordsFor()) {
        candidates.push({
          actor: { kind: 'system' },
          action: { type: 'TIMER_EXPIRED' },
          words,
        })
      }
    }
  } else if (event.kind === 'vote_result') {
    for (const words of event.method === 'random' ? randomWordsFor() : [[]]) {
      candidates.push({
        actor: { kind: 'system' },
        action: { type: 'TIMER_EXPIRED' },
        words,
      })
    }
    if (event.method === 'majority') {
      for (const voter of votingTeam(state)) {
        candidates.push({
          actor: { kind: 'player', playerId: voter },
          action: { type: 'CAST_VOTE', candidateId: event.selectedPlayerId },
          words: [],
        })
      }
    }
  } else if (event.kind === 'voting_status') {
    candidates.push({
      actor: { kind: 'system' },
      action: { type: 'TIMER_EXPIRED' },
      words: [],
    })
    if (phase.kind === 'question') {
      candidates.push({
        actor: { kind: 'system' },
        action: { type: 'TIMER_EXPIRED' },
        words: [],
      })
    }
  } else if (event.kind === 'game_finished' && event.lastDeclaration) {
    return advanceDeclaration(
      state,
      expected,
      event.lastDeclaration,
      memory,
      actorId,
      step,
    )
  }

  const successes = []
  for (const candidate of candidates) {
    const next = tryAction(
      state,
      candidate.actor,
      candidate.action,
      step,
      candidate.words,
      expected,
    )
    if (next) successes.push(next)
  }
  if (successes.length === 0) return null
  const privateCommand =
    event.kind === 'ballot_counted' ||
    (event.kind === 'declaration_result' &&
      event.outcome !== 'assignment_timeout')
  return {
    state: successes[0].state,
    alternatives: privateCommand ? successes.length : 0,
    seatId: successes[0].seatId,
    event: privateCommand && successes.length === 1 ? successes[0].event : null,
  }
}

function advanceDeclaration(
  state: GameState,
  expected: PolicyMemory['publicEvents'][number],
  declaration: {
    readonly declarerId: PlayerId
    readonly setId: SetId
    readonly outcome: 'correct' | 'incorrect' | 'assignment_timeout'
  },
  memory: PolicyMemory,
  actorId: PlayerId,
  step: number,
): {
  state: GameState
  alternatives: number
  seatId: PlayerId | null
  event: ReturnType<typeof projectPrivate>
} | null {
  if (state.phase.kind !== 'assignment') return null
  const candidates: {
    actor: Command['actor']
    action: PlayerAction | SystemAction
    words: readonly number[]
  }[] = []
  if (declaration.outcome === 'assignment_timeout') {
    candidates.push({
      actor: { kind: 'system' },
      action: { type: 'TIMER_EXPIRED' },
      words: [],
    })
  } else if (declaration.declarerId === actorId) {
    const action = actorDeclaration(memory, declaration.setId)
    if (!action) return null
    candidates.push({
      actor: { kind: 'player', playerId: actorId },
      action,
      words: [],
    })
  } else {
    for (const action of legalAssignments(
      state,
      declaration.declarerId,
      state.lastAcceptedAtMs,
    )) {
      candidates.push({
        actor: { kind: 'player', playerId: declaration.declarerId },
        action,
        words: [],
      })
    }
  }
  const successes = []
  for (const candidate of candidates) {
    const next = tryAction(
      state,
      candidate.actor,
      candidate.action,
      step,
      candidate.words,
      expected,
    )
    if (next) successes.push(next)
  }
  if (successes.length === 0) return null
  const unique =
    declaration.outcome !== 'assignment_timeout' && successes.length === 1
  return {
    state: successes[0].state,
    alternatives:
      declaration.outcome === 'assignment_timeout' ? 0 : successes.length,
    seatId: successes[0].seatId,
    event: unique ? successes[0].event : null,
  }
}
