import * as fc from 'fast-check'
import {
  applyAction,
  getCurrentDeadline,
  getLegalActions,
  getPlayerObservation,
  initializeGame,
  isGameFinished,
  validateInvariants,
  type GameState,
  type PlayerAction,
} from '@literature/game-engine'
import { playerCommand } from '../helpers/commands.ts'
import { immutabilityFailure, snapshotState } from '../helpers/immutability.ts'
import { createSeededRng, pickIndex } from '../helpers/rng.ts'
import { evalShouldStop, emitOutcome } from '../helpers/runtime.ts'
import { SEATS } from '../helpers/seats.ts'
import { resolveFixture } from '../helpers/states.ts'
import { sequentialTape } from '../helpers/tape.ts'
import type { CaseOutcome } from '../types.ts'

function actorsFor(state: GameState): string[] {
  switch (state.phase.kind) {
    case 'question':
      return [state.phase.activePlayerId]
    case 'set_selection':
    case 'assignment':
      return [state.phase.declarerId]
    case 'teammate_selection':
      return [state.phase.outgoingPlayerId]
    case 'turn_vote':
      return state.seats
        .filter(
          (seat) =>
            state.phase.kind === 'turn_vote' &&
            seat.teamId === state.phase.votingTeamId,
        )
        .map((seat) => seat.playerId)
    case 'endgame_idle':
    case 'endgame_vote':
      return state.seats
        .filter(
          (seat) =>
            (state.phase.kind === 'endgame_idle' ||
              state.phase.kind === 'endgame_vote') &&
            seat.teamId === state.phase.remainingTeamId,
        )
        .map((seat) => seat.playerId)
    case 'finished':
      return []
  }
}

function legalAction(
  state: GameState,
  playerId: string,
  nowMs: number,
  rng: () => number,
): PlayerAction | null {
  const legal = getLegalActions(state, playerId, nowMs)
  switch (legal.kind) {
    case 'question':
      if (legal.requests.length === 0) {
        return legal.canStartDeclaration ? { type: 'START_DECLARATION' } : null
      }
      if (legal.canStartDeclaration && pickIndex(rng, 4) === 0) {
        return { type: 'START_DECLARATION' }
      }
      {
        const request = legal.requests[pickIndex(rng, legal.requests.length)]
        return {
          type: 'REQUEST_CARD',
          cardId: request.cardId,
          targetId: request.targetId,
        }
      }
    case 'set_selection':
      return legal.eligibleSetIds.length === 0
        ? null
        : {
            type: 'SELECT_SET',
            setId:
              legal.eligibleSetIds[pickIndex(rng, legal.eligibleSetIds.length)],
          }
    case 'assignment':
      if (legal.choices.some((choice) => choice.ownerOptions.length === 0)) {
        return null
      }
      return {
        type: 'SUBMIT_DECLARATION',
        assignments: [
          ...legal.fixedSelfCards.map((cardId) => ({
            cardId,
            ownerId: playerId,
          })),
          ...legal.choices.map((choice) => ({
            cardId: choice.cardId,
            ownerId:
              choice.ownerOptions[pickIndex(rng, choice.ownerOptions.length)] ??
              playerId,
          })),
        ],
      }
    case 'teammate_selection':
      return legal.eligibleTeammateIds.length === 0
        ? null
        : {
            type: 'SELECT_TEAMMATE',
            teammateId:
              legal.eligibleTeammateIds[
                pickIndex(rng, legal.eligibleTeammateIds.length)
              ],
          }
    case 'endgame_idle':
      return legal.eligibleSetIds.length === 0
        ? null
        : {
            type: 'INITIATE_ENDGAME_VOTE',
            setId:
              legal.eligibleSetIds[pickIndex(rng, legal.eligibleSetIds.length)],
          }
    case 'voting':
      if (legal.canVolunteer && pickIndex(rng, 2) === 0) {
        return { type: 'VOLUNTEER' }
      }
      if (legal.canVote && legal.candidateIds.length > 0) {
        return {
          type: 'CAST_VOTE',
          candidateId:
            legal.candidateIds[pickIndex(rng, legal.candidateIds.length)] ??
            legal.candidateIds[0],
        }
      }
      return null
    case 'none':
      return null
  }
}

function observeSafe(
  state: GameState,
  playerId: string,
  nowMs: number,
): boolean {
  const observation = getPlayerObservation(state, playerId, nowMs)
  const own = new Set(
    state.hands.find((hand) => hand.playerId === playerId)?.cards ?? [],
  )
  return observation.ownHand.every((cardId) => own.has(cardId))
}

function conserved(state: GameState): boolean {
  return validateInvariants(state).length === 0
}

const PHASE_FIXTURES: Array<{
  id: string
  fixture: string
  actor: string
  illegal: PlayerAction
  timed: boolean
  expiresAtMs: number | null
}> = [
  {
    id: 'question',
    fixture: 'question-standard',
    actor: 'A1',
    illegal: { type: 'CAST_VOTE', candidateId: 'B1' },
    timed: true,
    expiresAtMs: 35_000,
  },
  {
    id: 'set_selection',
    fixture: 'selection-standard',
    actor: 'A1',
    illegal: { type: 'REQUEST_CARD', cardId: 'S:3', targetId: 'B1' },
    timed: true,
    expiresAtMs: 15_000,
  },
  {
    id: 'assignment',
    fixture: 'assignment-set1',
    actor: 'A1',
    illegal: { type: 'SELECT_SET', setId: 1 },
    timed: true,
    expiresAtMs: 65_000,
  },
  {
    id: 'teammate_selection',
    fixture: 'teammate-a1-empty',
    actor: 'A1',
    illegal: { type: 'START_DECLARATION' },
    timed: true,
    expiresAtMs: 35_000,
  },
  {
    id: 'turn_vote',
    fixture: 'turn-vote-round-1',
    actor: 'B1',
    illegal: { type: 'REQUEST_CARD', cardId: 'S:3', targetId: 'B1' },
    timed: true,
    expiresAtMs: 65_000,
  },
  {
    id: 'endgame_idle',
    fixture: 'endgame-idle-a',
    actor: 'A1',
    illegal: { type: 'REQUEST_CARD', cardId: 'S:3', targetId: 'B1' },
    timed: true,
    expiresAtMs: 35_000,
  },
  {
    id: 'endgame_vote',
    fixture: 'endgame-vote-set1',
    actor: 'A1',
    illegal: { type: 'REQUEST_CARD', cardId: 'S:3', targetId: 'B1' },
    timed: true,
    expiresAtMs: 65_000,
  },
  {
    id: 'finished',
    fixture: 'finished-5-0',
    actor: 'A1',
    illegal: { type: 'START_DECLARATION' },
    timed: false,
    expiresAtMs: null,
  },
]

function runPhaseSequences(): CaseOutcome[] {
  const outcomes: CaseOutcome[] = []
  for (const entry of PHASE_FIXTURES) {
    if (evalShouldStop()) break
    const started = Date.now()
    const state = resolveFixture(entry.fixture)
    const before = snapshotState(state)
    const rejected = applyAction(
      state,
      playerCommand(state, entry.actor, entry.illegal),
      { nowMs: 5_001, randomWords: [] },
    )
    const rejectImmutability = immutabilityFailure(state, before)
    const legal = legalAction(state, entry.actor, 5_001, createSeededRng(3))
    let progressed: boolean
    let progressDetail: unknown = null
    if (legal) {
      const accepted = applyAction(
        state,
        playerCommand(state, entry.actor, legal),
        { nowMs: 5_001, randomWords: sequentialTape(8, 11) },
      )
      const acceptImmutability = accepted.ok
        ? immutabilityFailure(state, before, accepted.state)
        : 'accepted action rejected'
      progressed =
        accepted.ok &&
        acceptImmutability === null &&
        accepted.state.revision === state.revision + 1 &&
        conserved(accepted.state) &&
        observeSafe(accepted.state, 'A1', 5_002)
      progressDetail = accepted.ok
        ? { revision: accepted.state.revision, acceptImmutability }
        : accepted.error.code
    } else if (entry.fixture === 'finished-5-0') {
      progressed = isGameFinished(state)
    } else if (!entry.timed) {
      progressed = legal !== null
    } else {
      progressed = false
    }

    let timeoutOk = true
    if (entry.timed && entry.expiresAtMs !== null) {
      const timeoutBefore = snapshotState(state)
      const timeout = applyAction(
        state,
        {
          actionId: `timeout-${entry.id}`,
          expectedPhaseId: state.phase.phaseId,
          actor: { kind: 'system' },
          action: { type: 'TIMER_EXPIRED' },
        },
        { nowMs: entry.expiresAtMs, randomWords: sequentialTape(8, 19) },
      )
      timeoutOk =
        timeout.ok &&
        immutabilityFailure(state, timeoutBefore, timeout.state) === null &&
        timeout.state.revision === state.revision + 1 &&
        conserved(timeout.state)
    }

    const ok =
      !rejected.ok && rejectImmutability === null && progressed && timeoutOk
    if (
      !emitOutcome(
        outcomes,
        {
          id: `PROP-PHASE-${entry.id}`,
          category: 'properties',
          status: ok ? 'passed' : 'failed',
          durationMs: Date.now() - started,
          expected: { immutable: true, progressed: true, timeoutOk: true },
          actual: {
            rejected: rejected.ok ? 'accepted' : rejected.error.code,
            rejectImmutability,
            progressed,
            progressDetail,
            timeoutOk,
          },
        },
        false,
      )
    ) {
      break
    }
  }
  return outcomes
}

export async function runPropertyEvaluations(
  seed: number,
  cases: number,
): Promise<CaseOutcome[]> {
  const outcomes: CaseOutcome[] = [...runPhaseSequences()]
  if (evalShouldStop()) return outcomes
  const started = Date.now()
  try {
    await fc.assert(
      fc.property(
        fc.integer({ min: 1, max: 10_000 }),
        fc.integer({ min: 4, max: 16 }),
        fc.boolean(),
        (value, length, injectIllegal) => {
          const init = initializeGame(
            { gameId: `prop-${value}`, seats: SEATS },
            { nowMs: 1_000, randomWords: sequentialTape(80, value) },
          )
          if (!init.ok) return false
          let state = init.state
          let nowMs = 1_001
          const rng = createSeededRng(value)
          if (!conserved(state)) return false
          for (let step = 0; step < length; step += 1) {
            if (isGameFinished(state)) {
              const frozen = snapshotState(state)
              const late = applyAction(
                state,
                {
                  actionId: `late-${step}`,
                  expectedPhaseId: state.phase.phaseId,
                  actor: { kind: 'player', playerId: 'A1' },
                  action: { type: 'START_DECLARATION' },
                },
                { nowMs, randomWords: [] },
              )
              return !late.ok && immutabilityFailure(state, frozen) === null
            }
            const before = snapshotState(state)
            if (injectIllegal && step % 3 === 0) {
              const rejected = applyAction(
                state,
                { nope: true },
                { nowMs, randomWords: [] },
              )
              if (rejected.ok || immutabilityFailure(state, before) !== null) {
                return false
              }
            }
            const actors = actorsFor(state)
            const actor = actors[pickIndex(rng, Math.max(actors.length, 1))]
            if (!actor) return isGameFinished(state)
            const action = legalAction(state, actor, nowMs, rng)
            if (!action) {
              const deadline = getCurrentDeadline(state)
              if (!deadline) return false
              nowMs = deadline.expiresAtMs
              const timeoutBefore = snapshotState(state)
              const timeout = applyAction(
                state,
                {
                  actionId: `t-${step}`,
                  expectedPhaseId: state.phase.phaseId,
                  actor: { kind: 'system' },
                  action: { type: 'TIMER_EXPIRED' },
                },
                { nowMs, randomWords: sequentialTape(8, value + step) },
              )
              if (
                !timeout.ok ||
                immutabilityFailure(state, timeoutBefore, timeout.state) !==
                  null ||
                timeout.state.revision !== state.revision + 1
              ) {
                return false
              }
              state = timeout.state
            } else {
              const accepted = applyAction(
                state,
                {
                  actionId: `a-${step}`,
                  expectedPhaseId: state.phase.phaseId,
                  actor: { kind: 'player', playerId: actor },
                  action,
                },
                {
                  nowMs,
                  randomWords: sequentialTape(8, value + step + 3),
                },
              )
              if (!accepted.ok) return false
              if (immutabilityFailure(state, before, accepted.state) !== null) {
                return false
              }
              if (accepted.state.revision !== state.revision + 1) return false
              state = accepted.state
              nowMs += 1
            }
            if (!conserved(state)) return false
            if (!observeSafe(state, 'A1', nowMs)) return false
          }
          return true
        },
      ),
      { seed, numRuns: cases },
    )
    emitOutcome(
      outcomes,
      {
        id: 'PROP-MULTI-STEP',
        category: 'properties',
        status: 'passed',
        durationMs: Date.now() - started,
      },
      false,
    )
  } catch (error) {
    const details = error as {
      seed?: number
      counterexample?: unknown
      counterexamplePath?: string
      numShrinks?: number
      message?: string
    }
    const propertySeed = details.seed ?? seed
    emitOutcome(
      outcomes,
      {
        id: 'PROP-MULTI-STEP',
        category: 'properties',
        status: 'failed',
        durationMs: Date.now() - started,
        classification: 'property',
        expected: 'multi-step properties hold',
        actual: {
          seed: propertySeed,
          propertyCases: cases,
          counterexample: details.counterexample ?? null,
          counterexamplePath: details.counterexamplePath ?? null,
          numShrinks: details.numShrinks ?? null,
        },
        message:
          details.message ??
          `property failed at seed ${propertySeed} path ${details.counterexamplePath ?? 'unknown'}`,
        reproduction: `npm run eval:game-engine -- --property-cases ${cases} --seed ${propertySeed} --scenario PROP-MULTI-STEP`,
      },
      false,
    )
  }
  return outcomes
}
