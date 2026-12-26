import {
  applyAction,
  canonicalCardIds,
  initializeGame,
  validateInvariants,
  type GameState,
} from '@literature/game-engine'
import type { CaseOutcome, Scenario } from '../types.ts'
import { evaluateAssertions } from './assertions.ts'
import { commandFromStep } from './commands.ts'
import { resolveFixture } from './states.ts'

function loadState(scenario: Scenario): {
  state: GameState | null
  error?: string
} {
  if (scenario.setup.kind === 'catalog') return { state: null }
  if (scenario.setup.kind === 'fixture') {
    const state = resolveFixture(scenario.setup.fixtureRef)
    if (validateInvariants(state).length > 0) {
      return { state, error: 'fixture invariants failed' }
    }
    return { state }
  }
  if (scenario.setup.kind === 'inline-state') {
    if (
      scenario.setup.requireInvariants &&
      validateInvariants(scenario.setup.state).length > 0
    ) {
      return {
        state: scenario.setup.state,
        error: 'inline state invariants failed',
      }
    }
    return { state: scenario.setup.state }
  }
  const init = initializeGame(
    { gameId: scenario.setup.gameId, seats: scenario.setup.seats },
    {
      nowMs: scenario.setup.nowMs,
      randomWords: scenario.setup.randomWords,
    },
  )
  if (!init.ok) return { state: null, error: init.error.code }
  return { state: init.state }
}

export function executeScenario(scenario: Scenario): CaseOutcome {
  const started = Date.now()
  try {
    if (
      (scenario.setup.kind === 'initialize' ||
        scenario.setup.kind === 'catalog') &&
      scenario.steps.length === 0
    ) {
      if (scenario.setup.kind === 'catalog') {
        const cards = canonicalCardIds()
        const passed = cards.length === 54 && new Set(cards).size === 54
        return {
          id: scenario.id,
          category: scenario.category,
          status: passed ? 'passed' : 'failed',
          durationMs: Date.now() - started,
          expected: { uniqueCards: 54 },
          actual: { uniqueCards: new Set(cards).size, length: cards.length },
        }
      }
      const loaded = loadState(scenario)
      const passed = loaded.state !== null && !loaded.error
      return {
        id: scenario.id,
        category: scenario.category,
        status: passed ? 'passed' : 'failed',
        durationMs: Date.now() - started,
        message: loaded.error,
      }
    }
    if (
      scenario.setup.kind === 'initialize' &&
      scenario.steps[0]?.expected.accepted === false &&
      scenario.steps.length === 1 &&
      !scenario.steps[0].command &&
      !scenario.steps[0].action
    ) {
      const init = initializeGame(
        { gameId: scenario.setup.gameId, seats: scenario.setup.seats },
        {
          nowMs: scenario.setup.nowMs,
          randomWords: scenario.setup.randomWords,
        },
      )
      const expected = scenario.steps[0].expected
      const ok =
        !init.ok &&
        (!expected.errorCode || init.error.code === expected.errorCode)
      return {
        id: scenario.id,
        category: scenario.category,
        status: ok ? 'passed' : 'failed',
        durationMs: Date.now() - started,
        expected,
        actual: init.ok ? 'accepted' : init.error.code,
      }
    }

    const loaded = loadState(scenario)
    if (scenario.setup.kind === 'initialize' && !loaded.state) {
      const expected = scenario.steps[0]?.expected
      const ok = expected ? expected.accepted === false : false
      return {
        id: scenario.id,
        category: scenario.category,
        status: ok ? 'passed' : 'failed',
        durationMs: Date.now() - started,
        actual: loaded.error,
      }
    }
    if (!loaded.state) {
      return {
        id: scenario.id,
        category: scenario.category,
        status: 'failed',
        durationMs: Date.now() - started,
        message: loaded.error ?? 'unable to construct initial state',
      }
    }

    let state = loaded.state
    for (const [index, step] of scenario.steps.entries()) {
      const previous = state
      const before = JSON.stringify(state)
      const command = commandFromStep(state, step, index)
      const setupTape =
        scenario.setup.kind === 'catalog'
          ? []
          : (scenario.setup.randomWords ?? [])
      const result = applyAction(state, command, {
        nowMs: step.nowMs,
        randomWords: step.randomWords ?? setupTape,
      })
      if (step.expected.accepted) {
        if (!result.ok) {
          return {
            id: scenario.id,
            category: scenario.category,
            status: 'failed',
            durationMs: Date.now() - started,
            expected: step.expected,
            actual: result.error.code,
            message: `step ${index} rejected`,
          }
        }
        if (JSON.stringify(previous) !== before) {
          return {
            id: scenario.id,
            category: scenario.category,
            status: 'failed',
            durationMs: Date.now() - started,
            message: 'engine mutated previous state',
          }
        }
        const assertionErrors = evaluateAssertions(
          result.state,
          previous,
          step.expected.assertions ?? [],
          step.nowMs,
        )
        if (
          step.expected.assertions?.some(
            (assertion) => assertion.type === 'randomWordsConsumed',
          )
        ) {
          const expected = step.expected.assertions.find(
            (assertion) => assertion.type === 'randomWordsConsumed',
          )
          if (
            expected &&
            expected.type === 'randomWordsConsumed' &&
            result.randomWordsConsumed !== expected.count
          ) {
            assertionErrors.push('randomWordsConsumed mismatch')
          }
        }
        if (assertionErrors.length > 0) {
          return {
            id: scenario.id,
            category: scenario.category,
            status: 'failed',
            durationMs: Date.now() - started,
            expected: step.expected.assertions,
            actual: assertionErrors,
            message: assertionErrors.join('; '),
          }
        }
        state = result.state
      } else {
        if (result.ok) {
          return {
            id: scenario.id,
            category: scenario.category,
            status: 'failed',
            durationMs: Date.now() - started,
            message: `step ${index} accepted unexpectedly`,
          }
        }
        if (
          step.expected.errorCode &&
          result.error.code !== step.expected.errorCode
        ) {
          return {
            id: scenario.id,
            category: scenario.category,
            status: 'failed',
            durationMs: Date.now() - started,
            expected: step.expected.errorCode,
            actual: result.error.code,
          }
        }
        if (JSON.stringify(state) !== before) {
          return {
            id: scenario.id,
            category: scenario.category,
            status: 'failed',
            durationMs: Date.now() - started,
            message: 'rejected command mutated state',
          }
        }
      }
    }
    return {
      id: scenario.id,
      category: scenario.category,
      status: 'passed',
      durationMs: Date.now() - started,
    }
  } catch (error) {
    return {
      id: scenario.id,
      category: scenario.category,
      status: 'failed',
      durationMs: Date.now() - started,
      classification: 'infrastructure',
      message: error instanceof Error ? error.message : String(error),
    }
  }
}
