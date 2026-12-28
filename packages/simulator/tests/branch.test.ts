import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { canonicalJson } from '../src/record/canonical.ts'
import {
  branchGame,
  legalAlternatives,
  prefixMatches,
  restoreState,
} from '../src/scenarios/branch.ts'
import {
  initializeAuthoredDeal,
  handsFromState,
} from '../src/scenarios/deal.ts'
import { playGame, SEATS } from '../src/runner/game.ts'
import { resolveConfig } from '../src/runner/config.ts'
import { play, PLAIN, TEST_SEED, VERSIONS, walk } from './helpers.ts'

function request(
  gameIndex: number,
  overrides: Parameters<typeof resolveConfig>[0] = {},
) {
  return {
    masterSeed: TEST_SEED,
    config: resolveConfig({
      ...PLAIN,
      rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }],
      ...overrides,
    }),
    gameIndex,
    versions: VERSIONS,
  }
}

describe('branching', () => {
  it('matches the parent when the original action is replayed', () => {
    const parent = play(0, {
      rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }],
    }).replay
    const stepIndex = parent.steps.findIndex(
      (step) => step.command.actor.kind === 'player',
    )
    const action = parent.steps[stepIndex].command.action
    if (action.type === 'TIMER_EXPIRED')
      throw new Error('expected a player action')
    const child = branchGame(request(0), parent, stepIndex, action)
    assert.equal(child.game.replay.steps.length, parent.steps.length)
    assert.equal(
      child.game.summary.winner,
      play(0, {
        rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }],
      }).summary.winner,
    )
    assert.equal(child.game.replay.provenance, 'branch')
    assert.equal(child.game.replay.parent, null)
    assert.equal(child.lineage.parentGameId, parent.gameId)
    assert.equal(child.game.replay.dealGroupId, parent.dealGroupId)
    assert.ok(prefixMatches(parent, child.game.replay, parent.steps.length))
    assert.deepEqual(
      child.game.replay.steps.map((step) => step.command.action),
      parent.steps.map((step) => step.command.action),
    )
  })

  it('keeps the prefix and changes only the branched action', () => {
    const parent = play(1, {
      rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }],
    }).replay
    const stepIndex = parent.steps.findIndex((step, index) => {
      if (step.command.actor.kind !== 'player') return false
      return legalAlternatives(parent, index).length > 1
    })
    assert.ok(stepIndex >= 0)
    const original = parent.steps[stepIndex].command.action
    const alternative = legalAlternatives(parent, stepIndex).find(
      (action) => canonicalJson(action) !== canonicalJson(original),
    )
    assert.ok(alternative)
    const child = branchGame(request(1), parent, stepIndex, alternative)
    assert.ok(prefixMatches(parent, child.game.replay, stepIndex))
    assert.notEqual(
      canonicalJson(child.game.replay.steps[stepIndex].command.action),
      canonicalJson(original),
    )
    assert.equal(child.game.replay.parent, null)
  })

  it('branches after a wait and at a later phase when those decisions exist', () => {
    const waits = {
      question: 200,
      set_selection: 200,
      assignment: 0,
      teammate_selection: 200,
      turn_vote: 200,
      endgame_idle: 200,
      endgame_vote: 200,
    }
    const parent = play(2, {
      rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }],
      waitPerMille: waits,
    }).replay
    const afterWait = parent.steps.findIndex(
      (step) =>
        step.command.actor.kind === 'player' &&
        step.turns.some((turn) => turn.disposition === 'WAIT'),
    )
    assert.ok(afterWait >= 0)
    const waitAction = parent.steps[afterWait].command.action
    if (waitAction.type === 'TIMER_EXPIRED') throw new Error('expected player')
    const waited = branchGame(
      request(2, { waitPerMille: waits }),
      parent,
      afterWait,
      waitAction,
    )
    assert.deepEqual(
      waited.game.replay.steps.map((step) => step.command),
      parent.steps.map((step) => step.command),
    )
    const later = parent.steps.findIndex((step, index) => {
      if (step.command.actor.kind !== 'player') return false
      const state = restoreState(parent, index)
      return state.phase.kind !== 'question'
    })
    assert.ok(later >= 0)
    const action = parent.steps[later].command.action
    if (action.type === 'TIMER_EXPIRED') throw new Error('expected player')
    const child = branchGame(
      request(2, { waitPerMille: waits }),
      parent,
      later,
      action,
    )
    assert.deepEqual(
      child.game.replay.steps.map((step) => step.command),
      parent.steps.map((step) => step.command),
    )
    assert.ok([...walk(parent)].length > 0)
  })

  it('plays an authored deal with the same runner', () => {
    const natural = play(3, {
      rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }],
    })
    const started = restoreState(natural.replay, 0)
    const starter =
      started.phase.kind === 'question' ? started.phase.activePlayerId : 'A1'
    const authored = initializeAuthoredDeal({
      gameId: 'authored-3',
      deal: { hands: handsFromState(started), starter },
      nowMs: natural.replay.init.startTimeMs,
    })
    const played = playGame(request(3), {
      authored: {
        randomWords: authored.randomWords,
        provenance: 'authored_deal',
        dealGroupId: natural.replay.dealGroupId,
        gameId: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
      },
    })
    assert.equal(played.replay.provenance, 'authored_deal')
    assert.equal(
      played.replay.init.randomWords.join(),
      authored.randomWords.join(),
    )
    assert.equal(SEATS.length, 6)
  })
})
