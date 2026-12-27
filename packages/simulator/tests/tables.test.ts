import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  canonicalCardIds,
  getPlayerObservation,
  getPublicState,
} from '@literature/game-engine'
import type { GameState } from '@literature/game-engine'
import {
  deriveTables,
  everyPhase,
  randomPolicy,
  SEAT_IDS,
  TABLE_NAMES,
  TABLES,
} from '../src/index.ts'
import type { DerivedTables, ReplayRow } from '../src/index.ts'
import { play, walk } from './helpers.ts'

const CARDS = canonicalCardIds()
/** Idle seats make votes, timeouts and split ballots common. */
const GAMES = [0, 1, 2, 3].map((index) => {
  const { replay } = play(index, {
    waitPerMille: everyPhase(100),
    transitionLimit: 300,
  })
  return { replay, tables: deriveTables(replay, 'salt') }
})
const whole = play(5)
const wholeTables = deriveTables(whole.replay, 'salt')

function each(run: (replay: ReplayRow, tables: DerivedTables) => void): void {
  for (const { replay, tables } of GAMES) run(replay, tables)
  run(whole.replay, wholeTables)
}

describe('derived tables', () => {
  it('records the state before each action, and its labels', () => {
    each((replay, tables) => {
      let next = 0
      const asked = tables.behavior.filter((row) => row.decisionId !== null)
      const check = (
        state: GameState,
        cursor: number,
        playerId: string,
        atMs: number,
      ) => {
        const seen = getPlayerObservation(state, playerId, atMs)
        const input = tables.actor_inputs[next]
        const label = tables.labels[next]
        assert.equal(input.seatId, playerId)
        assert.equal(input.eventCursor, cursor)
        assert.deepEqual(input.ownHand, seen.ownHand)
        assert.deepEqual(input.legalActions, seen.legalActions)
        assert.equal(label.decisionId, input.decisionId)
        assert.equal(asked[next].decisionId, input.decisionId)
        assert.equal(asked[next].seatId, playerId)
        CARDS.forEach((card, index) => {
          const owner = state.hands.findIndex((hand) =>
            hand.cards.includes(card),
          )
          assert.equal(label.owners[index], owner < 0 ? null : owner)
          assert.equal(
            label.unknownMask[index],
            owner >= 0 && SEAT_IDS[owner] !== playerId,
          )
        })
        next += 1
        return asked[next - 1]
      }
      let cursor = 0
      for (const { state, step } of walk(replay)) {
        for (const { seatId, atMs } of step.turns) {
          if (atMs === null) continue
          const row = check(state, cursor, seatId, atMs)
          assert.equal(row.disposition, 'WAIT')
          assert.equal(row.action, null)
          assert.equal(row.resultEventIndex, null)
        }
        if (step.command.actor.kind === 'player') {
          const { playerId } = step.command.actor
          const row = check(state, cursor, playerId, step.nowMs)
          assert.equal(row.disposition, 'ACT')
          assert.deepEqual(row.action, step.command.action)
          assert.equal(row.resultEventIndex, cursor + 1)
        }
        cursor += 1
      }
      assert.equal(next, tables.actor_inputs.length)
      assert.equal(asked.length, next)
      assert.equal(tables.labels.length, next)
      const ids = tables.actor_inputs.map((row) => row.decisionId)
      assert.equal(new Set(ids).size, ids.length)
    })
  })

  it('stores each public event once, with the engine’s public view', () => {
    each((replay, tables) => {
      const views = [...walk(replay)].map(({ state }) => getPublicState(state))
      assert.equal(tables.public_events.length, replay.steps.length + 1)
      tables.public_events.forEach((row, index) => {
        assert.equal(row.eventIndex, index)
        const at = index === 0 ? replay.init.startTimeMs : null
        assert.equal(row.atMs, at ?? replay.steps[index - 1].nowMs)
        // `walk` stops before the last state.
        if (index === views.length) return
        const view = views[index]
        assert.deepEqual(row.view.phase, view.phase)
        assert.deepEqual(row.view.scores, view.scores)
        assert.deepEqual(row.view.awardedSets, view.awardedSets)
        assert.deepEqual(row.view.latestRequest, view.latestRequest)
        assert.deepEqual(
          row.view.cardCounts,
          view.players.map((player) => player.cardCount),
        )
      })
    })
  })

  it('records every request, including one repeated in a row', () => {
    // Always asks for the same card from the same seat, which keeps failing.
    const { replay } = play(
      0,
      { transitionLimit: 60 },
      {
        policyFor: () => ({
          id: 'first-choice',
          decide: (input) => {
            const { legalActions } = input.observation
            if (legalActions.kind !== 'question')
              return randomPolicy.decide(input)
            const [request] = legalActions.requests
            return request
              ? { action: { type: 'REQUEST_CARD', ...request }, probability: 1 }
              : randomPolicy.decide(input)
          },
        }),
      },
    )
    const requests = replay.steps.flatMap(({ command }) =>
      command.actor.kind === 'player' && command.action.type === 'REQUEST_CARD'
        ? [{ requesterId: command.actor.playerId, ...command.action }]
        : [],
    )
    const events = deriveTables(replay, 's').public_events.flatMap(
      ({ event }) => (event.kind === 'request_resolved' ? [event] : []),
    )
    assert.ok(requests.length > 20)
    assert.deepEqual(
      events.map((event) => [event.requesterId, event.targetId, event.cardId]),
      requests.map((entry) => [
        entry.requesterId,
        entry.targetId,
        entry.cardId,
      ]),
    )
  })

  it('hides the voter, and gives each ballot to its own seat only', () => {
    let ballots = 0
    let unseen = 0
    each((_, tables) => {
      for (const { event } of tables.public_events) {
        if (event.kind === 'ballot_counted') {
          assert.deepEqual(Object.keys(event).sort(), ['candidateId', 'kind'])
        }
      }
      const cast = tables.behavior.filter(
        (row) => row.action?.type === 'CAST_VOTE',
      )
      const own = tables.seat_events.filter(
        (row) => row.event.kind === 'own_ballot',
      )
      assert.deepEqual(
        own.map((row) => [row.seatId, row.afterEventIndex]),
        cast.map((row) => [row.seatId, row.resultEventIndex]),
      )
      ballots += own.length
      unseen += own.filter(
        (row) =>
          tables.public_events[row.afterEventIndex].event.kind !==
          'ballot_counted',
      ).length
    })
    assert.ok(ballots > 0 && unseen > 0, `${ballots} ballots, ${unseen} unseen`)
  })

  it('gives a declaration’s six claims to the declarer only', () => {
    let declarations = 0
    each((_, tables) => {
      const submitted = tables.behavior.filter(
        (row) => row.action?.type === 'SUBMIT_DECLARATION',
      )
      const own = tables.seat_events.filter(
        (row) => row.event.kind === 'own_declaration',
      )
      assert.deepEqual(
        own.map((row) => [row.seatId, row.afterEventIndex]),
        submitted.map((row) => [row.seatId, row.resultEventIndex]),
      )
      assert.ok(!JSON.stringify(tables.public_events).includes('assignments'))
      declarations += own.length
    })
    assert.ok(declarations > 0)
  })

  it('keeps final hands and outcomes in the games table', () => {
    const [game] = wholeTables.games
    assert.equal(game.termination, 'finished')
    assert.equal(game.winner, whole.summary.winner)
    assert.ok(game.finalHands)
    assert.equal(
      game.scoreEvents.length,
      game.scoresAtEnd.A + game.scoresAtEnd.B,
    )
    const last = wholeTables.public_events[wholeTables.public_events.length - 1]
    assert.equal(last.view.phase.kind, 'finished')
    assert.ok(!JSON.stringify(wholeTables.public_events).includes('finalHands'))
  })

  it('gives a truncated game no winner and no final hands', () => {
    const { replay } = play(5, { transitionLimit: 40 })
    const tables = deriveTables(replay, 'salt')
    const [game] = tables.games
    assert.equal(game.termination, 'truncated')
    assert.equal(game.winner, null)
    assert.equal(game.finalHands, null)
    assert.deepEqual(game.truncation, {
      reason: 'transition_limit',
      transitions: 40,
    })
    // Cutting a game leaves its earlier rows as they were.
    assert.deepEqual(
      tables.public_events,
      wholeTables.public_events.slice(0, 41),
    )
  })

  it('matches the schema in every row of every table', () => {
    each((replay, tables) => {
      const all = { replays: [replay], ...tables }
      for (const table of TABLE_NAMES) {
        for (const row of all[table]) TABLES[table].check(row, table)
      }
    })
  })
})
