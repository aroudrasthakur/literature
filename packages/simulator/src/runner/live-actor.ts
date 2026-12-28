/**
 * Builds the same ActorInput the dataset loader builds, from a live game.
 * Memory updates use the TypeScript store. Python does not rebuild memory.
 */
import {
  getCurrentDeadline,
  getPlayerObservation,
  getPublicState,
} from '@literature/game-engine'
import type { Command, GameState } from '@literature/game-engine'
import type { PlayerId } from '@literature/game-engine/client'
import {
  contextFromView,
  privateEvidence,
  publicEvidence,
} from '../memory/evidence.ts'
import { applyBatch, emptyMemory } from '../memory/store.ts'
import type { SeatMemoryState } from '../memory/types.ts'
import { buildActorInput } from '../loader/actor.ts'
import type { ActorInput } from '../loader/actor.ts'
import { projectPrivate, projectPublic } from '../record/project.ts'
import type {
  ActorInputRow,
  PublicEventRow,
  SeatEventRow,
  SeatId,
} from '../record/schema.ts'
import { DATASET_SCHEMA, SEAT_IDS } from '../record/schema.ts'
import { createStream } from '../rng/streams.ts'
import type { RandomStream } from '../rng/streams.ts'
import { DEFAULT_CONFIG } from './config.ts'

interface LiveSeat {
  readonly seatId: SeatId
  readonly rating: number
  memory: SeatMemoryState
  readonly stream: RandomStream
  readonly events: SeatEventRow[]
}

function memoryDraw(stream: RandomStream, revision: number) {
  return (_revision: number, code: number) => {
    const sub = Math.floor(code / 8)
    const word = code % 8
    return stream.words(word + 1, revision, sub)[word]
  }
}

function factsFrom(
  observation: ReturnType<typeof getPlayerObservation>,
  seatIndex: number,
) {
  const { phase } = observation.public
  const lockedSet =
    phase.kind === 'assignment' || phase.kind === 'endgame_vote'
      ? phase.setId
      : null
  return {
    self: seatIndex,
    hand: observation.ownHand,
    cardCounts: observation.public.players.map((player) => player.cardCount),
    awardedSets: observation.public.awardedSets.map(({ setId }) => setId),
    scores: observation.public.scores,
    lockedSet,
  }
}

function retained(
  memory: SeatMemoryState,
  channel: 'public' | 'private',
  cursor: number,
): 'all' | number[] {
  if (memory.rating === 100) return 'all'
  return memory.entries.flatMap((entry) => {
    if (entry.channel !== channel) return []
    const index =
      entry.channel === 'public' ? entry.eventIndex : entry.seatEventIndex
    return index <= cursor ? [index] : []
  })
}

export class LiveActorSession {
  readonly gameId: string
  state: GameState
  nowMs: number
  private view: ReturnType<typeof getPublicState>
  private readonly publicEvents: PublicEventRow[] = []
  private readonly seats: LiveSeat[]
  private readonly memoryConfigId: string

  constructor(options: {
    readonly gameId: string
    readonly state: GameState
    readonly nowMs: number
    readonly masterSeed: string
    readonly ratings?: readonly number[]
    readonly corpus?: string
    readonly gameIndex?: number
  }) {
    this.gameId = options.gameId
    this.state = options.state
    this.nowMs = options.nowMs
    this.view = getPublicState(options.state)
    this.memoryConfigId = DEFAULT_CONFIG.memoryConfigId
    const ratings = options.ratings ?? SEAT_IDS.map(() => 100)
    this.seats = SEAT_IDS.map((seatId, seatIndex) => ({
      seatId,
      rating: ratings[seatIndex] ?? 100,
      memory: emptyMemory(this.memoryConfigId, ratings[seatIndex] ?? 100),
      stream: createStream({
        masterSeed: options.masterSeed,
        corpus: options.corpus ?? 'live',
        scope: 'game',
        index: options.gameIndex ?? 0,
        stream: 'memory',
        seat: seatIndex,
      }),
      events: [],
    }))
    const opening = projectPublic(null, this.view, this.nowMs)
    this.publicEvents.push({
      schemaVersion: DATASET_SCHEMA,
      gameId: this.gameId,
      eventIndex: 0,
      atMs: this.nowMs,
      event: opening.event,
      cardCountChanges: opening.cardCountChanges,
      view: opening.view,
    } as PublicEventRow)
    for (const seat of this.seats) {
      const observation = getPlayerObservation(
        this.state,
        seat.seatId,
        this.nowMs,
      )
      seat.events.push({
        schemaVersion: DATASET_SCHEMA,
        gameId: this.gameId,
        seatId: seat.seatId,
        seatEventIndex: 0,
        afterEventIndex: 0,
        event: { kind: 'initial_hand', cards: [...observation.ownHand] },
      } as SeatEventRow)
      seat.memory = applyBatch(
        seat.memory,
        {
          revision: 0,
          publicEvent: publicEvidence(
            0,
            opening.event as never,
            opening.cardCountChanges,
            0,
            contextFromView(opening.event as never, this.view.phase),
          ),
          privateEvents: [
            privateEvidence(0, 0, seat.events[0].event as never, 0),
          ],
        },
        factsFrom(observation, SEAT_IDS.indexOf(seat.seatId)),
        memoryDraw(seat.stream, 0),
        DEFAULT_CONFIG.memory,
        seat.seatId,
      )
    }
  }

  observe(seatId: string, nowMs = this.nowMs): ActorInput {
    this.nowMs = nowMs
    const seat = this.seats.find((item) => item.seatId === seatId)
    if (!seat) throw new Error(`unknown seat ${seatId}`)
    const deadline = getCurrentDeadline(this.state)
    if (!deadline) throw new Error('no deadline')
    const observation = getPlayerObservation(
      this.state,
      seatId as PlayerId,
      this.nowMs,
    )
    const eventCursor = this.publicEvents.length - 1
    const seatEventCursor = seat.events.length - 1
    const row = {
      schemaVersion: DATASET_SCHEMA,
      gameId: this.gameId,
      decisionId: `live-${eventCursor}-${seat.seatId}`,
      seatId: seat.seatId,
      eventCursor,
      seatEventCursor,
      ownHand: [...observation.ownHand],
      legalActions: observation.legalActions,
      remainingMs: Math.max(1, deadline.expiresAtMs - this.nowMs),
      difficulty: seat.rating,
      memoryConfigId: this.memoryConfigId,
      retainedEvents: retained(seat.memory, 'public', eventCursor),
      retainedSeatEvents: retained(seat.memory, 'private', seatEventCursor),
    } as ActorInputRow
    return buildActorInput(row, this.publicEvents, seat.events)
  }

  record(
    before: GameState,
    after: GameState,
    command: Command,
    atMs: number,
  ): void {
    const previous = getPublicState(before)
    this.state = after
    this.nowMs = atMs
    this.view = getPublicState(this.state)
    const projected = projectPublic(previous, this.view, atMs)
    this.publicEvents.push({
      schemaVersion: DATASET_SCHEMA,
      gameId: this.gameId,
      eventIndex: projected.eventIndex,
      atMs,
      event: projected.event,
      cardCountChanges: projected.cardCountChanges,
      view: projected.view,
    } as PublicEventRow)
    const known = projectPrivate(previous, command)
    if (known && command.actor.kind === 'player') {
      const actorId =
        command.actor.kind === 'player' ? command.actor.playerId : ''
      const seat = this.seats.find((item) => item.seatId === actorId)
      if (!seat) throw new Error('private event for an unknown seat')
      seat.events.push({
        schemaVersion: DATASET_SCHEMA,
        gameId: this.gameId,
        seatId: seat.seatId,
        seatEventIndex: seat.events.length,
        afterEventIndex: projected.eventIndex,
        event: known,
      } as SeatEventRow)
    }
    for (const seat of this.seats) {
      const observation = getPlayerObservation(this.state, seat.seatId, atMs)
      const privateIndex = seat.memory.nextPrivateIndex
      const own =
        known &&
        command.actor.kind === 'player' &&
        command.actor.playerId === seat.seatId
          ? [
              privateEvidence(
                privateIndex,
                projected.eventIndex,
                known as never,
                seat.memory.requestCount +
                  (projected.event.kind === 'request_resolved' ? 1 : 0),
              ),
            ]
          : []
      seat.memory = applyBatch(
        seat.memory,
        {
          revision: projected.eventIndex,
          publicEvent: publicEvidence(
            projected.eventIndex,
            projected.event as never,
            projected.cardCountChanges,
            seat.memory.requestCount +
              (projected.event.kind === 'request_resolved' ? 1 : 0),
            contextFromView(projected.event as never, this.view.phase),
          ),
          privateEvents: own,
        },
        factsFrom(
          observation.public.phase.kind === 'finished'
            ? { ...observation, ownHand: observation.ownHand }
            : observation,
          SEAT_IDS.indexOf(seat.seatId),
        ),
        memoryDraw(seat.stream, projected.eventIndex),
        DEFAULT_CONFIG.memory,
        seat.seatId,
      )
    }
  }
}
