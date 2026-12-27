import { defineSchema, defineTable } from 'convex/server'
import { v } from 'convex/values'
import {
  domainEventValidator,
  gameStateValidator,
  publicEventValidator,
  seatIndexValidator,
  teamIdValidator,
} from './lib/engineValidators'

const gameClockValidator = v.object({
  wallAnchorMs: v.number(),
  logicalAnchorMs: v.number(),
  running: v.boolean(),
})

export default defineSchema({
  users: defineTable({
    displayName: v.string(),
    avatar: v.optional(v.string()),
    status: v.union(v.literal('active'), v.literal('disabled')),
    createdAt: v.number(),
    signInMethod: v.optional(
      v.union(v.literal('google'), v.literal('emailPassword')),
    ),
  }),

  rooms: defineTable({
    code: v.string(),
    hostUserId: v.id('users'),
    status: v.union(
      v.literal('lobby'),
      v.literal('in_game'),
      v.literal('finished'),
      v.literal('closed'),
    ),
    activeGameId: v.union(v.id('games'), v.null()),
    createdAt: v.number(),
    updatedAt: v.number(),
  })
    .index('by_code', ['code'])
    .index('by_host_status', ['hostUserId', 'status']),

  roomMembers: defineTable({
    roomId: v.id('rooms'),
    userId: v.union(v.id('users'), v.null()),
    seatIndex: seatIndexValidator,
    kind: v.union(v.literal('human'), v.literal('bot')),
    ready: v.boolean(),
    botDifficulty: v.union(v.number(), v.null()),
    joinedAt: v.number(),
  })
    .index('by_room', ['roomId'])
    .index('by_room_seat', ['roomId', 'seatIndex'])
    .index('by_room_user', ['roomId', 'userId'])
    .index('by_user', ['userId']),

  games: defineTable({
    roomId: v.id('rooms'),
    engineState: gameStateValidator,
    rulesetId: v.literal('literature-6p-v1.1'),
    rulesetVersion: v.literal('1.2'),
    clock: gameClockValidator,
    runState: v.union(
      v.literal('running'),
      v.literal('paused'),
      v.literal('finished'),
      v.literal('cancelled'),
    ),
    timerGeneration: v.number(),
    timerJobId: v.union(v.id('_scheduled_functions'), v.null()),
    pauseGeneration: v.number(),
    graceExpiresAt: v.union(v.number(), v.null()),
    graceJobId: v.union(v.id('_scheduled_functions'), v.null()),
    eventSequence: v.number(),
    createdAt: v.number(),
    finishedAt: v.union(v.number(), v.null()),
    initialRandomWords: v.optional(v.array(v.number())),
    engineCommit: v.optional(v.string()),
  })
    .index('by_room', ['roomId'])
    .index('by_run_state', ['runState']),

  gameSeats: defineTable({
    gameId: v.id('games'),
    enginePlayerId: v.string(),
    seatIndex: seatIndexValidator,
    teamId: teamIdValidator,
    originalUserId: v.union(v.id('users'), v.null()),
    controllerKind: v.union(v.literal('human'), v.literal('bot')),
    controllerEpoch: v.number(),
    graceUsed: v.boolean(),
    connectionState: v.union(
      v.literal('connected'),
      v.literal('disconnected'),
      v.literal('none'),
    ),
    activeConnectionEpoch: v.number(),
    acknowledgedSequence: v.optional(v.number()),
    deliveryTail: v.optional(v.number()),
    catchupSessionEpoch: v.optional(v.union(v.number(), v.null())),
    botDifficulty: v.union(v.number(), v.null()),
  })
    .index('by_game', ['gameId'])
    .index('by_game_seat', ['gameId', 'seatIndex'])
    .index('by_game_player', ['gameId', 'enginePlayerId'])
    .index('by_game_user', ['gameId', 'originalUserId'])
    .index('by_user', ['originalUserId']),

  // Heartbeats write here often. Kept apart from gameSeats so a ping does not
  // rewrite controller or roster fields.
  presenceLeases: defineTable({
    gameId: v.id('games'),
    seatId: v.id('gameSeats'),
    sessionEpoch: v.number(),
    lastSeenAt: v.number(),
    expiresAt: v.number(),
    state: v.union(v.literal('active'), v.literal('expired')),
  })
    .index('by_game_seat', ['gameId', 'seatId'])
    .index('by_expiry', ['expiresAt']),

  gameActions: defineTable({
    gameId: v.id('games'),
    actorKey: v.string(),
    actionId: v.string(),
    payloadDigest: v.string(),
    acceptedRevision: v.number(),
    receivedAt: v.number(),
    controllerKind: v.optional(
      v.union(v.literal('human'), v.literal('bot'), v.literal('system')),
    ),
    controllerEpoch: v.optional(v.number()),
    logicalTimeMs: v.optional(v.number()),
    randomWords: v.optional(v.array(v.number())),
    command: v.optional(v.any()),
  })
    .index('by_game_actor_action', ['gameId', 'actorKey', 'actionId'])
    .index('by_game_revision', ['gameId', 'acceptedRevision']),

  gameEvents: defineTable({
    gameId: v.id('games'),
    sequence: v.number(),
    revision: v.number(),
    eventType: v.string(),
    privatePayload: domainEventValidator,
    logicalTimeMs: v.number(),
    wallTimeMs: v.number(),
    controllerKind: v.union(
      v.literal('human'),
      v.literal('bot'),
      v.literal('system'),
    ),
    controllerEpoch: v.optional(v.union(v.number(), v.null())),
    enginePlayerId: v.union(v.string(), v.null()),
  })
    .index('by_game_sequence', ['gameId', 'sequence'])
    .index('by_game_revision', ['gameId', 'revision']),

  // Per-seat authorized copies of events. Clients never query gameEvents.
  seatEvents: defineTable({
    gameId: v.id('games'),
    seatId: v.id('gameSeats'),
    deliverySequence: v.number(),
    sourceEventSequence: v.number(),
    authorizedPayload: v.object({
      publicEvent: v.union(publicEventValidator, v.null()),
      ownHand: v.array(v.string()),
      latestRequest: v.optional(
        v.union(
          v.object({
            requesterId: v.string(),
            targetId: v.string(),
            cardId: v.string(),
            outcome: v.union(v.literal('success'), v.literal('failure')),
          }),
          v.null(),
        ),
      ),
      ownHandChanged: v.optional(v.boolean()),
      projectionKind: v.optional(v.string()),
      scores: v.optional(
        v.union(
          v.object({
            A: v.number(),
            B: v.number(),
          }),
          v.null(),
        ),
      ),
    }),
  }).index('by_game_seat_sequence', ['gameId', 'seatId', 'deliverySequence']),

  botJobs: defineTable({
    gameId: v.id('games'),
    seatId: v.id('gameSeats'),
    controllerEpoch: v.number(),
    phaseId: v.number(),
    revision: v.number(),
    decisionKey: v.string(),
    status: v.union(
      v.literal('pending'),
      v.literal('running'),
      v.literal('completed'),
      v.literal('failed'),
      v.literal('suspended'),
      v.literal('retryable_failure'),
      v.literal('stale'),
      v.literal('terminal_failure'),
    ),
    attempts: v.number(),
    expiresAt: v.number(),
  })
    .index('by_decision_key', ['decisionKey'])
    .index('by_game_status', ['gameId', 'status']),

  gameResults: defineTable({
    gameId: v.id('games'),
    winnerTeam: teamIdValidator,
    scoreA: v.number(),
    scoreB: v.number(),
    finishedAt: v.number(),
    rulesetVersion: v.literal('1.2'),
    participants: v.array(
      v.object({
        seatIndex: seatIndexValidator,
        enginePlayerId: v.string(),
        teamId: teamIdValidator,
        originalUserId: v.union(v.id('users'), v.null()),
        controllerKind: v.union(v.literal('human'), v.literal('bot')),
        humanActionCount: v.optional(v.number()),
        botActionCount: v.optional(v.number()),
        humanEvidence: v.optional(
          v.union(
            v.literal('complete'),
            v.literal('partial'),
            v.literal('insufficient'),
            v.literal('not_applicable'),
          ),
        ),
        segments: v.optional(
          v.array(
            v.object({
              controllerKind: v.union(v.literal('human'), v.literal('bot')),
              controllerEpoch: v.number(),
              startSequence: v.number(),
              endSequence: v.number(),
              actionCount: v.number(),
            }),
          ),
        ),
      }),
    ),
  })
    .index('by_game', ['gameId'])
    .index('by_finished_at', ['finishedAt']),

  userGameHistory: defineTable({
    userId: v.id('users'),
    gameId: v.id('games'),
    resultId: v.id('gameResults'),
    finishedAt: v.number(),
    teamId: teamIdValidator,
    seatIndex: seatIndexValidator,
  })
    .index('by_user_finished', ['userId', 'finishedAt'])
    .index('by_user_game', ['userId', 'gameId']),
})
