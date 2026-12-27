import {
  initializeGame,
  RULESET,
  validateInvariants,
  type GameState,
  type Seat,
  type SeatIndex,
} from '@literature/game-engine'
import { v } from 'convex/values'
import { mutation, query } from './_generated/server'
import { requireUser } from './lib/auth'
import { enforceRateLimit } from './lib/rateLimits'
import { createClock } from './lib/clock'
import { createRoomCode, normalizeRoomCode } from './lib/codes'
import { planBotJobs } from './lib/bots'
import { recordAcceptedTransition, scheduleGameDeadline } from './lib/commands'
import { startHumanLeases } from './lib/presence'
import { appError } from './lib/errors'
import {
  clearHumanReady,
  firstOpenSeat,
  getRoomByCode,
  listRoomMembers,
  requireLobbyHost,
  requireRoomMember,
} from './lib/rooms'
import { seatIndexValidator } from './lib/engineValidators'
import { createRandomTape } from './lib/random'
import { toStoredEngineState } from './lib/store'
import { enginePlayerIdForSeat, teamForSeat } from './lib/seats'

export const create = mutation({
  args: {},
  handler: async (ctx) => {
    const user = await requireUser(ctx)
    await enforceRateLimit(ctx, 'createRoom', user._id)
    const now = Date.now()

    let code = createRoomCode()
    for (let attempt = 0; attempt < 8; attempt += 1) {
      const existing = await getRoomByCode(ctx, code)
      if (existing === null) {
        break
      }
      code = createRoomCode()
      if (attempt === 7) {
        throw appError('ROOM_NOT_FOUND', 'Could not allocate a room code.')
      }
    }

    const roomId = await ctx.db.insert('rooms', {
      code,
      hostUserId: user._id,
      status: 'lobby',
      activeGameId: null,
      createdAt: now,
      updatedAt: now,
    })

    await ctx.db.insert('roomMembers', {
      roomId,
      userId: user._id,
      seatIndex: 0,
      kind: 'human',
      ready: false,
      botDifficulty: null,
      joinedAt: now,
    })

    return { roomId, code }
  },
})

export const joinByCode = mutation({
  args: { code: v.string() },
  handler: async (ctx, args) => {
    const user = await requireUser(ctx)
    await enforceRateLimit(ctx, 'joinRoom', user._id)
    const room = await getRoomByCode(ctx, normalizeRoomCode(args.code))
    if (room === null || room.status !== 'lobby') {
      throw appError('ROOM_NOT_FOUND', 'Room not found.')
    }

    const existing = await ctx.db
      .query('roomMembers')
      .withIndex('by_room_user', (q) =>
        q.eq('roomId', room._id).eq('userId', user._id),
      )
      .unique()
    if (existing !== null) {
      return { roomId: room._id, code: room.code }
    }

    const seatIndex = await firstOpenSeat(ctx, room._id)
    if (seatIndex === null) {
      throw appError('ROOM_FULL', 'This room is full.')
    }

    await ctx.db.insert('roomMembers', {
      roomId: room._id,
      userId: user._id,
      seatIndex,
      kind: 'human',
      ready: false,
      botDifficulty: null,
      joinedAt: Date.now(),
    })
    await clearHumanReady(ctx, room._id)
    await ctx.db.patch('rooms', room._id, { updatedAt: Date.now() })
    return { roomId: room._id, code: room.code }
  },
})

export const get = query({
  args: { roomId: v.id('rooms') },
  handler: async (ctx, args) => {
    const user = await requireUser(ctx)
    const room = await ctx.db.get('rooms', args.roomId)
    if (room === null) {
      throw appError('ROOM_NOT_FOUND', 'Room not found.')
    }
    await requireRoomMember(ctx, room._id, user._id)
    const members = await listRoomMembers(ctx, room._id)

    const roster = []
    for (const member of members) {
      const profile =
        member.userId === null ? null : await ctx.db.get('users', member.userId)
      roster.push({
        seatIndex: member.seatIndex,
        kind: member.kind,
        ready: member.ready,
        botDifficulty: member.botDifficulty,
        displayName:
          member.kind === 'bot'
            ? `Bot ${member.seatIndex + 1}`
            : (profile?.displayName ?? 'Player'),
        isHost: member.userId === room.hostUserId,
        isSelf: member.userId === user._id,
      })
    }

    return {
      roomId: room._id,
      code: room.code,
      status: room.status,
      hostUserId: room.hostUserId,
      activeGameId: room.activeGameId,
      members: roster.sort((left, right) => left.seatIndex - right.seatIndex),
    }
  },
})

export const leave = mutation({
  args: { roomId: v.id('rooms') },
  handler: async (ctx, args) => {
    const user = await requireUser(ctx)
    const room = await ctx.db.get('rooms', args.roomId)
    if (room === null) {
      throw appError('ROOM_NOT_FOUND', 'Room not found.')
    }
    if (room.status !== 'lobby') {
      throw appError('ROOM_CLOSED', 'You cannot leave after the match starts.')
    }

    const member = await requireRoomMember(ctx, room._id, user._id)
    await ctx.db.delete('roomMembers', member._id)

    const remaining = await listRoomMembers(ctx, room._id)
    const remainingHumans = remaining
      .filter((entry) => entry.kind === 'human' && entry.userId !== null)
      .sort((left, right) => left.joinedAt - right.joinedAt)

    if (remainingHumans.length === 0) {
      await ctx.db.patch('rooms', room._id, {
        status: 'closed',
        updatedAt: Date.now(),
      })
      return
    }

    if (room.hostUserId === user._id) {
      const nextHost = remainingHumans[0]
      if (nextHost?.userId) {
        await ctx.db.patch('rooms', room._id, {
          hostUserId: nextHost.userId,
          updatedAt: Date.now(),
        })
      }
    } else {
      await ctx.db.patch('rooms', room._id, { updatedAt: Date.now() })
    }
    await clearHumanReady(ctx, room._id)
  },
})

export const setReady = mutation({
  args: {
    roomId: v.id('rooms'),
    ready: v.boolean(),
  },
  handler: async (ctx, args) => {
    const user = await requireUser(ctx)
    const room = await ctx.db.get('rooms', args.roomId)
    if (room === null || room.status !== 'lobby') {
      throw appError('ROOM_NOT_FOUND', 'Room not found.')
    }
    const member = await requireRoomMember(ctx, room._id, user._id)
    await ctx.db.patch('roomMembers', member._id, { ready: args.ready })
  },
})

export const moveSeat = mutation({
  args: {
    roomId: v.id('rooms'),
    fromSeat: seatIndexValidator,
    toSeat: seatIndexValidator,
  },
  handler: async (ctx, args) => {
    const user = await requireUser(ctx)
    const room = await ctx.db.get('rooms', args.roomId)
    if (room === null) {
      throw appError('ROOM_NOT_FOUND', 'Room not found.')
    }
    await requireLobbyHost(room, user._id)
    if (args.fromSeat === args.toSeat) {
      return
    }

    const fromMember = await ctx.db
      .query('roomMembers')
      .withIndex('by_room_seat', (q) =>
        q.eq('roomId', room._id).eq('seatIndex', args.fromSeat),
      )
      .unique()
    if (fromMember === null) {
      throw appError('INVALID_SEAT', 'That seat is empty.')
    }

    const toMember = await ctx.db
      .query('roomMembers')
      .withIndex('by_room_seat', (q) =>
        q.eq('roomId', room._id).eq('seatIndex', args.toSeat),
      )
      .unique()

    await ctx.db.patch('roomMembers', fromMember._id, {
      seatIndex: args.toSeat,
    })
    if (toMember !== null) {
      await ctx.db.patch('roomMembers', toMember._id, {
        seatIndex: args.fromSeat,
      })
    }
    await clearHumanReady(ctx, room._id)
    await ctx.db.patch('rooms', room._id, { updatedAt: Date.now() })
  },
})

export const removeMember = mutation({
  args: {
    roomId: v.id('rooms'),
    seatIndex: seatIndexValidator,
  },
  handler: async (ctx, args) => {
    const user = await requireUser(ctx)
    const room = await ctx.db.get('rooms', args.roomId)
    if (room === null) {
      throw appError('ROOM_NOT_FOUND', 'Room not found.')
    }
    await requireLobbyHost(room, user._id)

    const member = await ctx.db
      .query('roomMembers')
      .withIndex('by_room_seat', (q) =>
        q.eq('roomId', room._id).eq('seatIndex', args.seatIndex),
      )
      .unique()
    if (member === null) {
      throw appError('INVALID_SEAT', 'That seat is empty.')
    }
    if (member.userId === user._id) {
      throw appError('FORBIDDEN', 'The host cannot remove themselves.')
    }
    await ctx.db.delete('roomMembers', member._id)
    await clearHumanReady(ctx, room._id)
    await ctx.db.patch('rooms', room._id, { updatedAt: Date.now() })
  },
})

export const addBot = mutation({
  args: {
    roomId: v.id('rooms'),
    difficulty: v.number(),
  },
  handler: async (ctx, args) => {
    const user = await requireUser(ctx)
    const room = await ctx.db.get('rooms', args.roomId)
    if (room === null) {
      throw appError('ROOM_NOT_FOUND', 'Room not found.')
    }
    await requireLobbyHost(room, user._id)
    if (
      !Number.isInteger(args.difficulty) ||
      args.difficulty < 0 ||
      args.difficulty > 100
    ) {
      throw appError('INVALID_DIFFICULTY', 'Difficulty must be 0 to 100.')
    }

    const seatIndex = await firstOpenSeat(ctx, room._id)
    if (seatIndex === null) {
      throw appError('ROOM_FULL', 'This room is full.')
    }

    await ctx.db.insert('roomMembers', {
      roomId: room._id,
      userId: null,
      seatIndex,
      kind: 'bot',
      ready: true,
      botDifficulty: args.difficulty,
      joinedAt: Date.now(),
    })
    await clearHumanReady(ctx, room._id)
    await ctx.db.patch('rooms', room._id, { updatedAt: Date.now() })
  },
})

export const configureBot = mutation({
  args: {
    roomId: v.id('rooms'),
    seatIndex: seatIndexValidator,
    difficulty: v.number(),
  },
  handler: async (ctx, args) => {
    const user = await requireUser(ctx)
    const room = await ctx.db.get('rooms', args.roomId)
    if (room === null) {
      throw appError('ROOM_NOT_FOUND', 'Room not found.')
    }
    await requireLobbyHost(room, user._id)
    if (
      !Number.isInteger(args.difficulty) ||
      args.difficulty < 0 ||
      args.difficulty > 100
    ) {
      throw appError('INVALID_DIFFICULTY', 'Difficulty must be 0 to 100.')
    }

    const member = await ctx.db
      .query('roomMembers')
      .withIndex('by_room_seat', (q) =>
        q.eq('roomId', room._id).eq('seatIndex', args.seatIndex),
      )
      .unique()
    if (member === null || member.kind !== 'bot') {
      throw appError('INVALID_SEAT', 'That seat is not a bot.')
    }
    await ctx.db.patch('roomMembers', member._id, {
      botDifficulty: args.difficulty,
    })
    await clearHumanReady(ctx, room._id)
    await ctx.db.patch('rooms', room._id, { updatedAt: Date.now() })
  },
})

export const startGame = mutation({
  args: { roomId: v.id('rooms') },
  handler: async (ctx, args) => {
    const user = await requireUser(ctx)
    const room = await ctx.db.get('rooms', args.roomId)
    if (room === null) {
      throw appError('ROOM_NOT_FOUND', 'Room not found.')
    }
    if (room.hostUserId !== user._id) {
      throw appError('FORBIDDEN', 'Only the host can do that.')
    }
    if (room.activeGameId !== null) {
      return { gameId: room.activeGameId }
    }
    if (room.status !== 'lobby') {
      throw appError('ROOM_CLOSED', 'This room is no longer in the lobby.')
    }

    const members = await listRoomMembers(ctx, room._id)
    if (members.length !== 6) {
      throw appError('ROOM_NOT_READY', 'All six seats must be occupied.')
    }
    const humans = members.filter((member) => member.kind === 'human')
    if (humans.some((member) => !member.ready)) {
      throw appError('ROOM_NOT_READY', 'All human players must be ready.')
    }

    const seats: Seat[] = members
      .slice()
      .sort((left, right) => left.seatIndex - right.seatIndex)
      .map((member) => ({
        playerId: enginePlayerIdForSeat(member.seatIndex as SeatIndex),
        teamId: teamForSeat(member.seatIndex as SeatIndex),
        seatIndex: member.seatIndex as SeatIndex,
      }))

    const now = Date.now()
    const placeholderState: GameState = {
      gameId: 'pending',
      rulesetId: RULESET.id,
      revision: 0,
      lastAcceptedAtMs: now,
      seats,
      hands: seats.map((seat) => ({ playerId: seat.playerId, cards: [] })),
      awards: [],
      latestRequest: null,
      currentPublicEvent: null,
      phase: {
        kind: 'question',
        phaseId: 0,
        activePlayerId: seats[0]?.playerId ?? 'A1',
        deadline: { startsAtMs: now, expiresAtMs: now },
      },
    }

    const gameId = await ctx.db.insert('games', {
      roomId: room._id,
      engineState: toStoredEngineState(placeholderState),
      rulesetId: RULESET.id,
      rulesetVersion: RULESET.version,
      clock: createClock(now),
      runState: 'running',
      timerGeneration: 0,
      timerJobId: null,
      pauseGeneration: 0,
      graceExpiresAt: null,
      graceJobId: null,
      eventSequence: 0,
      createdAt: now,
      finishedAt: null,
    })

    const initialRandomWords = createRandomTape()
    const initialized = initializeGame(
      { gameId, seats },
      { nowMs: now, randomWords: initialRandomWords },
    )
    if (!initialized.ok) {
      throw new Error(`Game initialization failed: ${initialized.error.code}`)
    }
    if (validateInvariants(initialized.state).length > 0) {
      throw new Error('Engine invariant violation')
    }

    await ctx.db.patch('games', gameId, {
      engineState: toStoredEngineState(initialized.state),
      initialRandomWords,
    })

    for (const member of members) {
      await ctx.db.insert('gameSeats', {
        gameId,
        enginePlayerId: enginePlayerIdForSeat(member.seatIndex as SeatIndex),
        seatIndex: member.seatIndex,
        teamId: teamForSeat(member.seatIndex as SeatIndex),
        originalUserId: member.userId,
        controllerKind: member.kind,
        controllerEpoch: 1,
        graceUsed: false,
        connectionState: member.kind === 'human' ? 'connected' : 'none',
        activeConnectionEpoch: 0,
        acknowledgedSequence: 0,
        deliveryTail: 0,
        catchupSessionEpoch: null,
        botDifficulty: member.botDifficulty,
      })
    }

    const game = await ctx.db.get('games', gameId)
    if (game === null) {
      throw new Error('Game was not stored.')
    }
    await recordAcceptedTransition(ctx, {
      game,
      nextState: initialized.state,
      events: initialized.events,
      logicalTimeMs: now,
      wallTimeMs: now,
      controllerKind: 'system',
      controllerEpoch: null,
      enginePlayerId: null,
    })
    const stored = await ctx.db.get('games', gameId)
    if (stored === null) {
      throw new Error('Game was not stored.')
    }
    await scheduleGameDeadline(ctx, stored)
    await startHumanLeases(ctx, gameId)
    await planBotJobs(ctx, gameId)
    await ctx.db.patch('rooms', room._id, {
      status: 'in_game',
      activeGameId: gameId,
      updatedAt: now,
    })
    return { gameId }
  },
})
