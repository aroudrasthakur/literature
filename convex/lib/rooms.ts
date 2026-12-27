import type { Doc, Id } from '../_generated/dataModel'
import type { MutationCtx, QueryCtx } from '../_generated/server'
import { appError } from './errors'
import { SEAT_INDEXES } from './seats'

export async function getRoomByCode(
  ctx: QueryCtx | MutationCtx,
  code: string,
): Promise<Doc<'rooms'> | null> {
  return await ctx.db
    .query('rooms')
    .withIndex('by_code', (q) => q.eq('code', code))
    .unique()
}

export async function listRoomMembers(
  ctx: QueryCtx | MutationCtx,
  roomId: Id<'rooms'>,
): Promise<Doc<'roomMembers'>[]> {
  return await ctx.db
    .query('roomMembers')
    .withIndex('by_room', (q) => q.eq('roomId', roomId))
    .take(6)
}

export async function requireRoomMember(
  ctx: QueryCtx | MutationCtx,
  roomId: Id<'rooms'>,
  userId: Id<'users'>,
): Promise<Doc<'roomMembers'>> {
  const member = await ctx.db
    .query('roomMembers')
    .withIndex('by_room_user', (q) =>
      q.eq('roomId', roomId).eq('userId', userId),
    )
    .unique()
  if (member === null) {
    throw appError('FORBIDDEN', 'You are not a member of this room.')
  }
  return member
}

export async function requireLobbyHost(
  room: Doc<'rooms'>,
  userId: Id<'users'>,
): Promise<void> {
  if (room.status !== 'lobby') {
    throw appError('ROOM_CLOSED', 'This room is no longer in the lobby.')
  }
  if (room.hostUserId !== userId) {
    throw appError('FORBIDDEN', 'Only the host can do that.')
  }
}

export async function firstOpenSeat(
  ctx: MutationCtx,
  roomId: Id<'rooms'>,
): Promise<(typeof SEAT_INDEXES)[number] | null> {
  const members = await listRoomMembers(ctx, roomId)
  const occupied = new Set(members.map((member) => member.seatIndex))
  return SEAT_INDEXES.find((seatIndex) => !occupied.has(seatIndex)) ?? null
}

export async function clearHumanReady(
  ctx: MutationCtx,
  roomId: Id<'rooms'>,
): Promise<void> {
  const members = await listRoomMembers(ctx, roomId)
  for (const member of members) {
    if (member.kind === 'human' && member.ready) {
      await ctx.db.patch('roomMembers', member._id, { ready: false })
    }
  }
}
