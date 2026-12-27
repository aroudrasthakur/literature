/** Evidence identity, order and content checks. */
import type {
  Evidence,
  MemoryBatch,
  PrivateEvidence,
  PublicEvidence,
} from './types.ts'

export function publicId(eventIndex: number): string {
  return `p:${eventIndex}`
}

export function privateId(seatEventIndex: number): string {
  return `s:${seatEventIndex}`
}

export function entryCode(entry: Evidence): number {
  return entry.channel === 'public'
    ? 2 * entry.eventIndex
    : 2 * entry.seatEventIndex + 1
}

export function eventIndexOf(entry: Evidence): number {
  return entry.channel === 'public' ? entry.eventIndex : entry.afterEventIndex
}

export function compareEvidence(left: Evidence, right: Evidence): number {
  const byEvent = eventIndexOf(left) - eventIndexOf(right)
  if (byEvent !== 0) return byEvent
  if (left.channel !== right.channel) {
    return left.channel === 'public' ? -1 : 1
  }
  return entryCode(left) - entryCode(right)
}

export function fingerprintBatch(batch: MemoryBatch): string {
  return JSON.stringify({
    revision: batch.revision,
    publicEvent: batch.publicEvent,
    privateEvents: batch.privateEvents,
  })
}

export function batchEntries(batch: MemoryBatch): Evidence[] {
  const entries: Evidence[] = []
  if (batch.publicEvent) entries.push(batch.publicEvent)
  entries.push(...batch.privateEvents)
  return entries.sort(compareEvidence)
}

export function sameContent(left: Evidence, right: Evidence): boolean {
  return JSON.stringify(left) === JSON.stringify(right)
}

export function publicEvidence(
  eventIndex: number,
  event: PublicEvidence['event'],
  cardCountChanges: readonly number[],
  observedAtRequest: number,
): PublicEvidence {
  return {
    id: publicId(eventIndex),
    channel: 'public',
    eventIndex,
    event,
    cardCountChanges,
    observedAtRequest,
  }
}

export function privateEvidence(
  seatEventIndex: number,
  afterEventIndex: number,
  event: PrivateEvidence['event'],
  observedAtRequest: number,
): PrivateEvidence {
  return {
    id: privateId(seatEventIndex),
    channel: 'private',
    seatEventIndex,
    afterEventIndex,
    event,
    observedAtRequest,
  }
}
