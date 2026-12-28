/** Atomic seat memory: admit, maybe forget once, then enforce capacity. */
import { capacityFor, lambdaFor } from './config.ts'
import type { MemoryCoefficients } from './config.ts'
import { controlOf } from './control.ts'
import {
  batchEntries,
  compareEvidence,
  entryCode,
  fingerprintBatch,
  sameContent,
} from './evidence.ts'
import { compareEviction, hazardCacheOf, hazardOf } from './hazard.ts'
import { setOfEntry } from './claims.ts'
import type { ControlClass } from './control.ts'
import type {
  Evidence,
  MemoryBatch,
  MemoryDraw,
  ObservationFacts,
  SeatMemoryState,
} from './types.ts'

const UINT32 = 0x1_0000_0000

export function emptyMemory(
  memoryConfigId: string,
  rating: number,
): SeatMemoryState {
  return {
    memoryConfigId,
    rating,
    lastRevision: -1,
    nextPrivateIndex: 0,
    requestCount: 0,
    entries: [],
    lastBatchFingerprint: null,
  }
}

function freezeState(state: SeatMemoryState): SeatMemoryState {
  return Object.freeze({
    ...state,
    entries: Object.freeze(state.entries.map((entry) => Object.freeze(entry))),
  })
}

export function applyBatch(
  state: SeatMemoryState,
  batch: MemoryBatch,
  facts: ObservationFacts,
  draw: MemoryDraw,
  memory: MemoryCoefficients,
  playerId: string,
): SeatMemoryState {
  const fingerprint = fingerprintBatch(batch)
  if (batch.revision === state.lastRevision) {
    if (fingerprint === state.lastBatchFingerprint) return state
    throw new Error('The same revision was delivered with different content')
  }
  if (batch.revision !== state.lastRevision + 1) {
    throw new Error('Memory batches must arrive in revision order')
  }
  if (batch.publicEvent && batch.publicEvent.eventIndex !== batch.revision) {
    throw new Error('A public event must match its revision')
  }
  for (const [offset, entry] of batch.privateEvents.entries()) {
    if (entry.seatEventIndex !== state.nextPrivateIndex + offset) {
      throw new Error('Private events must arrive in seat order')
    }
    if (entry.afterEventIndex !== batch.revision) {
      throw new Error('A private event must name the current revision')
    }
  }

  const incoming = batchEntries(batch)
  const retained = new Map(state.entries.map((entry) => [entry.id, entry]))
  for (const entry of incoming) {
    const previous = retained.get(entry.id)
    if (previous && !sameContent(previous, entry)) {
      throw new Error(`Identity ${entry.id} arrived with different content`)
    }
    if (previous) {
      throw new Error(`Identity ${entry.id} was delivered again`)
    }
    retained.set(entry.id, entry)
  }

  let requestCount = state.requestCount
  if (batch.publicEvent?.event.kind === 'request_resolved') {
    requestCount += 1
  }
  let entries = [...retained.values()].sort(compareEvidence)
  const eligible =
    batch.publicEvent?.event.kind === 'request_resolved' ||
    batch.publicEvent?.event.kind === 'declaration_result'

  const controlBySet = new Map<number, ControlClass>()
  const controlFor = (entry: Evidence): ControlClass => {
    const setId = setOfEntry(entry)
    if (setId === null) return 'normal'
    const cached = controlBySet.get(setId)
    if (cached !== undefined) return cached
    const kind = controlOf(
      setId,
      entries,
      facts,
      batch.revision,
      state.rating,
      {
        halfLife: memory.confidenceHalfLife,
        cap: memory.confidenceCap,
      },
    ).kind
    controlBySet.set(setId, kind)
    return kind
  }

  if (lambdaFor(state.rating, memory) > 0 && eligible) {
    const cache = hazardCacheOf(entries)
    const kept: Evidence[] = []
    for (const entry of entries) {
      const control = controlFor(entry)
      const { probability } = hazardOf({
        entry,
        retained: entries,
        facts,
        playerId,
        rating: state.rating,
        requestCount,
        memory,
        control,
        cache,
      })
      const word = draw(batch.revision, entryCode(entry))
      if (word >= Math.floor(probability * UINT32)) kept.push(entry)
    }
    entries = kept
  }

  const limit = capacityFor(state.rating)
  if (limit !== null && entries.length > limit) {
    controlBySet.clear()
    const cache = hazardCacheOf(entries)
    const scored = entries.map((entry) => ({
      entry,
      score: hazardOf({
        entry,
        retained: entries,
        facts,
        playerId,
        rating: state.rating,
        requestCount,
        memory,
        control: controlFor(entry),
        cache,
      }).score,
    }))
    scored.sort(compareEviction)
    const drop = new Set(
      scored.slice(0, entries.length - limit).map(({ entry }) => entry.id),
    )
    entries = entries.filter((entry) => !drop.has(entry.id))
  }

  return freezeState({
    memoryConfigId: state.memoryConfigId,
    rating: state.rating,
    lastRevision: batch.revision,
    nextPrivateIndex: state.nextPrivateIndex + batch.privateEvents.length,
    requestCount,
    entries,
    lastBatchFingerprint: fingerprint,
  })
}

export function snapshotOf(state: SeatMemoryState): {
  public: 'all' | number[]
  own: 'all' | number[]
} {
  if (state.rating === 100) return { public: 'all', own: 'all' }
  return {
    public: state.entries.flatMap((entry) =>
      entry.channel === 'public' ? [entry.eventIndex] : [],
    ),
    own: state.entries.flatMap((entry) =>
      entry.channel === 'private' ? [entry.seatEventIndex] : [],
    ),
  }
}
