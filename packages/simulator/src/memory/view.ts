/** One decision view from the current observation and retained entries. */
import type { Evidence, PublicEvidence, PrivateEvidence } from './types.ts'

export interface ViewEntry {
  readonly id: string
  readonly eventsAgo: number
  readonly missingLater: number
  readonly requestsAgo?: number
  readonly event: PublicEvidence['event'] | PrivateEvidence['event']
  readonly cardCountChanges?: readonly number[]
  readonly context?: Readonly<Record<string, string | number>>
}

export interface DecisionMemoryView {
  readonly publicEntries: readonly ViewEntry[]
  readonly privateEntries: readonly ViewEntry[]
  readonly pacing:
    | { readonly known: true; readonly events: number }
    | { readonly known: false }
}

function missingLater(
  eventIndex: number,
  retained: ReadonlySet<number>,
  cursor: number,
): number {
  let missing = 0
  for (let index = eventIndex + 1; index <= cursor; index += 1) {
    if (!retained.has(index)) missing += 1
  }
  return missing
}

function requestsAgoOf(
  eventIndex: number,
  entries: readonly Evidence[],
  cursor: number,
  retained: ReadonlySet<number>,
): number | undefined {
  if (missingLater(eventIndex, retained, cursor) > 0) return undefined
  let count = 0
  for (const entry of entries) {
    if (entry.channel !== 'public') continue
    if (entry.eventIndex <= eventIndex || entry.eventIndex > cursor) continue
    if (entry.event.kind === 'request_resolved') count += 1
  }
  return count
}

/** Context comes from this entry alone. A missing field drops the inference. */
export function contextOf(
  entry: Evidence,
): Readonly<Record<string, string | number>> | undefined {
  if (entry.channel === 'private') {
    if (entry.event.kind === 'own_ballot') {
      return { purpose: entry.event.purpose, round: entry.event.round }
    }
    if (entry.event.kind === 'own_declaration') {
      return { setId: entry.event.setId }
    }
    return undefined
  }
  return entry.context
}

export function pacingOf(
  awarded: number,
  entries: readonly Evidence[],
  cursor: number,
): DecisionMemoryView['pacing'] {
  if (awarded === 0) return { known: true, events: cursor }
  const retained = new Set(
    entries.flatMap((entry) =>
      entry.channel === 'public' ? [entry.eventIndex] : [],
    ),
  )
  const latest = [...entries]
    .reverse()
    .find(
      (entry) =>
        entry.channel === 'public' && entry.event.kind === 'declaration_result',
    )
  if (!latest || latest.channel !== 'public') return { known: false }
  if (missingLater(latest.eventIndex, retained, cursor) > 0) {
    return { known: false }
  }
  return { known: true, events: cursor - latest.eventIndex }
}

export function buildMemoryView(
  entries: readonly Evidence[],
  cursor: number,
  awarded: number,
): DecisionMemoryView {
  const retained = new Set(
    entries.flatMap((entry) =>
      entry.channel === 'public' ? [entry.eventIndex] : [],
    ),
  )
  const publicEntries = entries.flatMap((entry) => {
    if (entry.channel !== 'public') return []
    const missing = missingLater(entry.eventIndex, retained, cursor)
    const requestsAgo = requestsAgoOf(
      entry.eventIndex,
      entries,
      cursor,
      retained,
    )
    return [
      {
        id: entry.id,
        eventsAgo: cursor - entry.eventIndex,
        missingLater: missing,
        ...(requestsAgo === undefined ? {} : { requestsAgo }),
        event: entry.event,
        cardCountChanges: entry.cardCountChanges,
        context: contextOf(entry),
      },
    ]
  })
  const privateEntries = entries.flatMap((entry) => {
    if (entry.channel !== 'private') return []
    const missing = missingLater(entry.afterEventIndex, retained, cursor)
    const requestsAgo = requestsAgoOf(
      entry.afterEventIndex,
      entries,
      cursor,
      retained,
    )
    return [
      {
        id: entry.id,
        eventsAgo: cursor - entry.afterEventIndex,
        missingLater: missing,
        ...(requestsAgo === undefined ? {} : { requestsAgo }),
        event: entry.event,
        context: contextOf(entry),
      },
    ]
  })
  return {
    publicEntries,
    privateEntries,
    pacing: pacingOf(awarded, entries, cursor),
  }
}
