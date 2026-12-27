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

export function contextOf(
  entry: Evidence,
  publicByIndex: ReadonlyMap<number, PublicEvidence>,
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
  const row = publicByIndex.get(entry.eventIndex) ?? entry
  if (row.event.kind === 'volunteered') {
    let setId: number | undefined
    for (let index = row.eventIndex; index >= 0; index -= 1) {
      const earlier = publicByIndex.get(index)
      if (earlier?.event.kind === 'set_locked') {
        setId = earlier.event.setId
        break
      }
      if (earlier?.event.kind === 'declaration_result') break
    }
    return setId === undefined ? undefined : { setId }
  }
  if (row.event.kind === 'ballot_counted') {
    let purpose: string | undefined
    let round: number | undefined
    let setId: number | undefined
    for (let index = row.eventIndex; index >= 0; index -= 1) {
      const earlier = publicByIndex.get(index)
      if (!earlier) continue
      if (earlier.event.kind === 'voting_status') {
        purpose = earlier.event.purpose
        round = earlier.event.round
      }
      if (
        earlier.event.kind === 'set_locked' &&
        earlier.event.mode === 'endgame'
      ) {
        setId = earlier.event.setId
      }
      if (purpose) break
    }
    if (!purpose || round === undefined) return undefined
    return setId === undefined ? { purpose, round } : { purpose, round, setId }
  }
  if (row.event.kind === 'vote_result') {
    let purpose: string | undefined
    for (let index = row.eventIndex; index >= 0; index -= 1) {
      const earlier = publicByIndex.get(index)
      if (earlier?.event.kind === 'voting_status') {
        purpose = earlier.event.purpose
        break
      }
    }
    return purpose ? { purpose } : undefined
  }
  return undefined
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
  const publicByIndex = new Map(
    entries.flatMap((entry) =>
      entry.channel === 'public' ? [[entry.eventIndex, entry] as const] : [],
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
        context: contextOf(entry, publicByIndex),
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
        context: contextOf(entry, publicByIndex),
      },
    ]
  })
  return {
    publicEntries,
    privateEntries,
    pacing: pacingOf(awarded, entries, cursor),
  }
}
