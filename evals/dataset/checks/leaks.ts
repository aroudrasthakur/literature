/** Deliberate leaks. Each one must make the named check fail. */
import { buildActorInput, deriveTables } from '@literature/simulator'
import type { DerivedTables } from '@literature/simulator'
import {
  allowlistFailures,
  auditGames,
  buildAt,
  metadataFailures,
  rowFailures,
} from './isolation.ts'
import type { BuildInput, Game } from './isolation.ts'

interface Leak {
  /** Text that the failing check must report. */
  readonly expect: string
  readonly failures: (games: readonly Game[], masterSeed: string) => string[]
}

/** Changes stored rows, then runs the row checks. */
function inRows(
  expect: string,
  change: (tables: DerivedTables, masterSeed: string) => DerivedTables | null,
): Leak {
  return {
    expect,
    failures: (games, masterSeed) => {
      for (const { replay, tables } of games) {
        const changed = change(tables, masterSeed)
        if (changed) {
          return rowFailures({ replay, tables: changed }, masterSeed)
        }
      }
      throw new Error('no game offers a place for this leak')
    },
  }
}

/** Replaces the actor loader with one that adds something. */
function inLoader(
  expect: string,
  extra: (...args: Parameters<BuildInput>) => object,
): Leak {
  return {
    expect,
    failures: (games, masterSeed) =>
      auditGames(games.slice(0, 2), masterSeed, 4, (...args) => ({
        ...buildActorInput(...args),
        ...extra(...args),
      })).failures,
  }
}

function replaceAt<T>(
  rows: readonly T[],
  index: number,
  change: (row: T) => object,
): T[] | null {
  return index < 0
    ? null
    : rows.map((row, at) => (at === index ? (change(row) as T) : row))
}

function publicRow(
  find: (row: DerivedTables['public_events'][number]) => boolean,
  change: (row: DerivedTables['public_events'][number]) => object,
) {
  return (tables: DerivedTables): DerivedTables | null => {
    const { public_events } = tables
    const rows = replaceAt(public_events, public_events.findIndex(find), change)
    return rows && { ...tables, public_events: rows }
  }
}

const extraInputField = (field: string, value: unknown) =>
  inRows(
    `.${field}: expected no such field`,
    (tables) =>
      ({
        ...tables,
        actor_inputs: tables.actor_inputs.map((row) => ({
          ...row,
          [field]: value,
        })),
      }) as DerivedTables,
  )

export const PLANTED_LEAKS: Readonly<Record<string, Leak>> = {
  'the master seed inside an ID': inRows(
    'contains part of the master seed',
    (tables, masterSeed) => ({
      ...tables,
      actor_inputs: tables.actor_inputs.map((row) => ({
        ...row,
        decisionId: masterSeed.slice(0, 32),
      })),
    }),
  ),
  'the voter of a counted ballot': inRows(
    '.voterId: expected no such field',
    publicRow(
      ({ event }) => event.kind === 'ballot_counted',
      (row) => ({ ...row, event: { ...row.event, voterId: 'A1' } }),
    ),
  ),
  'a ballot that closed its round': inRows(
    'no public tally change',
    (tables) => {
      const closing = tables.behavior.find(
        ({ action, resultEventIndex }) =>
          action?.type === 'CAST_VOTE' &&
          tables.public_events[Number(resultEventIndex)].event.kind !==
            'ballot_counted',
      )
      if (closing?.action?.type !== 'CAST_VOTE') return null
      const { candidateId } = closing.action
      return publicRow(
        ({ eventIndex }) => eventIndex === closing.resultEventIndex,
        (row) => ({ ...row, event: { kind: 'ballot_counted', candidateId } }),
      )(tables)
    },
  ),
  'final hands in the last view': inRows(
    '.finalHands: expected no such field',
    publicRow(
      ({ event }) => event.kind === 'game_finished',
      (row) => ({ ...row, view: { ...row.view, finalHands: [] } }),
    ),
  ),
  'a cursor that includes the result': inRows(
    'not just before the action',
    (tables) => ({
      ...tables,
      actor_inputs: tables.actor_inputs.map((row) => ({
        ...row,
        eventCursor: row.eventCursor + 1,
      })),
    }),
  ),
  'the policy identity': extraInputField('policyId', 'random-legal/1'),
  'a scenario tag': extraInputField('tags', ['trap']),
  'a truncation flag': extraInputField('truncated', true),
  'why a deadline passed': extraInputField('expiryCause', 'overrun'),
  'what other seats did with their turns': {
    expect: 'depends on restricted metadata',
    failures: (games) =>
      metadataFailures(games[0], (replay, salt) => {
        const tables = deriveTables(replay, salt)
        return {
          ...tables,
          public_events: tables.public_events.map((row, index) => ({
            ...row,
            atMs: row.atMs + (replay.steps[index - 1]?.turns.length ?? 0),
          })),
        }
      }),
  },
  'policy identity inside an allowed field': {
    expect: 'depends on restricted metadata',
    failures: (games) =>
      metadataFailures(games[0], (replay, salt) => {
        const tables = deriveTables(replay, salt)
        const memoryConfigId = replay.roster[0].policyId
        return {
          ...tables,
          actor_inputs: tables.actor_inputs.map((row) => ({
            ...row,
            memoryConfigId,
          })),
        }
      }),
  },
  'another seat’s ballot in the private history': inRows(
    'belongs to another seat',
    (tables) => {
      const { seat_events } = tables
      const rows = replaceAt(
        seat_events,
        seat_events.findIndex(({ event }) => event.kind === 'own_ballot'),
        (row) => ({ ...row, seatId: row.seatId === 'A1' ? 'A2' : 'A1' }),
      )
      return rows && { ...tables, seat_events: rows }
    },
  ),
  'every initial hand': inLoader(
    'depends on hidden cards',
    (_input, _events, seatEvents) => ({
      privateHistory: seatEvents
        .filter(({ event }) => event.kind === 'initial_hand')
        .map(({ event }) => event),
    }),
  ),
  'the length of the game': inLoader(
    'depends on later events',
    (_input, events) => ({ history: [{ eventsAgo: events.length }] }),
  ),
  'a forgotten event': inLoader(
    'depends on a forgotten event',
    (input, events) => ({
      history: events
        .slice(0, input.eventCursor + 1)
        .map(({ cardCountChanges }) => ({ cardCountChanges })),
    }),
  ),
  'a tactical estimate': inLoader('field tacticalEstimate', () => ({
    tacticalEstimate: 0.2,
  })),
  'an experimental tactical target': inLoader(
    'field experimentalTacticalTarget',
    () => ({
      experimentalTacticalTarget: true,
    }),
  ),
  'an actual-state estimate': inLoader('field actualStateEstimate', () => ({
    actualStateEstimate: 0.4,
  })),
  'a privileged detector result': inLoader('field privilegedDetector', () => ({
    privilegedDetector: 'supported_sacrifice',
  })),
  'a tactical holdout marker': extraInputField('split', 'tactical_holdout'),
  'the absolute seat': {
    expect: 'text outside the allowlist',
    failures: ([{ tables }]) =>
      allowlistFailures(
        JSON.parse(
          buildAt(
            (input, ...rest) => ({
              ...buildActorInput(input, ...rest),
              seat: input.seatId,
            }),
            tables,
            0,
          ),
        ),
      ),
  },
}

/** Leaks that no check reported, which would mean the checks are too weak. */
export function missedLeaks(
  games: readonly Game[],
  masterSeed: string,
): string[] {
  return Object.entries(PLANTED_LEAKS)
    .filter(
      ([, leak]) =>
        !leak
          .failures(games, masterSeed)
          .some((failure) => failure.includes(leak.expect)),
    )
    .map(([name]) => `not caught: ${name}`)
}
