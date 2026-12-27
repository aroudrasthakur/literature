/** Plays one game and turns it into the text of its rows in every table. */
import { canonicalJson } from '../record/canonical.ts'
import { TABLE_NAMES } from '../record/schema.ts'
import type { TableName } from '../record/schema.ts'
import { deriveTables } from '../record/tables.ts'
import { playGame } from './game.ts'
import type { GameRequest, GameSummary } from './game.ts'

export interface TableText {
  readonly text: string
  readonly rows: number
}

export interface SerializedGame {
  readonly tables: Readonly<Record<TableName, TableText>>
  readonly summary: GameSummary
}

export function toText(rows: readonly unknown[]): TableText {
  return {
    text: rows.map((row) => `${canonicalJson(row)}\n`).join(''),
    rows: rows.length,
  }
}

export function serializeGame(request: GameRequest): SerializedGame {
  const { replay, summary } = playGame(request)
  const rows = {
    replays: [replay],
    ...deriveTables(replay, request.config.splitSalt),
  }
  return {
    tables: Object.fromEntries(
      TABLE_NAMES.map((table) => [table, toText(rows[table])]),
    ) as Record<TableName, TableText>,
    summary,
  }
}
