/**
 * Dedicated tactical holdout. It uses its own corpus namespace and authored
 * deals, and is never a training split.
 */
import type { CardId, PlayerId } from '@literature/game-engine/client'
import { cardsInSet } from '@literature/game-engine/client'
import { sha256Hex } from '../record/canonical.ts'
import { dealFingerprint } from '../record/split.ts'
import { deriveTables } from '../record/tables.ts'
import type { ReplayRow } from '../record/replay.ts'
import { playGame, SEATS } from '../runner/game.ts'
import { resolveConfig } from '../runner/config.ts'
import { collectVersions } from '../version.ts'
import { completePartialDeal, wordsForHands } from './deal.ts'

export const HOLDOUT_CORPUS = 'tactical-holdout'
export const HOLDOUT_SALT = 'tactical-holdout'

export interface HoldoutGame {
  readonly replay: ReplayRow
  readonly fingerprint: string
}

function ownersOf(
  hands: Readonly<Record<PlayerId, readonly CardId[]>>,
): number[] {
  const owners = Array<number>(54).fill(-1)
  const catalog = [
    ...cardsInSet(1),
    ...cardsInSet(2),
    ...cardsInSet(3),
    ...cardsInSet(4),
    ...cardsInSet(5),
    ...cardsInSet(6),
    ...cardsInSet(7),
    ...cardsInSet(8),
    ...cardsInSet(9),
  ]
  for (const seat of SEATS) {
    for (const card of hands[seat.playerId]) {
      owners[catalog.indexOf(card)] = seat.seatIndex
    }
  }
  return owners
}

export function playHoldoutGame(input: {
  readonly masterSeed: string
  readonly index: number
}): HoldoutGame {
  const deal = completePartialDeal({
    specified: {
      A1: cardsInSet(
        ((input.index % 9) + 1) as 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9,
      ),
    },
    masterSeed: input.masterSeed,
    corpus: HOLDOUT_CORPUS,
    index: input.index,
    starter: 'A1',
  })
  const randomWords = wordsForHands(
    SEATS.map((seat) => deal.hands[seat.playerId]),
    0,
  )
  const config = resolveConfig({
    corpus: HOLDOUT_CORPUS,
    games: 1,
    rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }],
  })
  const { replay } = playGame(
    {
      masterSeed: input.masterSeed,
      config,
      gameIndex: input.index,
      versions: collectVersions(),
    },
    {
      authored: {
        randomWords,
        provenance: 'authored_deal',
        dealGroupId: sha256Hex(
          `literature-holdout-deal/1|${input.masterSeed}|${input.index}`,
        ).slice(0, 32),
        gameId: sha256Hex(
          `literature-holdout-game/1|${input.masterSeed}|${input.index}`,
        ).slice(0, 32),
      },
    },
  )
  const tables = deriveTables(replay, HOLDOUT_SALT)
  if (tables.games[0]?.split !== 'tactical_holdout') {
    throw new Error('holdout game was not marked tactical_holdout')
  }
  return {
    replay,
    fingerprint: dealFingerprint(ownersOf(deal.hands)),
  }
}

export function holdoutIsolationFailures(
  holdout: readonly HoldoutGame[],
  others: readonly {
    fingerprint: string
    dealGroupId: string
    split: string
  }[],
): string[] {
  const failures: string[] = []
  const holdoutPrints = new Set(holdout.map((game) => game.fingerprint))
  const holdoutGroups = new Set(holdout.map((game) => game.replay.dealGroupId))
  for (const other of others) {
    if (holdoutPrints.has(other.fingerprint)) {
      failures.push('a holdout fingerprint appears in another split')
    }
    if (holdoutGroups.has(other.dealGroupId)) {
      failures.push('a holdout deal group appears in another split')
    }
    if (other.split === 'tactical_holdout') {
      failures.push('a non-holdout listing used the holdout split')
    }
  }
  return failures
}
