/**
 * Rating-100 information-set sampler.
 *
 * Target distribution: uniform over initial deals consistent with the acting
 * player's authorized history. This is not a behavioural posterior.
 *
 * Compatible private histories are feasibility alternatives. Selecting one
 * history that reproduces the public events is not statistical
 * marginalization, and original hidden private events are not reused.
 *
 * Lower ratings are unsupported. Incomplete searches are inconclusive.
 */
import type { CardId, PlayerId } from '@literature/game-engine/client'
import type { PlayerObservation } from '@literature/game-engine/client'
import type { PolicyMemory } from '../agents/types.ts'
import type { ReplayRow } from '../record/replay.ts'
import { SEATS } from '../runner/game.ts'
import { createStream } from '../rng/streams.ts'
import { CARD_IDS, compileConstraints } from './constraints.ts'
import { enumerateConstraints } from './search.ts'
import type { SearchBudget } from './search.ts'
import { replayAuthorized, verifyDeal } from './verify.ts'

export interface SampledWorld {
  readonly hands: Readonly<Record<PlayerId, readonly CardId[]>>
  readonly starter: PlayerId
}

export interface SamplerBudget {
  readonly samples: number
  readonly masterSeed: string
  readonly corpus: string
  readonly maxNodes?: number
  readonly maxMs?: number
  readonly maxSolutions?: number
  readonly retainAllUpTo?: number
}

export interface SamplerReport {
  readonly status: 'ok' | 'unsupported' | 'inconclusive' | 'failed'
  readonly reason: string | null
  readonly rating: number
  readonly method: 'opening_uniform' | 'enumeration' | null
  readonly targetDistribution: 'uniform_feasible_deals'
  readonly behaviouralPosterior: false
  readonly compatibleDealCount: string | null
  readonly enumerationComplete: boolean
  readonly worlds: readonly SampledWorld[]
  readonly worldWeight: number | null
  readonly samples: readonly SampledWorld[]
  readonly rawSampleCount: number
  readonly uniqueWorldCount: number
  readonly unknownInitialCards: number
  readonly searchNodes: number
  readonly privateHistory: 'none' | 'determined' | 'ambiguous' | 'unknown'
  readonly continuationSupported: boolean
  readonly compileMs: number
  readonly searchMs: number
  readonly verifyMs: number
  readonly elapsedMs: number
  readonly authorizedKey: string | null
}

export interface TranscriptStep {
  readonly command: ReplayRow['steps'][number]['command']
  readonly nowMs: number
  readonly randomWords: readonly number[]
}

const DEFAULT_SEARCH: SearchBudget = {
  maxNodes: 1_000_000,
  maxMs: 8_000,
  maxSolutions: 20_000,
}

export function transcriptOf(
  replay: ReplayRow,
  stepIndex: number,
): TranscriptStep[] {
  return replay.steps.slice(0, stepIndex).map((step) => ({
    command: step.command,
    nowMs: step.nowMs,
    randomWords: step.randomWords,
  }))
}

function emptyReport(
  status: SamplerReport['status'],
  reason: string,
  rating: number,
  started: number,
): SamplerReport {
  return {
    status,
    reason,
    rating,
    method: null,
    targetDistribution: 'uniform_feasible_deals',
    behaviouralPosterior: false,
    compatibleDealCount: null,
    enumerationComplete: false,
    worlds: [],
    worldWeight: null,
    samples: [],
    rawSampleCount: 0,
    uniqueWorldCount: 0,
    unknownInitialCards: 0,
    searchNodes: 0,
    privateHistory: 'unknown',
    continuationSupported: false,
    compileMs: 0,
    searchMs: 0,
    verifyMs: 0,
    elapsedMs: Date.now() - started,
    authorizedKey: null,
  }
}

function factorial(value: number): bigint {
  let result = 1n
  for (let next = 2; next <= value; next += 1) result *= BigInt(next)
  return result
}

function openingDealCount(): bigint {
  return factorial(45) / factorial(9) ** 5n
}

function worldFromOwners(
  owners: readonly number[],
  starter: PlayerId,
): SampledWorld {
  const hands = Object.fromEntries(
    SEATS.map((seat) => [seat.playerId, [] as CardId[]]),
  ) as Record<PlayerId, CardId[]>
  owners.forEach((seat, card) => {
    hands[SEATS[seat].playerId].push(CARD_IDS[card])
  })
  return { hands, starter }
}

function worldKey(world: SampledWorld): string {
  return SEATS.map(
    (seat) =>
      `${seat.playerId}:${[...(world.hands[seat.playerId] ?? [])].sort().join(',')}`,
  ).join('|')
}

function shuffle<T>(items: readonly T[], next: (bound: number) => number): T[] {
  const copy = items.slice()
  for (let index = copy.length - 1; index > 0; index -= 1) {
    const swap = next(index + 1)
    const current = copy[index]
    copy[index] = copy[swap]
    copy[swap] = current
  }
  return copy
}

function openingWorld(
  actorId: PlayerId,
  ownHand: readonly CardId[],
  starter: PlayerId,
  next: (bound: number) => number,
): SampledWorld {
  const held = new Set(ownHand)
  const rest = shuffle(
    CARD_IDS.filter((card) => !held.has(card)),
    next,
  )
  const hands = Object.fromEntries(
    SEATS.map((seat) => [seat.playerId, [] as CardId[]]),
  ) as Record<PlayerId, CardId[]>
  hands[actorId] = [...ownHand]
  const others = SEATS.filter((seat) => seat.playerId !== actorId)
  others.forEach((seat, index) => {
    hands[seat.playerId] = rest.slice(index * 9, index * 9 + 9)
  })
  return { hands, starter }
}

function drawIndex(next: (bound: number) => number, size: number): number {
  return next(size)
}

export function sampleInformationSet(input: {
  readonly rating: number
  readonly actorId: PlayerId
  readonly memory: PolicyMemory
  readonly observation: PlayerObservation
  readonly gameId: string
  readonly startTimeMs: number
  readonly budget: SamplerBudget
}): SamplerReport {
  const started = Date.now()
  if (input.rating !== 100) {
    return emptyReport(
      'unsupported',
      'V1 information-set estimates cover rating 100 only',
      input.rating,
      started,
    )
  }

  const compileStarted = Date.now()
  let compiled
  try {
    compiled = compileConstraints(
      input.actorId,
      input.memory,
      input.observation,
    )
  } catch (error) {
    return emptyReport(
      'failed',
      error instanceof Error ? error.message : 'constraint compilation failed',
      100,
      started,
    )
  }
  const compileMs = Date.now() - compileStarted
  const budget: SearchBudget = {
    maxNodes: input.budget.maxNodes ?? DEFAULT_SEARCH.maxNodes,
    maxMs: input.budget.maxMs ?? DEFAULT_SEARCH.maxMs,
    maxSolutions: input.budget.maxSolutions ?? DEFAULT_SEARCH.maxSolutions,
  }
  const retainAllUpTo = input.budget.retainAllUpTo ?? 256
  const stream = createStream({
    masterSeed: input.budget.masterSeed,
    corpus: input.budget.corpus,
    scope: 'game',
    index: 0,
    stream: 'deal',
  })
  let tick = 0
  const next = (bound: number) => stream.source(++tick).int(bound)

  const opening =
    input.memory.publicEvents.length === 1 &&
    input.memory.publicEvents[0]?.event.kind === 'game_started'

  if (opening) {
    const samples: SampledWorld[] = []
    for (let index = 0; index < input.budget.samples; index += 1) {
      samples.push(
        openingWorld(
          input.actorId,
          compiled.ownHand.length === 9
            ? compiled.ownHand
            : input.observation.ownHand,
          compiled.starter,
          next,
        ),
      )
    }
    const verifyStarted = Date.now()
    for (const world of samples) {
      const checked = verifyDeal(
        world,
        input.actorId,
        input.memory,
        input.observation.ownHand,
        input.gameId,
        input.startTimeMs,
      )
      if (!checked.ok) {
        return {
          ...emptyReport(
            'failed',
            checked.reason ?? 'opening verification failed',
            100,
            started,
          ),
          compileMs,
          authorizedKey: compiled.key,
        }
      }
    }
    return {
      status: 'ok',
      reason: null,
      rating: 100,
      method: 'opening_uniform',
      targetDistribution: 'uniform_feasible_deals',
      behaviouralPosterior: false,
      compatibleDealCount: openingDealCount().toString(),
      enumerationComplete: false,
      worlds: [],
      worldWeight: null,
      samples,
      rawSampleCount: samples.length,
      uniqueWorldCount: new Set(samples.map(worldKey)).size,
      unknownInitialCards: 45,
      searchNodes: 0,
      privateHistory: 'none',
      continuationSupported: true,
      compileMs,
      searchMs: 0,
      verifyMs: Date.now() - verifyStarted,
      elapsedMs: Date.now() - started,
      authorizedKey: compiled.key,
    }
  }

  const searched = enumerateConstraints(compiled, budget)
  if (!searched.complete) {
    return {
      ...emptyReport(
        'inconclusive',
        searched.reason ?? 'search budget exceeded',
        100,
        started,
      ),
      unknownInitialCards: compiled.unknownCards.length,
      searchNodes: searched.nodes,
      compileMs,
      searchMs: searched.elapsedMs,
      authorizedKey: compiled.key,
    }
  }

  const verifyStarted = Date.now()
  const accepted: SampledWorld[] = []
  let privateHistory: SamplerReport['privateHistory'] = 'none'
  for (const owners of searched.solutions) {
    const world = worldFromOwners(owners, compiled.starter)
    const checked = verifyDeal(
      world,
      input.actorId,
      input.memory,
      input.observation.ownHand,
      input.gameId,
      input.startTimeMs,
    )
    if (!checked.ok) continue
    accepted.push(world)
    if (checked.privateHistory === 'ambiguous') privateHistory = 'ambiguous'
    else if (
      checked.privateHistory === 'determined' &&
      privateHistory === 'none'
    ) {
      privateHistory = 'determined'
    }
  }
  const verifyMs = Date.now() - verifyStarted

  if (accepted.length === 0) {
    return {
      ...emptyReport(
        'failed',
        'no deal consistent with the authorized history',
        100,
        started,
      ),
      compatibleDealCount: '0',
      enumerationComplete: true,
      unknownInitialCards: compiled.unknownCards.length,
      searchNodes: searched.nodes,
      compileMs,
      searchMs: searched.elapsedMs,
      verifyMs,
      authorizedKey: compiled.key,
    }
  }

  const retain = accepted.length <= retainAllUpTo
  const worlds = retain ? accepted : []
  const samples: SampledWorld[] = []
  if (retain) {
    samples.push(...accepted)
  } else {
    for (let index = 0; index < input.budget.samples; index += 1) {
      samples.push(accepted[drawIndex(next, accepted.length)])
    }
  }

  return {
    status: 'ok',
    reason: null,
    rating: 100,
    method: 'enumeration',
    targetDistribution: 'uniform_feasible_deals',
    behaviouralPosterior: false,
    compatibleDealCount: String(accepted.length),
    enumerationComplete: true,
    worlds,
    worldWeight: retain ? 1 / accepted.length : null,
    samples,
    rawSampleCount: samples.length,
    uniqueWorldCount: new Set(samples.map(worldKey)).size,
    unknownInitialCards: compiled.unknownCards.length,
    searchNodes: searched.nodes,
    privateHistory,
    continuationSupported: privateHistory !== 'ambiguous',
    compileMs,
    searchMs: searched.elapsedMs,
    verifyMs,
    elapsedMs: Date.now() - started,
    authorizedKey: compiled.key,
  }
}

export function reconstructSeatMemory(
  world: SampledWorld,
  seatId: PlayerId,
  actorId: PlayerId,
  memory: PolicyMemory,
): PolicyMemory {
  if (seatId === actorId) {
    return {
      publicEvents: memory.publicEvents,
      ownEvents: memory.ownEvents,
    }
  }
  return {
    publicEvents: memory.publicEvents,
    ownEvents: [
      {
        afterEventIndex: 0,
        event: {
          kind: 'initial_hand',
          cards: world.hands[seatId] ?? [],
        },
      },
    ],
  }
}

export function seatMemoryFromWorld(
  world: SampledWorld,
  seatId: PlayerId,
  actorId: PlayerId,
  memory: PolicyMemory,
  ownHand: readonly CardId[],
  gameId: string,
  startTimeMs: number,
): PolicyMemory | null {
  const replayed = replayAuthorized(
    world,
    actorId,
    memory,
    ownHand,
    gameId,
    startTimeMs,
  )
  if (!replayed.ok || replayed.privateHistory === 'ambiguous') return null
  return {
    publicEvents: memory.publicEvents,
    ownEvents: replayed.ownEvents[seatId] ?? [],
  }
}

export function verifyWorld(
  world: SampledWorld,
  actorId: PlayerId,
  memory: PolicyMemory,
  observationHand: readonly CardId[],
  gameId: string,
  startTimeMs: number,
): boolean {
  return verifyDeal(
    world,
    actorId,
    memory,
    observationHand,
    gameId,
    startTimeMs,
  ).ok
}
