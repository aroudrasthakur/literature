/**
 * Reuse of validated information sets. The cache key is the authorized
 * information identity plus the sampler budget. Hidden deals are not keys.
 */
import type { PlayerObservation } from '@literature/game-engine/client'
import type { PlayerId } from '@literature/game-engine/client'
import type { PolicyMemory } from '../agents/types.ts'
import { authorizedKey, compileConstraints } from './constraints.ts'
import { sampleInformationSet } from './information.ts'
import type { SamplerBudget, SamplerReport } from './information.ts'

export interface CheapFilter {
  readonly enumerate: boolean
  readonly reason: string | null
  readonly unknownCards: number | null
  readonly authorizedKey: string | null
  readonly compileMs: number
}

export function cheapAuthorizedFilter(input: {
  readonly rating: number
  readonly actorId: PlayerId
  readonly memory: PolicyMemory
  readonly observation: PlayerObservation
}): CheapFilter {
  const started = Date.now()
  if (input.rating !== 100) {
    return {
      enumerate: false,
      reason: 'rating below 100 is unsupported',
      unknownCards: null,
      authorizedKey: null,
      compileMs: Date.now() - started,
    }
  }
  const compiled = compileConstraints(
    input.actorId,
    input.memory,
    input.observation,
  )
  return {
    enumerate: true,
    reason: continuationBlock(input.memory),
    unknownCards: compiled.unknownCards.length,
    authorizedKey: compiled.key,
    compileMs: Date.now() - started,
  }
}

/** Public events that make V1 continuation unsupported. */
export function continuationBlock(memory: PolicyMemory): string | null {
  for (const entry of memory.publicEvents) {
    if (
      entry.event.kind === 'declaration_result' &&
      entry.event.outcome === 'incorrect'
    ) {
      return 'incorrect declaration leaves continuation unsupported'
    }
    if (entry.event.kind === 'ballot_counted') {
      return 'unseen ballots leave continuation unsupported'
    }
  }
  return null
}

export class InformationSetCache {
  readonly #entries = new Map<string, SamplerReport>()
  hits = 0
  misses = 0

  keyOf(
    actorId: PlayerId,
    memory: PolicyMemory,
    ownHand: PlayerObservation['ownHand'],
    budget: SamplerBudget,
  ): string {
    return JSON.stringify({
      authorized: authorizedKey(actorId, memory, ownHand),
      samples: budget.samples,
      masterSeed: budget.masterSeed,
      corpus: budget.corpus,
      maxNodes: budget.maxNodes ?? null,
      maxMs: budget.maxMs ?? null,
      maxSolutions: budget.maxSolutions ?? null,
      retainAllUpTo: budget.retainAllUpTo ?? null,
    })
  }

  sample(input: {
    readonly rating: number
    readonly actorId: PlayerId
    readonly memory: PolicyMemory
    readonly observation: PlayerObservation
    readonly gameId: string
    readonly startTimeMs: number
    readonly budget: SamplerBudget
  }): SamplerReport {
    const key = this.keyOf(
      input.actorId,
      input.memory,
      input.observation.ownHand,
      input.budget,
    )
    const cached = this.#entries.get(key)
    if (cached) {
      this.hits += 1
      return cached
    }
    this.misses += 1
    const sampled = sampleInformationSet(input)
    if (sampled.enumerationComplete) {
      this.#entries.set(key, sampled)
    }
    return sampled
  }
}
