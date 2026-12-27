/**
 * Named deterministic random streams: SHA-256 in counter mode.
 *
 *   key      = SHA-256("literature-rng/v1|<seed>|<corpus>/<scope>|<index>|<stream>|<seat or ->")
 *   block(c) = SHA-256(key || uint64_be(c))   -> eight big-endian uint32 words
 *   c        = position * 2^32 + subPosition * 2^8 + block
 *
 * A position is tied to an event (an engine revision, a decision number), so an
 * extra draw in one place cannot shift the words used anywhere else.
 *
 * Changing any of this changes every generated game: bump STREAM_VERSION.
 */
import { createHash, randomBytes } from 'node:crypto'

export const STREAM_VERSION = 'literature-rng/v1'

export type StreamName =
  | 'deal'
  | 'fallback'
  | 'policy'
  | 'order'
  | 'timing'
  | 'wait'
  | 'memory'
  | 'difficulty'
  | 'roster'
  | 'id'

export type StreamScope = 'deal' | 'game'

export interface StreamAddress {
  /** 64 lowercase hex characters. Restricted: never give it to a policy. */
  readonly masterSeed: string
  readonly corpus: string
  readonly scope: StreamScope
  readonly index: number
  readonly stream: StreamName
  readonly seat?: number
}

export interface RandomSource {
  /** Uniform integer in [0, bound). */
  readonly int: (bound: number) => number
}

export interface RandomStream {
  readonly words: (
    count: number,
    position?: number,
    subPosition?: number,
  ) => number[]
  readonly source: (position?: number, subPosition?: number) => RandomSource
}

const MASTER_SEED_PATTERN = /^[0-9a-f]{64}$/
const CORPUS_PATTERN = /^[a-z0-9][a-z0-9-]{0,63}$/
const UINT32_RANGE = 0x1_0000_0000
const WORDS_PER_BLOCK = 8
const BLOCKS_PER_POSITION = 256
const SUB_POSITIONS = 0x100_0000

export function parseMasterSeed(value: unknown): string {
  if (typeof value !== 'string' || !MASTER_SEED_PATTERN.test(value)) {
    // The value itself is deliberately left out of the message.
    throw new Error('Master seed must be 64 lowercase hex characters')
  }
  return value
}

export function newMasterSeed(): string {
  return randomBytes(32).toString('hex')
}

export function parseCorpus(value: unknown): string {
  if (typeof value !== 'string' || !CORPUS_PATTERN.test(value)) {
    throw new Error('Corpus must match [a-z0-9][a-z0-9-]{0,63}')
  }
  return value
}

/**
 * Rejection sampling, identical to the engine's: words at or above the largest
 * multiple of `bound` are discarded, so the remainder has no modulo bias.
 */
export function boundedInt(nextWord: () => number, bound: number): number {
  if (!Number.isInteger(bound) || bound < 1 || bound > UINT32_RANGE) {
    throw new RangeError(`Invalid random bound: ${bound}`)
  }
  if (bound === 1) return 0
  const limit = Math.floor(UINT32_RANGE / bound) * bound
  for (;;) {
    const word = nextWord()
    if (word < limit) return word % bound
  }
}

function assertBelow(name: string, value: number, limit: number): void {
  if (!Number.isInteger(value) || value < 0 || value >= limit) {
    throw new RangeError(`${name} out of range: ${value}`)
  }
}

export function createStream(address: StreamAddress): RandomStream {
  const masterSeed = parseMasterSeed(address.masterSeed)
  const corpus = parseCorpus(address.corpus)
  assertBelow('index', address.index, Number.MAX_SAFE_INTEGER)
  const seat = address.seat === undefined ? '-' : String(address.seat)
  const key = createHash('sha256')
    .update(
      [
        STREAM_VERSION,
        masterSeed,
        `${corpus}/${address.scope}`,
        address.index,
        address.stream,
        seat,
      ].join('|'),
    )
    .digest()

  function block(
    position: number,
    subPosition: number,
    blockIndex: number,
  ): Buffer {
    assertBelow('block', blockIndex, BLOCKS_PER_POSITION)
    const counter = Buffer.alloc(8)
    counter.writeUInt32BE(position, 0)
    counter.writeUInt32BE(subPosition * BLOCKS_PER_POSITION + blockIndex, 4)
    return createHash('sha256').update(key).update(counter).digest()
  }

  /** Sequential words starting at a position. */
  function reader(position: number, subPosition: number): () => number {
    assertBelow('position', position, UINT32_RANGE)
    assertBelow('subPosition', subPosition, SUB_POSITIONS)
    let buffer: Buffer | null = null
    let drawn = 0
    return () => {
      const offset = drawn % WORDS_PER_BLOCK
      if (offset === 0) {
        buffer = block(position, subPosition, drawn / WORDS_PER_BLOCK)
      }
      drawn += 1
      return (buffer as Buffer).readUInt32BE(offset * 4)
    }
  }

  return Object.freeze({
    words(count: number, position = 0, subPosition = 0): number[] {
      const next = reader(position, subPosition)
      return Array.from({ length: count }, next)
    },
    source(position = 0, subPosition = 0): RandomSource {
      const next = reader(position, subPosition)
      // A frozen closure: holders can draw, but cannot reach the key.
      return Object.freeze({
        int: (bound: number) => boundedInt(next, bound),
      })
    },
  })
}
