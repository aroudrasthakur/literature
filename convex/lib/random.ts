const RANDOM_TAPE_LENGTH = 256

export function createRandomTape(length = RANDOM_TAPE_LENGTH): number[] {
  const words = new Uint32Array(length)
  crypto.getRandomValues(words)
  return Array.from(words)
}

export function digestPayload(value: unknown): string {
  return JSON.stringify(canonicalize(value))
}

function canonicalize(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map((entry) => canonicalize(entry))
  }
  if (value !== null && typeof value === 'object') {
    const record = value as Record<string, unknown>
    const sorted: Record<string, unknown> = {}
    for (const key of Object.keys(record).sort()) {
      sorted[key] = canonicalize(record[key])
    }
    return sorted
  }
  return value
}
