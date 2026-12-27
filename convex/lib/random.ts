const RANDOM_TAPE_LENGTH = 256

export function createRandomTape(length = RANDOM_TAPE_LENGTH): number[] {
  const words = new Uint32Array(length)
  crypto.getRandomValues(words)
  return Array.from(words)
}

export function digestPayload(value: unknown): string {
  return JSON.stringify(value)
}
