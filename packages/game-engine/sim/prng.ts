export function createPrng(seed: number): () => number {
  let state = seed >>> 0
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0
    return state
  }
}

export function tapeFromSeed(seed: number, count: number): number[] {
  const next = createPrng(seed)
  return Array.from({ length: count }, () => next())
}
