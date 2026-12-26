export function createSeededRng(seed: number): () => number {
  let state = seed >>> 0
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0
    return state
  }
}

export function pickIndex(rng: () => number, length: number): number {
  if (length <= 0) return 0
  return Math.floor((rng() / 0x1_0000_0000) * length)
}
