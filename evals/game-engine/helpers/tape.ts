export function tapeFromSeed(seed: number, count: number): number[] {
  let state = seed >>> 0
  return Array.from({ length: count }, () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0
    return state
  })
}

export function sequentialTape(count: number, start = 1): number[] {
  return Array.from({ length: count }, (_, index) => (start + index * 17) >>> 0)
}
