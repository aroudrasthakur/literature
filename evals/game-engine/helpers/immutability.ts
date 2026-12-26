import type { GameState } from '@literature/game-engine'

export function snapshotState(state: GameState): string {
  return JSON.stringify(state)
}

export function inputUnchanged(state: GameState, before: string): boolean {
  return JSON.stringify(state) === before
}

function collectRefs(
  value: unknown,
  refs: Set<object>,
  seen: Set<object>,
): void {
  if (value === null || typeof value !== 'object') return
  if (seen.has(value)) return
  seen.add(value)
  refs.add(value)
  if (Array.isArray(value)) {
    for (const item of value) collectRefs(item, refs, seen)
    return
  }
  for (const item of Object.values(value)) collectRefs(item, refs, seen)
}

export function sharedMutablePaths(
  previous: GameState,
  next: GameState,
): string[] {
  const previousRefs = new Set<object>()
  collectRefs(previous, previousRefs, new Set())
  const shared: string[] = []
  const visit = (value: unknown, path: string, seen: Set<object>) => {
    if (value === null || typeof value !== 'object') return
    if (seen.has(value)) return
    seen.add(value)
    if (previousRefs.has(value)) shared.push(path)
    if (Array.isArray(value)) {
      value.forEach((item, index) => visit(item, `${path}[${index}]`, seen))
      return
    }
    for (const [key, item] of Object.entries(value)) {
      visit(item, `${path}.${key}`, seen)
    }
  }
  visit(next, 'state', new Set())
  return shared
}

export function immutabilityFailure(
  previous: GameState,
  before: string,
  next?: GameState,
): string | null {
  if (!inputUnchanged(previous, before)) {
    return 'input state mutated'
  }
  if (next) {
    const shared = sharedMutablePaths(previous, next)
    if (shared.length > 0) {
      return `returned state shares mutable references: ${shared.join(', ')}`
    }
  }
  return null
}
