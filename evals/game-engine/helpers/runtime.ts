import type { CaseOutcome } from '../types.ts'

export type EvalRuntime = {
  shouldStop: () => boolean
  notePlanned: (count?: number) => void
  onOutcome?: (outcome: CaseOutcome) => void
}

let runtime: EvalRuntime = {
  shouldStop: () => false,
  notePlanned: () => undefined,
}

export function setEvalRuntime(next: EvalRuntime): void {
  runtime = next
}

export function resetEvalRuntime(): void {
  runtime = {
    shouldStop: () => false,
    notePlanned: () => undefined,
  }
}

export function evalShouldStop(): boolean {
  return runtime.shouldStop()
}

export function notePlannedCase(count = 1): void {
  runtime.notePlanned(count)
}

export function emitOutcome<T>(
  outcomes: T[],
  outcome: T,
  planned = true,
): boolean {
  if (planned) notePlannedCase()
  outcomes.push(outcome)
  runtime.onOutcome?.(outcome as CaseOutcome)
  return !evalShouldStop()
}

export function recordGenerated(
  outcomes: CaseOutcome[],
  outcome: CaseOutcome,
): boolean {
  return emitOutcome(outcomes, outcome)
}
