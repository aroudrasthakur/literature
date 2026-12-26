import type {
  CardId,
  Command,
  EngineErrorCode,
  GameState,
  PlayerId,
  Seat,
  SetId,
  TeamId,
} from '@literature/game-engine'

export const DATASET_VERSION = 4
export const SCHEMA_VERSION = 1
export const RULESET_VERSION = '1.2'

export type FixtureClass =
  'reachable' | 'constructed' | 'malformed-state' | 'invalid-input' | 'replay'

export type RiskClass = 'critical' | 'high' | 'medium' | 'low'

export type ScenarioCategory =
  | 'catalog'
  | 'initialization'
  | 'requests'
  | 'declarations'
  | 'ownership'
  | 'voting'
  | 'endgame'
  | 'timers'
  | 'transitions'
  | 'scoring'
  | 'privacy'
  | 'legality'
  | 'randomness'
  | 'invalid-inputs'
  | 'properties'
  | 'simulations'
  | 'replay'
  | 'regression'

export type Assertion =
  | { readonly type: 'phaseKind'; readonly kind: string }
  | { readonly type: 'activePlayer'; readonly playerId: PlayerId }
  | { readonly type: 'declarer'; readonly playerId: PlayerId }
  | {
      readonly type: 'cardOwner'
      readonly cardId: CardId
      readonly ownerId: PlayerId | null
    }
  | {
      readonly type: 'cardCount'
      readonly playerId: PlayerId
      readonly count: number
    }
  | { readonly type: 'score'; readonly teamA: number; readonly teamB: number }
  | { readonly type: 'deadlineExpiresAt'; readonly expiresAtMs: number }
  | { readonly type: 'savedQuestionRemainingMs'; readonly remainingMs: number }
  | { readonly type: 'publicEventKind'; readonly kind: string }
  | {
      readonly type: 'latestRequest'
      readonly requesterId: PlayerId
      readonly targetId: PlayerId
      readonly cardId: CardId
      readonly outcome: 'success' | 'failure'
    }
  | { readonly type: 'revision'; readonly revision: number }
  | { readonly type: 'phaseIdChanged' }
  | { readonly type: 'phaseIdUnchanged' }
  | { readonly type: 'winner'; readonly teamId: TeamId }
  | { readonly type: 'notFinished' }
  | { readonly type: 'finished' }
  | { readonly type: 'invariantsHold' }
  | { readonly type: 'randomWordsConsumed'; readonly count: number }
  | {
      readonly type: 'legalRequest'
      readonly cardId: CardId
      readonly targetId: PlayerId
      readonly present: boolean
    }
  | {
      readonly type: 'ownHandContains'
      readonly playerId: PlayerId
      readonly cardId: CardId
    }
  | { readonly type: 'publicHidesCard'; readonly cardId: CardId }
  | {
      readonly type: 'awardedSet'
      readonly setId: SetId
      readonly teamId: TeamId
    }
  | { readonly type: 'setUnresolved'; readonly setId: SetId }
  | { readonly type: 'voteRound'; readonly round: 1 | 2 | 3 }
  | { readonly type: 'finalHandsRevealed' }
  | { readonly type: 'stateUnchanged' }

export type ScenarioSetup =
  | {
      readonly kind: 'fixture'
      readonly fixtureRef: string
      readonly nowMs: number
      readonly randomWords?: readonly number[]
    }
  | {
      readonly kind: 'initialize'
      readonly gameId: string
      readonly seats: readonly Seat[]
      readonly nowMs: number
      readonly randomWords: readonly number[]
    }
  | {
      readonly kind: 'inline-state'
      readonly state: GameState
      readonly nowMs: number
      readonly randomWords?: readonly number[]
      readonly requireInvariants: boolean
    }
  | {
      readonly kind: 'catalog'
    }

export type ScenarioStep = {
  readonly command?: unknown
  readonly actorId?: PlayerId | 'system'
  readonly action?: unknown
  readonly expectedPhaseId?: number | 'current' | 'stale'
  readonly nowMs: number
  readonly randomWords?: readonly number[]
  readonly expected: {
    readonly accepted: boolean
    readonly errorCode?: EngineErrorCode
    readonly assertions?: readonly Assertion[]
  }
}

export type Scenario = {
  readonly schemaVersion: 1
  readonly id: string
  readonly description: string
  readonly category: ScenarioCategory
  readonly priority: RiskClass
  readonly risk: RiskClass
  readonly rules: readonly string[]
  readonly fixtureClass: FixtureClass
  readonly setup: ScenarioSetup
  readonly steps: readonly ScenarioStep[]
}

export type ReplayFixture = {
  readonly schemaVersion: 1
  readonly id: string
  readonly description: string
  readonly classification: 'regression-baseline'
  readonly seats: readonly Seat[]
  readonly gameId: string
  readonly initialNowMs: number
  readonly initialTape: readonly number[]
  readonly steps: readonly {
    readonly command: Command
    readonly nowMs: number
    readonly randomWords: readonly number[]
    readonly randomWordsConsumed: number
  }[]
  readonly expectedWinner: TeamId | null
  readonly expectedRevision: number
}

export type SimulationAgent = {
  readonly seat: number
  readonly strategy:
    'random' | 'request-heavy' | 'declaration-heavy' | 'timeout-heavy'
}

export type SimulationConfig = {
  readonly schemaVersion: 1
  readonly name: string
  readonly seedStart: number
  readonly numberOfGames: number
  readonly maxTransitionsPerGame: number
  readonly agents: readonly SimulationAgent[]
  readonly assertInvariantsAfterEveryTransition: boolean
  readonly saveFailingSeeds: boolean
}

export type EvalProfileName =
  'smoke' | 'standard' | 'extended' | 'stress' | 'exhaustive'

export type EvalConfig = {
  readonly schemaVersion: 1
  readonly name: EvalProfileName
  readonly categories: readonly ScenarioCategory[] | 'all'
  readonly fixtureSelection: 'critical' | 'all'
  readonly propertyCases: number
  readonly simulationGames: number
  readonly seed: number
  readonly maxTransitionsPerGame: number
  readonly maxDurationMs: number
  readonly concurrency: number
  readonly failFast: boolean
  readonly persistResults: boolean
  readonly runGenerated: boolean
  readonly runProperties: boolean
  readonly runSimulations: boolean
  readonly runReplay: boolean
  readonly runMutation: boolean
  readonly truncatedSimulationPolicy: 'fail' | 'report'
  readonly outputLocation: string
}

export type EvalOptions = {
  readonly profile?: EvalProfileName
  readonly category?: ScenarioCategory
  readonly scenarioId?: string
  readonly seed?: number
  readonly games?: number
  readonly propertyCases?: number
  readonly maxTransitionsPerGame?: number
  readonly maxDurationMs?: number
  readonly concurrency?: number
  readonly failFast?: boolean
  readonly persistResults?: boolean
  readonly replayFailurePath?: string
  readonly outputLocation?: string
}

export type CaseOutcome = {
  readonly id: string
  readonly category: ScenarioCategory
  readonly status: 'passed' | 'failed' | 'skipped' | 'unexecuted' | 'truncated'
  readonly durationMs: number
  readonly classification?: string
  readonly expected?: unknown
  readonly actual?: unknown
  readonly message?: string
  readonly reproduction?: string
}

export type FailureRecord = {
  readonly scenarioId: string
  readonly seed: number | null
  readonly category: ScenarioCategory
  readonly classification: string
  readonly expected: unknown
  readonly actual: unknown
  readonly revision: number | null
  readonly phase: string | null
  readonly reproduction: string
  readonly message: string
  readonly commandSequence?: unknown
  readonly randomTape?: unknown
  readonly profile?: string
  readonly propertySeed?: number
  readonly shrinkPath?: string
  readonly simulationConfig?: unknown
  readonly fixture?: unknown
  readonly timers?: unknown
  readonly engineCommit?: string
  readonly datasetVersion?: number
  readonly rulesetVersion?: string
}

export type EvalResult = {
  readonly schemaVersion: 1
  readonly runId: string
  readonly profile: EvalProfileName
  readonly rulesetVersion: string
  readonly datasetVersion: number
  readonly engineCommit: string
  readonly workingTreeDirty: boolean
  readonly startedAt: string
  readonly completedAt: string
  readonly durationMs: number
  readonly status:
    'completed' | 'failed' | 'interrupted' | 'infrastructure-error'
  readonly summary: {
    readonly planned: number
    readonly executed: number
    readonly passed: number
    readonly failed: number
    readonly skipped: number
    readonly unexecuted: number
    readonly passRate: number
  }
  readonly simulations: {
    readonly attempted: number
    readonly completed: number
    readonly truncated: number
    readonly failed: number
    readonly cancelled: number
    readonly unexecuted: number
    readonly acceptedTransitions: number
    readonly invariantViolations: number
    readonly completionRate: number
    readonly gamesPerSecond: number
    readonly transitionsPerSecond: number
  }
  readonly categories: readonly {
    readonly name: string
    readonly planned: number
    readonly passed: number
    readonly failed: number
    readonly skipped: number
    readonly durationMs: number
  }[]
  readonly failures: readonly FailureRecord[]
  readonly coverage: unknown
  readonly profileCoverage: unknown
  readonly performance: unknown
  readonly configuration: unknown
}
