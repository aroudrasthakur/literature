/**
 * Joins actor inputs with targets for training. Targets come from restricted
 * tables and stay in a separate object that the actor must never be given.
 */
import { SchemaError } from '../record/schema.ts'
import type { BehaviorRow, GameRow, LabelRow } from '../record/schema.ts'
import { POLICIES } from '../runner/policies.ts'
import type { ActorInput } from './actor.ts'
import { egoView } from './ego.ts'
import type { EgoRecord } from './ego.ts'
import { gameReader, loadActorInputs, shardCountOf } from './read.ts'

export interface Targets {
  /** For grouping and weighting by game. */
  readonly gameId: string
  /** Null when the policy chose to wait. */
  readonly action: EgoRecord | null
  readonly actionProbability: number | null
  /** Relative owner per card in catalog order, or null once resolved. */
  readonly owners: readonly (number | null)[]
  readonly unknownMask: readonly boolean[]
  /** A truncated game has no outcome: it is censored, not lost. */
  readonly outcome: 'win' | 'loss' | 'censored'
}

export interface DecisionMetadata {
  readonly policyId: string
  readonly decisionSource: 'policy' | 'random'
  readonly disposition: 'ACT' | 'WAIT'
  readonly informationRegime: 'authorized' | 'privileged'
  readonly eligibility: {
    readonly ownership: boolean
    readonly imitation: boolean
    readonly value: boolean
  }
}

export interface TrainingExample {
  readonly decisionId: string
  readonly input: ActorInput
  readonly targets: Targets
  readonly metadata: DecisionMetadata
}

export const ELIGIBILITY_CONTRACT = 'literature-imitation-eligibility/1'

const APPROVED_IMITATION_IDS = new Set(
  ['heuristic-balanced', 'heuristic-cautious', 'heuristic-bold'].map(
    (name) => POLICIES[name].id,
  ),
)

/** Counts legal ego-relative actions. One action means the decision is forced. */
export function countLegalActions(
  legal: ActorInput['legalActions'] | Record<string, unknown>,
): number {
  const kind = legal.kind
  if (kind === 'question') {
    const requests = Array.isArray(legal.requests) ? legal.requests.length : 0
    return requests + (legal.canStartDeclaration === true ? 1 : 0)
  }
  if (kind === 'set_selection' || kind === 'endgame_idle') {
    return Array.isArray(legal.eligibleSetIds) ? legal.eligibleSetIds.length : 0
  }
  if (kind === 'teammate_selection') {
    return Array.isArray(legal.eligibleTeammates)
      ? legal.eligibleTeammates.length
      : 0
  }
  if (kind === 'voting') {
    const ballots =
      legal.canVote === true && Array.isArray(legal.candidates)
        ? legal.candidates.length
        : 0
    return ballots + (legal.canVolunteer === true ? 1 : 0)
  }
  if (kind === 'assignment') {
    if (!Array.isArray(legal.choices) || legal.choices.length === 0) return 1
    let count = 1
    for (const choice of legal.choices) {
      if (
        typeof choice !== 'object' ||
        choice === null ||
        !Array.isArray(choice.ownerOptions) ||
        choice.ownerOptions.length === 0
      ) {
        return 0
      }
      count *= choice.ownerOptions.length
    }
    return count
  }
  return 0
}

export function approvedImitationPolicy(policyId: string): boolean {
  return APPROVED_IMITATION_IDS.has(policyId)
}

export function approvedImitationPolicyIds(): readonly string[] {
  return [...APPROVED_IMITATION_IDS].sort()
}

export function decisionMetadata(
  behavior: BehaviorRow,
  game: GameRow,
  input?: Pick<ActorInput, 'legalActions'>,
): DecisionMetadata {
  if (behavior.disposition !== 'ACT' && behavior.disposition !== 'WAIT') {
    throw new SchemaError('a training decision must be ACT or WAIT')
  }
  const random = /^random-legal(?:\/1)?$/.test(behavior.policyId)
  const decisionSource = random ? 'random' : 'policy'
  const legalCount = input ? countLegalActions(input.legalActions) : 0
  const forced = !input || legalCount <= 1
  const imitation =
    behavior.disposition === 'ACT' &&
    behavior.action !== null &&
    behavior.informationRegime === 'authorized' &&
    decisionSource === 'policy' &&
    approvedImitationPolicy(behavior.policyId) &&
    !forced &&
    game.provenance === 'natural'
  return {
    policyId: behavior.policyId,
    decisionSource,
    disposition: behavior.disposition,
    informationRegime: behavior.informationRegime,
    eligibility: {
      ownership:
        behavior.informationRegime === 'authorized' &&
        game.provenance === 'natural',
      imitation,
      value:
        game.termination === 'finished' &&
        game.winner !== null &&
        game.provenance === 'natural',
    },
  }
}

export interface Selection {
  readonly split: GameRow['split']
  /** Defaults to natural games only. */
  readonly provenance?: readonly GameRow['provenance'][]
  /** Defaults to every policy. */
  readonly policyIds?: readonly string[]
  /** Decisions in which the policy chose to wait. Left out by default. */
  readonly includeWaits?: boolean
}

function targetsOf(
  behavior: BehaviorRow,
  label: LabelRow,
  game: GameRow,
): Targets {
  const ego = egoView(behavior.seatId)
  return {
    gameId: game.gameId,
    action: behavior.action && ego.record(behavior.action),
    actionProbability: behavior.actionProbability,
    owners: label.owners.map((owner) =>
      owner === null ? null : ego.seatIndex(owner),
    ),
    unknownMask: label.unknownMask.slice(),
    outcome:
      game.winner === null
        ? 'censored'
        : ego.team(game.winner) === 'own'
          ? 'win'
          : 'loss',
  }
}

function selectsGame(game: GameRow, selection: Selection): boolean {
  const provenance = selection.provenance ?? ['natural']
  return (
    game.split !== 'tactical_holdout' &&
    game.split === selection.split &&
    provenance.includes(game.provenance)
  )
}

function selectsBehavior(behavior: BehaviorRow, selection: Selection): boolean {
  if (behavior.informationRegime !== 'authorized') return false
  if (behavior.disposition !== 'ACT' && !selection.includeWaits) return false
  if (selection.policyIds && !selection.policyIds.includes(behavior.policyId)) {
    return false
  }
  return true
}

async function selectedGameIds(
  directory: string,
  shard: number,
  selection: Selection,
): Promise<Set<string>> {
  const selected = new Set<string>()
  const games = gameReader(directory, 'games', shard)
  try {
    for (;;) {
      const gameId = await games.nextGameId()
      if (gameId === null) break
      const [game] = await games.take(gameId)
      if (game && selectsGame(game, selection)) selected.add(gameId)
    }
  } finally {
    await games.close()
  }
  return selected
}

/**
 * Identities of the examples loadTrainingExamples would return, read from the
 * game, behavior and label tables without rebuilding actor inputs.
 */
export async function* loadTrainingSelection(
  directory: string,
  selection: Selection,
): AsyncGenerator<{ readonly decisionId: string; readonly game: GameRow }> {
  if (selection.split === 'tactical_holdout') return
  for (let shard = 0; shard < shardCountOf(directory); shard += 1) {
    const behaviors = gameReader(directory, 'behavior', shard)
    const labels = gameReader(directory, 'labels', shard)
    const games = gameReader(directory, 'games', shard)
    try {
      for (;;) {
        const gameId = await games.nextGameId()
        if (gameId === null) break
        const [game] = await games.take(gameId)
        const behaviorRows = (await behaviors.take(gameId)).filter(
          (row) => row.decisionId !== null,
        )
        const labelRows = await labels.take(gameId)
        if (!game || behaviorRows.length !== labelRows.length) {
          throw new SchemaError('tables do not cover the same decisions')
        }
        if (!selectsGame(game, selection)) continue
        for (const [index, behavior] of behaviorRows.entries()) {
          if (behavior.decisionId !== labelRows[index].decisionId) {
            throw new SchemaError('decision IDs do not line up')
          }
          if (!selectsBehavior(behavior, selection)) continue
          yield { decisionId: behavior.decisionId as string, game }
        }
      }
      await behaviors.expectEnd()
      await labels.expectEnd()
    } finally {
      await Promise.all([behaviors.close(), labels.close(), games.close()])
    }
  }
}

export async function* loadTrainingExamples(
  directory: string,
  selection: Selection,
): AsyncGenerator<TrainingExample> {
  if (selection.split === 'tactical_holdout') {
    return
  }
  for (let shard = 0; shard < shardCountOf(directory); shard += 1) {
    const wanted = await selectedGameIds(directory, shard, selection)
    const behaviors = gameReader(directory, 'behavior', shard)
    const labels = gameReader(directory, 'labels', shard)
    const games = gameReader(directory, 'games', shard)
    try {
      for await (const { gameId, decisions, decisionCount } of loadActorInputs(
        directory,
        shard,
        (id) => wanted.has(id),
      )) {
        const [game] = await games.take(gameId)
        // Turns in which no policy was asked have no actor input.
        const behaviorRows = (await behaviors.take(gameId)).filter(
          (row) => row.decisionId !== null,
        )
        const labelRows = await labels.take(gameId)
        if (
          !game ||
          behaviorRows.length !== decisionCount ||
          labelRows.length !== decisionCount
        ) {
          throw new SchemaError('tables do not cover the same decisions')
        }
        if (!selectsGame(game, selection)) continue
        for (const [index, { decisionId, input }] of decisions.entries()) {
          const behavior = behaviorRows[index]
          const label = labelRows[index]
          if (
            behavior.decisionId !== decisionId ||
            label.decisionId !== decisionId
          ) {
            throw new SchemaError('decision IDs do not line up')
          }
          if (!selectsBehavior(behavior, selection)) continue
          yield {
            decisionId,
            input,
            targets: targetsOf(behavior, label, game),
            metadata: decisionMetadata(behavior, game, input),
          }
        }
      }
      await behaviors.expectEnd()
      await labels.expectEnd()
      await games.expectEnd()
    } finally {
      await Promise.all([behaviors.close(), labels.close(), games.close()])
    }
  }
}
