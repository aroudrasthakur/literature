/** Experimental V1 memory coefficients. Every value is hashed into the config ID. */

export interface MemoryCoefficients {
  readonly lambdaBase: number
  readonly lambdaPower: number
  readonly relevanceWeight: number
  readonly claimWeight: number
  readonly reinforcementWeight: number
  readonly epsilon: number
  readonly ageHalf: number
  readonly inactivityHalf: number
  readonly reinforcementHalfLife: number
  readonly failedRequestFactor: number
  readonly settledMultiplier: number
  readonly provenMultiplier: number
  readonly suspectedMultiplier: number
  readonly confidenceHalfLife: number
  readonly confidenceCap: number
  readonly sameCardStrength: number
  readonly consecutiveSameTarget: number
  readonly consecutiveOtherTarget: number
  readonly sameSetStrength: number
  readonly claimPlacement: number
  readonly claimFailure: number
  readonly claimVolunteer: number
  readonly claimDeclaration: number
  readonly claimOwnDeclaration: number
  readonly claimInitialHand: number
  readonly claimVoteResult: number
  readonly claimOwnBallot: number
  readonly claimSetContext: number
  readonly claimBallot: number
  readonly claimTeammate: number
  readonly claimVotingStatus: number
  readonly claimGameStarted: number
}

export const DEFAULT_MEMORY: MemoryCoefficients = Object.freeze({
  lambdaBase: 0.08,
  lambdaPower: 1.5,
  relevanceWeight: 0.4,
  claimWeight: 0.3,
  reinforcementWeight: 0.3,
  epsilon: 0.05,
  ageHalf: 16,
  inactivityHalf: 12,
  reinforcementHalfLife: 16,
  failedRequestFactor: 1.5,
  settledMultiplier: 2,
  provenMultiplier: 2.5,
  suspectedMultiplier: 1.5,
  confidenceHalfLife: 24,
  confidenceCap: 0.98,
  sameCardStrength: 1,
  consecutiveSameTarget: 0.9,
  consecutiveOtherTarget: 0.8,
  sameSetStrength: 0.6,
  claimPlacement: 1,
  claimFailure: 0.5,
  claimVolunteer: 0.5,
  claimDeclaration: 0.6,
  claimOwnDeclaration: 0.4,
  claimInitialHand: 0.25,
  claimVoteResult: 0.25,
  claimOwnBallot: 0.2,
  claimSetContext: 0.2,
  claimBallot: 0.15,
  claimTeammate: 0.15,
  claimVotingStatus: 0.1,
  claimGameStarted: 0.05,
})

const CAPACITY_ANCHORS = [
  [0, 8],
  [25, 16],
  [50, 32],
  [75, 64],
  [99, 256],
] as const

export function capacityFor(rating: number): number | null {
  if (!Number.isInteger(rating) || rating < 0 || rating > 100) {
    throw new Error('Memory rating must be an integer from 0 to 100')
  }
  if (rating === 100) return null
  if (rating === 99) return 256
  for (let index = 1; index < CAPACITY_ANCHORS.length; index += 1) {
    const [rightRating, rightCapacity] = CAPACITY_ANCHORS[index]
    const [leftRating, leftCapacity] = CAPACITY_ANCHORS[index - 1]
    if (rating > rightRating) continue
    const share = (rating - leftRating) / (rightRating - leftRating)
    const logged =
      Math.log(leftCapacity) +
      share * (Math.log(rightCapacity) - Math.log(leftCapacity))
    return Math.round(Math.exp(logged))
  }
  return 256
}

export function resolveMemory(
  overrides: Partial<MemoryCoefficients> = {},
): MemoryCoefficients {
  for (const key of Object.keys(overrides)) {
    if (!Object.hasOwn(DEFAULT_MEMORY, key)) {
      throw new Error(`Unknown memory setting: ${key}`)
    }
  }
  const memory = { ...DEFAULT_MEMORY, ...overrides }
  for (const [key, value] of Object.entries(memory)) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
      throw new Error(`Memory setting ${key} must be a finite number`)
    }
  }
  if (memory.confidenceCap <= 0 || memory.confidenceCap >= 1) {
    throw new Error('confidenceCap must be between 0 and 1')
  }
  if (
    Math.abs(
      memory.relevanceWeight +
        memory.claimWeight +
        memory.reinforcementWeight -
        1,
    ) > 1e-12
  ) {
    throw new Error('Importance weights must sum to 1')
  }
  return Object.freeze(memory)
}

export function lambdaFor(rating: number, memory: MemoryCoefficients): number {
  const remaining = 1 - rating / 100
  return memory.lambdaBase * remaining ** memory.lambdaPower
}
