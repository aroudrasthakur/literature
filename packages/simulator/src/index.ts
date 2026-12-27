/** Host API. Policies must not import this; see src/agents. */
export { randomPolicy } from './agents/random.ts'
export type {
  AgentAction,
  Policy,
  PolicyDecision,
  PolicyInput,
} from './agents/types.ts'
export { canonicalJson, sha256Hex } from './record/canonical.ts'
export { stateHash, verifyReplay } from './record/replay.ts'
export type { ReplayRow, ReplayStep, Versions } from './record/replay.ts'
export { buildActorInput } from './loader/actor.ts'
export type { ActorInput } from './loader/actor.ts'
export { loadActorInputs, readRows, shardPath } from './loader/read.ts'
export { loadTrainingExamples } from './loader/training.ts'
export type { Selection, Targets, TrainingExample } from './loader/training.ts'
export {
  DATASET_SCHEMA,
  SchemaError,
  SEAT_IDS,
  TABLE_NAMES,
  TABLES,
} from './record/schema.ts'
export type { TableName, TableRow } from './record/schema.ts'
export { dealFingerprint, splitOf } from './record/split.ts'
export { deriveTables } from './record/tables.ts'
export type { DerivedTables } from './record/tables.ts'
export { splitConflicts, verifyDataset } from './record/verify.ts'
export type { VerifyReport } from './record/verify.ts'
export {
  boundedInt,
  createStream,
  newMasterSeed,
  parseMasterSeed,
  STREAM_VERSION,
} from './rng/streams.ts'
export type { RandomSource, StreamAddress } from './rng/streams.ts'
export { DEFAULT_CONFIG, resolveConfig } from './runner/config.ts'
export type { GenerationConfig } from './runner/config.ts'
export { opaqueId, playGame, SEATS } from './runner/game.ts'
export type { GameResult, GameSummary } from './runner/game.ts'
export { createStats, generateDataset } from './runner/generate.ts'
export type { GenerationStats, PublicManifest } from './runner/generate.ts'
export { collectVersions } from './version.ts'
