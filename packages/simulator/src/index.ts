/** Host API. Policies must not import this; see src/agents. */
export { deduce } from './agents/beliefs.ts'
export type { Beliefs } from './agents/beliefs.ts'
export { HEURISTICS, heuristicPolicy } from './agents/heuristic.ts'
export { hasLegalAction } from './agents/legal.ts'
export { randomPolicy } from './agents/random.ts'
export type {
  AgentAction,
  Policy,
  PolicyDecision,
  PolicyInput,
  PolicyMemory,
} from './agents/types.ts'
export { AUTOMATIC_RESULTS } from './record/actors.ts'
export { canonicalJson, sha256Hex } from './record/canonical.ts'
export { stateHash, verifyReplay } from './record/replay.ts'
export type { ReplayRow, ReplayStep, Versions } from './record/replay.ts'
export { buildActorInput } from './loader/actor.ts'
export type { ActorInput } from './loader/actor.ts'
export { loadActorInputs, readRows, shardPath } from './loader/read.ts'
export {
  approvedImitationPolicy,
  approvedImitationPolicyIds,
  countLegalActions,
  decisionMetadata,
  ELIGIBILITY_CONTRACT,
  loadTrainingExamples,
} from './loader/training.ts'
export type {
  DecisionMetadata,
  Selection,
  Targets,
  TrainingExample,
} from './loader/training.ts'
export {
  acceptDatasetSchema,
  loadTrainingViews,
  pythonV1CarryReport,
  readDatasetSchema,
  toPythonSchemaV1,
  writeTrainingViews,
  writeTrainingViewDirectory,
  acceptTrainingViewSchema,
  PYTHON_TRAINING_SCHEMA,
  TRAINING_VIEW_SCHEMA,
  PREVIOUS_TRAINING_VIEW_SCHEMA,
} from './loader/compat.ts'
export {
  readViewProvenance,
  validateViewDirectory,
  VIEW_PROVENANCE_SCHEMA,
} from './loader/views-validate.ts'
export type {
  RepresentedGame,
  ViewDealProvenance,
  ViewProvenance,
  ViewValidationReport,
} from './loader/views-validate.ts'
export type {
  PythonV1CarryReport,
  TrainingView,
  ViewManifest,
} from './loader/compat.ts'
export {
  DATASET_SCHEMA,
  SchemaError,
  SEAT_IDS,
  TABLE_NAMES,
  TABLES,
} from './record/schema.ts'
export type { TableName, TableRow } from './record/schema.ts'
export {
  dealFingerprint,
  relatedDealKey,
  splitOf,
  teamSwapOwners,
} from './record/split.ts'
export { deriveTables } from './record/tables.ts'
export type { DerivedTables } from './record/tables.ts'
export { datasetStatistics } from './record/statistics.ts'
export type {
  DatasetStatistics,
  PolicyStatistics,
} from './record/statistics.ts'
export {
  countDatasetReplayPasses,
  resetDatasetReplayPasses,
  splitConflicts,
  verifyDataset,
} from './record/verify.ts'
export type { VerifyReport } from './record/verify.ts'
export {
  boundedInt,
  createStream,
  newMasterSeed,
  parseMasterSeed,
  STREAM_VERSION,
} from './rng/streams.ts'
export type { RandomSource, StreamAddress } from './rng/streams.ts'
export { scheduleSeats } from './runner/clock.ts'
export { DEFAULT_CONFIG, everyPhase, resolveConfig } from './runner/config.ts'
export type { ConfigOverrides, GenerationConfig } from './runner/config.ts'
export { opaqueId, playGame, SEATS } from './runner/game.ts'
export { LiveActorSession } from './runner/live-actor.ts'
export { policyObservation } from './runner/observation.ts'
export type { GameRequest, GameResult, GameSummary } from './runner/game.ts'
export { POLICIES } from './runner/policies.ts'
export type { RosterRule } from './runner/policies.ts'
export { createStats, generateDataset } from './runner/generate.ts'
export type { GenerationStats, PublicManifest } from './runner/generate.ts'
export {
  corpusStatistics,
  corpusStatus,
  isolateCorpora,
  mergeCorpora,
  mergeViews,
  type MergeOptions,
  type PublishHooks,
  planBlocks,
  productionDealConflicts,
  resolveProductionConfig,
  runCorpus,
  verifyCorpus,
  exportCorpusViews,
  forgetVerifiedBlocks,
  DEFAULT_BLOCK_SIZE,
  MERGE_SCHEMA,
  PRODUCTION_SCHEMA,
} from './runner/corpus.ts'
export { checkpointCounts, enableCheckpoints } from './runner/checkpoints.ts'
export type {
  BlockPlan,
  CorpusHooks,
  CorpusManifest,
  GenerationTarget,
  MergeManifest,
  ProductionConfig,
} from './runner/corpus.ts'
export {
  collectVersions,
  recordedVersionsCompatible,
  compatibleRecordedVersions,
  compatibleGeneratorSourceHashes,
  resumeVersionsMatch,
  COMPATIBLE_GENERATOR_SOURCE_HASHES,
} from './version.ts'
export {
  bindProvenanceIntegrity,
  provenanceIntegrityPayload,
} from './loader/views-validate.ts'
export { detectAll } from './scenarios/detectors.ts'
export {
  coverageGaps,
  decisionMemory,
  mineReplay,
  summarizeMining,
} from './scenarios/mining.ts'
export { CONCEPTS } from './scenarios/registry.ts'
export {
  completePartialDeal,
  initializeAuthoredDeal,
  wordsForHands,
} from './scenarios/deal.ts'
export { applyScript } from './scenarios/script.ts'
export {
  branchGame,
  legalAlternatives,
  restoreState,
} from './scenarios/branch.ts'
export {
  reconstructSeatMemory,
  sampleInformationSet,
  seatMemoryFromWorld,
  verifyWorld,
} from './scenarios/information.ts'
export { evaluateCounterfactual } from './scenarios/counterfactual.ts'
export {
  cheapAuthorizedFilter,
  continuationBlock,
  InformationSetCache,
} from './scenarios/cache.ts'
export {
  chooseDeclarationSet,
  planDeclarationAssignment,
} from './scenarios/declaration.ts'
export {
  censoringBounds,
  ESTIMATOR_VERSION,
  estimateClusteredComparison,
  PRACTICAL_MARGIN,
  supportInterval,
} from './scenarios/stats.ts'
export {
  checkEstimateRow,
  checkLineageRow,
  estimateIdOf,
  sidecarBytes,
  TACTICAL_SCHEMA,
} from './scenarios/sidecar.ts'
export {
  holdoutIsolationFailures,
  HOLDOUT_CORPUS,
  playHoldoutGame,
} from './scenarios/holdout.ts'
