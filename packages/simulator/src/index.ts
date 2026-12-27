/** Host API. Policies must not import this; see src/agents. */
export { randomPolicy } from './agents/random.ts'
export type { Policy, PolicyInput, AgentAction } from './agents/types.ts'
export { canonicalJson, sha256Hex } from './record/canonical.ts'
export { stateHash, verifyReplay } from './record/replay.ts'
export type { ReplayRow, ReplayStep, Versions } from './record/replay.ts'
export { readRows, verifyDataset } from './record/verify.ts'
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
export { opaqueGameId, playGame, SEATS } from './runner/game.ts'
export type { GameResult, GameSummary } from './runner/game.ts'
export { createStats, generateDataset } from './runner/generate.ts'
export type { GenerationStats, PublicManifest } from './runner/generate.ts'
export { collectVersions } from './version.ts'
