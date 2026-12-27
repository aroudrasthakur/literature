import { parentPort, workerData } from 'node:worker_threads'
import { auditGames, sampleGames } from './isolation.ts'
import type { AuditPart } from './audit.ts'

if (!parentPort) throw new Error('The audit worker needs a parent port')
const { masterSeed, config, versions, gameIndices, probesPerGame } =
  workerData as AuditPart
const games = sampleGames(masterSeed, config, versions, gameIndices)
parentPort.postMessage(auditGames(games, masterSeed, probesPerGame))
