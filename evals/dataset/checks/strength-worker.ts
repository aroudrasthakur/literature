import { parentPort, workerData } from 'node:worker_threads'
import { playDeals } from './strength.ts'
import type { MatchPart } from './strength.ts'

if (!parentPort) throw new Error('The match worker needs a parent port')
parentPort.postMessage(playDeals(workerData as MatchPart))
