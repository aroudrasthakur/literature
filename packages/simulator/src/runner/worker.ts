import { parentPort, workerData } from 'node:worker_threads'
import { canonicalJson } from '../record/canonical.ts'
import { playGame } from './game.ts'
import type { GameRequest } from './game.ts'

if (!parentPort) throw new Error('The game worker needs a parent port')
const port = parentPort
const shared = workerData as Omit<GameRequest, 'gameIndex'>

port.on('message', (gameIndex: number) => {
  const { replay, summary } = playGame({ ...shared, gameIndex })
  port.postMessage({ line: canonicalJson(replay), summary })
})
