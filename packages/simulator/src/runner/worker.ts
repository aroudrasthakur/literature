import { parentPort, workerData } from 'node:worker_threads'
import type { GameRequest } from './game.ts'
import { serializeGame } from './serialize.ts'

if (!parentPort) throw new Error('The game worker needs a parent port')
const port = parentPort
const shared = workerData as Omit<GameRequest, 'gameIndex'>

port.on('message', (gameIndex: number) => {
  port.postMessage(serializeGame({ ...shared, gameIndex }))
})
