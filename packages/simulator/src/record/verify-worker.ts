import { parentPort, workerData } from 'node:worker_threads'
import { verifyShard } from './verify-shard.ts'
import type { ShardRequest } from './verify-shard.ts'

if (!parentPort) throw new Error('The verify worker needs a parent port')
const port = parentPort
const shared = workerData as Omit<ShardRequest, 'shard'>

port.on('message', async (shard: number) => {
  port.postMessage(await verifyShard({ ...shared, shard }))
})
