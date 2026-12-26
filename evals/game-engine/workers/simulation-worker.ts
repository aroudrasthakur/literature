import { parentPort } from 'node:worker_threads'
import { runSimulationGame } from '../generators/simulations.ts'
import type { SimulationConfig } from '../types.ts'

if (!parentPort) {
  throw new Error('simulation worker requires a parent port')
}

parentPort.on(
  'message',
  (message: { seed: number; config: SimulationConfig }) => {
    parentPort?.postMessage(runSimulationGame(message.seed, message.config))
  },
)
