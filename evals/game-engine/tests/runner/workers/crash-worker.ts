import { parentPort } from 'node:worker_threads'

if (!parentPort) {
  throw new Error('crash worker requires a parent port')
}

parentPort.on('message', () => {
  throw new Error('injected worker crash')
})
