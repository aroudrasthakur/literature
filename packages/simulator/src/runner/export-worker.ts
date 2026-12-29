import { parentPort, workerData } from 'node:worker_threads'
import { writeTrainingViewDirectory } from '../loader/compat.ts'
import { validateViewDirectory } from '../loader/views-validate.ts'
import type { GameRow } from '../record/schema.ts'

if (!parentPort) throw new Error('The export worker needs a parent port')
const { source, target, split } = workerData as {
  source: string
  target: string
  split: GameRow['split'] | 'all'
}

const manifest = await writeTrainingViewDirectory(source, target, split)
const report = await validateViewDirectory(target)
if (report.failures.length > 0) throw new Error(report.failures[0])
if (report.records !== manifest.views) {
  throw new Error('exported block view count differs')
}
parentPort.postMessage(manifest.views)
