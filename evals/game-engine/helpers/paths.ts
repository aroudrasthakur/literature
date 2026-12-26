import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

export const EVAL_ROOT = join(dirname(fileURLToPath(import.meta.url)), '..')

export function evalPath(...parts: string[]): string {
  return join(EVAL_ROOT, ...parts)
}
