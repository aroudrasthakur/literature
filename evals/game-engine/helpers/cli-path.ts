import { existsSync } from 'node:fs'
import { isAbsolute, resolve } from 'node:path'
import { evalPath } from './paths.ts'

export function resolveInputPath(path: string): string {
  if (isAbsolute(path)) return path
  const candidates = [
    resolve(process.cwd(), path),
    evalPath(path),
    resolve(evalPath('..', '..'), path),
  ]
  return candidates.find((candidate) => existsSync(candidate)) ?? candidates[0]
}
