/**
 * Output directories are built under a temporary sibling name and renamed into
 * place once complete. Nothing here deletes a directory that holds a dataset,
 * so a failed command leaves existing data as it was.
 */
import {
  existsSync,
  mkdirSync,
  readdirSync,
  renameSync,
  rmdirSync,
  rmSync,
} from 'node:fs'
import { join, resolve } from 'node:path'

const DATASET_MARKERS = [
  'manifest.json',
  'restricted-corpus.json',
  'restricted',
  'blocks',
]

export function requireEmptyOutput(outDir: string, kind: string): void {
  if (existsSync(outDir) && readdirSync(outDir).length > 0) {
    throw new Error(`${kind} output directory is not empty: ${outDir}`)
  }
}

/** Creates `<outDir>.tmp`, replacing only the partial files of a stopped run. */
export function createWorkingDirectory(outDir: string): string {
  const temporary = `${resolve(outDir)}.tmp`
  if (DATASET_MARKERS.some((name) => existsSync(join(temporary, name)))) {
    throw new Error(
      `${temporary} may hold a dataset. Check it, then move or delete it, or choose another output directory`,
    )
  }
  rmSync(temporary, { recursive: true, force: true })
  mkdirSync(temporary, { recursive: true })
  return temporary
}

/** Refuses, instead of replacing, an output directory filled in the meantime. */
export function publishDirectory(temporary: string, outDir: string): void {
  if (existsSync(outDir)) rmdirSync(outDir)
  renameSync(temporary, outDir)
}
