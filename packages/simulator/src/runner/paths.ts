/**
 * Portable dataset paths are stored relative to the manifest that names them.
 * Sibling references are allowed inside one bundle. Absolute paths, drive
 * letters and traversal outside that bundle are rejected.
 */
import { existsSync, lstatSync, realpathSync } from 'node:fs'
import { dirname, isAbsolute, relative, resolve, sep } from 'node:path'

function reject(detail: string): never {
  throw new Error(`path: ${detail}`)
}

export function toPosixPath(path: string): string {
  return path.split(sep).join('/')
}

export function isAbsoluteManifestPath(reference: string): boolean {
  return (
    isAbsolute(reference) ||
    /^[A-Za-z]:[\\/]/.test(reference) ||
    reference.startsWith('\\\\')
  )
}

export function normalizeManifestPath(
  reference: unknown,
  kind: string,
): string {
  if (
    typeof reference !== 'string' ||
    !reference ||
    reference.trim() !== reference
  ) {
    reject(`invalid ${kind} reference`)
  }
  if (isAbsoluteManifestPath(reference)) {
    reject(`absolute ${kind} paths are not portable`)
  }
  const parts: string[] = []
  for (const part of reference.replaceAll('\\', '/').split('/')) {
    if (!part || part === '.') continue
    if (part === '..') {
      if (parts.length > 0 && parts[parts.length - 1] !== '..') parts.pop()
      else parts.push('..')
      continue
    }
    parts.push(part)
  }
  if (parts.length === 0) reject(`invalid ${kind} reference`)
  return parts.join('/')
}

export function bundleRootFor(
  manifestDir: string,
  references: readonly string[],
): string {
  const resolved = resolve(manifestDir)
  return references.some((reference) =>
    normalizeManifestPath(reference, 'source').split('/').includes('..'),
  )
    ? dirname(resolved)
    : resolved
}

function realOrResolved(path: string): string {
  return existsSync(path) ? realpathSync(path) : resolve(path)
}

export function insideBundle(child: string, bundleRoot: string): boolean {
  const root = realOrResolved(bundleRoot)
  const target = realOrResolved(child)
  const rel = relative(root, target)
  return rel === '' || (!rel.startsWith('..') && !isAbsolute(rel))
}

export function resolveManifestPath(
  manifestDir: string,
  reference: unknown,
  kind: string,
  bundleRoot = manifestDir,
): string {
  const normalized = normalizeManifestPath(reference, kind)
  const child = resolve(manifestDir, ...normalized.split('/'))
  if (existsSync(child) && lstatSync(child).isSymbolicLink()) {
    const real = realpathSync(child)
    if (!insideBundle(real, bundleRoot)) {
      reject(`${kind} symlink escapes the dataset bundle: ${String(reference)}`)
    }
  }
  if (!insideBundle(child, bundleRoot)) {
    reject(`${kind} escapes the dataset bundle: ${String(reference)}`)
  }
  return child
}

export function storedManifestPath(
  manifestDir: string,
  source: string,
  bundleRoot: string,
): string {
  const resolved = resolve(source)
  if (!insideBundle(resolved, bundleRoot)) {
    reject('source is outside the dataset bundle')
  }
  const stored = toPosixPath(relative(resolve(manifestDir), resolved))
  if (!stored || isAbsoluteManifestPath(stored)) {
    reject('source path is not portable')
  }
  return stored
}

export function commonBundleRoot(paths: readonly string[]): string {
  if (paths.length === 0) reject('bundle has no paths')
  const resolved = paths.map((path) => resolve(path))
  let root = resolved[0]
  for (const path of resolved) {
    while (!insideBundle(path, root)) {
      const parent = dirname(root)
      if (parent === root) reject('paths do not share a portable bundle')
      root = parent
    }
  }
  return root
}
