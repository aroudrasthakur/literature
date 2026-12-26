import {
  cpSync,
  existsSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { spawnSync } from 'node:child_process'

type Replacement = {
  file: string
  find: string
  replace: string
}

type Defect = {
  id: number
  replacements: Replacement[]
}

const root = join(dirname(fileURLToPath(import.meta.url)), '..')
const repoRoot = join(root, '..', '..')
const defects = JSON.parse(
  readFileSync(join(root, 'mutants/defects.json'), 'utf8'),
) as Defect[]

function linkModules(target: string, source: string): void {
  if (!existsSync(source) || existsSync(target)) return
  symlinkSync(source, target, 'junction')
}

let failed = 0
for (const defect of defects) {
  const dir = mkdtempSync(join(tmpdir(), 'literature-mutant-'))
  cpSync(root, dir, {
    recursive: true,
    filter: (source) =>
      !source.includes('node_modules') && !source.includes('.stryker-tmp'),
  })
  linkModules(join(dir, 'node_modules'), join(root, 'node_modules'))
  linkModules(join(dir, 'repo-node_modules'), join(repoRoot, 'node_modules'))
  let stale = false
  for (const replacement of defect.replacements) {
    const target = join(dir, replacement.file)
    const original = readFileSync(target, 'utf8')
    const matches = original.split(replacement.find).length - 1
    if (matches !== 1) {
      console.error(`defect ${defect.id} matched ${matches} times`)
      failed += 1
      stale = true
      break
    }
    writeFileSync(
      target,
      original.replace(replacement.find, replacement.replace),
    )
  }
  if (stale) {
    rmSync(dir, { recursive: true, force: true })
    continue
  }
  const vitestBin = join(repoRoot, 'node_modules', 'vitest', 'vitest.mjs')
  const result = spawnSync(
    process.execPath,
    [vitestBin, 'run', '--project', 'fast'],
    { cwd: dir, encoding: 'utf8' },
  )
  if (result.status === 0) {
    console.error(`defect ${defect.id} survived`)
    failed += 1
  } else {
    console.log(`defect ${defect.id} detected`)
  }
  rmSync(dir, { recursive: true, force: true })
}

if (failed > 0) process.exitCode = 1
