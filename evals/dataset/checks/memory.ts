/** Memory behaviour checks for Phase 4. */
import { collectVersions, playGame, resolveConfig } from '@literature/simulator'

export function memoryFailures(masterSeed: string): {
  failures: string[]
  detail: unknown
} {
  const failures: string[] = []
  const versions = collectVersions()
  const complete = playGame({
    masterSeed,
    config: resolveConfig({
      corpus: 'eval-memory',
      games: 1,
      rosterMix: [{ weight: 1, seats: ['random-legal'] }],
    }),
    gameIndex: 0,
    versions,
  })
  if (complete.replay.roster.some((seat) => seat.difficulty !== 100)) {
    failures.push('default rating is not 100')
  }
  if (
    complete.replay.steps.some(
      (step) =>
        step.command.actor.kind === 'player' &&
        (step.actorMemory?.public !== 'all' || step.actorMemory.own !== 'all'),
    )
  ) {
    failures.push('rating 100 lost an authorized event')
  }
  const partial = playGame({
    masterSeed,
    config: resolveConfig({
      corpus: 'eval-memory',
      games: 1,
      difficulty: { kind: 'fixed', rating: 20 },
      rosterMix: [{ weight: 1, seats: ['random-legal'] }],
    }),
    gameIndex: 0,
    versions,
  })
  for (const step of partial.replay.steps) {
    const snapshot = step.actorMemory
    if (!snapshot || snapshot.public === 'all' || snapshot.own === 'all') {
      if (snapshot) failures.push('rating 20 stored a complete snapshot')
      continue
    }
    const size = snapshot.public.length + snapshot.own.length
    if (size > 14) failures.push('rating 20 exceeded capacity')
  }
  return {
    failures,
    detail: {
      complete: complete.summary.termination,
      partial: partial.summary.termination,
    },
  }
}
