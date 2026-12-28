/**
 * What a policy may see. Identifiers, the revision and absolute deadlines stay
 * inside the runner. Remaining time is derived from the decision clock.
 */
import type { PlayerObservation } from '@literature/game-engine'

export function policyObservation(
  observation: PlayerObservation,
  atMs: number,
): PlayerObservation {
  const copy = structuredClone(observation)
  const phase = copy.public.phase
  const remainingMs =
    phase.kind === 'finished' ? 0 : phase.deadline.expiresAtMs - atMs
  const { gameId, revision, phaseId, ...publicRest } = copy.public
  void gameId
  void revision
  void phaseId
  const {
    phaseId: ignoredPhase,
    deadline,
    ...phaseRest
  } = phase as typeof phase & {
    phaseId?: number
    deadline?: { expiresAtMs: number }
  }
  void ignoredPhase
  void deadline
  const current = publicRest.currentPublicEvent
  const currentPublicEvent =
    current && 'expiresAtMs' in current
      ? (({ expiresAtMs, ...rest }) => {
          void expiresAtMs
          return rest
        })(current)
      : current
  return {
    ...copy,
    public: {
      ...publicRest,
      currentPublicEvent,
      phase: { ...phaseRest, remainingMs },
    },
  } as unknown as PlayerObservation
}
