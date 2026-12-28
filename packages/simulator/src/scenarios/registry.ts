import type { ConceptDefinition, ConceptId } from './types.ts'

export const CONCEPTS: readonly ConceptDefinition[] = Object.freeze([
  {
    id: 'opponent_collection',
    summary:
      'An opponent appears to be collecting cards from one set. One request is not collection.',
  },
  {
    id: 'opponent_threat',
    summary:
      'Failing a request could give the turn to an opponent who may collect or declare.',
  },
  {
    id: 'teammate_opportunity',
    summary:
      'Transferring the turn to a teammate could improve the team position.',
  },
  {
    id: 'possible_sacrifice',
    summary:
      'A legal declaration could be incorrect without giving the opponents a fifth point. This is not a quality label.',
  },
  {
    id: 'opponent_control',
    summary:
      'A set appears controlled by opponents, as a proof, a suspicion, or neither.',
  },
  {
    id: 'memory_gap',
    summary:
      'Retained evidence is stale, forgotten, or contradicted by the current table.',
  },
  {
    id: 'endgame_admin',
    summary:
      'Empty hands, teammate selection, voting, timeouts or endgame declarations.',
  },
])

export function conceptOf(id: ConceptId): ConceptDefinition {
  const found = CONCEPTS.find((concept) => concept.id === id)
  if (!found) throw new Error(`Unknown concept: ${id}`)
  return found
}
