import type { CardId, SetId } from '@literature/game-engine/client'

export type UiPlayerAction =
  | { type: 'REQUEST_CARD'; cardId: CardId; targetId: string }
  | { type: 'START_DECLARATION' }
  | { type: 'SELECT_SET'; setId: SetId }
  | {
      type: 'SUBMIT_DECLARATION'
      assignments: { cardId: CardId; ownerId: string }[]
    }
  | { type: 'SELECT_TEAMMATE'; teammateId: string }
  | { type: 'INITIATE_ENDGAME_VOTE'; setId: SetId }
  | { type: 'VOLUNTEER' }
  | { type: 'CAST_VOTE'; candidateId: string }
