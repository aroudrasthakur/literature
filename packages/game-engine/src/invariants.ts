import { canonicalCardIds, cardsInSet, isCardId, SET_IDS } from './catalog.ts'
import {
  cardCount,
  emptyTeam,
  holdsSetCard,
  phaseDeadline,
  scoreOf,
  teamOf,
  winnerTeam,
} from './queries.ts'
import { RULESET } from './ruleset.ts'
import type { GameState, InvariantViolation, PlayerId } from './types.ts'

function violation(code: string, detail: string): InvariantViolation {
  return { code, detail }
}

export function validateInvariants(
  state: GameState,
): readonly InvariantViolation[] {
  const found: InvariantViolation[] = []
  const catalog = canonicalCardIds()
  if (catalog.length !== RULESET.cardCount || new Set(catalog).size !== 54) {
    found.push(violation('CATALOG', 'Catalog must contain 54 distinct cards'))
  }
  for (const setId of SET_IDS) {
    if (cardsInSet(setId).length !== RULESET.cardsPerSet) {
      found.push(violation('CATALOG_SET', `Set ${setId} is not six cards`))
    }
  }

  if (state.rulesetId !== RULESET.id) {
    found.push(violation('RULESET', 'Unexpected ruleset'))
  }
  if (state.seats.length !== 6 || state.hands.length !== 6) {
    found.push(violation('ROSTER_SIZE', 'Expected six seats and six hands'))
  }

  const playerIds = state.seats.map((seat) => seat.playerId)
  const seatIndexes = state.seats.map((seat) => seat.seatIndex)
  if (new Set(playerIds).size !== playerIds.length) {
    found.push(violation('DUPLICATE_PLAYER', 'Player IDs must be unique'))
  }
  if (new Set(seatIndexes).size !== seatIndexes.length) {
    found.push(violation('DUPLICATE_SEAT', 'Seat indexes must be unique'))
  }
  const teamA = state.seats.filter((seat) => seat.teamId === 'A').length
  const teamB = state.seats.filter((seat) => seat.teamId === 'B').length
  if (teamA !== 3 || teamB !== 3) {
    found.push(violation('TEAM_SIZE', 'Each team must have three players'))
  }
  const ordered = state.seats.slice().sort((a, b) => a.seatIndex - b.seatIndex)
  for (let index = 1; index < ordered.length; index += 1) {
    if (ordered[index].teamId === ordered[index - 1].teamId) {
      found.push(violation('SEATING', 'Teams must alternate by seat'))
      break
    }
  }

  const seen = new Map<string, number>()
  for (const hand of state.hands) {
    if (!playerIds.includes(hand.playerId)) {
      found.push(violation('HAND_PLAYER', 'Hand player is not on the roster'))
    }
    for (const cardId of hand.cards) {
      if (!isCardId(cardId)) {
        found.push(violation('UNKNOWN_CARD', 'Hand contains an unknown card'))
        continue
      }
      seen.set(cardId, (seen.get(cardId) ?? 0) + 1)
    }
  }

  const awarded = new Set(state.awards.map((award) => award.setId))
  if (awarded.size !== state.awards.length) {
    found.push(violation('DOUBLE_AWARD', 'A set was awarded twice'))
  }
  for (const award of state.awards) {
    if (award.winningTeamId !== 'A' && award.winningTeamId !== 'B') {
      found.push(violation('AWARD_TEAM', 'Award team is invalid'))
    }
    for (const cardId of cardsInSet(award.setId)) {
      if ((seen.get(cardId) ?? 0) !== 0) {
        found.push(
          violation('RESOLVED_IN_HAND', 'Resolved card remains in a hand'),
        )
      }
    }
  }

  for (const cardId of catalog) {
    const count = seen.get(cardId) ?? 0
    const resolved = SET_IDS.some(
      (id) => awarded.has(id) && cardsInSet(id).includes(cardId),
    )
    if (resolved) {
      if (count !== 0) {
        found.push(violation('CARD_CONSERVATION', 'Resolved card is owned'))
      }
    } else if (count !== 1) {
      found.push(
        violation('CARD_CONSERVATION', 'Unresolved card must have one owner'),
      )
    }
  }

  const handTotal = state.hands.reduce(
    (sum, hand) => sum + hand.cards.length,
    0,
  )
  if (handTotal + 6 * state.awards.length !== 54) {
    found.push(violation('CARD_TOTAL', 'Hand cards plus awards must equal 54'))
  }

  const scoreA = scoreOf(state, 'A')
  const scoreB = scoreOf(state, 'B')
  if (scoreA + scoreB !== state.awards.length) {
    found.push(violation('SCORE_SUM', 'Scores must equal the number of awards'))
  }
  if (scoreA > 5 || scoreB > 5) {
    found.push(violation('SCORE_CAP', 'Score cannot exceed five'))
  }

  const winner = winnerTeam(state)
  if (state.phase.kind === 'finished') {
    if (winner === null || state.phase.winningTeamId !== winner) {
      found.push(violation('FINISHED_WINNER', 'Finished game needs one winner'))
    }
    if (scoreA >= 5 && scoreB >= 5) {
      found.push(violation('TWO_WINNERS', 'Both teams cannot have five'))
    }
  } else if (winner !== null) {
    found.push(violation('UNFINISHED_WINNER', 'A team has five before finish'))
  }

  const deadline = phaseDeadline(state.phase)
  if (deadline) {
    if (
      !Number.isInteger(deadline.startsAtMs) ||
      !Number.isInteger(deadline.expiresAtMs) ||
      deadline.expiresAtMs < deadline.startsAtMs
    ) {
      found.push(violation('DEADLINE', 'Deadline timestamps are invalid'))
    }
  }

  checkPhase(state, found)
  return found
}

function checkPhase(state: GameState, found: InvariantViolation[]): void {
  const phase = state.phase
  const roster = new Set(state.seats.map((seat) => seat.playerId))
  const requirePlayer = (playerId: PlayerId, code: string) => {
    if (!roster.has(playerId)) {
      found.push(violation(code, 'Phase player is not on the roster'))
    }
  }

  switch (phase.kind) {
    case 'question':
      requirePlayer(phase.activePlayerId, 'QUESTION_PLAYER')
      if (cardCount(state, phase.activePlayerId) < 1) {
        found.push(violation('EMPTY_ACTIVE', 'Active player has no cards'))
      }
      if (emptyTeam(state) !== null) {
        found.push(
          violation('QUESTION_ENDGAME', 'Question phase during endgame'),
        )
      }
      break
    case 'set_selection':
      requirePlayer(phase.declarerId, 'SELECTION_PLAYER')
      if (cardCount(state, phase.declarerId) < 1) {
        found.push(violation('EMPTY_DECLARER', 'Declarer has no cards'))
      }
      break
    case 'assignment':
      requirePlayer(phase.declarerId, 'ASSIGNMENT_PLAYER')
      if (
        state.awards.some((award) => award.setId === phase.setId) ||
        !holdsSetCard(state, phase.declarerId, phase.setId)
      ) {
        found.push(
          violation('ASSIGNMENT_LOCK', 'Declarer must hold the locked set'),
        )
      }
      break
    case 'teammate_selection':
      requirePlayer(phase.outgoingPlayerId, 'TEAMMATE_PLAYER')
      if (cardCount(state, phase.outgoingPlayerId) !== 0) {
        found.push(
          violation('TEAMMATE_NONEMPTY', 'Outgoing player still has cards'),
        )
      }
      if (emptyTeam(state) !== null) {
        found.push(
          violation('TEAMMATE_ENDGAME', 'Teammate selection during endgame'),
        )
      }
      break
    case 'turn_vote': {
      requirePlayer(phase.timedOutPlayerId, 'VOTE_PLAYER')
      const timedOutTeam = teamOf(state, phase.timedOutPlayerId)
      if (timedOutTeam && timedOutTeam === phase.votingTeamId) {
        found.push(violation('VOTE_TEAM', 'Voting team must be the opponents'))
      }
      checkBallots(
        state,
        phase.votingTeamId,
        phase.vote.ballots,
        found,
        (id) => cardCount(state, id) > 0,
      )
      break
    }
    case 'endgame_idle':
    case 'endgame_vote': {
      const empty = emptyTeam(state)
      if (empty === null || empty === phase.remainingTeamId) {
        found.push(
          violation('ENDGAME_TEAMS', 'Endgame requires one empty team'),
        )
      }
      if (phase.kind === 'endgame_vote') {
        if (state.awards.some((award) => award.setId === phase.setId)) {
          found.push(
            violation('ENDGAME_LOCK', 'Locked set is already resolved'),
          )
        }
        for (const volunteerId of phase.volunteers) {
          if (
            teamOf(state, volunteerId) !== phase.remainingTeamId ||
            !holdsSetCard(state, volunteerId, phase.setId)
          ) {
            found.push(
              violation('VOLUNTEER', 'Volunteer is not an eligible holder'),
            )
          }
        }
        checkBallots(
          state,
          phase.remainingTeamId,
          phase.vote.ballots,
          found,
          (id) => phase.volunteers.includes(id),
        )
      }
      break
    }
    case 'finished':
      break
  }

  if (phase.kind === 'turn_vote' || phase.kind === 'endgame_vote') {
    if (phase.vote.round < 1 || phase.vote.round > 3) {
      found.push(violation('VOTE_ROUND', 'Vote round must be 1, 2, or 3'))
    }
    const counts = new Map<PlayerId, number>()
    for (const ballot of phase.vote.ballots) {
      counts.set(ballot.candidateId, (counts.get(ballot.candidateId) ?? 0) + 1)
    }
    if ([...counts.values()].some((count) => count >= 2)) {
      found.push(
        violation('MAJORITY_OPEN', 'A majority cannot remain unresolved'),
      )
    }
    if (phase.vote.ballots.length >= 3) {
      found.push(
        violation(
          'SPLIT_OPEN',
          'Three ballots without a majority must end the round',
        ),
      )
    }
  }
}

function checkBallots(
  state: GameState,
  votingTeamId: 'A' | 'B',
  ballots: GameState extends never
    ? never
    : readonly { voterId: PlayerId; candidateId: PlayerId }[],
  found: InvariantViolation[],
  candidateOk: (playerId: PlayerId) => boolean,
): void {
  const voters = new Set<PlayerId>()
  for (const ballot of ballots) {
    if (teamOf(state, ballot.voterId) !== votingTeamId) {
      found.push(violation('BALLOT_TEAM', 'Ballot is not from the voting team'))
    }
    if (voters.has(ballot.voterId)) {
      found.push(violation('BALLOT_DUP', 'A voter cast two ballots'))
    }
    voters.add(ballot.voterId)
    if (!candidateOk(ballot.candidateId)) {
      found.push(violation('BALLOT_CANDIDATE', 'Ballot target is not eligible'))
    }
  }
}
