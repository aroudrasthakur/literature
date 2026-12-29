import {
  RULESET,
  type PublicPhaseView,
  type PublicPlayerView,
} from '@literature/game-engine/client'
import { SET_NAMES } from './cards'
import { subjectName, teamName, type Viewer } from './viewer'

export type PhaseSummary = { title: string; detail: string }

export function describePhase(
  phase: PublicPhaseView,
  viewer: Viewer,
  players: readonly PublicPlayerView[],
): PhaseSummary {
  const isViewer = (playerId: string): boolean => playerId === viewer.playerId
  switch (phase.kind) {
    case 'question': {
      if (isViewer(phase.activePlayerId)) {
        return {
          title: 'Your turn',
          detail: 'Ask for a card, or declare a set.',
        }
      }
      const active = players.find(
        (player) => player.playerId === phase.activePlayerId,
      )
      return {
        title: `${viewer.nameFor(phase.activePlayerId)}’s turn`,
        detail:
          active?.teamId === viewer.teamId
            ? 'Your teammate is asking the other team.'
            : 'They are asking your team.',
      }
    }
    case 'set_selection':
      return isViewer(phase.declarerId)
        ? {
            title: 'Pick a set',
            detail: 'If time runs out, your turn carries on.',
          }
        : {
            title: `${viewer.nameFor(phase.declarerId)} is declaring`,
            detail: 'They are choosing which set.',
          }
    case 'assignment':
      return isViewer(phase.declarerId)
        ? {
            title: `Declare ${SET_NAMES[phase.setId]}`,
            detail: 'Say who on your team holds each card.',
          }
        : {
            title: `${viewer.nameFor(phase.declarerId)} is declaring`,
            detail: `They are naming who holds ${SET_NAMES[phase.setId]}.`,
          }
    case 'teammate_selection':
      return isViewer(phase.outgoingPlayerId)
        ? {
            title: 'Pass the turn',
            detail: 'You are out of cards. Choose who plays next.',
          }
        : {
            title: `${viewer.nameFor(phase.outgoingPlayerId)} is out of cards`,
            detail: 'They are choosing a teammate to play next.',
          }
    case 'turn_vote':
      return {
        title: `${teamName(viewer, phase.votingTeamId)} is voting`,
        detail: `Time ran out, so ${
          phase.votingTeamId === viewer.teamId ? 'you' : 'they'
        } choose who plays next. Round ${phase.round} of ${RULESET.maxVoteRounds}.`,
      }
    case 'endgame_idle':
      return {
        title: 'Final sets',
        detail:
          phase.remainingTeamId === viewer.teamId
            ? 'Only your team has cards. Pick the next set to declare.'
            : 'Only the other team has cards. They must declare what is left.',
      }
    case 'endgame_vote':
      return {
        title: `${teamName(viewer, phase.remainingTeamId)} is voting`,
        detail: `Who declares ${SET_NAMES[phase.setId]}? Round ${phase.round} of ${RULESET.maxVoteRounds}.`,
      }
    case 'finished':
      return {
        title: `${teamName(viewer, phase.winningTeamId)} wins`,
        detail: '',
      }
    default: {
      const exhaustive: never = phase
      return exhaustive
    }
  }
}

/** What a seated player is doing right now, or null when they are waiting. */
export function seatActivity(
  phase: PublicPhaseView,
  player: PublicPlayerView,
): string | null {
  switch (phase.kind) {
    case 'question':
      return phase.activePlayerId === player.playerId ? 'asking' : null
    case 'set_selection':
    case 'assignment':
      return phase.declarerId === player.playerId ? 'declaring' : null
    case 'teammate_selection':
      return phase.outgoingPlayerId === player.playerId ? 'passing' : null
    case 'turn_vote':
      return phase.votingTeamId === player.teamId ? 'voting' : null
    case 'endgame_idle':
      return phase.remainingTeamId === player.teamId && player.cardCount > 0
        ? 'choosing'
        : null
    case 'endgame_vote':
      return phase.remainingTeamId === player.teamId ? 'voting' : null
    case 'finished':
      return null
    default: {
      const exhaustive: never = phase
      return exhaustive
    }
  }
}

export function waitingHint(phase: PublicPhaseView, viewer: Viewer): string {
  if (phase.kind === 'question') {
    return 'If someone asks you for a card you don’t have, the turn is yours.'
  }
  if (phase.kind === 'set_selection' || phase.kind === 'assignment') {
    return `Waiting for ${subjectName(viewer, phase.declarerId)}.`
  }
  return 'Waiting for the others.'
}
