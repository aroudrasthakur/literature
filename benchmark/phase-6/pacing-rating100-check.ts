import {
  collectVersions,
  HEURISTICS,
  heuristicPolicy,
  playGame,
  resolveConfig,
} from '../../packages/simulator/src/index.ts'

const SEED = '19bcd0897213e58ce517fe24b8fd1758787baf26e9288be6d82663b83df3a1ed'
const versions = collectVersions()
const config = resolveConfig({
  corpus: 'phase6-pacing-100-identity',
  games: 16,
  difficulty: { kind: 'fixed', rating: 100 },
  rosterMix: [{ weight: 1, seats: ['heuristic-balanced'] }],
})

function play(mode: 'hold' | 'floor' | 'lower-bound') {
  const policy = heuristicPolicy(`heuristic-balanced/experiment/${mode}`, {
    ...HEURISTICS['heuristic-balanced'],
    unknownPacing: mode,
  })
  return Array.from({ length: 16 }, (_, gameIndex) => {
    const { replay, summary } = playGame(
      { masterSeed: SEED, config, gameIndex, versions },
      { policyFor: () => policy },
    )
    return {
      gameIndex,
      transitions: summary.transitions,
      termination: summary.termination,
      hash: replay.finalHash,
    }
  })
}

const hold = play('hold')
const floor = play('floor')
const lower = play('lower-bound')
console.log(
  JSON.stringify(
    {
      floorMatchesHold: JSON.stringify(hold) === JSON.stringify(floor),
      lowerMatchesHold: JSON.stringify(hold) === JSON.stringify(lower),
      hold,
      floor,
      lower,
    },
    null,
    2,
  ),
)
