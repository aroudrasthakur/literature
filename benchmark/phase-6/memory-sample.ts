import { loadActorInputs } from '../../packages/simulator/src/index.ts'

const ratings = [0, 25, 50, 75] as const
const rows = []
for (const rating of ratings) {
  const directory = `C:/Users/aroud/literature-phase6-data/trunc-r${rating}`
  let decisions = 0
  let history = 0
  let gaps = 0
  let unknownPacing = 0
  for await (const game of loadActorInputs(directory, 0)) {
    for (const decision of game.decisions) {
      decisions += 1
      history +=
        decision.input.history.length + decision.input.privateHistory.length
      if (
        decision.input.history.some((entry) => entry.missingLater > 0) ||
        decision.input.privateHistory.some((entry) => entry.missingLater > 0)
      ) {
        gaps += 1
      }
      if (!decision.input.pacing.known) unknownPacing += 1
    }
  }
  rows.push({
    rating,
    decisions,
    meanHistory: history / decisions,
    gapRate: gaps / decisions,
    unknownPacingRate: unknownPacing / decisions,
  })
}
console.log(JSON.stringify({ rows }, null, 2))
