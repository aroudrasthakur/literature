import type { EvalResult } from './types.ts'

export function renderMarkdown(result: EvalResult): string {
  const lines = [
    `# Game engine evaluation`,
    ``,
    `- Status: ${result.status}`,
    `- Profile: ${result.profile}`,
    `- Run: ${result.runId}`,
    `- Duration: ${result.durationMs} ms`,
    `- Planned: ${result.summary.planned}`,
    `- Executed: ${result.summary.executed}`,
    `- Passed: ${result.summary.passed}`,
    `- Failed: ${result.summary.failed}`,
    `- Skipped: ${result.summary.skipped}`,
    `- Unexecuted: ${result.summary.unexecuted}`,
    `- Pass rate: ${result.summary.passRate}`,
    ``,
    `## Simulations`,
    ``,
    `- Attempted: ${result.simulations.attempted}`,
    `- Completed: ${result.simulations.completed}`,
    `- Truncated: ${result.simulations.truncated}`,
    `- Failed: ${result.simulations.failed}`,
    `- Games/s: ${result.simulations.gamesPerSecond}`,
    `- Transitions/s: ${result.simulations.transitionsPerSecond}`,
    ``,
    `## Categories`,
    ``,
  ]
  for (const category of result.categories) {
    lines.push(
      `- ${category.name}: ${category.passed} passed, ${category.failed} failed, ${category.durationMs} ms`,
    )
  }
  if (result.failures.length > 0) {
    lines.push(``, `## Failures`, ``)
    for (const failure of result.failures) {
      lines.push(`- ${failure.scenarioId}: ${failure.message}`)
      lines.push(`  - ${failure.reproduction}`)
    }
  }
  lines.push(``)
  return lines.join('\n')
}

export function renderTerminal(result: EvalResult): string {
  return [
    `eval ${result.profile}: ${result.status}`,
    `passed ${result.summary.passed}/${result.summary.executed} executed, ${result.summary.failed} failed, ${result.summary.unexecuted} unexecuted`,
    `simulations completed ${result.simulations.completed}/${result.simulations.attempted}, truncated ${result.simulations.truncated}`,
    `duration ${result.durationMs} ms`,
  ].join('\n')
}
