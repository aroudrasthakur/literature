import { defineConfig } from 'vitest/config'

const fastInclude = [
  'tests/unit/**/*.test.ts',
  'tests/integration/**/*.test.ts',
  'tests/state-machine/**/*.test.ts',
  'tests/contract/**/*.test.ts',
  'tests/security/**/*.test.ts',
  'tests/regression/**/*.test.ts',
  'tests/properties/**/*.test.ts',
  'tests/simulation/smoke.test.ts',
  'tests/simulation/truncation.test.ts',
  'tests/simulation/runner.test.ts',
]

export default defineConfig({
  test: {
    projects: [
      {
        test: {
          name: 'fast',
          include: fastInclude,
        },
      },
      {
        test: {
          name: 'extended',
          include: ['tests/simulation/extended.test.ts'],
        },
      },
    ],
  },
})
