import js from '@eslint/js'
import eslintConfigPrettier from 'eslint-config-prettier'
import reactHooks from 'eslint-plugin-react-hooks'
import reactRefresh from 'eslint-plugin-react-refresh'
import tseslint from 'typescript-eslint'

export default tseslint.config(
  {
    ignores: [
      'dist',
      'convex/_generated',
      'coverage',
      '**/coverage',
      'packages/*/dist',
      'packages/*/.stryker-tmp',
      'packages/*/reports',
    ],
  },
  {
    extends: [js.configs.recommended, ...tseslint.configs.recommended],
    files: ['**/*.{ts,tsx}'],
    languageOptions: {
      ecmaVersion: 2023,
    },
    plugins: {
      'react-hooks': reactHooks,
      'react-refresh': reactRefresh,
    },
    rules: {
      ...reactHooks.configs.recommended.rules,
      'react-refresh/only-export-components': [
        'warn',
        { allowConstantExport: true },
      ],
    },
  },
  {
    files: ['packages/game-engine/src/**/*.ts'],
    rules: {
      'no-restricted-globals': [
        'error',
        { name: 'Date', message: 'The engine must not read the wall clock.' },
        { name: 'fetch', message: 'The engine must not perform I/O.' },
      ],
      'no-restricted-properties': [
        'error',
        {
          object: 'Math',
          property: 'random',
          message: 'The engine must use the trusted random tape.',
        },
      ],
      'no-restricted-imports': [
        'error',
        {
          patterns: [
            {
              group: [
                'react',
                'react-dom',
                'convex',
                'convex/*',
                'node:*',
                'fs',
                'path',
                'crypto',
              ],
              message:
                'Engine source must stay free of UI, backend, and Node APIs.',
            },
          ],
        },
      ],
    },
  },
  {
    // Policies and memory must not be able to reach hidden game state.
    files: [
      'packages/simulator/src/agents/**/*.ts',
      'packages/simulator/src/memory/**/*.ts',
    ],
    rules: {
      'no-restricted-imports': [
        'error',
        {
          patterns: [
            {
              regex: '^(?!\\./|@literature/game-engine/client$)',
              message:
                'Only sibling files and @literature/game-engine/client are allowed here.',
            },
            {
              regex: '(^|/)\\.\\.(/|$)',
              message: 'Do not import from outside this folder.',
            },
          ],
        },
      ],
      'no-restricted-syntax': [
        'error',
        {
          selector: 'ImportExpression, TSImportType',
          message: 'Use a static import so the boundary can be checked.',
        },
      ],
      'no-restricted-globals': [
        'error',
        'process',
        'globalThis',
        'require',
        'fetch',
        'Date',
      ],
      'no-restricted-properties': [
        'error',
        {
          object: 'Math',
          property: 'random',
          message: 'Use the seeded stream passed to the policy.',
        },
      ],
    },
  },
  eslintConfigPrettier,
)
