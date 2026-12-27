import { defineConfig } from 'vitest/config'

export default defineConfig({
  test: {
    environment: 'edge-runtime',
    include: ['tests/convex/**/*.test.ts'],
    restoreMocks: true,
    testTimeout: 60_000,
    env: {
      CONVEX_CLOUD_URL: 'https://test.convex.cloud',
      RESEND_API_KEY: 're_test_key',
      SENDER_EMAIL: 'auth@example.com',
      SENDER_NAME: 'Literature',
      SITE_URL: 'http://localhost:5173',
    },
  },
})
