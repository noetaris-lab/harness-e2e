import { defineConfig } from "vitest/config"

export default defineConfig({
  test: {
    include: ["src/**/*.test.ts"],
    // live provider tests spend real money; they run only via `pnpm test:live`
    exclude: ["**/node_modules/**", "**/*.live.test.ts"],
    // one Postgres and one Redis server for the whole run; a server that is missing fails the run
    globalSetup: ["src/global-setup.ts"],
    testTimeout: 15_000,
  },
})
