import { defineConfig } from "vitest/config"

// Keys and model names may live in e2e/.env (gitignored). Variables already set in the shell win.
try {
  process.loadEnvFile(".env")
} catch {
  // no .env file: rely on the shell environment
}

export default defineConfig({
  test: {
    include: ["src/**/*.live.test.ts"],
    testTimeout: 120_000,
    hookTimeout: 120_000,
  },
})
