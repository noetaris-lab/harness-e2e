import { defineConfig } from "vitest/config"

export default defineConfig({
  test: {
    include: ["src/**/*.test.ts"],
    // live provider tests spend real money; they run only via `pnpm test:live`
    exclude: ["**/node_modules/**", "**/*.live.test.ts"],
  },
})
