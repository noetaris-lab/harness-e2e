import { describe, it, expect, beforeAll, afterAll } from 'vitest'
import { Ollama } from '@noetaris/harness-ollama'

// -----------------------------------------------------------------------
// Live check that `numCtx` reaches the Ollama server: after a call, the
// server's own list of loaded models (`GET /api/ps`) reports the context
// length the model was loaded with. Run with `pnpm test:live` (never part of
// `pnpm test`).
//
// Runs only when LIVE_OLLAMA_MODEL is set (in the shell or in the gitignored
// e2e/.env) and the server answers (OLLAMA_API_BASE, default
// http://localhost:11434). Any installed chat model will do. When enabled, a
// failure FAILS the run; it is never skipped.
//
// The two values (2048, 8192) differ from each other; a server whose default
// context length is one of them still fails the other test without num_ctx.
//
// The test unloads the model before it starts and after it ends, so a model
// another client is using on the same server gets reloaded.
// -----------------------------------------------------------------------

const OLLAMA_BASE = process.env['OLLAMA_API_BASE'] ?? 'http://localhost:11434'
const MODEL = process.env['LIVE_OLLAMA_MODEL']

async function ollamaReachable(): Promise<boolean> {
  try {
    const res = await fetch(`${OLLAMA_BASE}/api/version`, { signal: AbortSignal.timeout(2000) })
    return res.ok
  } catch {
    return false
  }
}

type LoadedModel = { name: string; context_length?: number }

// The context length the server loaded the model with, or undefined when it is not loaded.
async function loadedContextLength(model: string): Promise<number | undefined> {
  const res = await fetch(`${OLLAMA_BASE}/api/ps`)
  // as: the /api/ps response body is untyped JSON
  const data = await res.json() as { models?: LoadedModel[] }
  // the server lists a tagless model name with the tag `latest`
  return data.models?.find((m) => m.name === model || m.name === `${model}:latest`)?.context_length
}

// An empty generate request with keep_alive 0 unloads the model.
async function unload(model: string): Promise<void> {
  await fetch(`${OLLAMA_BASE}/api/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model, keep_alive: 0 }),
  })
  const deadline = Date.now() + 30_000
  while ((await loadedContextLength(model)) !== undefined) {
    if (Date.now() > deadline) throw new Error(`${model} is still loaded after 30 s`)
    await new Promise((resolve) => setTimeout(resolve, 250))
  }
}

const skipReason =
  MODEL === undefined || MODEL === ''
    ? 'set LIVE_OLLAMA_MODEL'
    : (await ollamaReachable()) ? null : `Ollama server not reachable at ${OLLAMA_BASE}`

describe.skipIf(skipReason !== null)(
  skipReason === null ? 'Ollama numCtx (live)' : `Ollama numCtx (live) (skipped: ${skipReason})`,
  () => {
    // as: the suite is skipped when MODEL is unset
    const model = MODEL as string
    // one token is enough: the call only has to load the model
    const invokeWith = (numCtx: number) =>
      new Ollama(model, { baseUrl: OLLAMA_BASE, numCtx, maxTokens: 1 }).invoke([{ role: 'user', content: 'hi' }])

    beforeAll(() => unload(model))
    afterAll(() => unload(model))

    it('loads the model with the context length given as numCtx', async () => {
      // act
      const res = await invokeWith(2048)

      // assert
      expect(await loadedContextLength(model)).toBe(2048)
      expect(res.usage.contextWindowSize).toBe(2048)
    })

    it('reloads the model when the next call asks for another numCtx', async () => {
      // arrange
      await invokeWith(2048)
      expect(await loadedContextLength(model)).toBe(2048)

      // act
      const res = await invokeWith(8192)

      // assert
      expect(await loadedContextLength(model)).toBe(8192)
      expect(res.usage.contextWindowSize).toBe(8192)
    })
  },
)
