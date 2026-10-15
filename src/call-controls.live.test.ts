import { describe, it, expect } from 'vitest'
import { Claude } from '@noetaris/harness-anthropic'
import { OpenAI } from '@noetaris/harness-openai'
import { Gemini } from '@noetaris/harness-google'
import { Ollama } from '@noetaris/harness-ollama'
import type { TelemetryContext } from '@noetaris/harness'

// -----------------------------------------------------------------------
// Live call-control tests: cancel a call in flight, send a system prompt, read the usage
// fields each provider reports, and hit Anthropic's prompt cache. Run with `pnpm test:live`
// (never part of `pnpm test`).
//
// Each provider runs only when its variables are set, in the shell or in the
// gitignored e2e/.env. Model names have no default on purpose (they go stale).
//
//   Anthropic  ANTHROPIC_API_KEY + LIVE_ANTHROPIC_MODEL
//   OpenAI     OPENAI_API_KEY    + LIVE_OPENAI_MODEL            (a non-reasoning model, e.g. a gpt-4.1 family model)
//              LIVE_OPENAI_REASONING_MODEL (optional; a reasoning model, e.g. an o-series model)
//   Gemini     GEMINI_API_KEY    + LIVE_GEMINI_MODEL
//   Ollama     LIVE_OLLAMA_MODEL and a reachable server
//              (OLLAMA_API_BASE, default http://localhost:11434)
//
// A provider that is enabled and fails FAILS the run; it is never skipped.
// The Ollama case prints two `[Ollama KV cache]` lines: inputTokens of the same prompt sent twice.
//
// Prompt-cache options use the same variables: the Anthropic cache TTL cases (including a raw
// request to Anthropic's API) need ANTHROPIC_API_KEY + LIVE_ANTHROPIC_MODEL, the OpenAI
// retention / key case OPENAI_API_KEY + LIVE_OPENAI_MODEL, and the Ollama keepAlive case
// LIVE_OLLAMA_MODEL and a reachable server.
// -----------------------------------------------------------------------

type Invoke = Claude['invoke']
type Llm = { invoke: Invoke }

const OLLAMA_BASE = process.env['OLLAMA_API_BASE'] ?? 'http://localhost:11434'

async function ollamaReachable(): Promise<boolean> {
  try {
    const res = await fetch(`${OLLAMA_BASE}/api/version`, { signal: AbortSignal.timeout(2000) })
    return res.ok
  } catch {
    return false
  }
}

function needs(...names: string[]): string | null {
  const missing = names.filter((n) => !process.env[n])
  return missing.length === 0 ? null : `set ${missing.join(' and ')}`
}

const ollamaSkip =
  needs('LIVE_OLLAMA_MODEL') ?? ((await ollamaReachable()) ? null : `Ollama server not reachable at ${OLLAMA_BASE}`)

interface Provider {
  name: string
  skipReason: string | null
  make: () => Llm
  /** How long to let a call run before the abort test cancels it. */
  abortAfterMs: number
  /** The cache fields this provider reports: present as numbers, or absent. */
  cacheFields: { read: boolean; write: 'always' | 'never' | 'maybe' }
}

const providers: Provider[] = [
  {
    name: 'Anthropic',
    skipReason: needs('ANTHROPIC_API_KEY', 'LIVE_ANTHROPIC_MODEL'),
    // no temperature: newer Claude models reject it
    make: () => new Claude(process.env['LIVE_ANTHROPIC_MODEL']!),
    abortAfterMs: 300,
    cacheFields: { read: true, write: 'always' },
  },
  {
    name: 'OpenAI',
    skipReason: needs('OPENAI_API_KEY', 'LIVE_OPENAI_MODEL'),
    make: () => new OpenAI(process.env['LIVE_OPENAI_MODEL']!, { temperature: 0 }),
    abortAfterMs: 300,
    cacheFields: { read: true, write: 'maybe' },
  },
  {
    name: 'Gemini',
    skipReason: needs('GEMINI_API_KEY', 'LIVE_GEMINI_MODEL'),
    make: () => new Gemini(process.env['LIVE_GEMINI_MODEL']!, { temperature: 0 }),
    abortAfterMs: 300,
    cacheFields: { read: true, write: 'never' },
  },
  {
    name: 'Ollama',
    skipReason: ollamaSkip,
    // maxTokens leaves room for a thinking model
    make: () => new Ollama(process.env['LIVE_OLLAMA_MODEL']!, { baseUrl: OLLAMA_BASE, temperature: 0, maxTokens: 2000 }),
    // a local server is slower to its first token
    abortAfterMs: 1000,
    cacheFields: { read: false, write: 'never' },
  },
]

/** A telemetry context that records the events of one call. */
function recorder() {
  const events: string[] = []
  const telemetry: TelemetryContext = {
    observer: { onEvent: (_ctx, type) => { events.push(type) } },
    stepContext: { agentId: 'live', sessionId: 'live', runId: 'live', stepName: 'call' },
    within: (_type, _payload, fn) => fn(),
  }
  return { events, telemetry }
}

const SYSTEM = 'Whatever the user asks, answer with exactly one word: PINEAPPLE.'
const QUESTION = [{ role: 'user' as const, content: 'What is 2 + 2?' }]
const LONG_ANSWER = [{ role: 'user' as const, content: 'Count from 1 to 500, one number per line, with no other text.' }]

async function expectFollowsSystem(llm: Llm): Promise<void> {
  const res = await llm.invoke(QUESTION, { system: SYSTEM })
  expect(res.text.toUpperCase(), `reply was: ${res.text}`).toContain('PINEAPPLE')
}

describe('Call controls (live)', () => {
  for (const p of providers) {
    describe.skipIf(p.skipReason !== null)(p.skipReason === null ? p.name : `${p.name} (skipped: ${p.skipReason})`, () => {

      it('aborts a call in flight', async () => {
        // arrange: a first call does the adapter's one-time context-window lookup (Anthropic,
        // Gemini), so the timed call below is cut in flight and not during that lookup
        const llm = p.make()
        await llm.invoke(QUESTION)
        const { events, telemetry } = recorder()
        const started = Date.now()

        // act
        const error = await llm.invoke(LONG_ANSWER, { signal: AbortSignal.timeout(p.abortAfterMs), telemetry }).then(
          (res) => ({ resolvedWith: res.text }),
          (e: unknown) => e,
        )

        // assert
        expect((error as Error).name, `outcome was: ${JSON.stringify(error)}`).toBe('TimeoutError')
        expect(Date.now() - started).toBeLessThan(p.abortAfterMs + 5000)
        expect(events).toEqual(['llm.request', 'llm.error'])
      })

      it('follows the system prompt', async () => {
        await expectFollowsSystem(p.make())
      })

      it('reports the usage fields the provider gives', async () => {
        // arrange
        const llm = p.make()

        // act
        const res = await llm.invoke(QUESTION)

        // assert
        const { cacheReadTokens, cacheWriteTokens } = res.usage
        if (p.cacheFields.read) expect(typeof cacheReadTokens).toBe('number')
        else expect(cacheReadTokens).toBeUndefined()
        if (p.cacheFields.write === 'always') expect(typeof cacheWriteTokens).toBe('number')
        if (p.cacheFields.write === 'never') expect(cacheWriteTokens).toBeUndefined()
        if (p.cacheFields.write === 'maybe' && cacheWriteTokens !== undefined) expect(typeof cacheWriteTokens).toBe('number')

        if (p.name === 'Ollama') {
          // Ollama 0.24.0 reports the full prompt even when it reuses its KV cache; older versions may count only new tokens.
          const again = await llm.invoke(QUESTION)
          console.info(`[Ollama KV cache] inputTokens, first call: ${res.usage.inputTokens}`)
          console.info(`[Ollama KV cache] inputTokens, same prompt again: ${again.usage.inputTokens}`)
        }
      })
    })
  }

  const reasoningModel = process.env['LIVE_OPENAI_REASONING_MODEL']
  const reasoningSkip = needs('OPENAI_API_KEY', 'LIVE_OPENAI_REASONING_MODEL')
  describe.skipIf(reasoningSkip !== null)(reasoningSkip === null ? 'OpenAI reasoning model' : `OpenAI reasoning model (skipped: ${reasoningSkip})`, () => {
    it('follows the system prompt sent as a developer message', async () => {
      // reasoning models take no temperature
      await expectFollowsSystem(new OpenAI(reasoningModel!))
    })
  })

  const anthropicModel = process.env['LIVE_ANTHROPIC_MODEL']
  const anthropicSkip = needs('ANTHROPIC_API_KEY', 'LIVE_ANTHROPIC_MODEL')
  describe.skipIf(anthropicSkip !== null)(anthropicSkip === null ? 'Anthropic prompt cache' : `Anthropic prompt cache (skipped: ${anthropicSkip})`, () => {

    // About 9 000 tokens: above every Claude model's minimum cacheable prefix. A random tag keeps
    // each test's prefix new, so the first call writes and the second reads.
    const longText = (tag: string): string =>
      Array.from({ length: 800 }, (_, i) => `Reference line ${i + 1} (${tag}): the archive keeps this sentence unchanged.`).join('\n')
    const ASK = [{ role: 'user' as const, content: 'Reply with the single word OK.' }]

    it('reads the cache on the second call with cachePoint', async () => {
      // arrange
      const llm = new Claude(anthropicModel!, { maxTokens: 20 })
      const system = [{ type: 'text' as const, text: longText(crypto.randomUUID()), cachePoint: true as const }]

      // act
      const first = await llm.invoke(ASK, { system })
      const second = await llm.invoke(ASK, { system })

      // assert
      expect((first.usage.cacheReadTokens ?? 0) + (first.usage.cacheWriteTokens ?? 0), `first usage: ${JSON.stringify(first.usage)}`).toBeGreaterThan(0)
      expect(second.usage.cacheReadTokens, `second usage: ${JSON.stringify(second.usage)}`).toBeGreaterThan(0)
      expect(second.usage.inputTokens).toBeGreaterThanOrEqual((second.usage.cacheReadTokens ?? 0) + (second.usage.cacheWriteTokens ?? 0))
    })

    it('reads the cache on the second call with autoCache', async () => {
      // arrange
      const llm = new Claude(anthropicModel!, { maxTokens: 20, autoCache: true })
      const messages = [{ role: 'user' as const, content: `${longText(crypto.randomUUID())}\n\nReply with the single word OK.` }]

      // act
      await llm.invoke(messages)
      const second = await llm.invoke(messages)

      // assert
      expect(second.usage.cacheReadTokens, `second usage: ${JSON.stringify(second.usage)}`).toBeGreaterThan(0)
    })

    it('accepts autoCache together with 3 cache points', async () => {
      // arrange: 3 marked blocks plus the automatic marker, Anthropic's 4 slots
      const llm = new Claude(anthropicModel!, { maxTokens: 20, autoCache: true })
      const lines = longText(crypto.randomUUID()).split('\n')
      const size = Math.ceil(lines.length / 3)
      const system = [0, 1, 2].map((i) => ({
        type: 'text' as const,
        text: lines.slice(i * size, (i + 1) * size).join('\n'),
        cachePoint: true as const,
      }))

      // act
      const res = await llm.invoke(ASK, { system })

      // assert
      expect(['end', 'max_tokens']).toContain(res.stopReason)
    })

    it('splits cache writes by TTL: 1h for cache points, 5m for autoCache', async () => {
      // arrange
      const llm = new Claude(anthropicModel!, { maxTokens: 20, autoCache: true, cacheTtl: { points: '1h', auto: '5m' } })
      const system = [{ type: 'text' as const, text: longText(crypto.randomUUID()), cachePoint: true as const }]
      // a shorter tail after the 1h point, written by autoCache at 5m
      const tail = longText(crypto.randomUUID()).split('\n').slice(0, 50).join('\n')
      const messages = [{ role: 'user' as const, content: `${tail}\n\nReply with the single word OK.` }]
      const responses: Array<{ tokens: { cacheWriteByTtl?: Record<string, number> } }> = []
      const telemetry: TelemetryContext = {
        observer: { onEvent: (_ctx, type, payload) => { if (type === 'llm.response') responses.push(payload as (typeof responses)[number]) } },
        stepContext: { agentId: 'live', sessionId: 'live', runId: 'live', stepName: 'call' },
        within: (_type, _payload, fn) => fn(),
      }

      // act
      const first = await llm.invoke(messages, { system, telemetry })
      const second = await llm.invoke(messages, { system })

      // assert
      const split = first.usage.cacheWriteTokensByTtl ?? {}
      const usage = `first usage: ${JSON.stringify(first.usage)}`
      expect(split['1h'], usage).toBeGreaterThan(0)
      expect(split['5m'], usage).toBeGreaterThan(0)
      expect(split['5m']! + split['1h']!, usage).toBe(first.usage.cacheWriteTokens)
      expect(responses[0]?.tokens.cacheWriteByTtl).toEqual(first.usage.cacheWriteTokensByTtl)
      expect(second.usage.cacheReadTokens, `second usage: ${JSON.stringify(second.usage)}`).toBeGreaterThan(0)
    })

    it('Anthropic rejects a cache point on the last block with a TTL different from autoCache, and the adapter throws first', async () => {
      // arrange
      const text = longText(crypto.randomUUID())
      const body = {
        model: anthropicModel,
        max_tokens: 20,
        cache_control: { type: 'ephemeral' },
        messages: [{ role: 'user', content: [{ type: 'text', text, cache_control: { type: 'ephemeral', ttl: '1h' } }] }],
      }
      const llm = new Claude(anthropicModel!, { maxTokens: 20, autoCache: true, cacheTtl: { points: '1h', auto: '5m' } })

      // act
      const res = await fetch('https://api.anthropic.com/v1/messages', {
        method: 'POST',
        headers: { 'x-api-key': process.env['ANTHROPIC_API_KEY']!, 'anthropic-version': '2023-06-01', 'content-type': 'application/json' },
        body: JSON.stringify(body),
      })
      const error = await llm.invoke([{ role: 'user', content: [{ type: 'text', text, cachePoint: true }] }]).then(
        (r) => ({ resolvedWith: r.text }),
        (e: unknown) => e,
      )

      // assert
      expect(res.status, `raw response: ${await res.text()}`).toBe(400)
      expect((error as Error).message, `outcome was: ${String((error as Error).message ?? JSON.stringify(error))}`).toMatch(/^Cache point on the last block conflicts with autoCache for Anthropic/)
    })
  })

  const openaiModel = process.env['LIVE_OPENAI_MODEL']
  const openaiSkip = needs('OPENAI_API_KEY', 'LIVE_OPENAI_MODEL')
  describe.skipIf(openaiSkip !== null)(openaiSkip === null ? 'OpenAI prompt cache options' : `OpenAI prompt cache options (skipped: ${openaiSkip})`, () => {
    it('accepts promptCacheRetention 24h with a promptCacheKey', async () => {
      // arrange
      const llm = new OpenAI(openaiModel!, { temperature: 0, promptCacheRetention: '24h', promptCacheKey: `e2e-${crypto.randomUUID()}` })

      // act
      const res = await llm.invoke(QUESTION)

      // assert
      expect(res.stopReason).toBe('end')
    })
  })

  describe.skipIf(ollamaSkip !== null)(ollamaSkip === null ? 'Ollama keepAlive' : `Ollama keepAlive (skipped: ${ollamaSkip})`, () => {
    const model = process.env['LIVE_OLLAMA_MODEL']!
    type Loaded = { name: string; model: string; expires_at: string }
    const loadedModels = async (): Promise<Loaded[]> => ((await (await fetch(`${OLLAMA_BASE}/api/ps`)).json()) as { models: Loaded[] }).models
    const matches = (m: Loaded, name: string): boolean => [name, `${name}:latest`].includes(m.name) || [name, `${name}:latest`].includes(m.model)

    it.each<[string | number, number]>([
      [120, 120],
      ['7m', 420],
    ])('keepAlive %s keeps the model loaded for %i seconds', async (keepAlive, seconds) => {
      // arrange: unload the model first, so the call loads it fresh and no earlier keep_alive carries over
      await fetch(`${OLLAMA_BASE}/api/generate`, { method: 'POST', body: JSON.stringify({ model, keep_alive: 0 }) })
      for (let i = 0; i < 50 && (await loadedModels()).some((m) => matches(m, model)); i++) await new Promise((r) => setTimeout(r, 200))
      const llm = new Ollama(model, { baseUrl: OLLAMA_BASE, keepAlive, maxTokens: 20 })

      // act
      await llm.invoke(QUESTION)
      const ended = Date.now()
      const loaded = await loadedModels()

      // assert
      const entry = loaded.find((m) => matches(m, model))
      expect(entry, `loaded models: ${JSON.stringify(loaded.map((m) => m.name))}`).toBeDefined()
      const remaining = (Date.parse(entry!.expires_at) - ended) / 1000
      expect(remaining).toBeGreaterThan(seconds - 15)
      expect(remaining).toBeLessThan(seconds + 15)
    })
  })
})
