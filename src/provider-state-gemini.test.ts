import { describe, it, expect, beforeAll, afterAll, afterEach, vi } from 'vitest'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { randomUUID } from 'node:crypto'
import { join } from 'node:path'
import { createHarness, createAgent, field, runtime, type Agent, type SessionStore } from '@noetaris/harness'
import type { LLM, Message, Tool } from '@noetaris/harness-types'
import { LocalFileSessionStore } from '@noetaris/harness-store'
import { PostgresSessionStore } from '@noetaris/harness-store-postgres'
import { RedisSessionStore } from '@noetaris/harness-store-redis'
import { Gemini } from '@noetaris/harness-google'
import { openPostgres, openRedis, closeBackends } from './backends.js'
import { Pool } from 'pg'
import { Redis } from 'ioredis'

// -----------------------------------------------------------------------
// A Gemini tool loop that pauses after the tool call and resumes on a new agent, a new store
// object and a new Gemini instance. The Gemini API is a fake `fetch`: no network.
// The thought signature must reach the resumed request through the session store.
// -----------------------------------------------------------------------

const [pgUrl, redisUrl] = [await openPostgres(), openRedis()]

interface Pair {
  readonly sid: string
  readonly a: SessionStore
  readonly b: SessionStore
  close(): Promise<void>
}
interface Backend {
  readonly name: string
  readonly skip: boolean
  open(): Promise<Pair>
}

let tmpDir: string

const localFile: Backend = {
  name: 'local-file',
  skip: false,
  async open() {
    const dir = await mkdtemp(join(tmpDir, 'gemini-state-'))
    return { sid: randomUUID(), a: new LocalFileSessionStore({ dir }), b: new LocalFileSessionStore({ dir }), close: async () => {} }
  },
}

const postgres: Backend = {
  name: 'postgres',
  skip: pgUrl === undefined,
  async open() {
    const poolA = new Pool({ connectionString: pgUrl })
    const poolB = new Pool({ connectionString: pgUrl })
    const a = new PostgresSessionStore({ pool: poolA })
    await a.migrate()
    return { sid: randomUUID(), a, b: new PostgresSessionStore({ pool: poolB }), close: async () => { await poolA.end(); await poolB.end() } }
  },
}

// as: the linked store resolves its own ioredis copy, whose class types do not match this one's
type RedisClient = ConstructorParameters<typeof RedisSessionStore>[0]['client']

const redis: Backend = {
  name: 'redis',
  skip: redisUrl === undefined,
  async open() {
    const clientA = new Redis(redisUrl!)
    const clientB = new Redis(redisUrl!)
    return {
      sid: randomUUID(),
      a: new RedisSessionStore({ client: clientA as unknown as RedisClient }),
      b: new RedisSessionStore({ client: clientB as unknown as RedisClient }),
      close: async () => { clientA.disconnect(); clientB.disconnect() },
    }
  },
}

const backends = [localFile, postgres, redis].filter((b) => !b.skip)

// -----------------------------------------------------------------------
// Fake Gemini API: the first generateContent answers with a signed tool call, the next with text.
// -----------------------------------------------------------------------

const SIGNATURE = 'c2lnbmF0dXJlLWZyb20tZ2VtaW5p'

interface SentPart { text?: string; functionCall?: { name?: string }; thoughtSignature?: string }
interface SentBody { contents: { role: string; parts: SentPart[] }[] }

function json(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200, headers: { 'content-type': 'application/json' } })
}

function fakeGeminiApi(): SentBody[] {
  const sent: SentBody[] = []
  vi.stubGlobal('fetch', async (url: string | URL, init?: RequestInit) => {
    if (!String(url).includes(':generateContent')) return json({ name: 'models/gemini-3.8-flash', inputTokenLimit: 1_048_576 })
    sent.push(JSON.parse(String(init?.body)) as SentBody)
    const parts = sent.length === 1
      ? [{ functionCall: { name: 'get_weather', args: { city: 'Hanoi' } }, thoughtSignature: SIGNATURE }]
      : [{ text: 'It is sunny.' }]
    return json({
      candidates: [{ content: { role: 'model', parts }, finishReason: 'STOP' }],
      usageMetadata: { promptTokenCount: 10, candidatesTokenCount: 5 },
    })
  })
  return sent
}

// -----------------------------------------------------------------------
// Agent: `think` calls the model; `act` asks before it runs the tool, then goes back to `think`.
// -----------------------------------------------------------------------

const weather: Tool = {
  name: 'get_weather',
  description: 'Get the current weather for a city.',
  inputSchema: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
}

function makeAgent(store: SessionStore): Agent {
  const h = createHarness<{ llm: LLM }>()({
    messages: field<Message[]>({ default: () => [], reduce: (a, b) => [...a, ...b] }),
  })
    .provide('llm', runtime())
    .store({ session: store })
    .loop((loop) => {
      loop.start().step('think', {
        run: async (state, ctx) => {
          const res = await ctx.llm.invoke(state.messages, { tools: [weather] })
          return { messages: [{ role: 'assistant', content: res.text, toolCalls: res.toolCalls }] }
        },
        route: (state) => {
          const last = state.messages.at(-1)
          return last?.role === 'assistant' && (last.toolCalls?.length ?? 0) > 0 ? 'act' : 'done'
        },
      }).on('act').to('act').on('done').end()

      loop.step('act', {
        run: async (state, ctx) => {
          await ctx.interrupt('run the tool?', 'approve')
          const last = state.messages.at(-1) as Extract<Message, { role: 'assistant' }>
          return { messages: (last.toolCalls ?? []).map((tc): Message => ({ role: 'tool', toolCallId: tc.id, content: '{"tempC":31}' })) }
        },
        route: () => 'think',
      }).on('think').to('think')
    })
  return createAgent('gemini-provider-state', h, {})
}

beforeAll(async () => {
  tmpDir = await mkdtemp(join(tmpdir(), 'e2e-gemini-state-'))
})

afterEach(() => {
  vi.unstubAllGlobals()
})

afterAll(async () => {
  await rm(tmpDir, { recursive: true, force: true })
  await closeBackends()
})

describe('Gemini thought signature across a resume', () => {

  it.each(backends)('a new Gemini instance sends back the signature stored with the tool call ($name)', async (backend) => {
    const pair = await backend.open()
    try {
      const sent = fakeGeminiApi()

      // instance A: the model asks for the tool; the run pauses before the tool runs
      const paused = await makeAgent(pair.a).run(
        { messages: [{ role: 'user', content: 'What is the weather in Hanoi?' }] },
        { sessionId: pair.sid, llm: new Gemini('gemini-3.8-flash', { apiKey: 'fake-key' }) },
      )
      expect(paused.signal).toBe('$interrupt')

      // instance B: a new agent, store object and Gemini instance resume the run
      const done = await makeAgent(pair.b).resume(true, pair.sid, 'approve', {
        llm: new Gemini('gemini-3.8-flash', { apiKey: 'fake-key' }),
      })
      expect(done.state['$error'] ?? null).toBeNull()
      expect(done.signal).toBe('done')

      expect(sent).toHaveLength(2)
      const modelTurn = sent[1]!.contents.find((c) => c.role === 'model')!
      expect(modelTurn.parts).toEqual([
        { functionCall: { name: 'get_weather', args: { city: 'Hanoi' } }, thoughtSignature: SIGNATURE },
      ])
    } finally {
      await pair.close()
    }
  })

})
