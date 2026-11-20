import { describe, it, expect, beforeAll, afterAll, afterEach, vi } from 'vitest'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { randomUUID } from 'node:crypto'
import { join } from 'node:path'
import { createHarness, createAgent, field, required, type SessionStore } from '@noetaris/harness'
import { LocalFileSessionStore } from '@noetaris/harness-store'
import { PostgresSessionStore } from '@noetaris/harness-store-postgres'
import { RedisSessionStore } from '@noetaris/harness-store-redis'
import { OpenAI } from '@noetaris/harness-openai'
import type { LLM, Message } from '@noetaris/harness-types'
import { openPostgres, openRedis, closeBackends } from './backends.js'
import { Pool } from 'pg'
import { Redis } from 'ioredis'

// -----------------------------------------------------------------------
// OpenAI reasoning items travel on the tool call through a session store.
// The real adapter runs against a fake fetch: the first reply reasons and calls
// a tool, the run pauses, and a new agent with a new OpenAI instance resumes it
// from the store. The second request must carry the item as it came, without its id.
// -----------------------------------------------------------------------

const [pgUrl, redisUrl] = [await openPostgres(), openRedis()]

let tmpDir: string

interface Backend {
  readonly name: string
  readonly skip: boolean
  /** Two store objects on one backend stand for two processes. */
  open(): Promise<{ a: SessionStore; b: SessionStore; close(): Promise<void> }>
}

// as: the linked store resolves its own ioredis copy, whose class types do not match this one's
type RedisClient = ConstructorParameters<typeof RedisSessionStore>[0]['client']

const backends: Backend[] = [
  {
    name: 'local-file',
    skip: false,
    async open() {
      const dir = await mkdtemp(join(tmpDir, 'store-'))
      return { a: new LocalFileSessionStore({ dir }), b: new LocalFileSessionStore({ dir }), close: async () => {} }
    },
  },
  {
    name: 'postgres',
    skip: pgUrl === undefined,
    async open() {
      const poolA = new Pool({ connectionString: pgUrl })
      const poolB = new Pool({ connectionString: pgUrl })
      const a = new PostgresSessionStore({ pool: poolA })
      await a.migrate()
      return { a, b: new PostgresSessionStore({ pool: poolB }), close: async () => { await poolA.end(); await poolB.end() } }
    },
  },
  {
    name: 'redis',
    skip: redisUrl === undefined,
    async open() {
      const clientA = new Redis(redisUrl!)
      const clientB = new Redis(redisUrl!)
      return {
        a: new RedisSessionStore({ client: clientA as unknown as RedisClient }),
        b: new RedisSessionStore({ client: clientB as unknown as RedisClient }),
        close: async () => { clientA.disconnect(); clientB.disconnect() },
      }
    },
  },
].filter((b) => !b.skip)

const MODEL = 'gpt-6.2-sol'

const SUMMARY = [{ type: 'summary_text', text: 'The user wants the weather in Hanoi.' }]
const ENCRYPTED = 'Z0FBQUFBQm9fZW5jcnlwdGVkLXJlYXNvbmluZw=='

const TOOL_REPLY = {
  id: 'resp_1', object: 'response', created_at: 1, model: MODEL, status: 'completed',
  output: [
    { id: 'rs_1', type: 'reasoning', summary: SUMMARY, encrypted_content: ENCRYPTED },
    {
      id: 'fc_1', type: 'function_call', status: 'completed',
      call_id: 'call_1', name: 'weather', arguments: '{"city":"Hanoi"}',
    },
  ],
  usage: { input_tokens: 50, output_tokens: 40, total_tokens: 90, output_tokens_details: { reasoning_tokens: 30 } },
}

const END_REPLY = {
  id: 'resp_2', object: 'response', created_at: 2, model: MODEL, status: 'completed',
  output: [{
    id: 'msg_2', type: 'message', role: 'assistant', status: 'completed',
    content: [{ type: 'output_text', text: 'It is sunny.', annotations: [] }],
  }],
  usage: { input_tokens: 90, output_tokens: 5, total_tokens: 95 },
}

interface SentBody {
  store?: boolean
  include?: string[]
  input: Array<Record<string, unknown>>
}

/** A fake Responses API: answers each POST with the next reply and keeps each request body. */
function fakeApi(replies: object[]) {
  const bodies: SentBody[] = []
  const fetch = vi.fn(async (input: string | URL | Request, init?: RequestInit) => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url
    if (!url.endsWith('/responses')) return new Response('not found', { status: 404 })
    bodies.push(JSON.parse(String(init?.body)) as SentBody)
    return Response.json(replies.shift(), { headers: { 'x-request-id': 'req_test' } })
  })
  return { fetch, bodies }
}

const tools = [{ name: 'weather', description: 'Weather for a city', inputSchema: { type: 'object', properties: { city: { type: 'string' } } } }]

function makeAgent(store: SessionStore, llm: LLM) {
  const h = createHarness<{ llm: LLM }>()({
    messages: field<Message[]>({ default: () => [], reduce: (a, b) => [...a, ...b] }),
  })
    .provide('llm', required())
    .store({ session: store })
    .loop((l) =>
      l.start()
        .step('think', {
          run: async (state, ctx) => {
            const res = await ctx.llm.invoke(state.messages, { tools })
            const reply: Message = { role: 'assistant', content: res.text }
            if (res.toolCalls.length > 0) reply.toolCalls = res.toolCalls
            return { messages: [reply] }
          },
          route: (state) => {
            const last = state.messages[state.messages.length - 1]
            return last?.role === 'assistant' && last.toolCalls !== undefined ? 'act' : 'done'
          },
        })
        .on('act').to('act')
        .on('done').end()
        .step('act', {
          run: async (state, ctx) => {
            const approved = await ctx.interrupt('Run the tool?', 'approve')
            const last = state.messages[state.messages.length - 1]
            const calls = last?.role === 'assistant' ? last.toolCalls ?? [] : []
            return { messages: calls.map((tc): Message => ({ role: 'tool', toolCallId: tc.id, content: `sunny (${String(approved)})` })) }
          },
        })
        .next('think'),
    )
  return createAgent('provider-state-openai', h, { llm })
}

beforeAll(async () => {
  tmpDir = await mkdtemp(join(tmpdir(), 'e2e-provider-state-openai-'))
})

afterEach(() => {
  vi.unstubAllGlobals()
})

afterAll(async () => {
  await rm(tmpDir, { recursive: true, force: true })
  await closeBackends()
})

describe('OpenAI reasoning items across a session store', () => {

  it.each(backends)('a new agent and a new OpenAI instance send the stored reasoning item back before its function call ($name)', async (backend) => {
    const stores = await backend.open()
    try {
      // arrange
      const api = fakeApi([TOOL_REPLY, END_REPLY])
      // the SDK reads the global fetch when the client is built
      vi.stubGlobal('fetch', api.fetch)
      const sessionId = randomUUID()
      const first = makeAgent(stores.a, new OpenAI(MODEL, { apiKey: 'test-key' }))
      const paused = await first.run({ messages: [{ role: 'user', content: 'Weather in Hanoi?' }] }, { sessionId })
      expect(paused.signal).toBe('$interrupt')

      // act
      const second = makeAgent(stores.b, new OpenAI(MODEL, { apiKey: 'test-key' }))
      const done = await second.resume('yes', sessionId, 'approve')

      // assert
      expect(done.state['$error'] ?? null).toBeNull()
      expect(done.signal).toBe('done')
      expect(api.bodies).toHaveLength(2)
      const sent = api.bodies[1]!
      expect(sent.store).toBe(false)
      expect(sent.include).toEqual(['reasoning.encrypted_content'])
      expect(sent.input).toEqual([
        { role: 'user', content: 'Weather in Hanoi?' },
        { type: 'reasoning', summary: SUMMARY, encrypted_content: ENCRYPTED },
        { type: 'function_call', call_id: 'call_1', name: 'weather', arguments: '{"city":"Hanoi"}' },
        { type: 'function_call_output', call_id: 'call_1', output: 'sunny (yes)' },
      ])
    } finally {
      await stores.close()
    }
  })
})
