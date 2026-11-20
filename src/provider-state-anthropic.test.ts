import { describe, it, expect, beforeAll, afterAll, afterEach, vi } from 'vitest'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { randomUUID } from 'node:crypto'
import { join } from 'node:path'
import { createHarness, createAgent, field, required, type SessionStore } from '@noetaris/harness'
import { LocalFileSessionStore } from '@noetaris/harness-store'
import { PostgresSessionStore } from '@noetaris/harness-store-postgres'
import { RedisSessionStore } from '@noetaris/harness-store-redis'
import { Claude } from '@noetaris/harness-anthropic'
import type { LLM, Message } from '@noetaris/harness-types'
import { openPostgres, openRedis, closeBackends } from './backends.js'
import { Pool } from 'pg'
import { Redis } from 'ioredis'

// -----------------------------------------------------------------------
// Claude's thinking blocks travel on the tool call through a session store.
// The real adapter runs against a fake fetch: the first reply thinks and calls
// a tool, the run pauses, and a new agent with a new Claude instance resumes it
// from the store. The second request must carry the blocks as they came.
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

const THINKING = { type: 'thinking', thinking: 'The user wants the weather in Hanoi.', signature: 'c2lnbmF0dXJlLWE=' }
const REDACTED = { type: 'redacted_thinking', data: 'RW5jcnlwdGVkQmxvYg==' }

const TOOL_REPLY = {
  id: 'msg_1', type: 'message', role: 'assistant', model: 'claude-opus-4-7',
  content: [
    THINKING,
    REDACTED,
    { type: 'text', text: 'Let me check.' },
    { type: 'tool_use', id: 'toolu_1', name: 'weather', input: { city: 'Hanoi' } },
  ],
  stop_reason: 'tool_use', stop_sequence: null,
  usage: { input_tokens: 50, output_tokens: 40 },
}

const END_REPLY = {
  id: 'msg_2', type: 'message', role: 'assistant', model: 'claude-opus-4-7',
  content: [{ type: 'text', text: 'It is sunny.' }],
  stop_reason: 'end_turn', stop_sequence: null,
  usage: { input_tokens: 90, output_tokens: 5 },
}

/** A fake Messages API: answers each POST with the next reply and keeps each request body. */
function fakeApi(replies: object[]) {
  const bodies: Array<{ messages: Array<{ role: string; content: unknown }> }> = []
  const fetch = vi.fn(async (input: string | URL | Request, init?: RequestInit) => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url
    if (url.includes('/v1/messages')) {
      bodies.push(JSON.parse(String(init?.body)))
      return Response.json(replies.shift(), { headers: { 'request-id': 'req_test' } })
    }
    // the one-time context-window lookup
    return Response.json({ id: 'claude-opus-4-7', type: 'model', max_input_tokens: 200000 })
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
  return createAgent('provider-state-anthropic', h, { llm })
}

beforeAll(async () => {
  tmpDir = await mkdtemp(join(tmpdir(), 'e2e-provider-state-anthropic-'))
})

afterEach(() => {
  vi.unstubAllGlobals()
})

afterAll(async () => {
  await rm(tmpDir, { recursive: true, force: true })
  await closeBackends()
})

describe('Claude thinking blocks across a session store', () => {

  it.each(backends)('a new agent and a new Claude instance send the stored thinking blocks back unchanged ($name)', async (backend) => {
    const stores = await backend.open()
    try {
      // arrange
      const api = fakeApi([TOOL_REPLY, END_REPLY])
      // the SDK reads the global fetch when the client is built
      vi.stubGlobal('fetch', api.fetch)
      const sessionId = randomUUID()
      const first = makeAgent(stores.a, new Claude('claude-opus-4-7', { apiKey: 'test-key' }))
      const paused = await first.run({ messages: [{ role: 'user', content: 'Weather in Hanoi?' }] }, { sessionId })
      expect(paused.signal).toBe('$interrupt')

      // act
      const second = makeAgent(stores.b, new Claude('claude-opus-4-7', { apiKey: 'test-key' }))
      const done = await second.resume('yes', sessionId, 'approve')

      // assert
      expect(done.signal).toBe('done')
      expect(api.bodies).toHaveLength(2)
      expect(api.bodies[1]!.messages[1]).toEqual({
        role: 'assistant',
        content: [
          THINKING,
          REDACTED,
          { type: 'text', text: 'Let me check.' },
          { type: 'tool_use', id: 'toolu_1', name: 'weather', input: { city: 'Hanoi' } },
        ],
      })
    } finally {
      await stores.close()
    }
  })
})
