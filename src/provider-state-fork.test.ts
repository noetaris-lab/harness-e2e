import { describe, it, expect, beforeAll, afterAll } from 'vitest'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { randomUUID } from 'node:crypto'
import { join } from 'node:path'
import { createHarness, createAgent, field, runtime, type Agent, type SessionStore } from '@noetaris/harness'
import { LocalFileSessionStore } from '@noetaris/harness-store'
import { PostgresSessionStore } from '@noetaris/harness-store-postgres'
import { RedisSessionStore } from '@noetaris/harness-store-redis'
import { MockClaude } from '@noetaris/harness-anthropic'
import type { LLM, LLMResponse, Message, ToolCall } from '@noetaris/harness-types'
import { openPostgres, openRedis, closeBackends } from './backends.js'
import { Pool } from 'pg'
import { Redis } from 'ioredis'

// -----------------------------------------------------------------------
// Provider state on tool calls made inside a fork branch. A mock model returns tool calls that
// carry Gemini, Anthropic and OpenAI state. The branch pauses before it runs the tools; a new
// agent with a new store object and a new model resumes it. The join must keep the message list
// (the state is plain JSON, so the branch's updates fold one by one), and the state must reach
// the model after the join and the stored final state unchanged.
// -----------------------------------------------------------------------

const [pgUrl, redisUrl] = [await openPostgres(), openRedis()]

const AGENT_ID = 'provider-state-fork-e2e'

/** Two store objects on one backend stand for two processes. */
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
    const dir = await mkdtemp(join(tmpDir, 'fork-state-'))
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

async function withPair(backend: Backend, fn: (pair: Pair) => Promise<void>): Promise<void> {
  const pair = await backend.open()
  try {
    await fn(pair)
  } finally {
    await pair.close()
  }
}

beforeAll(async () => {
  tmpDir = await mkdtemp(join(tmpdir(), 'e2e-provider-state-fork-'))
})

afterAll(async () => {
  await rm(tmpDir, { recursive: true, force: true })
  await closeBackends()
})

// -----------------------------------------------------------------------
// Tool calls with each provider's state, in the shapes the adapters write.
// -----------------------------------------------------------------------

const CALLS: ToolCall[] = [
  {
    id: 'call_gemini', name: 'weather', input: { city: 'Hanoi' },
    providerState: { gemini: { thoughtSignature: 'c2lnbmF0dXJlLWZyb20tZ2VtaW5p' } },
  },
  {
    id: 'call_anthropic', name: 'weather', input: { city: 'Hue' },
    providerState: {
      anthropic: {
        blocks: [
          { type: 'thinking', thinking: 'The user wants the weather in Hue.', signature: 'c2lnbmF0dXJlLWE=' },
          { type: 'redacted_thinking', data: 'RW5jcnlwdGVkQmxvYg==' },
        ],
      },
    },
  },
  {
    id: 'call_openai', name: 'weather', input: { city: 'Da Nang' },
    providerState: {
      openai: {
        items: [{
          type: 'reasoning',
          summary: [{ type: 'summary_text', text: 'The user wants the weather in Da Nang.' }],
          encrypted_content: 'Z0FBQUFBQm9fZW5jcnlwdGVkLXJlYXNvbmluZw==',
        }],
      },
    },
  },
]

const usage = { inputTokens: 10, outputTokens: 5 }
const TOOL_REPLY: LLMResponse = { text: 'Let me check.', toolCalls: CALLS, stopReason: 'tool_use', usage }
const END_REPLY: LLMResponse = { text: 'Sunny everywhere.', toolCalls: [], stopReason: 'end', usage }

const USER: Message = { role: 'user', content: 'Weather in Hanoi, Hue and Da Nang?' }

// A JSON copy of the calls, taken before any run can touch the objects above.
const EXPECTED_CALLS = JSON.parse(JSON.stringify(CALLS)) as ToolCall[]

const EXPECTED_MESSAGES: Message[] = [
  USER,
  { role: 'assistant', content: 'Let me check.', toolCalls: EXPECTED_CALLS },
  ...EXPECTED_CALLS.map((c): Message => ({ role: 'tool', toolCallId: c.id, content: 'sunny' })),
  { role: 'user', content: 'notes checked' },
]

/** True when the value is plain JSON data: what a store gives back unchanged. */
function isPlainJson(value: unknown): boolean {
  if (value === null || typeof value === 'string' || typeof value === 'boolean') return true
  if (typeof value === 'number') return Number.isFinite(value) && !Object.is(value, -0)
  if (Array.isArray(value)) return Object.keys(value).length === value.length && value.every(isPlainJson)
  if (typeof value !== 'object') return false
  const proto = Object.getPrototypeOf(value) as unknown
  if (proto !== Object.prototype && proto !== null) return false
  return Object.values(value).every(isPlainJson)
}

function toolCallsOf(messages: Message[]): ToolCall[] {
  return messages.flatMap((m) => (m.role === 'assistant' ? m.toolCalls ?? [] : []))
}

// -----------------------------------------------------------------------
// Agent: ask the user, fork [tools: think -> approve, notes: check], then answer after the join.
// Both branches write `messages`, so the join folds each branch's updates in order.
// -----------------------------------------------------------------------

function makeAgent(store: SessionStore, options: { pause: boolean }): Agent {
  const h = createHarness<{ llm: LLM }>()({
    messages: field<Message[]>({ default: () => [], reduce: (a, b) => [...a, ...b] }),
  })
    .provide('llm', runtime())
    .store({ session: store })
    .loop((l) => {
      l.start()
        .fork('work')
        .branch('tools', (b) => b.start()
          .step('think', {
            run: async (state, ctx) => {
              const res = await ctx.llm.invoke(state.messages)
              return { messages: [{ role: 'assistant', content: res.text, toolCalls: res.toolCalls }] }
            },
          })
          .step('approve', {
            run: async (state, ctx) => {
              if (options.pause) await ctx.interrupt('Run the tools?', 'approve')
              return { messages: toolCallsOf(state.messages).map((c): Message => ({ role: 'tool', toolCallId: c.id, content: 'sunny' })) }
            },
            route: () => 'done',
          })
          .on('done').end())
        .branch('notes', (b) => b.start()
          .step('check', { run: async () => ({ messages: [{ role: 'user', content: 'notes checked' }] }), route: () => 'done' })
          .on('done').end())
        .step('answer', {
          run: async (state, ctx) => {
            const res = await ctx.llm.invoke(state.messages)
            return { messages: [{ role: 'assistant', content: res.text }] }
          },
          route: () => 'done',
        })
        .on('done').end()
    })
  return createAgent(AGENT_ID, h, {})
}

// -----------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------

describe('Provider state on tool calls made in a fork branch', () => {
  describe.each(backends)('$name', (backend) => {

    it('the join keeps the message list and the state of every provider, and the store gives it back unchanged', () => withPair(backend, async (pair) => {
      // arrange
      const llm = new MockClaude([TOOL_REPLY, END_REPLY])

      // act
      const done = await makeAgent(pair.a, { pause: false }).run({ messages: [USER] }, { sessionId: pair.sid, llm })
      const stored = await pair.b.load(AGENT_ID, pair.sid)

      // assert
      expect(done.state['$error'] ?? null).toBeNull()
      expect(done.signal).toBe('done')
      expect(llm.lastMessages).toEqual(EXPECTED_MESSAGES)
      expect(toolCallsOf(llm.lastMessages)).toEqual(EXPECTED_CALLS)
      expect(isPlainJson(llm.lastMessages)).toBe(true)
      expect(stored?.phase).toBe('completed')
      const storedMessages = stored?.finalState['messages'] as Message[]
      expect(storedMessages).toEqual([...EXPECTED_MESSAGES, { role: 'assistant', content: 'Sunny everywhere.' }])
      expect(isPlainJson(storedMessages)).toBe(true)
    }))

    it('a branch paused after the model call resumes on a new agent and the model after the join gets the state unchanged', () => withPair(backend, async (pair) => {
      // arrange
      const paused = await makeAgent(pair.a, { pause: true }).run(
        { messages: [USER] },
        { sessionId: pair.sid, llm: new MockClaude([TOOL_REPLY, END_REPLY]) },
      )
      expect(paused.signal).toBe('$interrupt')
      const second = new MockClaude(END_REPLY)

      // act
      const done = await makeAgent(pair.b, { pause: true }).resume(true, pair.sid, 'approve', { llm: second })
      const stored = await pair.a.load(AGENT_ID, pair.sid)

      // assert
      expect(done.state['$error'] ?? null).toBeNull()
      expect(done.signal).toBe('done')
      expect(second.lastMessages).toEqual(EXPECTED_MESSAGES)
      expect(toolCallsOf(second.lastMessages)).toEqual(EXPECTED_CALLS)
      expect(isPlainJson(second.lastMessages)).toBe(true)
      const storedMessages = stored?.finalState['messages'] as Message[]
      expect(storedMessages).toEqual([...EXPECTED_MESSAGES, { role: 'assistant', content: 'Sunny everywhere.' }])
      expect(isPlainJson(storedMessages)).toBe(true)
    }))
  })
})
