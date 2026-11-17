import { describe, it, expect, beforeAll, afterAll, vi } from 'vitest'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { randomUUID } from 'node:crypto'
import { join } from 'node:path'
import { createHarness, createAgent, field, required, type Agent, type SessionStore } from '@noetaris/harness'
import { LocalFileSessionStore } from '@noetaris/harness-store'
import { PostgresSessionStore } from '@noetaris/harness-store-postgres'
import { MockClaude } from '@noetaris/harness-anthropic'
import type { LLM, LLMResponse, Message } from '@noetaris/harness-types'
import { PostgreSqlContainer, type StartedPostgreSqlContainer } from '@testcontainers/postgresql'
import { Pool } from 'pg'

// -----------------------------------------------------------------------
// Postgres — a throwaway Testcontainers database, or PG_URL; without either the Postgres cases skip.
// -----------------------------------------------------------------------

let container: StartedPostgreSqlContainer | undefined
async function startPostgres(): Promise<string | undefined> {
  if (process.env.PG_URL !== undefined) return process.env.PG_URL
  try {
    container = await new PostgreSqlContainer('postgres:16-alpine').start()
    return container.getConnectionUri()
  } catch {
    return undefined
  }
}
const pgUrl = await startPostgres()

// -----------------------------------------------------------------------
// Backends: two store objects on one backend stand for two instances.
// -----------------------------------------------------------------------

interface Pair {
  /** A session id no other test uses, so tests never need to clear a shared database. */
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
    const dir = await mkdtemp(join(tmpDir, 'stop-'))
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

// Without Postgres its rows are left out rather than passed empty.
const backends = [localFile, postgres].filter((b) => !b.skip)

async function withPair(backend: Backend, fn: (pair: Pair) => Promise<void>): Promise<void> {
  const pair = await backend.open()
  try {
    await fn(pair)
  } finally {
    await pair.close()
  }
}

// -----------------------------------------------------------------------
// Agent — `think` calls the model on ctx.signal; `recover` is the l.onError() step.
// -----------------------------------------------------------------------

const schema = { log: field<string[]>({ default: () => [], reduce: (a, b) => [...a, ...b] }) }

const MESSAGES: Message[] = [{ role: 'user', content: 'hi' }]
const answer = (text: string): LLMResponse => ({ text, toolCalls: [], stopReason: 'end', usage: { inputTokens: 3, outputTokens: 2 } })

/** prep → think (one model call on ctx.signal) → tail → end; an error in a step goes to `recover`. */
function makeAgent(store: SessionStore, llm: LLM): Agent {
  const h = createHarness<{ llm: LLM }>()(schema)
    .provide('llm', required())
    .store({ session: store })
    .loop((l) => {
      l.onError('recover').start()
        .step('prep', { run: async () => ({ log: ['prep'] }) }).next('think')
        .step('think', {
          run: async (_s, ctx) => {
            const { llm, signal } = ctx as unknown as { llm: LLM; signal: AbortSignal } // as: the loop builder types ctx from the harness; the step needs its full ctx
            const response = await llm.invoke(MESSAGES, { signal })
            return { log: [`think:${response.text}`] }
          },
        }).next('tail')
        .step('tail', { run: async () => ({ log: ['tail'] }), route: () => 'done' })
        .on('done').end()
      l.step('recover', { run: async () => ({ log: ['recover'] }), route: () => 'failed' })
        .on('failed').end()
    })
  return createAgent('stopper', h, { llm })
}

beforeAll(async () => {
  tmpDir = await mkdtemp(join(tmpdir(), 'e2e-stop-'))
})

afterAll(async () => {
  await rm(tmpDir, { recursive: true, force: true })
  await container?.stop()
})

describe('A stop that cuts a model call', () => {

  it.each(backends)('pauses the session on the cut step, and another instance runs that step again ($name)', async (backend) => {
    await withPair(backend, async (pair) => {
      // arrange: instance A waits on a model call that will not answer in time
      const slow = new MockClaude(answer('late'), { latencyMs: 60_000 })
      const a = makeAgent(pair.a, slow)
      const handle = a.run({}, { sessionId: pair.sid })
      await vi.waitFor(() => expect(slow.lastOptions.signal).toBeDefined())

      // act: the stop cuts the call
      handle.stop()
      const stopped = await handle

      // assert: a plain stop, not an error, and the error step did not run
      expect(slow.lastOptions.signal?.aborted).toBe(true)
      expect(stopped.signal).toBeNull()
      expect(stopped.state['$error']).toBeNull()
      expect(stopped.state['log']).toEqual(['prep'])

      // act: instance B looks at the session and continues it
      const quick = new MockClaude(answer('ok'))
      const b = makeAgent(pair.b, quick)
      expect(await b.status(pair.sid)).toEqual({ phase: 'paused', step: 'think', pendingInterrupts: [] })
      const outcome = await b.run({}, { sessionId: pair.sid })

      // assert: `think` ran again on B, with B's model, and the run finished
      expect(quick.lastMessages).toEqual(MESSAGES)
      expect(outcome.signal).toBe('done')
      expect(outcome.state['$error']).toBeNull()
      expect(outcome.state['log']).toEqual(['prep', 'think:ok', 'tail'])
      expect(await b.status(pair.sid)).toEqual({ phase: 'completed', signal: 'done' })
    })
  })

  it.each(backends)('does the same when the caller\'s signal cuts the call ($name)', async (backend) => {
    await withPair(backend, async (pair) => {
      // arrange
      const controller = new AbortController()
      const slow = new MockClaude(answer('late'), { latencyMs: 60_000 })
      const handle = makeAgent(pair.a, slow).run({}, { sessionId: pair.sid, signal: controller.signal })
      await vi.waitFor(() => expect(slow.lastOptions.signal).toBeDefined())

      // act
      controller.abort(new Error('user left'))
      const stopped = await handle

      // assert
      expect(stopped.signal).toBeNull()
      expect(stopped.state['$error']).toBeNull()
      const b = makeAgent(pair.b, new MockClaude(answer('ok')))
      expect(await b.status(pair.sid)).toEqual({ phase: 'paused', step: 'think', pendingInterrupts: [] })
      const outcome = await b.run({}, { sessionId: pair.sid })
      expect(outcome.signal).toBe('done')
      expect(outcome.state['log']).toEqual(['prep', 'think:ok', 'tail'])
    })
  })
})
