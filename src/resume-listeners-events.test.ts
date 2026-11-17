import { describe, it, expect, beforeAll, afterAll } from 'vitest'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { randomUUID } from 'node:crypto'
import { join } from 'node:path'
import { createHarness, createAgent, field, type Agent, type SessionStore } from '@noetaris/harness'
import { LocalFileSessionStore } from '@noetaris/harness-store'
import { PostgresSessionStore } from '@noetaris/harness-store-postgres'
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
// Backends: two store objects on one backend stand for two processes.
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
    const dir = await mkdtemp(join(tmpDir, 'listeners-'))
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
// Agent — `ask` asks `q1`, `work` emits `progress`, `ask2` asks `q2`, `work2` emits `progress`, `after` ends.
// -----------------------------------------------------------------------

const schema = { log: field<string[]>({ default: () => [], reduce: (a, b) => [...a, ...b] }) }

interface StepCtx {
  emit(name: string, payload?: unknown): void
  interrupt(prompt: unknown, id: string): Promise<unknown>
}

function makeAgent(store: SessionStore): Agent {
  const ask = (name: string, id: string) => ({
    run: async (_s: unknown, ctx: StepCtx) => { await ctx.interrupt(`${name}?`, id); return { log: [name] } },
  })
  const work = (name: string) => ({
    run: async (_s: unknown, ctx: StepCtx) => { ctx.emit('progress', name); return { log: [name] } },
  })
  return createAgent('listeners', createHarness<Record<never, never>>()(schema)
    .store({ session: store })
    .loop((l) =>
      l.start()
        .step('ask', ask('ask', 'q1')).next('work')
        .step('work', work('work')).next('ask2')
        .step('ask2', ask('ask2', 'q2')).next('work2')
        .step('work2', work('work2')).next('after')
        .step('after', { run: async () => ({ log: ['after'] }), route: () => 'done' })
        .on('done').end(),
    ), {})
}

/** Listeners and event callbacks that write what they got, in call order, into `calls`. */
function recording(calls: string[]) {
  return {
    listeners: { progress: (step: unknown) => { calls.push(`emit:${String(step)}`) } },
    events: {
      onBeforeStep: (name: string) => { calls.push(`before:${name}`) },
      onAfterStep: (name: string) => { calls.push(`after:${name}`) },
      onInterrupt: (_prompt: unknown, interruptId: string) => { calls.push(`interrupt:${interruptId}`) },
      onComplete: (_state: unknown, signal: string) => { calls.push(`complete:${signal}`) },
    },
  }
}

const AFTER_Q1 = ['before:ask', 'after:ask', 'before:work', 'emit:work', 'after:work', 'before:ask2', 'interrupt:q2']
const AFTER_Q2 = ['before:ask2', 'after:ask2', 'before:work2', 'emit:work2', 'after:work2', 'before:after', 'after:after', 'complete:done']

beforeAll(async () => {
  tmpDir = await mkdtemp(join(tmpdir(), 'e2e-listeners-'))
})

afterAll(async () => {
  await rm(tmpDir, { recursive: true, force: true })
  await container?.stop()
})

describe('Listeners and events on a resumed run', () => {

  it.each(backends)('agent.resume() in another instance calls the listeners and events passed in resources ($name)', async (backend) => {
    await withPair(backend, async (pair) => {
      // arrange: instance A pauses on q1 with its own listeners and events
      const callsA: string[] = []
      const paused = await makeAgent(pair.a).run({}, { sessionId: pair.sid, ...recording(callsA) })
      expect(paused.signal).toBe('$interrupt')
      callsA.length = 0
      const callsB: string[] = []
      const b = makeAgent(pair.b)

      // act: instance B answers q1, then q2 on the handle it got
      const second = b.resume('one', pair.sid, 'q1', recording(callsB))
      expect((await second).signal).toBe('$interrupt')
      const afterQ1 = [...callsB]
      callsB.length = 0
      const third = await second.resume('two', 'q2')

      // assert: B's callbacks saw both resumed runs; A's saw nothing after its own run
      expect(afterQ1).toEqual(AFTER_Q1)
      expect(callsB).toEqual(AFTER_Q2)
      expect(callsA).toEqual([])
      expect(third.signal).toBe('done')
      expect(third.state['log']).toEqual(['ask', 'work', 'ask2', 'work2', 'after'])
    })
  })

  it.each(backends)('handle.resume() keeps the listeners and events given to agent.run() ($name)', async (backend) => {
    await withPair(backend, async (pair) => {
      // arrange
      const calls: string[] = []
      const first = makeAgent(pair.a).run({}, { sessionId: pair.sid, ...recording(calls) })
      expect((await first).signal).toBe('$interrupt')
      calls.length = 0

      // act
      const resumed = await first.resume('one', 'q1')

      // assert
      expect(resumed.signal).toBe('$interrupt')
      expect(calls).toEqual(AFTER_Q1)
    })
  })

  it.each(backends)('an events callback that throws on agent.resume() does not stop the resumed run ($name)', async (backend) => {
    await withPair(backend, async (pair) => {
      // arrange: instance A pauses on q1; instance B answers with callbacks that throw
      await makeAgent(pair.a).run({}, { sessionId: pair.sid })
      const b = makeAgent(pair.b)
      const reports: string[] = []
      const failing = {
        events: {
          onBeforeStep: () => { throw new Error('before failed') },
          onAfterStep: () => { throw new Error('after failed') },
          onInterrupt: () => { throw new Error('interrupt failed') },
          onComplete: () => { throw new Error('complete failed') },
        },
        onObserverError: (error: unknown, ctx: { hookName: string }) => { reports.push(`${ctx.hookName}:${(error as Error).message}`) }, // as: the callbacks above throw Errors
      }

      // act: both questions are answered on instance B
      const second = b.resume('one', pair.sid, 'q1', failing)
      const afterQ1 = await second
      const rowAfterQ1 = await pair.a.load('listeners', pair.sid)
      const third = await second.resume('two', 'q2')

      // assert: each run settles as without the callbacks, the row follows, every throw is reported
      expect(afterQ1.signal).toBe('$interrupt')
      expect(rowAfterQ1).toMatchObject({ phase: 'paused', step: 'ask2', signal: '$interrupt' })
      expect(third.signal).toBe('done')
      expect(third.state['log']).toEqual(['ask', 'work', 'ask2', 'work2', 'after'])
      expect(third.state['$error']).toBeNull()
      const row = await pair.a.load('listeners', pair.sid)
      expect(row).toMatchObject({ phase: 'completed', signal: 'done' })
      expect(row?.finalState['log']).toEqual(['ask', 'work', 'ask2', 'work2', 'after'])
      expect(await makeAgent(pair.a).status(pair.sid)).toMatchObject({ phase: 'completed' })
      expect(reports).toEqual([
        'events.onBeforeStep:before failed', 'events.onAfterStep:after failed',
        'events.onBeforeStep:before failed', 'events.onAfterStep:after failed',
        'events.onBeforeStep:before failed', 'events.onInterrupt:interrupt failed',
        'events.onBeforeStep:before failed', 'events.onAfterStep:after failed',
        'events.onBeforeStep:before failed', 'events.onAfterStep:after failed',
        'events.onBeforeStep:before failed', 'events.onAfterStep:after failed',
        'events.onComplete:complete failed',
      ])
    })
  })
})
