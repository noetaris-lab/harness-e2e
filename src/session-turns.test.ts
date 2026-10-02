import { describe, it, expect, beforeAll, afterAll } from 'vitest'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { randomUUID } from 'node:crypto'
import { join } from 'node:path'
import {
  createHarness,
  createAgent,
  field,
  SessionPendingInterruptError,
  SessionBusyError,
  type Agent,
  type SessionStore,
} from '@noetaris/harness'
import { InMemorySessionStore, LocalFileSessionStore } from '@noetaris/harness-store'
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
// In-memory can't be shared between objects, so both "instances" use one object.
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

const inMemory: Backend = {
  name: 'in-memory',
  skip: false,
  async open() {
    const store = new InMemorySessionStore()
    return { sid: randomUUID(), a: store, b: store, close: async () => {} }
  },
}

const localFile: Backend = {
  name: 'local-file',
  skip: false,
  async open() {
    const dir = await mkdtemp(join(tmpDir, 'turns-'))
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
const withPostgres = (list: Backend[]): Backend[] => list.filter((b) => !b.skip)
const crossProcess = withPostgres([localFile, postgres])
const allBackends = withPostgres([inMemory, localFile, postgres])

async function withPair(backend: Backend, fn: (pair: Pair) => Promise<void>): Promise<void> {
  const pair = await backend.open()
  try {
    await fn(pair)
  } finally {
    await pair.close()
  }
}

const historyLength = async (store: SessionStore, sessionId: string): Promise<number> =>
  (await store.loadHistory!('turns', sessionId)).length

// -----------------------------------------------------------------------
// Agents — the same agent id on both instances; one step counter shared by both.
// -----------------------------------------------------------------------

const schema = { messages: field<string[]>({ default: () => [], reduce: (a, b) => [...a, ...b] }) }

/** `reply` appends `r<n>`, n counting every run of the step on either instance. */
function turnAgents(pair: Pair): { a: Agent; b: Agent; calls: { count: number } } {
  const calls = { count: 0 }
  const make = (store: SessionStore): Agent => createAgent('turns', createHarness()(schema).store({ session: store }).loop((l) =>
    l.start()
      .step('reply', { run: async () => { calls.count++; return { messages: [`r${calls.count}`] } }, route: () => 'done' })
      .on('done').end(),
  ), {})
  return { a: make(pair.a), b: make(pair.b), calls }
}

/** `ask` interrupts with id `q1`, then appends the answer. */
function askAgents(pair: Pair): { a: Agent; b: Agent; calls: { count: number } } {
  const calls = { count: 0 }
  const make = (store: SessionStore): Agent => createAgent('turns', createHarness()(schema).store({ session: store }).loop((l) =>
    l.start()
      .step('ask', {
        run: async (_s, ctx) => { calls.count++; const answer = await ctx.interrupt('?', 'q1'); return { messages: [String(answer)] } },
        route: () => 'done',
      })
      .on('done').end(),
  ), {})
  return { a: make(pair.a), b: make(pair.b), calls }
}

// -----------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------

beforeAll(async () => {
  tmpDir = await mkdtemp(join(tmpdir(), 'e2e-turns-'))
})

afterAll(async () => {
  await rm(tmpDir, { recursive: true, force: true })
  await container?.stop()
})

describe('Store-side pending interrupt check across instances', () => {

  it.each(crossProcess)('run() on another instance settles with SessionPendingInterruptError and runs nothing; resume() answers it ($name)', async (backend) => {
    await withPair(backend, async (pair) => {
      // arrange
      const { a, b, calls } = askAgents(pair)
      expect((await a.run({}, { sessionId: pair.sid })).signal).toBe('$interrupt')
      const rowsBefore = await historyLength(pair.b, pair.sid)

      // act
      const rejected = await b.run({}, { sessionId: pair.sid })

      // assert
      expect(rejected.signal).toBe('$error')
      expect(rejected.state['$error']).toBeInstanceOf(SessionPendingInterruptError)
      expect(calls.count).toBe(1)
      expect(await historyLength(pair.b, pair.sid)).toBe(rowsBefore)

      const resumed = await b.resume('ans', pair.sid, 'q1')
      expect(resumed.signal).toBe('done')
      expect(resumed.state['messages']).toEqual(['ans'])
    })
  })
})

describe('Turns on a session across instances', () => {

  it.each(allBackends)('a keyless run() on a completed session is a new turn; reduce fields accumulate ($name)', async (backend) => {
    await withPair(backend, async (pair) => {
      // arrange
      const { a, b, calls } = turnAgents(pair)
      await a.run({ messages: ['m1'] }, { sessionId: pair.sid })

      // act
      const second = await b.run({ messages: ['m2'] }, { sessionId: pair.sid })

      // assert
      expect(calls.count).toBe(2)
      expect(second.signal).toBe('done')
      expect(second.state['messages']).toEqual(['m1', 'r1', 'm2', 'r2'])
    })
  })

  it.each(allBackends)('a retry of the latest requestId returns its outcome and runs nothing ($name)', async (backend) => {
    await withPair(backend, async (pair) => {
      // arrange
      const { a, b, calls } = turnAgents(pair)
      const first = await a.run({ messages: ['m1'] }, { sessionId: pair.sid, requestId: 'r1' })
      const rowsBefore = await historyLength(pair.b, pair.sid)

      // act
      const retry = await b.run({ messages: ['dup'] }, { sessionId: pair.sid, requestId: 'r1' })

      // assert
      expect(retry.signal).toBe(first.signal)
      expect(retry.state).toEqual(first.state)
      expect(calls.count).toBe(1)
      expect(await historyLength(pair.b, pair.sid)).toBe(rowsBefore)
    })
  })

  it.each(allBackends)('a retry of an earlier requestId is found by the store and returned, not run ($name)', async (backend) => {
    await withPair(backend, async (pair) => {
      // arrange
      const { a, b, calls } = turnAgents(pair)
      const r1 = await a.run({ messages: ['m1'] }, { sessionId: pair.sid, requestId: 'r1' })
      await b.run({ messages: ['m2'] }, { sessionId: pair.sid, requestId: 'r2' })

      // act
      const retry = await b.run({ messages: ['x'] }, { sessionId: pair.sid, requestId: 'r1' })

      // assert
      expect(retry.state).toEqual(r1.state)
      expect(calls.count).toBe(2)
    })
  })

  it.each(crossProcess)('a retry of a turn resumed to completion by the other instance returns the completed outcome ($name)', async (backend) => {
    await withPair(backend, async (pair) => {
      // arrange
      const { a, b } = askAgents(pair)
      expect((await a.run({}, { sessionId: pair.sid, requestId: 'r1' })).signal).toBe('$interrupt')
      expect((await b.resume('ans', pair.sid, 'q1')).signal).toBe('done')

      // act
      const retry = await a.run({}, { sessionId: pair.sid, requestId: 'r1' })

      // assert
      expect(retry.signal).toBe('done')
      expect(retry.state['messages']).toEqual(['ans'])
    })
  })

  it.each(allBackends)('a new turn after a run that completed with an error starts with a null error ($name)', async (backend) => {
    await withPair(backend, async (pair) => {
      // arrange
      const seen: unknown[] = []
      let fail = true
      const make = (store: SessionStore): Agent => createAgent('turns', createHarness()(schema).store({ session: store }).loop((l) =>
        l.start()
          .step('reply', {
            optin: '$error',
            run: async (s) => { seen.push(s.$error); if (fail) throw new Error('boom'); return {} },
            route: (s) => (s.$error ? '$error' : 'done'),
          })
          .on('$error').end()
          .on('done').end(),
      ), {})
      const first = await make(pair.a).run({}, { sessionId: pair.sid })
      expect(first.state['$error']).toBeInstanceOf(Error)
      fail = false

      // act
      const second = await make(pair.b).run({}, { sessionId: pair.sid })

      // assert
      expect(seen[1]).toBeNull()
      expect(second.signal).toBe('done')
    })
  })
})

describe('Concurrent duplicates with claims', () => {

  it.skipIf(pgUrl === undefined)('a duplicate request while the first holds the claim settles SessionBusyError; its retry returns the outcome (postgres)', async () => {
    await withPair(postgres, async (pair) => {
      // arrange
      let calls = 0
      let entered!: () => void
      const reached = new Promise<void>((r) => { entered = r })
      let open!: () => void
      const gate = new Promise<void>((r) => { open = r })
      const make = (store: SessionStore): Agent => createAgent('turns', createHarness()(schema).store({ session: store }).loop((l) =>
        l.start()
          .step('work', { run: async () => { calls++; if (calls === 1) { entered(); await gate } return { messages: ['worked'] } }, route: () => 'done' })
          .on('done').end(),
      ), {})
      const a = make(pair.a)
      const b = make(pair.b)
      const first = a.run({}, { sessionId: pair.sid, requestId: 'r1' })
      await reached

      // act
      const duplicate = await b.run({}, { sessionId: pair.sid, requestId: 'r1' })
      open()
      const firstOutcome = await first
      const retry = await b.run({}, { sessionId: pair.sid, requestId: 'r1' })

      // assert
      expect(duplicate.signal).toBe('$error')
      expect(duplicate.state['$error']).toBeInstanceOf(SessionBusyError)
      expect(firstOutcome.signal).toBe('done')
      expect(retry.signal).toBe('done')
      expect(retry.state).toEqual(firstOutcome.state)
      expect(calls).toBe(1)
    })
  })
})
