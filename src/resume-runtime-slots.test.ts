import { describe, it, expect, beforeAll, afterAll } from 'vitest'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { randomUUID } from 'node:crypto'
import { join } from 'node:path'
import { createHarness, createAgent, field, runtime, MissingRuntimeSlotError, type Agent, type SessionStore } from '@noetaris/harness'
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
    const dir = await mkdtemp(join(tmpDir, 'slots-'))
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
// Agent — the model is a runtime() slot, so each call brings its own.
// -----------------------------------------------------------------------

interface Model { invoke(prompt: string): Promise<string> }

const model = (name: string): Model => ({ invoke: async (prompt) => `${name}:${prompt}` })

const schema = { messages: field<string[]>({ default: () => [], reduce: (a, b) => [...a, ...b] }) }

/** `ask` asks `q1` and sends the answer to the model; `confirm` asks `q2` and does the same. */
function makeAgent(store: SessionStore): Agent {
  return createAgent('slots', createHarness<{ model: Model }>()(schema)
    .provide('model', runtime())
    .store({ session: store })
    .loop((l) =>
      l.start()
        .step('ask', {
          run: async (_s, ctx) => ({ messages: [await ctx.model.invoke(String(await ctx.interrupt('?', 'q1')))] }),
        }).next('confirm')
        .step('confirm', {
          run: async (_s, ctx) => ({ messages: [await ctx.model.invoke(String(await ctx.interrupt('?', 'q2')))] }),
          route: () => 'done',
        })
        .on('done').end(),
    ), {})
}

beforeAll(async () => {
  tmpDir = await mkdtemp(join(tmpdir(), 'e2e-slots-'))
})

afterAll(async () => {
  await rm(tmpDir, { recursive: true, force: true })
  await container?.stop()
})

describe('Runtime slots on a resume in another instance', () => {

  it.each(backends)('agent.resume() gives the resumed steps the model passed in resources ($name)', async (backend) => {
    await withPair(backend, async (pair) => {
      // arrange: instance A pauses on q1
      const paused = await makeAgent(pair.a).run({}, { sessionId: pair.sid, model: model('a') })
      expect(paused.signal).toBe('$interrupt')

      // act: instance B answers q1 with its own model, then q2 on the handle it got
      const second = makeAgent(pair.b).resume('one', pair.sid, 'q1', { model: model('b') })
      const secondOutcome = await second
      expect(secondOutcome.state['$error'] ?? null).toBeNull()
      expect(secondOutcome.signal).toBe('$interrupt')
      const third = await second.resume('two', 'q2')

      // assert
      expect(third.signal).toBe('done')
      expect(third.state['messages']).toEqual(['b:one', 'b:two'])
    })
  })

  it.each(backends)('agent.resume() without the model throws and leaves the interrupt pending ($name)', async (backend) => {
    await withPair(backend, async (pair) => {
      // arrange
      await makeAgent(pair.a).run({}, { sessionId: pair.sid, model: model('a') })
      const b = makeAgent(pair.b)

      // act
      let thrown: unknown
      try { b.resume('one', pair.sid, 'q1') } catch (err) { thrown = err }

      // assert
      expect(thrown).toBeInstanceOf(MissingRuntimeSlotError)
      expect((thrown as MissingRuntimeSlotError).key).toBe('model') // as: checked on the line above
      expect(await b.status(pair.sid)).toMatchObject({ phase: 'paused' })
      const resumed = await b.resume('one', pair.sid, 'q1', { model: model('b') })
      expect(resumed.state['messages']).toEqual(['b:one'])
    })
  })
})
