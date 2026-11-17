import { describe, it, expect, beforeAll, afterAll } from 'vitest'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { randomUUID } from 'node:crypto'
import { join } from 'node:path'
import { createHarness, createAgent, field, type Agent, type CheckpointMode, type SessionStore } from '@noetaris/harness'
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
    const dir = await mkdtemp(join(tmpDir, 'status-'))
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
// Agent — `work` tells when it started and waits until the test lets it go.
// -----------------------------------------------------------------------

const schema = { log: field<string[]>({ default: () => [], reduce: (a, b) => [...a, ...b] }) }

/** What the `work` step of one instance does: wait until released, or return at once. */
interface Work {
  readonly reached: Promise<void>
  release(): void
  run(): Promise<void>
}

function waitingWork(): Work {
  let started!: () => void
  let release!: () => void
  const reached = new Promise<void>((resolve) => { started = resolve })
  const released = new Promise<void>((resolve) => { release = resolve })
  return { reached, release, run: async () => { started(); await released } }
}

const noWait: Work = { reached: Promise.resolve(), release: () => {}, run: async () => {} }

interface AgentOpts {
  readonly work: Work
  /** Adds an `ask` step before `work`; it interrupts with id `q1`. */
  readonly ask?: boolean
  readonly checkpoint?: CheckpointMode
}

/** prep → (ask →) work → end. */
function makeAgent(store: SessionStore, opts: AgentOpts): Agent {
  const h = createHarness<Record<never, never>>()(schema)
    .store({ session: store })
    .loop((l) => {
      const prep = l.start().step('prep', { run: async () => ({ log: ['prep'] }) })
      const work = {
        run: async () => {
          await opts.work.run()
          return { log: ['work'] }
        },
        route: () => 'done',
      }
      if (opts.ask === true) {
        prep.next('ask')
          .step('ask', { run: async (_s, ctx) => ({ log: [`ask:${String(await ctx.interrupt('ok?', 'q1'))}`] }) }).next('work')
          .step('work', work).on('done').end()
      } else {
        prep.next('work').step('work', work).on('done').end()
      }
    })
  return createAgent('status-agent', h, {}, opts.checkpoint !== undefined ? { checkpoint: opts.checkpoint } : {})
}

const IN_FLIGHT = { phase: 'in-flight', step: null }
const COMPLETED = { phase: 'completed', signal: 'done' }

beforeAll(async () => {
  tmpDir = await mkdtemp(join(tmpdir(), 'e2e-status-'))
})

afterAll(async () => {
  await rm(tmpDir, { recursive: true, force: true })
  await container?.stop()
})

describe('agent.status() while one instance runs the session', () => {

  it.each(backends)('the running instance says in-flight, the other instance gives the stored phase, and both agree once the run settles ($name)', async (backend) => {
    await withPair(backend, async (pair) => {
      // arrange: instance A is inside `work` on the first turn
      const first = waitingWork()
      const a = makeAgent(pair.a, { work: first })
      const b = makeAgent(pair.b, { work: noWait })
      const run = a.run({}, { sessionId: pair.sid })
      await first.reached

      // act
      const inA = await a.status(pair.sid)
      const inB = await b.status(pair.sid)
      first.release()
      await run

      // assert: nothing is stored during the first turn; after it both read the same row
      expect(inA).toEqual(IN_FLIGHT)
      expect(inB).toEqual({ phase: 'fresh' })
      expect(await a.status(pair.sid)).toEqual(COMPLETED)
      expect(await b.status(pair.sid)).toEqual(COMPLETED)

      // act: a second turn on A
      const second = waitingWork()
      const a2 = makeAgent(pair.a, { work: second })
      const run2 = a2.run({}, { sessionId: pair.sid })
      await second.reached
      const inA2 = await a2.status(pair.sid)
      const inB2 = await b.status(pair.sid)
      const inOldA = await a.status(pair.sid)
      second.release()
      await run2

      // assert: only the agent that runs the turn says in-flight; the others still see the last turn
      expect(inA2).toEqual(IN_FLIGHT)
      expect(inB2).toEqual(COMPLETED)
      expect(inOldA).toEqual(COMPLETED)
      expect(await b.status(pair.sid)).toEqual(COMPLETED)
    })
  })

  it.each(backends)('with checkpoints the other instance sees the run as running on its current step ($name)', async (backend) => {
    await withPair(backend, async (pair) => {
      // arrange
      const work = waitingWork()
      const a = makeAgent(pair.a, { work, checkpoint: 'step' })
      const b = makeAgent(pair.b, { work: noWait })
      const run = a.run({}, { sessionId: pair.sid })
      await work.reached

      // act
      const inA = await a.status(pair.sid)
      const inB = await b.status(pair.sid)
      work.release()
      await run

      // assert
      expect(inA).toEqual(IN_FLIGHT)
      expect(inB).toMatchObject({ phase: 'running', step: 'work' })
      expect(await a.status(pair.sid)).toEqual(COMPLETED)
      expect(await b.status(pair.sid)).toEqual(COMPLETED)
    })
  })

  it.each(backends)('a resume on another instance is in-flight there and still paused for the instance that started the run ($name)', async (backend) => {
    await withPair(backend, async (pair) => {
      // arrange: A runs to the interrupt; both instances read the paused row
      const a = makeAgent(pair.a, { work: noWait, ask: true })
      const work = waitingWork()
      const b = makeAgent(pair.b, { work, ask: true })
      const paused = await a.run({}, { sessionId: pair.sid })
      expect(paused.signal).toBe('$interrupt')
      const beforeA = await a.status(pair.sid)
      const beforeB = await b.status(pair.sid)

      // act: B answers and is inside `work`
      const resumed = b.resume('yes', pair.sid, 'q1')
      await work.reached
      const inB = await b.status(pair.sid)
      const inA = await a.status(pair.sid)
      work.release()
      const outcome = await resumed

      // assert
      expect(beforeA).toMatchObject({ phase: 'paused', step: 'ask', signal: '$interrupt' })
      expect(beforeB).toEqual(beforeA)
      expect(inB).toEqual(IN_FLIGHT)
      expect(inA.phase).toBe('paused')
      expect(outcome.state['log']).toEqual(['prep', 'ask:yes', 'work'])
      expect(await a.status(pair.sid)).toEqual(COMPLETED)
      expect(await b.status(pair.sid)).toEqual(COMPLETED)
    })
  })
})
