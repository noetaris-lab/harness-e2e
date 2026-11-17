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
    const dir = await mkdtemp(join(tmpDir, 'signal-'))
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
// Agent — `work` waits until its ctx.signal aborts, so a caller's abort falls inside a running step.
// -----------------------------------------------------------------------

const schema = { log: field<string[]>({ default: () => [], reduce: (a, b) => [...a, ...b] }) }

/** Resolves `true` when `signal` aborts, `false` after `ms` without an abort. */
function aborted(signal: AbortSignal, ms: number): Promise<boolean> {
  return new Promise((resolve) => {
    if (signal.aborted) { resolve(true); return }
    const timer = setTimeout(() => resolve(false), ms)
    signal.addEventListener('abort', () => { clearTimeout(timer); resolve(true) }, { once: true })
  })
}

/**
 * `ask` asks `q1`; `work` calls `onWork`, then waits for its ctx.signal; `after` ends the run.
 * With `asks: false` the loop starts at `work`, so a plain run() reaches it without a resume.
 */
function makeAgent(store: SessionStore, onWork: () => void, asks = true): Agent {
  const work = {
    run: async (_s: unknown, ctx: { readonly signal: AbortSignal }) => {
      onWork()
      return { log: [(await aborted(ctx.signal, 2_000)) ? 'work:aborted' : 'work:not-aborted'] }
    },
  }
  const after = { run: async () => ({ log: ['after'] }), route: () => 'done' }
  return createAgent('signal', createHarness<Record<never, never>>()(schema)
    .store({ session: store })
    .loop((l) =>
      asks
        ? l.start()
            .step('ask', { run: async (_s, ctx) => { await ctx.interrupt('?', 'q1'); return { log: ['ask'] } } }).next('work')
            .step('work', work).next('after')
            .step('after', after)
            .on('done').end()
        : l.start()
            .step('work', work).next('after')
            .step('after', after)
            .on('done').end(),
    ), {})
}

/** Aborts `controller` a moment after the work step started, from outside the step. */
const abortSoon = (controller: AbortController) => (): void => { setTimeout(() => controller.abort(), 20) }

/** The outcome signal of a plain run() whose caller aborts its `signal` resource while `work` runs. */
async function signalOfAbortedRun(store: SessionStore): Promise<string | null> {
  const controller = new AbortController()
  const outcome = await makeAgent(store, abortSoon(controller), false).run({}, { sessionId: randomUUID(), signal: controller.signal })
  expect(outcome.state['log']).toEqual(['work:aborted'])
  return outcome.signal
}

beforeAll(async () => {
  tmpDir = await mkdtemp(join(tmpdir(), 'e2e-signal-'))
})

afterAll(async () => {
  await rm(tmpDir, { recursive: true, force: true })
  await container?.stop()
})

describe('The signal resource on a resumed run', () => {

  it.each(backends)('agent.resume() in another instance follows the signal passed in resources ($name)', async (backend) => {
    await withPair(backend, async (pair) => {
      // arrange: instance A pauses on q1
      const paused = await makeAgent(pair.a, () => {}).run({}, { sessionId: pair.sid })
      expect(paused.signal).toBe('$interrupt')
      const controller = new AbortController()
      const b = makeAgent(pair.b, abortSoon(controller))

      // act: instance B answers q1 with its own signal, and aborts it while `work` runs
      const resumed = await b.resume('one', pair.sid, 'q1', { signal: controller.signal })

      // assert: the step saw the abort, the run stopped as a run() does, and the session is not finished
      expect(resumed.state['log']).toEqual(['ask', 'work:aborted'])
      expect(resumed.signal).toBe(await signalOfAbortedRun(pair.a))
      expect((await b.status(pair.sid)).phase).not.toBe('completed')
    })
  })

  it.each(backends)('handle.resume() follows the signal given to agent.run() ($name)', async (backend) => {
    await withPair(backend, async (pair) => {
      // arrange
      const controller = new AbortController()
      const agent = makeAgent(pair.a, abortSoon(controller))
      const first = agent.run({}, { sessionId: pair.sid, signal: controller.signal })
      expect((await first).signal).toBe('$interrupt')

      // act
      const resumed = await first.resume('one', 'q1')

      // assert
      expect(resumed.state['log']).toEqual(['ask', 'work:aborted'])
      expect(resumed.signal).toBe(await signalOfAbortedRun(pair.b))
    })
  })
})
