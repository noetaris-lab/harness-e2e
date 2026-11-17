import { describe, it, expect, beforeAll, afterAll } from 'vitest'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { randomUUID } from 'node:crypto'
import { join } from 'node:path'
import { createHarness, createAgent, field, type Agent, type SessionStore } from '@noetaris/harness'
import { LocalFileSessionStore } from '@noetaris/harness-store'
import { PostgresSessionStore } from '@noetaris/harness-store-postgres'
import { RedisSessionStore } from '@noetaris/harness-store-redis'
import { PostgreSqlContainer, type StartedPostgreSqlContainer } from '@testcontainers/postgresql'
import { RedisContainer, type StartedRedisContainer } from '@testcontainers/redis'
import { Pool } from 'pg'
import { Redis } from 'ioredis'

// -----------------------------------------------------------------------
// Backends — throwaway Testcontainers, or PG_URL / REDIS_URL; without either a backend's cases skip.
// -----------------------------------------------------------------------

let pgContainer: StartedPostgreSqlContainer | undefined
async function startPostgres(): Promise<string | undefined> {
  if (process.env.PG_URL !== undefined) return process.env.PG_URL
  try {
    pgContainer = await new PostgreSqlContainer('postgres:16-alpine').start()
    return pgContainer.getConnectionUri()
  } catch {
    return undefined
  }
}

let redisContainer: StartedRedisContainer | undefined
async function startRedis(): Promise<string | undefined> {
  if (process.env.REDIS_URL !== undefined) return process.env.REDIS_URL
  try {
    redisContainer = await new RedisContainer('redis:7-alpine').start()
    return redisContainer.getConnectionUrl()
  } catch {
    return undefined
  }
}

const [pgUrl, redisUrl] = await Promise.all([startPostgres(), startRedis()])

const AGENT_ID = 'error-state-e2e'

/** Two store objects on one backend stand for two processes. */
interface Pair {
  /** A session id no other test uses. */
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
    const dir = await mkdtemp(join(tmpDir, 'error-'))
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

// Without its database a backend's rows are left out rather than passed empty.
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
  tmpDir = await mkdtemp(join(tmpdir(), 'e2e-error-'))
})

afterAll(async () => {
  await rm(tmpDir, { recursive: true, force: true })
  await pgContainer?.stop()
  await redisContainer?.stop()
})

// -----------------------------------------------------------------------
// Agent — `call` throws a custom error with fields and a cause.
// -----------------------------------------------------------------------

class QuotaError extends Error {
  readonly code = 'E_QUOTA'
  readonly status = 429
  constructor(message: string, options?: { cause?: unknown }) {
    super(message, options)
    this.name = 'QuotaError'
  }
}

const schema = { log: field<string[]>({ default: () => [], reduce: (a, b) => [...a, ...b] }) }

/** What the `recover` step saw in `state.$error`, one entry per time it ran. */
interface Seen {
  readonly values: unknown[]
}

/**
 * One process. `call` throws; with `handled`, the error goes to `recover`, the `l.onError()` step,
 * which asks before it goes on, so the session is saved while the error is in the state.
 */
function instance(store: SessionStore, handled: boolean): { agent: Agent; seen: Seen } {
  const seen: Seen = { values: [] }
  const harness = createHarness()(schema).store({ session: store }).loop((l) => {
    const b = handled ? l.onError('recover') : l
    b.start()
      .step('call', { run: async () => { throw new QuotaError('quota used up', { cause: new RangeError('socket closed') }) } }).next('recover')
      .step('recover', {
        run: async (state, ctx) => {
          const error = state.$error
          seen.values.push(error)
          const answer = await ctx.interrupt('retry?', 'q1')
          return { log: [`The turn failed: ${error?.name}: ${error?.message} (${String(error?.['code'])}, ${String(error?.cause?.name)}) retry=${String(answer)}`] }
        },
        route: () => 'failed',
      })
      .on('failed').end()
  })
  return { agent: createAgent(AGENT_ID, harness, {}), seen }
}

const PLAIN_SHAPE = {
  name: 'QuotaError',
  message: 'quota used up',
  stack: expect.stringContaining('QuotaError: quota used up'),
  code: 'E_QUOTA',
  status: 429,
  cause: { name: 'RangeError', message: 'socket closed', stack: expect.stringContaining('RangeError: socket closed') },
}

// -----------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------

describe('The error in the state is the same on both sides of a store', () => {
  describe.each(backends)('$name', (backend) => {
    it('a step that continues on another instance reads the name, message, field and cause the first instance saw', () => withPair(backend, async (pair) => {
      const a = instance(pair.a, true)
      const b = instance(pair.b, true)

      const first = await a.agent.run({}, { sessionId: pair.sid })
      const stored = await pair.b.load(AGENT_ID, pair.sid)
      const second = await b.agent.resume('no', pair.sid, 'q1')

      // the second instance has only the store
      expect(first.signal).toBe('$interrupt')
      expect(second.signal).toBe('failed')
      expect(second.state['log']).toEqual(['The turn failed: QuotaError: quota used up (E_QUOTA, RangeError) retry=no'])
      expect(second.state['$error']).toBeNull()
      expect(b.seen.values).toHaveLength(1)
      expect(b.seen.values[0]).toEqual(first.state['$error'])
      // the store holds what the first instance got
      expect(stored?.finalState['$error']).toEqual(first.state['$error'])
      // the first instance: a plain object in its outcome and in its error step
      expect(first.state['$error']).toEqual(PLAIN_SHAPE)
      expect(first.state['$error']).not.toBeInstanceOf(Error)
      expect(a.seen.values[0]).toEqual(first.state['$error'])
    }))

    it('a run paused on an unhandled error: another instance loads the same $error the caller got', () => withPair(backend, async (pair) => {
      const a = instance(pair.a, false)

      const outcome = await a.agent.run({}, { sessionId: pair.sid })
      const stored = await pair.b.load(AGENT_ID, pair.sid)

      expect(outcome.signal).toBe('$error')
      expect(outcome.state['$error']).toEqual(PLAIN_SHAPE)
      expect(stored?.phase).toBe('paused')
      expect(stored?.signal).toBe('$error')
      expect(stored?.finalState['$error']).toEqual(outcome.state['$error'])
    }))
  })
})
