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

const AGENT_ID = 'fork-join-writes-e2e'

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
    const dir = await mkdtemp(join(tmpDir, 'fork-writes-'))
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
  tmpDir = await mkdtemp(join(tmpdir(), 'e2e-fork-writes-'))
})

afterAll(async () => {
  await rm(tmpDir, { recursive: true, force: true })
  await pgContainer?.stop()
  await redisContainer?.stop()
})

// -----------------------------------------------------------------------
// Agent — plan → gather [web: search → review, docs: read, wiki: skim → cite] → write
// -----------------------------------------------------------------------

/** `tally` counts how many times its reducer ran, so a value folded twice shows even when it is empty. */
interface Tally { readonly folds: number; readonly items: readonly string[] }

const schema = {
  notes: field<string[]>({ default: () => [], reduce: (a, b) => [...a, ...b] }),
  tally: field<Tally>({ default: () => ({ folds: 0, items: [] }), reduce: (a, b) => ({ folds: a.folds + 1, items: [...a.items, ...b.items] }) }),
}

const one = (item: string): Tally => ({ folds: 0, items: [item] })

/**
 * One process. Every step appends its name to `notes` and `tally`. `review` (branch `web`) and
 * `cite` (branch `wiki`) ask before they write, so the fork is saved with two branches paused
 * after their first write and one branch done.
 */
function instance(store: SessionStore): Agent {
  const harness = createHarness()(schema).store({ session: store }).loop((l) => {
    l.start()
      .step('plan', { run: async () => ({ notes: ['plan'], tally: one('plan') }) })
      .fork('gather')
      .branch('web', (b) => b.start()
        .step('search', { run: async () => ({ notes: ['search'], tally: one('search') }) })
        .step('review', {
          run: async (_state, ctx) => {
            const answer = await ctx.interrupt('keep the web results?', 'q-web')
            return { notes: [`review:${String(answer)}`], tally: one('review') }
          },
          route: () => 'done',
        })
        .on('done').end())
      .branch('docs', (b) => b.start()
        .step('read', { run: async () => ({ notes: ['read'], tally: one('read') }), route: () => 'done' })
        .on('done').end())
      .branch('wiki', (b) => b.start()
        .step('skim', { run: async () => ({ notes: ['skim'], tally: one('skim') }) })
        .step('cite', {
          run: async (_state, ctx) => {
            const answer = await ctx.interrupt('cite the wiki?', 'q-wiki')
            return { notes: [`cite:${String(answer)}`], tally: one('cite') }
          },
          route: () => 'done',
        })
        .on('done').end())
      .step('write', { run: async () => ({ notes: ['write'], tally: one('write') }), route: () => 'done' })
      .on('done').end()
  })
  return createAgent(AGENT_ID, harness, {})
}

// -----------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------

describe('A fork join folds what each branch wrote, also when other instances finish the fork', () => {
  describe.each(backends)('$name', (backend) => {
    it('holds the value from before the fork once and each branch\'s writes once, in declaration order', () => withPair(backend, async (pair) => {
      // three instances: the one that starts, and one for each answer
      const first = await instance(pair.a).run({}, { sessionId: pair.sid })
      const second = await instance(pair.b).resume('no', pair.sid, 'q-wiki')
      const third = await instance(pair.a).resume('yes', pair.sid, 'q-web')

      expect(first.signal).toBe('$interrupt')
      expect(first.state['notes']).toEqual(['plan'])
      expect(second.signal).toBe('$interrupt')
      expect(second.state['notes']).toEqual(['plan'])
      expect(third.signal).toBe('done')
      expect(third.state['notes']).toEqual(['plan', 'search', 'review:yes', 'read', 'skim', 'cite:no', 'write'])
      expect(third.state['tally']).toEqual({ folds: 7, items: ['plan', 'search', 'review', 'read', 'skim', 'cite', 'write'] })
    }))

    it('answered on the handle that started the run: the same joined value, and the store holds it', () => withPair(backend, async (pair) => {
      const handle = instance(pair.a).run({}, { sessionId: pair.sid })
      await handle
      const afterWeb = await handle.resume('yes', 'q-web')
      const last = await handle.resume('no', 'q-wiki')

      expect(afterWeb.signal).toBe('$interrupt')
      expect(last.signal).toBe('done')
      expect(last.state['notes']).toEqual(['plan', 'search', 'review:yes', 'read', 'skim', 'cite:no', 'write'])
      const stored = await pair.b.load(AGENT_ID, pair.sid)
      expect(stored?.phase).toBe('completed')
      expect(stored?.finalState['notes']).toEqual(last.state['notes'])
    }))
  })
})
