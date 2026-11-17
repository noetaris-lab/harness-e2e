import { describe, it, expect, afterAll } from 'vitest'
import { randomUUID } from 'node:crypto'
import { setTimeout as sleep } from 'node:timers/promises'
import {
  createHarness,
  createAgent,
  field,
  type SessionBusyError,
  type Agent,
  type SessionStore,
} from '@noetaris/harness'
import { PostgresSessionStore } from '@noetaris/harness-store-postgres'
import { RedisSessionStore } from '@noetaris/harness-store-redis'
import { PostgreSqlContainer, type StartedPostgreSqlContainer } from '@testcontainers/postgresql'
import { RedisContainer, type StartedRedisContainer } from '@testcontainers/redis'
import { Pool } from 'pg'
import { Redis } from 'ioredis'

// -----------------------------------------------------------------------
// Backends — throwaway Testcontainers, or PG_URL / REDIS_URL; without either a backend's cases skip.
// A backend says how to read the claim record of a session straight from its database.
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

const AGENT_ID = 'claim-holder-e2e'

/** What the backend holds for a claimed session. */
interface ClaimRecord {
  /** The recorded holder; `null` when the claim names none. */
  readonly instanceId: string | null
  readonly expiresAt: number
}

/** Two store objects on one backend stand for two processes. */
interface Pair {
  /** A session id no other test uses. */
  readonly sid: string
  readonly a: SessionStore
  readonly b: SessionStore
  /** The session's claim as the backend stores it; `null` when the session is not claimed. */
  claimRecord(): Promise<ClaimRecord | null>
  /** End the session's claim in the backend, so that the next claim succeeds. */
  expireClaim(): Promise<void>
  close(): Promise<void>
}
interface Backend {
  readonly name: string
  readonly skip: boolean
  open(): Promise<Pair>
}

const postgres: Backend = {
  name: 'postgres',
  skip: pgUrl === undefined,
  async open() {
    const poolA = new Pool({ connectionString: pgUrl })
    const poolB = new Pool({ connectionString: pgUrl })
    const a = new PostgresSessionStore({ pool: poolA })
    await a.migrate()
    const sid = randomUUID()
    return {
      sid,
      a,
      b: new PostgresSessionStore({ pool: poolB }),
      claimRecord: async () => {
        const res = await poolB.query(
          'SELECT instance_id, expires_at FROM session_claims WHERE agent_id = $1 AND session_id = $2',
          [AGENT_ID, sid],
        )
        // as: pg types rows as any[]; these are the selected session_claims columns (BIGINT comes back as a string)
        const row = res.rows[0] as { instance_id: string | null; expires_at: string } | undefined
        return row === undefined ? null : { instanceId: row.instance_id, expiresAt: Number(row.expires_at) }
      },
      expireClaim: async () => {
        await poolB.query('UPDATE session_claims SET expires_at = 0 WHERE agent_id = $1 AND session_id = $2', [AGENT_ID, sid])
      },
      close: async () => { await poolA.end(); await poolB.end() },
    }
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
    const sid = randomUUID()
    const claimKey = `harness:{${AGENT_ID}:${sid}}:claims`
    return {
      sid,
      a: new RedisSessionStore({ client: clientA as unknown as RedisClient }),
      b: new RedisSessionStore({ client: clientB as unknown as RedisClient }),
      claimRecord: async () => {
        const value = await clientB.get(claimKey)
        if (value === null) return null
        // as: JSON.parse returns any; the claim key holds the store's JSON claim record
        const record = JSON.parse(value) as { instanceId?: string; expiresAt: number }
        return { instanceId: record.instanceId ?? null, expiresAt: record.expiresAt }
      },
      // an expired claim key is a missing key
      expireClaim: async () => { await clientB.del(claimKey) },
      close: async () => { clientA.disconnect(); clientB.disconnect() },
    }
  },
}

const backends = [postgres, redis].filter((b) => !b.skip)

afterAll(async () => {
  await pgContainer?.stop()
  await redisContainer?.stop()
})

// -----------------------------------------------------------------------
// Agents — the same agent id on both instances, two steps `first` then `second`.
// -----------------------------------------------------------------------

const schema = { log: field<string[]>({ default: () => [], reduce: (x, y) => [...x, ...y] }) }

type Step = 'first' | 'second'

interface Hold {
  /** Resolves once the step is waiting on this hold. */
  readonly entered: Promise<void>
  release(): void
}

interface Instance {
  readonly agent: Agent
  /** Make this instance wait in `step` until released. */
  hold(step: Step): Hold
  releaseAll(): void
}

/** One process: an agent on `store`, created with `instanceId` when one is given. */
function instance(store: SessionStore, instanceId?: string): Instance {
  const holds = new Map<Step, { enter: () => void; gate: Promise<void>; release: () => void }>()
  const run = (name: Step) => async () => {
    const held = holds.get(name)
    if (held !== undefined) { held.enter(); await held.gate }
    return { log: [name] }
  }
  const harness = createHarness()(schema).store({ session: store }).loop((l) => {
    l.start().step('first', { run: run('first'), route: () => 'next' }).on('next').to('second')
    l.step('second', { run: run('second'), route: () => 'done' }).on('done').end()
  })
  return {
    agent: createAgent(AGENT_ID, harness, {}, instanceId === undefined ? {} : { instanceId }),
    hold(step) {
      let enter!: () => void
      const entered = new Promise<void>((r) => { enter = r })
      let release!: () => void
      const gate = new Promise<void>((r) => { release = r })
      holds.set(step, { enter, gate, release })
      return { entered, release }
    },
    releaseAll() {
      for (const h of holds.values()) h.release()
    },
  }
}

/** Open a pair, build instance A (with `idA`) and B (with `idB`), and clean up whatever the test left held. */
async function withInstances(
  backend: Backend,
  ids: { readonly a?: string; readonly b?: string },
  fn: (pair: Pair, a: Instance, b: Instance, pending: PromiseLike<unknown>[]) => Promise<void>,
): Promise<void> {
  const pair = await backend.open()
  const a = instance(pair.a, ids.a)
  const b = instance(pair.b, ids.b)
  const pending: PromiseLike<unknown>[] = []
  try {
    await fn(pair, a, b, pending)
  } finally {
    a.releaseAll()
    b.releaseAll()
    await Promise.allSettled(pending)
    await pair.close()
  }
}

// -----------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------

describe('The claim record names the instance that holds the session', () => {

  it.each(backends)('names the running instance, keeps it when the claim is extended at a step boundary, and is gone after the run ($name)', async (backend) => {
    await withInstances(backend, { a: 'instance-a', b: 'instance-b' }, async (pair, a, _b, pending) => {
      // arrange
      const inFirst = a.hold('first')
      const inSecond = a.hold('second')

      // act
      const running = a.agent.run({}, { sessionId: pair.sid, claimOptions: { ttlMs: 30_000 }, checkpoint: 'off' })
      pending.push(running)
      await inFirst.entered
      const claimed = await pair.claimRecord()
      await sleep(20)
      inFirst.release()
      await inSecond.entered
      const extended = await pair.claimRecord()
      inSecond.release()
      const outcome = await running

      // assert
      expect(claimed?.instanceId).toBe('instance-a')
      expect(extended?.instanceId).toBe('instance-a')
      expect(extended!.expiresAt).toBeGreaterThan(claimed!.expiresAt)
      expect(outcome.signal).toBe('done')
      expect(await pair.claimRecord()).toBeNull()
    })
  })

  it.each(backends)('names the second instance once it has taken over an expired claim ($name)', async (backend) => {
    await withInstances(backend, { a: 'instance-a', b: 'instance-b' }, async (pair, a, b, pending) => {
      // arrange
      const staleHold = a.hold('first')
      const stale = a.agent.run({}, { sessionId: pair.sid, claimOptions: { ttlMs: 30_000 }, checkpoint: 'off' })
      pending.push(stale)
      await staleHold.entered
      const before = await pair.claimRecord()
      await pair.expireClaim()

      // act
      const takeoverHold = b.hold('first')
      const takeover = b.agent.run({}, { sessionId: pair.sid, claimOptions: { ttlMs: 30_000 }, checkpoint: 'off' })
      pending.push(takeover)
      await takeoverHold.entered
      const after = await pair.claimRecord()
      staleHold.release()
      const staleOutcome = await stale
      const afterStaleEnded = await pair.claimRecord()
      takeoverHold.release()
      const takeoverOutcome = await takeover

      // assert
      expect(before?.instanceId).toBe('instance-a')
      expect(after?.instanceId).toBe('instance-b')
      expect(staleOutcome.signal).toBe('$error')
      expect(staleOutcome.state['$error']).toMatchObject({ name: 'LeaseExpiredError' })
      // the stale owner's release does not touch the new holder's claim
      expect(afterStaleEnded?.instanceId).toBe('instance-b')
      expect(takeoverOutcome.signal).toBe('done')
      expect(await pair.claimRecord()).toBeNull()
    })
  })

  it.each(backends)('names no instance when the agent was created without an instance id ($name)', async (backend) => {
    await withInstances(backend, {}, async (pair, a, _b, pending) => {
      // arrange
      const inFirst = a.hold('first')
      const inSecond = a.hold('second')

      // act
      const running = a.agent.run({}, { sessionId: pair.sid, claimOptions: { ttlMs: 30_000 }, checkpoint: 'off' })
      pending.push(running)
      await inFirst.entered
      const claimed = await pair.claimRecord()
      inFirst.release()
      await inSecond.entered
      const extended = await pair.claimRecord()
      inSecond.release()
      const outcome = await running

      // assert
      expect(claimed).toMatchObject({ instanceId: null })
      expect(extended).toMatchObject({ instanceId: null })
      expect(outcome.signal).toBe('done')
    })
  })

  it.each(backends)('drops the old holder when an agent without an instance id takes over an expired claim ($name)', async (backend) => {
    await withInstances(backend, { a: 'instance-a' }, async (pair, a, b, pending) => {
      // arrange
      const staleHold = a.hold('first')
      const stale = a.agent.run({}, { sessionId: pair.sid, claimOptions: { ttlMs: 30_000 }, checkpoint: 'off' })
      pending.push(stale)
      await staleHold.entered
      await pair.expireClaim()

      // act
      const takeoverHold = b.hold('first')
      const takeover = b.agent.run({}, { sessionId: pair.sid, claimOptions: { ttlMs: 30_000 }, checkpoint: 'off' })
      pending.push(takeover)
      await takeoverHold.entered
      const after = await pair.claimRecord()

      // assert
      expect(after).toMatchObject({ instanceId: null })
    })
  })
})

describe('A refused claim says how long the holder\'s claim still lives', () => {

  /** The plain copy of the `SessionBusyError` a refused run resolved with: the same fields. */
  function busyError(outcome: { signal: string | null; state: Record<string, unknown> }): Pick<SessionBusyError, 'name' | 'sessionId' | 'retryAfter'> {
    expect(outcome.signal).toBe('$error')
    expect(outcome.state['$error']).toMatchObject({ name: 'SessionBusyError' })
    // as: checked by name on the line above
    return outcome.state['$error'] as Pick<SessionBusyError, 'name' | 'sessionId' | 'retryAfter'>
  }

  it.each(backends)('retryAfter is within the TTL of the holder, and the session runs again once the holder is done ($name)', async (backend) => {
    await withInstances(backend, { a: 'instance-a', b: 'instance-b' }, async (pair, a, b, pending) => {
      // arrange
      const inFirst = a.hold('first')
      const running = a.agent.run({}, { sessionId: pair.sid, claimOptions: { ttlMs: 20_000 }, checkpoint: 'off' })
      pending.push(running)
      await inFirst.entered

      // act: the refused instance asks with a longer TTL of its own
      const refused = await b.agent.run({}, { sessionId: pair.sid, claimOptions: { ttlMs: 120_000 }, checkpoint: 'off' })
      const holderAfterRefusal = await pair.claimRecord()
      inFirst.release()
      await running
      const retried = await b.agent.run({}, { sessionId: pair.sid, claimOptions: { ttlMs: 120_000 }, checkpoint: 'off' })

      // assert
      const error = busyError(refused)
      expect(error.sessionId).toBe(pair.sid)
      expect(typeof error.retryAfter).toBe('number')
      expect(error.retryAfter).toBeGreaterThan(0)
      expect(error.retryAfter).toBeLessThanOrEqual(20_000)
      // the lookup left the holder's claim alone
      expect(holderAfterRefusal?.instanceId).toBe('instance-a')
      expect(retried.signal).toBe('done')
    })
  })

  it.each(backends)('retryAfter grows again when the holder extends its claim at a step boundary ($name)', async (backend) => {
    await withInstances(backend, { a: 'instance-a', b: 'instance-b' }, async (pair, a, b, pending) => {
      // arrange
      const inFirst = a.hold('first')
      const inSecond = a.hold('second')
      const running = a.agent.run({}, { sessionId: pair.sid, claimOptions: { ttlMs: 10_000 }, checkpoint: 'off' })
      pending.push(running)
      await inFirst.entered
      await sleep(1_000)

      // act
      const beforeExtension = busyError(await b.agent.run({}, { sessionId: pair.sid, checkpoint: 'off' }))
      inFirst.release()
      await inSecond.entered
      const afterExtension = busyError(await b.agent.run({}, { sessionId: pair.sid, checkpoint: 'off' }))

      // assert
      expect(beforeExtension.retryAfter).toBeGreaterThan(0)
      // about 9 000 after the 1 000 ms wait; the bound leaves room for timers and clocks that are a little off
      expect(beforeExtension.retryAfter).toBeLessThanOrEqual(9_500)
      expect(afterExtension.retryAfter).toBeGreaterThan(9_500)
      expect(afterExtension.retryAfter).toBeGreaterThan(beforeExtension.retryAfter!)
      expect(afterExtension.retryAfter).toBeLessThanOrEqual(10_000)
    })
  })

  it.each(backends)('agent.resume() on a session another instance is resuming gets retryAfter too ($name)', async (backend) => {
    const pair = await backend.open()
    let letGo!: () => void
    const gate = new Promise<void>((r) => { letGo = r })
    let entered!: () => void
    const inAfter = new Promise<void>((r) => { entered = r })
    const asking = (store: SessionStore, id: string): Agent => {
      const harness = createHarness()(schema).store({ session: store }).loop((l) => {
        l.start().step('ask', { run: async (_s, ctx) => ({ log: [String(await ctx.interrupt('?', 'q1'))] }), route: () => 'next' }).on('next').to('after')
        l.step('after', { run: async () => { entered(); await gate; return { log: ['after'] } }, route: () => 'done' }).on('done').end()
      })
      return createAgent(AGENT_ID, harness, {}, { instanceId: id })
    }
    const a = asking(pair.a, 'instance-a')
    const b = asking(pair.b, 'instance-b')
    let resuming: PromiseLike<unknown> | undefined
    try {
      // arrange
      const paused = await a.run({}, { sessionId: pair.sid })
      resuming = a.resume('yes', pair.sid, 'q1', { claimOptions: { ttlMs: 20_000 } })
      await inAfter

      // act
      const refused = await b.resume('no', pair.sid, 'q1')

      // assert
      expect(paused.signal).toBe('$interrupt')
      const error = busyError(refused)
      expect(error.retryAfter).toBeGreaterThan(0)
      expect(error.retryAfter).toBeLessThanOrEqual(20_000)
    } finally {
      letGo()
      await resuming
      await pair.close()
    }
  })

  it.each(backends)('retryAfter is undefined with a store that cannot tell when the claim ends ($name)', async (backend) => {
    const pair = await backend.open()
    // a store with the claim methods only, as a custom store may be
    const plain: SessionStore = {
      load: (agentId, sessionId) => pair.b.load(agentId, sessionId),
      save: (agentId, sessionId, run, options) => pair.b.save(agentId, sessionId, run, options),
      claim: (agentId, sessionId, options) => pair.b.claim!(agentId, sessionId, options),
      release: (lease) => pair.b.release!(lease),
      extendClaim: (lease, options) => pair.b.extendClaim!(lease, options),
    }
    const a = instance(pair.a, 'instance-a')
    const b = instance(plain, 'instance-b')
    const inFirst = a.hold('first')
    const running = a.agent.run({}, { sessionId: pair.sid, claimOptions: { ttlMs: 20_000 }, checkpoint: 'off' })
    try {
      // arrange
      await inFirst.entered

      // act
      const refused = await b.agent.run({}, { sessionId: pair.sid, checkpoint: 'off' })

      // assert
      const error = busyError(refused)
      expect(error.retryAfter).toBeUndefined()
      expect(Object.hasOwn(error, 'retryAfter')).toBe(false)
    } finally {
      a.releaseAll()
      await running
      await pair.close()
    }
  })
})
