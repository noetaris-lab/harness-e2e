import { describe, it, expect, afterAll } from 'vitest'
import { randomUUID } from 'node:crypto'
import { setTimeout as sleep } from 'node:timers/promises'
import {
  createHarness,
  createAgent,
  field,
  type Agent,
  type ErrorInfo,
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

type RunOutcome = Awaited<ReturnType<Agent['run']>>

const AGENT_ID = 'checkpoint-e2e'

/** Two store objects on one backend stand for two processes. */
interface Pair {
  /** A session id no other test uses. */
  readonly sid: string
  readonly a: SessionStore
  readonly b: SessionStore
  /** Expire the session's claim in the backend, as a store whose clock runs ahead of the owner's sees it. */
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
    return {
      sid,
      a: new RedisSessionStore({ client: clientA as unknown as RedisClient }),
      b: new RedisSessionStore({ client: clientB as unknown as RedisClient }),
      expireClaim: async () => { await clientB.del(`harness:{${AGENT_ID}:${sid}}:claims`) },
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
// Agents — the same agent id on both instances; step counters shared by both.
// -----------------------------------------------------------------------

const schema = { log: field<string[]>({ default: () => [], reduce: (x, y) => [...x, ...y] }) }

interface Hold {
  /** Resolves once the step is waiting on this hold. */
  readonly entered: Promise<void>
  release(): void
}

/** A test's world: counters, holds and one agent per instance, all on `steps` run in order. */
interface World {
  readonly a: Agent
  readonly b: Agent
  /** Finished runs of each step, on either instance; a held step counts once it finishes. */
  readonly counts: Record<string, number>
  /** Make `instance` wait in `step` until released. */
  hold(instance: 'a' | 'b', step: string): Hold
  releaseAll(): void
}

function world(pair: Pair, steps: readonly string[], body?: (instance: 'a' | 'b', step: string) => Promise<void>): World {
  const counts: Record<string, number> = Object.fromEntries(steps.map((s) => [s, 0]))
  const holds = new Map<string, { enter: () => void; gate: Promise<void>; release: () => void }>()

  const make = (instance: 'a' | 'b', store: SessionStore): Agent =>
    createAgent(AGENT_ID, createHarness()(schema).store({ session: store }).loop((l) => {
      steps.forEach((name, i) => {
        const def = {
          run: async () => {
            const held = holds.get(`${instance}:${name}`)
            if (held !== undefined) { held.enter(); await held.gate }
            await body?.(instance, name)
            counts[name]!++
            return { log: [name] }
          },
          route: () => (i === steps.length - 1 ? 'done' : 'next'),
        }
        const node = i === 0 ? l.start().step(name, def) : l.step(name, def)
        const next = steps[i + 1]
        if (next === undefined) node.on('done').end()
        else node.on('next').to(next)
      })
    }), {}, { checkpoint: 'step' })

  return {
    a: make('a', pair.a),
    b: make('b', pair.b),
    counts,
    hold(instance, step) {
      let enter!: () => void
      const entered = new Promise<void>((r) => { enter = r })
      let release!: () => void
      const gate = new Promise<void>((r) => { release = r })
      holds.set(`${instance}:${step}`, { enter, gate, release })
      return { entered, release }
    },
    releaseAll() {
      for (const h of holds.values()) h.release()
    },
  }
}

async function withWorld(
  backend: Backend,
  steps: readonly string[],
  fn: (pair: Pair, w: World, pending: PromiseLike<unknown>[]) => Promise<void>,
  body?: (instance: 'a' | 'b', step: string) => Promise<void>,
): Promise<void> {
  const pair = await backend.open()
  const w = world(pair, steps, body)
  const pending: PromiseLike<unknown>[] = []
  try {
    await fn(pair, w, pending)
  } finally {
    w.releaseAll()
    await Promise.allSettled(pending)
    await pair.close()
  }
}

const isBusy = (o: RunOutcome): boolean => o.signal === '$error' && (o.state['$error'] as ErrorInfo | null)?.name === 'SessionBusyError'

/** Run until the session is no longer busy (the owner's claim expired); fails after 5 s. */
async function runWhenFree(agent: Agent, sessionId: string, requestId: string): Promise<RunOutcome> {
  const deadline = Date.now() + 5_000
  for (;;) {
    const outcome = await agent.run({}, { sessionId, requestId, claimOptions: { ttlMs: 300 } })
    if (!isBusy(outcome)) return outcome
    if (Date.now() > deadline) throw new Error('session still busy after 5 s')
    await sleep(50)
  }
}

/** A runs `a, b, c` and is held in `c` (crashed); B takes over once A's claim expires. */
async function crashInCAndFailover(pair: Pair, w: World, pending: PromiseLike<unknown>[]) {
  const held = w.hold('a', 'c')
  const stale = w.a.run({}, { sessionId: pair.sid, requestId: 'r1', claimOptions: { ttlMs: 300 } })
  pending.push(stale)
  await held.entered
  const status = await w.b.status(pair.sid)
  const busy = await w.b.run({}, { sessionId: pair.sid, requestId: 'r1', claimOptions: { ttlMs: 300 } })
  const continued = await runWhenFree(w.b, pair.sid, 'r1')
  return { held, stale, status, busy, continued }
}

const leaseLostCause = (o: RunOutcome): string | undefined =>
  (o.state['$error'] as ErrorInfo).cause?.name // as: the run settled with a LeaseExpiredError in $error, checked first

// -----------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------

describe('Failover from a checkpoint across instances', () => {

  it.each(backends)('a crash in a step is continued by another instance from its checkpoint; finished steps do not run again ($name)', async (backend) => {
    await withWorld(backend, ['a', 'b', 'c'], async (pair, w, pending) => {
      // arrange + act
      const { status, busy, continued } = await crashInCAndFailover(pair, w, pending)

      // assert
      expect(status).toMatchObject({ phase: 'running', step: 'c' })
      expect(isBusy(busy)).toBe(true)
      expect(continued.signal).toBe('done')
      expect(continued.state['log']).toEqual(['a', 'b', 'c'])
      expect(w.counts).toEqual({ a: 1, b: 1, c: 1 })
      expect((await pair.b.load(AGENT_ID, pair.sid))?.phase).toBe('completed')
    })
  })
})

describe('Fencing a stale owner', () => {

  it.each(backends)("a stale owner's terminal save is fenced: it settles LeaseExpiredError and the new owner's row is kept ($name)", async (backend) => {
    await withWorld(backend, ['a', 'b', 'c'], async (pair, w, pending) => {
      // arrange
      const { held, stale, continued } = await crashInCAndFailover(pair, w, pending)
      expect(continued.signal).toBe('done')
      const kept = await pair.b.load(AGENT_ID, pair.sid)

      // act
      held.release()
      const outcome = await stale

      // assert
      expect(outcome.signal).toBe('$error')
      expect(outcome.state['$error']).toMatchObject({ name: 'LeaseExpiredError' })
      expect(leaseLostCause(outcome)).toBe('LeaseLostError')
      const last = await pair.b.load(AGENT_ID, pair.sid)
      expect(last?.phase).toBe('completed')
      expect(last?.version).toBe(kept?.version)
      expect(w.counts).toEqual({ a: 1, b: 1, c: 2 })
    })
  })

  it.each(backends)("a stale owner is stopped by the store at its next step boundary, before it saves or runs another step ($name)", async (backend) => {
    await withWorld(backend, ['a', 'b', 'c'], async (pair, w, pending) => {
      // arrange
      const held = w.hold('a', 'b')
      const stale = w.a.run({}, { sessionId: pair.sid, requestId: 'r1', claimOptions: { ttlMs: 30_000 } })
      pending.push(stale)
      await held.entered
      await pair.expireClaim()
      const continued = await w.b.run({}, { sessionId: pair.sid, requestId: 'r1', claimOptions: { ttlMs: 30_000 } })
      const kept = await pair.b.load(AGENT_ID, pair.sid)

      // act
      held.release()
      const outcome = await stale

      // assert
      expect(continued.signal).toBe('done')
      expect(continued.state['log']).toEqual(['a', 'b', 'c'])
      expect(outcome.signal).toBe('$error')
      expect(outcome.state['$error']).toMatchObject({ name: 'LeaseExpiredError' })
      // the claim extension at the boundary comes before the checkpoint save, and the store refuses it
      expect(leaseLostCause(outcome)).toBe('LeaseNotFoundError')
      expect(w.counts).toEqual({ a: 1, b: 2, c: 1 })
      const last = await pair.b.load(AGENT_ID, pair.sid)
      expect(last?.phase).toBe('completed')
      expect(last?.version).toBe(kept?.version)
    })
  })
})

describe('Checkpoints keep the claim', () => {

  it.each(backends)('a run longer than its claim TTL keeps the claim while each step finishes within it ($name)', async (backend) => {
    const probes: RunOutcome[] = []
    let probe: (() => Promise<void>) | undefined
    await withWorld(backend, ['a', 'b', 'c', 'd'], async (pair, w) => {
      // arrange
      probe = async () => { probes.push(await w.b.run({}, { sessionId: pair.sid })) }

      // act
      const outcome = await w.a.run({}, { sessionId: pair.sid, claimOptions: { ttlMs: 400 } })

      // assert
      expect(probes).toHaveLength(3)
      expect(probes.every(isBusy)).toBe(true)
      expect(outcome.signal).toBe('done')
      expect(outcome.state['log']).toEqual(['a', 'b', 'c', 'd'])
      expect((await pair.b.load(AGENT_ID, pair.sid))?.phase).toBe('completed')
    }, async (instance, step) => {
      // each step takes 150 ms; from the second on, the other instance tries to take the session
      await sleep(150)
      if (instance === 'a' && step !== 'a') await probe!()
    })
  })
})

describe('A run without checkpoints keeps the claim', () => {

  it.each(backends)('a run longer than its claim TTL ends done and no other instance takes the session meanwhile ($name)', async (backend) => {
    const probes: RunOutcome[] = []
    let probe: (() => Promise<void>) | undefined
    await withWorld(backend, ['a', 'b', 'c', 'd'], async (pair, w) => {
      // arrange
      probe = async () => { probes.push(await w.b.run({}, { sessionId: pair.sid, checkpoint: 'off' })) }

      // act
      const outcome = await w.a.run({}, { sessionId: pair.sid, claimOptions: { ttlMs: 1_000 }, checkpoint: 'off' })

      // assert
      expect(outcome.signal).toBe('done')
      expect(outcome.state['log']).toEqual(['a', 'b', 'c', 'd'])
      expect(probes).toHaveLength(3)
      expect(probes.every(isBusy)).toBe(true)
      expect(w.counts).toEqual({ a: 1, b: 1, c: 1, d: 1 })
      // one stored row: the run saved no checkpoint on the way
      expect(await pair.b.load(AGENT_ID, pair.sid)).toMatchObject({ phase: 'completed', version: 0 })
    }, async (instance, step) => {
      // each step takes 400 ms, well under the 1 s TTL; the four together take well over it.
      // From the second step on, the other instance tries to take the session
      await sleep(400)
      if (instance === 'a' && step !== 'a') await probe!()
    })
  })

  it.each(backends)('a step longer than the claim TTL still loses the session to another instance ($name)', async (backend) => {
    await withWorld(backend, ['a', 'b'], async (pair, w, pending) => {
      // arrange
      const held = w.hold('a', 'a')
      const stale = w.a.run({}, { sessionId: pair.sid, requestId: 'r1', claimOptions: { ttlMs: 300 }, checkpoint: 'off' })
      pending.push(stale)
      await held.entered

      // act
      const continued = await runWhenFree(w.b, pair.sid, 'r1')
      held.release()
      const outcome = await stale

      // assert
      expect(continued.signal).toBe('done')
      expect(outcome.signal).toBe('$error')
      expect(outcome.state['$error']).toMatchObject({ name: 'LeaseExpiredError' })
      expect((await pair.b.load(AGENT_ID, pair.sid))?.phase).toBe('completed')
    })
  })
})
