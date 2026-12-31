import { PostgreSqlContainer } from '@testcontainers/postgresql'
import { RedisContainer } from '@testcontainers/redis'
import { Pool } from 'pg'
import { Redis } from 'ioredis'
import type { TestProject } from 'vitest/node'

declare module 'vitest' {
  export interface ProvidedContext {
    /** The Postgres server of this run; absent only when the backends are optional and it could not start. */
    pgServerUrl?: string
    /** The Redis server of this run; absent only when the backends are optional and it could not start. */
    redisUrl?: string
  }
}

type Stop = () => Promise<unknown>

/**
 * One Postgres and one Redis server for the whole run: `PG_URL` / `REDIS_URL` when set, a Testcontainers
 * container otherwise. A server that cannot be reached fails the run, so its cases never vanish from a
 * green result. `E2E_BACKENDS=optional` turns that into a warning: the cases of a missing backend skip.
 */
export default async function setup(project: TestProject): Promise<() => Promise<void>> {
  const stops: Stop[] = []
  const optional = process.env['E2E_BACKENDS'] === 'optional'

  const pgServerUrl = await backend('Postgres', 'PG_URL', optional, async () => {
    const container = await new PostgreSqlContainer('postgres:16-alpine').start()
    stops.push(() => container.stop())
    return container.getConnectionUri()
  }, checkPostgres)

  const redisUrl = await backend('Redis', 'REDIS_URL', optional, async () => {
    const container = await new RedisContainer('redis:7-alpine').start()
    stops.push(() => container.stop())
    return container.getConnectionUrl()
  }, checkRedis)

  if (pgServerUrl !== undefined) project.provide('pgServerUrl', pgServerUrl)
  if (redisUrl !== undefined) project.provide('redisUrl', redisUrl)

  return async () => {
    await Promise.allSettled(stops.map((stop) => stop()))
  }
}

async function backend(
  name: string,
  envName: string,
  optional: boolean,
  start: () => Promise<string>,
  check: (url: string) => Promise<void>,
): Promise<string | undefined> {
  const fromEnv = process.env[envName]
  let failure: unknown
  // A container gets a second try: a start can fail under load without anything being wrong.
  for (let attempt = 0; attempt < (fromEnv === undefined ? 2 : 1); attempt++) {
    try {
      const url = fromEnv ?? await start()
      await check(url)
      return url
    } catch (error) {
      failure = error
    }
  }
  const reason = failure instanceof Error ? failure.message : String(failure) // as: anything can be thrown
  const hint = fromEnv === undefined
    ? `no ${envName}, and a Testcontainers ${name} did not start (is Docker running?)`
    : `${envName} is set but the server does not answer`
  if (optional) {
    console.warn(`[e2e] ${name} cases will skip: ${hint}: ${reason}`)
    return undefined
  }
  throw new Error(`[e2e] ${name} is not available: ${hint}: ${reason}. Set E2E_BACKENDS=optional to run without it.`)
}

async function checkPostgres(url: string): Promise<void> {
  const pool = new Pool({ connectionString: url, max: 1 })
  try {
    await pool.query('SELECT 1')
  } finally {
    await pool.end()
  }
}

async function checkRedis(url: string): Promise<void> {
  // A new container can log that it is ready before its mapped port accepts connections.
  for (let attempt = 1; ; attempt++) {
    const client = new Redis(url, { lazyConnect: true, maxRetriesPerRequest: 1 })
    client.on('error', () => { /* the rejected ping below reports it */ })
    try {
      await client.connect()
      await client.ping()
      return
    } catch (error) {
      if (attempt === 25) throw error
      await new Promise((resolve) => setTimeout(resolve, 200))
    } finally {
      client.disconnect()
    }
  }
}
