import { describe, it, expect, afterAll } from 'vitest'
import { randomUUID } from 'node:crypto'
import { createHarness, createAgent, field } from '@noetaris/harness'
import { PostgresSessionStore } from '@noetaris/harness-store-postgres'
import { PostgreSqlContainer, type StartedPostgreSqlContainer } from '@testcontainers/postgresql'
import { Pool } from 'pg'

// A throwaway Testcontainers database, or PG_URL; without either the cases skip.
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
const skip = pgUrl === undefined

const AGENT_ID = 'migrate-together-e2e'
const INSTANCES = 4
const ROUNDS = 5

const pools: Pool[] = []
const schemas: string[] = []

afterAll(async () => {
  await Promise.all(pools.map((p) => p.end()))
  if (pgUrl !== undefined && schemas.length > 0) {
    const admin = new Pool({ connectionString: pgUrl })
    for (const name of schemas) await admin.query(`DROP SCHEMA IF EXISTS ${name} CASCADE`)
    await admin.end()
  }
  await container?.stop()
})

/** An empty schema: what a database looks like before the first instance has ever started. */
async function emptySchema(): Promise<string> {
  const name = `migrate_e2e_${randomUUID().replaceAll('-', '')}`
  const admin = new Pool({ connectionString: pgUrl })
  await admin.query(`CREATE SCHEMA ${name}`)
  await admin.end()
  schemas.push(name)
  return name
}

const state = { log: field<string[]>({ default: () => [], reduce: (x, y) => [...x, ...y] }) }

/** One process at start: its own pool, `migrate()`, then one session run by its agent. */
async function startInstance(schemaName: string, index: number): Promise<{ sessionId: string; log: unknown }> {
  const pool = new Pool({ connectionString: pgUrl, options: `-c search_path=${schemaName}` })
  pools.push(pool)
  // connect first: the instances then reach migrate() within the same few milliseconds
  await pool.query('SELECT 1')
  const store = new PostgresSessionStore({ pool })
  const harness = createHarness()(state).store({ session: store }).loop((l) => {
    l.start().step('work', { run: async () => ({ log: [`instance-${index}`] }), route: () => 'done' }).on('done').end()
  })
  const agent = createAgent(AGENT_ID, harness, {}, { instanceId: `instance-${index}` })
  const sessionId = randomUUID()

  await store.migrate()
  const outcome = await agent.run({}, { sessionId })

  expect(outcome.state['$error'] ?? null).toBeNull()
  return { sessionId, log: (await store.load(AGENT_ID, sessionId))?.finalState?.['log'] }
}

describe('Instances that start at the same moment on an empty database', () => {

  it.skipIf(skip)('all migrate and each runs a session', async () => {
    for (let round = 0; round < ROUNDS; round++) {
      const schemaName = await emptySchema()

      const started = await Promise.allSettled(
        Array.from({ length: INSTANCES }, (_, index) => startInstance(schemaName, index)),
      )

      const failures = started
        .filter((r): r is PromiseRejectedResult => r.status === 'rejected')
        .map((r) => (r.reason as Error).message) // as: a rejected start carries an Error
      expect(failures, `round ${round}`).toEqual([])
      const logs = started.map((r) => (r.status === 'fulfilled' ? r.value.log : undefined))
      expect(logs, `round ${round}`).toEqual(Array.from({ length: INSTANCES }, (_, index) => [`instance-${index}`]))
    }
  }, 60_000)

})
