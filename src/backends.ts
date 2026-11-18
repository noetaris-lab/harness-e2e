import { inject } from 'vitest'
import { randomUUID } from 'node:crypto'
import { Pool } from 'pg'

// The servers are started once per run (see global-setup.ts). A test file gets a Postgres database of
// its own, so files that run at the same moment never share a table.

const created: { server: string; database: string }[] = []

/** A fresh, empty database for this test file; `undefined` when the run has no Postgres. */
export async function openPostgres(): Promise<string | undefined> {
  const server = inject('pgServerUrl')
  if (server === undefined) return undefined
  const database = `e2e_${randomUUID().replaceAll('-', '')}`
  const admin = new Pool({ connectionString: server, max: 1 })
  try {
    // Files start together; a CREATE DATABASE can lose against another one copying the template.
    for (let attempt = 0; ; attempt++) {
      try {
        await admin.query(`CREATE DATABASE ${database}`)
        break
      } catch (error) {
        if (attempt === 4) throw error
        await new Promise((resolve) => setTimeout(resolve, 100 * (attempt + 1)))
      }
    }
  } finally {
    await admin.end()
  }
  created.push({ server, database })
  const url = new URL(server)
  url.pathname = `/${database}`
  return url.toString()
}

/** The Redis server of the run; `undefined` when the run has no Redis. Tests use session ids of their own. */
export function openRedis(): string | undefined {
  return inject('redisUrl')
}

/** Drops the databases this file opened. Call it in `afterAll`, after the pools are closed. */
export async function closeBackends(): Promise<void> {
  for (const { server, database } of created.splice(0)) {
    const admin = new Pool({ connectionString: server, max: 1 })
    try {
      await admin.query(`DROP DATABASE IF EXISTS ${database} WITH (FORCE)`)
    } finally {
      await admin.end()
    }
  }
}
