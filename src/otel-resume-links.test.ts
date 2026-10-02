import { describe, it, expect, beforeAll, afterAll, beforeEach } from 'vitest'
import { mkdtemp, rm } from 'node:fs/promises'
import { mkdtempSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { randomUUID } from 'node:crypto'
import { NodeTracerProvider } from '@opentelemetry/sdk-trace-node'
import { InMemorySpanExporter, SimpleSpanProcessor } from '@opentelemetry/sdk-trace-base'
import { createHarness, createAgent, field, type Observer, type SessionStore } from '@noetaris/harness'
import { InMemorySessionStore, LocalFileSessionStore } from '@noetaris/harness-store'
import { PostgresSessionStore } from '@noetaris/harness-store-postgres'
import { createOtelObserver } from '@noetaris/harness-otel'
import { PostgreSqlContainer, type StartedPostgreSqlContainer } from '@testcontainers/postgresql'
import { Pool } from 'pg'
import { spanFinder, expectLinkedTo, subAgent, callerAgent } from './otel-support.js'

// -----------------------------------------------------------------------
// OTel SDK setup — one provider for the file. register() installs the real
// AsyncLocalStorageContextManager, so context propagation is not simulated.
// -----------------------------------------------------------------------

const exporter = new InMemorySpanExporter()
const provider = new NodeTracerProvider({ spanProcessors: [new SimpleSpanProcessor(exporter)] })
const { spansNamed, parentOf, rootSpans } = spanFinder(exporter)
const newObserver = (): Observer => createOtelObserver(provider.getTracer('@noetaris/e2e'))

// -----------------------------------------------------------------------
// Postgres — a throwaway Testcontainers database, or PG_URL; without either the Postgres test skips.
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
// Stores and agents
// -----------------------------------------------------------------------

let tmpDir: string
const stores: Array<{ name: string; make: () => SessionStore }> = [
  { name: 'in-memory', make: () => new InMemorySessionStore() },
  // A fresh directory per store, so sessions never leak between tests.
  { name: 'local-file', make: () => new LocalFileSessionStore({ dir: mkdtempSync(join(tmpDir, 'store-')) }) },
]

/** `ask` interrupts (q1), then `finish` ends the run. */
function twoStep(store?: SessionStore) {
  const h = createHarness<Record<string, never>>()({ done: field<boolean>({ default: () => false }) })
  const withStore = store !== undefined ? h.store({ session: store }) : h
  return createAgent('two', withStore.loop((loop) => {
    loop.start()
      .step('ask', { run: async (_s, ctx) => { await ctx.interrupt('first?', 'q1'); return {} } })
      .step('finish', { run: async () => ({ done: true }), route: () => 'done' })
      .on('done').end()
  }), {})
}

/** `ask1` interrupts (q1), `ask2` interrupts (q2), then the run ends. */
function threeStep(store: SessionStore) {
  const h = createHarness<Record<string, never>>()({ done: field<boolean>({ default: () => false }) })
    .store({ session: store })
    .loop((loop) => {
      loop.start()
        .step('ask1', { run: async (_s, ctx) => { await ctx.interrupt('first?', 'q1'); return {} } })
        .step('ask2', { run: async (_s, ctx) => { await ctx.interrupt('second?', 'q2'); return {} }, route: () => 'done' })
        .on('done').end()
    })
  return createAgent('three', h, {})
}

/** One step that completes the run. */
function oneStep(store: SessionStore) {
  const h = createHarness<Record<string, never>>()({ done: field<boolean>({ default: () => false }) })
    .store({ session: store })
    .loop((loop) => {
      loop.start().step('go', { run: async () => ({ done: true }), route: () => 'done' }).on('done').end()
    })
  return createAgent('one', h, {})
}

/** A fork whose branch `a` interrupts (qa) while branch `b` ends, then `after` ends the run. */
function forkAgent(store: SessionStore) {
  const h = createHarness<Record<string, never>>()({ done: field<boolean>({ default: () => false }) })
    .store({ session: store })
    .loop((loop) => {
      loop.start()
        .fork('f')
        .branch('a', (b) => b.start().step('ask', { run: async (_s, ctx) => { await ctx.interrupt('?', 'qa'); return {} }, route: () => 'done' }).on('done').end())
        .branch('b', (b) => b.start().step('ok', { run: async () => ({}), route: () => 'done' }).on('done').end())
        .step('after', { run: async () => ({ done: true }), route: () => 'done' })
        .on('done').end()
    })
  return createAgent('forked', h, {})
}

describe('Span links between resumed and branched runs', () => {

  beforeAll(async () => {
    provider.register()
    tmpDir = await mkdtemp(join(tmpdir(), 'e2e-links-'))
  })

  afterAll(async () => {
    await provider.shutdown()
    await rm(tmpDir, { recursive: true, force: true })
    await container?.stop()
  })

  beforeEach(() => {
    exporter.reset()
  })

  describe('resumed runs', () => {

    it.each(stores)('agent.resume() links the resumed root to the interrupted root ($name)', async ({ make }) => {
      // arrange
      const agent = twoStep(make())
      const first = agent.run({}, { sessionId: 's1', observer: newObserver() })
      await first

      // act
      await agent.resume('yes', 's1', 'q1', { observer: newObserver() })

      // assert
      const [root0, root1] = rootSpans('two')
      expectLinkedTo(root1!, root0!, { type: 'resumed_from', runId: first.runId })
    })

    it.each(stores)('run.resume() with a store links the resumed root to the interrupted root ($name)', async ({ make }) => {
      // arrange
      const agent = twoStep(make())
      const first = agent.run({}, { sessionId: 's1', observer: newObserver() })
      await first

      // act
      await first.resume('yes', 'q1')

      // assert
      const [root0, root1] = rootSpans('two')
      expectLinkedTo(root1!, root0!, { type: 'resumed_from', runId: first.runId })
    })

    it('run.resume() without a store links the resumed root to the interrupted root', async () => {
      // arrange
      const agent = twoStep()
      const first = agent.run({}, { observer: newObserver() })
      await first

      // act
      await first.resume('yes', 'q1')

      // assert
      const [root0, root1] = rootSpans('two')
      expectLinkedTo(root1!, root0!, { type: 'resumed_from', runId: first.runId })
    })

    it.each(stores)('run() on a session paused by stop() links to the stopped run ($name)', async ({ make }) => {
      // arrange
      const agent = twoStep(make())
      const stopped = agent.run({}, { sessionId: 's1', observer: newObserver() })
      stopped.stop()
      expect((await stopped).signal).toBeNull()

      // act
      await agent.run({}, { sessionId: 's1', observer: newObserver() })

      // assert
      const [root0, root1] = rootSpans('two')
      expectLinkedTo(root1!, root0!, { type: 'resumed_from', runId: stopped.runId })
    })

    it.each(stores)('the third segment links to the second only ($name)', async ({ make }) => {
      // arrange
      const agent = threeStep(make())
      await agent.run({}, { sessionId: 's1', observer: newObserver() })
      const second = agent.resume('yes', 's1', 'q1', { observer: newObserver() })
      await second

      // act
      const third = await agent.resume('yes', 's1', 'q2', { observer: newObserver() })

      // assert
      expect(third.signal).toBe('done')
      const [, root1, root2] = rootSpans('three')
      expectLinkedTo(root2!, root1!, { type: 'resumed_from', runId: second.runId })
    })

    it('a fork paused and resumed links only the root span, carrying once per run', async () => {
      // arrange
      const agent = forkAgent(new InMemorySessionStore())
      const carries: string[] = []
      const counted = (): Observer => {
        const observer = newObserver()
        return { ...observer, carry: (ctx) => { carries.push(ctx.runId); return observer.carry!(ctx) } }
      }
      const first = agent.run({}, { sessionId: 's1', observer: counted() })
      expect((await first).signal).toBe('$interrupt')

      // act
      const resumed = agent.resume('yes', 's1', 'qa', { observer: counted() })
      expect((await resumed).signal).toBe('done')

      // assert
      const [root0, root1] = rootSpans('forked')
      expectLinkedTo(root1!, root0!, { type: 'resumed_from', runId: first.runId })
      const branches = [...spansNamed('harness.branch a'), ...spansNamed('harness.branch b')]
      expect(branches.length).toBeGreaterThan(0)
      for (const branch of branches) expect(branch.links).toHaveLength(0)
      expect(carries).toEqual([first.runId, resumed.runId])
    })
  })

  describe('sub agents', () => {

    it('a resumed sub agent links to its own earlier run and nests under the caller\'s current step', async () => {
      // arrange
      const observer = newObserver()
      const sub = subAgent()
      let subFirstRunId = ''
      const callerOne = callerAgent(async () => {
        const handle = sub.run({}, { sessionId: 'sub-s', observer })
        subFirstRunId = handle.runId
        await handle
      })
      const callerTwo = callerAgent(async () => { await sub.resume('yes', 'sub-s', 'q1', { observer }) })
      await callerOne.run({}, { observer })

      // act
      await callerTwo.run({}, { observer })

      // assert
      const [sub0, sub1] = rootSpans('sub')
      expectLinkedTo(sub1!, sub0!, { type: 'resumed_from', runId: subFirstRunId })
      const [, callerRoot1] = rootSpans('main')
      const callerStepTwo = spansNamed('harness.step work').find((s) => s.spanContext().traceId === callerRoot1!.spanContext().traceId)
      expect(parentOf(sub1!)).toBe(callerStepTwo)
    })
  })

  describe('branched sessions', () => {

    it.each(stores)('the first run of a branched session links to the source run ($name)', async ({ make }) => {
      // arrange
      const store = make()
      const agent = oneStep(store)
      const source = agent.run({}, { sessionId: 's1', observer: newObserver() })
      await source
      const branched = await store.branch!('one', 's1', source.runId)

      // act
      await agent.run({}, { sessionId: branched, observer: newObserver() })

      // assert
      const [root0, root1] = rootSpans('one')
      expectLinkedTo(root1!, root0!, { type: 'branched_from', sessionId: 's1', runId: source.runId })
    })

    it.skipIf(pgUrl === undefined)('the first run of a branched Postgres session runs and links to the source run', async () => {
      // arrange
      const pool = new Pool({ connectionString: pgUrl })
      try {
        const store = new PostgresSessionStore({ pool })
        await store.migrate()
        await pool.query('TRUNCATE session_runs, session_claims')
        const agent = oneStep(store)
        const source = agent.run({}, { sessionId: 's1', observer: newObserver() })
        await source
        const branched = await store.branch('one', 's1', source.runId)

        // act
        const outcome = await agent.run({}, { sessionId: branched, observer: newObserver() })

        // assert
        expect(outcome.signal).toBe('done')
        const roots = rootSpans('one')
        expect(roots, 'the branched session ran').toHaveLength(2)
        expectLinkedTo(roots[1]!, roots[0]!, { type: 'branched_from', sessionId: 's1', runId: source.runId })
        expect(spansNamed('harness.step go')).toHaveLength(2)
      } finally {
        await pool.end()
      }
    })
  })

  describe('new turns and requests', () => {

    it.each(stores)('a new turn on a completed session links to the previous run ($name)', async ({ make }) => {
      // arrange
      const agent = oneStep(make())
      const first = agent.run({}, { sessionId: 's1', observer: newObserver() })
      expect((await first).signal).toBe('done')

      // act
      const next = await agent.run({}, { sessionId: 's1', observer: newObserver() })

      // assert
      expect(next.signal).toBe('done')
      const [root0, root1] = rootSpans('one')
      expectLinkedTo(root1!, root0!, { type: 'continued_from', runId: first.runId })
    })

    it.skipIf(pgUrl === undefined)('a new turn on a completed Postgres session links to the previous run', async () => {
      // arrange
      const pool = new Pool({ connectionString: pgUrl })
      try {
        const store = new PostgresSessionStore({ pool })
        await store.migrate()
        const agent = oneStep(store)
        const sessionId = randomUUID()
        const first = agent.run({}, { sessionId, observer: newObserver() })
        await first

        // act
        await agent.run({}, { sessionId, observer: newObserver() })

        // assert
        const [root0, root1] = rootSpans('one')
        expectLinkedTo(root1!, root0!, { type: 'continued_from', runId: first.runId })
      } finally {
        await pool.end()
      }
    })

    it('every root span of a turn carries harness.request.id, the resumed one included', async () => {
      // arrange
      const agent = twoStep(new InMemorySessionStore())
      const first = await agent.run({}, { sessionId: 's1', requestId: 'r1', observer: newObserver() })
      expect(first.signal).toBe('$interrupt')

      // act
      const resumed = await agent.resume('yes', 's1', 'q1', { observer: newObserver() })

      // assert
      expect(resumed.signal).toBe('done')
      const roots = rootSpans('two')
      expect(roots).toHaveLength(2)
      for (const root of roots) expect(root.attributes['harness.request.id']).toBe('r1')
    })

    it('a fork puts harness.request.id on the root span only, not on its branch spans', async () => {
      // arrange
      const agent = forkAgent(new InMemorySessionStore())

      // act
      await agent.run({}, { sessionId: 's1', requestId: 'r1', observer: newObserver() })

      // assert
      const [root] = rootSpans('forked')
      expect(root!.attributes['harness.request.id']).toBe('r1')
      const branches = [...spansNamed('harness.branch a'), ...spansNamed('harness.branch b')]
      expect(branches).toHaveLength(2)
      for (const branch of branches) expect(branch.attributes).not.toHaveProperty('harness.request.id')
    })
  })
})

