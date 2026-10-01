import { describe, it, expect, beforeAll, afterAll, beforeEach } from 'vitest'
import { NodeTracerProvider } from '@opentelemetry/sdk-trace-node'
import { InMemorySpanExporter, SimpleSpanProcessor } from '@opentelemetry/sdk-trace-base'
import { createHarness, createAgent, field, required, composeObservers } from '@noetaris/harness'
import { InMemorySessionStore } from '@noetaris/harness-store'
import { createOtelObserver } from '@noetaris/harness-otel'
import { MockObserver } from '@noetaris/harness-testing'
import { MockClaude } from './mock-claude.js'
import { spanFinder } from './otel-support.js'
import { runTool } from '@noetaris/harness-types'

// -----------------------------------------------------------------------
// OTel SDK setup — created once for the entire suite
// -----------------------------------------------------------------------

type OtelCtx = { llm: MockClaude }

const exporter = new InMemorySpanExporter()
const provider = new NodeTracerProvider({ spanProcessors: [new SimpleSpanProcessor(exporter)] })
const { spanNamed } = spanFinder(exporter)

// -----------------------------------------------------------------------
// Schema — stateless, reused across all it() blocks
// -----------------------------------------------------------------------

const schema = {
  done: field<boolean>({ default: () => false }),
}

// -----------------------------------------------------------------------
// makeAgent — creates a fresh single-step agent per test
// -----------------------------------------------------------------------

function makeAgent(mockClaude: MockClaude, store: InMemorySessionStore) {
  const h = createHarness<OtelCtx>()(schema)
    .provide('llm', required())
    .store({ session: store })
    .loop((loop) => {
      loop.start().step('run', {
        run: async (_state, ctx) => {
          await ctx.llm.invoke([])
          await runTool(ctx, { id: 't1', name: 'lookup', input: {} }, async () => 'found')
          return { done: true }
        },
        route: () => 'done',
      }).on('done').end()
    })
  return createAgent('e2e-otel-agent', h, { llm: mockClaude })
}

// -----------------------------------------------------------------------
// makeInterruptAgent — single-step agent that pauses on an interrupt,
// then completes on resume. Used to exercise interrupt/resume under otel.
// -----------------------------------------------------------------------

function makeInterruptAgent(mockClaude: MockClaude, store: InMemorySessionStore) {
  const h = createHarness<OtelCtx>()({ name: field<string | null>({ default: () => null }) })
    .provide('llm', required())
    .store({ session: store })
    .loop((loop) => {
      loop.start().step('ask', {
        run: async (_state, ctx) => {
          const answer = await ctx.interrupt({ prompt: 'What is your name?' }, 'name-prompt')
          return { name: answer as string } // as: ctx.interrupt() returns unknown; runtime value is the resume argument
        },
        route: () => 'done',
      }).on('done').end()
    })
  return createAgent('e2e-otel-interrupt-agent', h, { llm: mockClaude })
}

// -----------------------------------------------------------------------
// OTelScenario
// -----------------------------------------------------------------------

describe('OTelScenario', () => {

  let mockClaude: MockClaude
  let otelObserver: ReturnType<typeof createOtelObserver>
  let store: InMemorySessionStore

  beforeAll(() => {
    provider.register()
  })

  afterAll(async () => {
    await provider.shutdown()
  })

  beforeEach(() => {
    exporter.reset()
    mockClaude = new MockClaude({ text: 'ok', toolCalls: [], stopReason: 'end' })
    otelObserver = createOtelObserver(provider.getTracer('@noetaris/e2e'))
    store = new InMemorySessionStore()
  })

  // -----------------------------------------------------------------------
  // Group 1: Lifecycle spans of a complete run
  // -----------------------------------------------------------------------

  describe('Lifecycle spans', () => {

    it('exports exactly one root span and one step span', async () => {
      // arrange
      const agent = makeAgent(mockClaude, store)

      // act
      await agent.run({}, { observer: otelObserver })

      // assert
      expect(exporter.getFinishedSpans().map(s => s.name).sort()).toEqual(['harness.run e2e-otel-agent', 'harness.step run'])
    })

    it('puts the run identity on the root span', async () => {
      // arrange — a MockObserver alongside reports the run's own ids
      const agent = makeAgent(mockClaude, store)
      const recorder = new MockObserver()

      // act
      await agent.run({}, { observer: composeObservers([otelObserver, recorder]) })

      // assert
      const run = recorder.calls.onRunStart[0]!.ctx
      const root = spanNamed('harness.run e2e-otel-agent')
      expect(root.attributes['harness.agent.id']).toBe('e2e-otel-agent')
      expect(root.attributes['harness.session.id']).toBe(run.sessionId)
      expect(root.attributes['harness.run.id']).toBe(run.runId)
      expect(run.runId).not.toBe(run.sessionId)
      expect(root.attributes['harness.run.signal']).toBe('done')
    })

    it('names the step and records its outcome', async () => {
      // arrange
      const agent = makeAgent(mockClaude, store)

      // act
      await agent.run({}, { observer: otelObserver })

      // assert
      const step = spanNamed('harness.step run')
      expect(step.attributes['harness.step.name']).toBe('run')
      expect(step.attributes['harness.step.outcome']).toBe('ok')
    })

    it('writes no gen_ai attribute and no non-harness span for a run with an LLM call and a tool', async () => {
      // arrange
      const agent = makeAgent(mockClaude, store)

      // act
      await agent.run({}, { observer: otelObserver })

      // assert
      const spans = exporter.getFinishedSpans()
      expect(spans.filter(s => !s.name.startsWith('harness.')).map(s => s.name)).toEqual([])
      const keys = spans.flatMap(s => [...Object.keys(s.attributes), ...s.events.flatMap(e => Object.keys(e.attributes ?? {}))])
      expect(keys.filter(k => k.startsWith('gen_ai.'))).toEqual([])
    })

    it('records the LLM and tool events on the step span, in order', async () => {
      // arrange
      const agent = makeAgent(mockClaude, store)

      // act
      await agent.run({}, { observer: otelObserver })

      // assert
      expect(spanNamed('harness.step run').events.map(e => e.name)).toEqual(['llm.request', 'llm.response', 'tool.call', 'tool.result'])
    })

    it('nests the step under the root and ends every span', async () => {
      // arrange
      const agent = makeAgent(mockClaude, store)

      // act
      await agent.run({}, { observer: otelObserver })

      // assert
      const root = spanNamed('harness.run e2e-otel-agent')
      const step = spanNamed('harness.step run')
      expect(step.parentSpanContext?.spanId).toBe(root.spanContext().spanId)
      for (const span of exporter.getFinishedSpans()) expect(span.endTime[0]).toBeGreaterThan(0)
    })

  })

  // -----------------------------------------------------------------------
  // Group 2: Observer lifecycle events alongside the otel observer
  // -----------------------------------------------------------------------

  describe('Observer lifecycle events', () => {

    let mockObserver: MockObserver
    let composedObserver: ReturnType<typeof composeObservers>

    beforeEach(() => {
      mockObserver = new MockObserver()
      composedObserver = composeObservers([otelObserver, mockObserver])
    })

    it('fires onRunStart once, onRunEnd once, onStepStart for the step and an llm.response event', async () => {
      // arrange
      const agent = makeAgent(mockClaude, store)

      // act
      await agent.run({}, { observer: composedObserver })

      // assert
      expect(mockObserver.calls.onRunStart).toHaveLength(1)
      expect(mockObserver.calls.onRunEnd).toHaveLength(1)
      expect(mockObserver.calls.onRunEnd[0]!.event.signal).toBe('done')
      expect(mockObserver.calls.onStepStart.map(c => c.ctx.stepName)).toEqual(['run'])
      expect(mockObserver.calls.onEvent.map(c => c.name)).toContain('llm.response')
    })

  })

  // -----------------------------------------------------------------------
  // Group 3: Interrupt / resume under the otel observer
  //
  // A run paused on an interrupt (and later resumed) must still end every span it opened.
  // -----------------------------------------------------------------------

  describe('Interrupt / resume under otel', () => {

    it('an interrupted run ends its root and step spans', async () => {
      // arrange
      const agent = makeInterruptAgent(mockClaude, store)

      // act
      const result = await agent.run({ name: null }, { observer: otelObserver })

      // assert
      expect(result.signal).toBe('$interrupt')
      const spans = exporter.getFinishedSpans()
      const root = spans.filter(s => s.name === 'harness.run e2e-otel-interrupt-agent')
      const step = spans.filter(s => s.name === 'harness.step ask')
      expect(root).toHaveLength(1)
      expect(root[0]!.attributes['harness.run.signal']).toBe('$interrupt')
      expect(step).toHaveLength(1)
      expect(step[0]!.attributes['harness.step.outcome']).toBe('interrupt')
    })

    it('resuming with the same observer opens a fresh, ended root span', async () => {
      // arrange
      const agent = makeInterruptAgent(mockClaude, store)
      const turn1 = agent.run({ name: null }, { observer: otelObserver })
      await turn1

      // act
      const resumed = await agent.resume('Alice', turn1.sessionId, 'name-prompt', { observer: otelObserver })

      // assert
      expect(resumed.signal).toBe('done')
      const roots = exporter.getFinishedSpans().filter(s => s.name === 'harness.run e2e-otel-interrupt-agent')
      expect(roots).toHaveLength(2)
      expect(roots[0]!.spanContext().spanId).not.toBe(roots[1]!.spanContext().spanId)
      expect(roots.map(r => r.attributes['harness.run.signal'])).toEqual(['$interrupt', 'done'])
    })

  })

  // -----------------------------------------------------------------------
  // Group 4: Fork pauses and failures under otel
  //
  // A fork node's own step span must be ended and exported whether the fork
  // completes, pauses (interrupt or stop) or fails — otherwise its branch spans
  // point at a parent the backend never receives.
  // -----------------------------------------------------------------------

  describe('Fork pauses and failures under otel', () => {

    // A promise plus its resolver, so one branch can wait until its sibling has entered its step.
    function gate(): { reached: Promise<void>; open: () => void } {
      let open!: () => void
      const reached = new Promise<void>((resolve) => { open = resolve })
      return { reached, open }
    }

    // any: an untyped test loop — the fork branches write ad-hoc keys
    function makeForkAgent(credit: (b: any) => void, fraud: (b: any) => void) {
      const h = createHarness<Record<string, never>>()()
        .store({ session: store })
        .loop((l: any) => {
          l.start()
            .fork('review')
            .branch('credit', credit)
            .branch('fraud', fraud)
            .step('decide', { run: async () => ({}), route: () => 'done' })
            .on('done').end()
        })
      return createAgent('e2e-otel-fork-agent', h, {})
    }

    function forkSpans() {
      const spans = exporter.getFinishedSpans()
      const find = (name: string) => spans.find(s => s.name === name)
      return {
        root: find('harness.run e2e-otel-fork-agent'),
        fork: find('harness.step review'),
        credit: find('harness.branch credit'),
        fraud: find('harness.branch fraud'),
      }
    }

    function expectBranchesUnderFork(s: ReturnType<typeof forkSpans>): void {
      expect(s.root).toBeDefined()
      expect(s.fork).toBeDefined()
      expect(s.fork!.parentSpanContext?.spanId).toBe(s.root!.spanContext().spanId)
      expect(s.credit!.parentSpanContext?.spanId).toBe(s.fork!.spanContext().spanId)
      expect(s.fraud!.parentSpanContext?.spanId).toBe(s.fork!.spanContext().spanId)
    }

    it('a fork paused on an interrupt exports its fork step span, and each branch span\'s parent is that exported span', async () => {
      // arrange
      const agent = makeForkAgent(
        (b) => b.start().step('checkCredit', {
          run: async (_s: unknown, ctx: any) => ({ creditScore: await ctx.interrupt('score?', 'credit-q') }), // any: untyped ctx
          route: () => 'done',
        }).on('done').end(),
        (b) => b.start().step('checkFraud', { run: async () => ({ fraudFlag: false }), route: () => 'done' }).on('done').end(),
      )

      // act
      const result = await agent.run({}, { sessionId: 'fork-interrupt', observer: otelObserver })

      // assert
      expect(result.signal).toBe('$interrupt')
      const s = forkSpans()
      expectBranchesUnderFork(s)
      expect(s.fork!.attributes['harness.step.outcome']).toBe('interrupt')
    })

    it('a fork stopped mid-flight exports its fork step span with outcome stopped', async () => {
      // arrange
      const fraudEntered = gate()
      let handle!: ReturnType<ReturnType<typeof makeForkAgent>['run']>
      const agent = makeForkAgent(
        (b) => b.start()
          .step('checkCredit', { run: async () => { await fraudEntered.reached; handle.stop(); return { creditScore: 1 } } }).next('scoreCredit')
          .step('scoreCredit', { run: async () => ({}), route: () => 'done' }).on('done').end(),
        (b) => b.start().step('checkFraud', {
          run: async () => { fraudEntered.open(); return { fraudFlag: false } },
          route: () => 'done',
        }).on('done').end(),
      )

      // act
      handle = agent.run({}, { sessionId: 'fork-stop', observer: otelObserver })
      const result = await handle

      // assert
      expect(result.signal).toBeNull()
      const s = forkSpans()
      expectBranchesUnderFork(s)
      expect(s.fork!.attributes['harness.step.outcome']).toBe('stopped')
    })

    it('a failed fork exports its fork step span with ERROR status and outcome error', async () => {
      // arrange
      const agent = makeForkAgent(
        (b) => b.start().step('checkCredit', { run: async () => { throw new Error('credit down') } }).next('scoreCredit')
          .step('scoreCredit', { run: async () => ({}), route: () => 'done' }).on('done').end(),
        (b) => b.start().step('checkFraud', { run: async () => ({ fraudFlag: false }), route: () => 'done' }).on('done').end(),
      )

      // act
      const result = await agent.run({}, { sessionId: 'fork-fail', observer: otelObserver })

      // assert
      expect(result.signal).toBe('$error')
      const s = forkSpans()
      expectBranchesUnderFork(s)
      expect(s.fork!.status.code).toBe(2) // SpanStatusCode.ERROR
      expect(s.fork!.attributes['harness.step.outcome']).toBe('error')
      expect(s.fork!.attributes['error.type']).toBe('Error')
    })

    it('a route-only step exports its step span', async () => {
      // arrange
      const h = createHarness<Record<string, never>>()()
        .store({ session: store })
        .loop((l: any) => { // any: untyped test loop
          l.start()
            .step('decide', { route: () => 'go' }).on('go').to('work')
            .step('work', { run: async () => ({}), route: () => 'done' }).on('done').end()
        })
      const agent = createAgent('e2e-otel-route-only-agent', h, {})

      // act
      const result = await agent.run({}, { sessionId: 'route-only', observer: otelObserver })

      // assert
      expect(result.signal).toBe('done')
      const spans = exporter.getFinishedSpans()
      const root = spans.find(s => s.name === 'harness.run e2e-otel-route-only-agent')
      const decide = spans.find(s => s.name === 'harness.step decide')
      expect(decide).toBeDefined()
      expect(decide!.parentSpanContext?.spanId).toBe(root!.spanContext().spanId)
      expect(decide!.attributes['harness.step.outcome']).toBe('ok')
    })

  })

})
