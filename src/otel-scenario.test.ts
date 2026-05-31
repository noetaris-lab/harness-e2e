import { describe, it, expect, beforeAll, afterAll, beforeEach } from 'vitest'
import { NodeTracerProvider } from '@opentelemetry/sdk-trace-node'
import { InMemorySpanExporter, SimpleSpanProcessor } from '@opentelemetry/sdk-trace-base'
import type { ReadableSpan } from '@opentelemetry/sdk-trace-base'
import { createHarness, createAgent, field, required, composeObservers } from '@noetaris/harness'
import { InMemorySessionStore } from '@noetaris/harness-store'
import { createOtelObserver } from '@noetaris/harness-otel'
import { MockObserver } from '@noetaris/harness-testing'
import { MockClaude } from './mock-claude.js'

// -----------------------------------------------------------------------
// OTel SDK setup — created once for the entire suite
// -----------------------------------------------------------------------

type OtelCtx = { llm: MockClaude }

const exporter = new InMemorySpanExporter()
const provider = new NodeTracerProvider({ spanProcessors: [new SimpleSpanProcessor(exporter)] })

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
          return { done: true }
        },
        route: () => 'done',
      }).on('done').end()
    })
  return createAgent('e2e-otel-agent', h, { llm: mockClaude })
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
  // Group 1: Span count
  // -----------------------------------------------------------------------

  describe('Span count', () => {

    it('returns at least 3 finished spans after a complete agent run', async () => {
      // arrange
      const agent = makeAgent(mockClaude, store)

      // act
      await agent.run({}, { observer: otelObserver })

      // assert
      const spans = exporter.getFinishedSpans()
      expect(spans.length).toBeGreaterThanOrEqual(3)
    })

  })

  // -----------------------------------------------------------------------
  // Group 2: Span names
  // -----------------------------------------------------------------------

  describe('Span names', () => {

    let spans: ReadableSpan[]

    beforeEach(async () => {
      const agent = makeAgent(mockClaude, store)
      await agent.run({}, { observer: otelObserver })
      spans = exporter.getFinishedSpans()
    })

    it('produces exactly one root span named invoke_agent e2e-otel-agent', () => {
      // arrange
      // spans captured in group beforeEach

      // act
      const rootSpans = spans.filter(s => s.name.startsWith('invoke_agent'))

      // assert
      expect(rootSpans).toHaveLength(1)
      expect(rootSpans[0]!.name).toBe('invoke_agent e2e-otel-agent')
    })

    it('produces at least one step span including harness.step run', () => {
      // arrange
      // spans captured in group beforeEach

      // act
      const stepSpans = spans.filter(s => s.name.startsWith('harness.step'))

      // assert
      expect(stepSpans.length).toBeGreaterThanOrEqual(1)
      expect(stepSpans.some(s => s.name === 'harness.step run')).toBe(true)
    })

    it('produces exactly one inference span named chat mock', () => {
      // arrange
      // spans captured in group beforeEach

      // act
      const chatSpans = spans.filter(s => s.name.startsWith('chat'))

      // assert
      expect(chatSpans).toHaveLength(1)
      expect(chatSpans[0]!.name).toBe('chat mock')
    })

  })

  // -----------------------------------------------------------------------
  // Group 3: Span attributes
  // -----------------------------------------------------------------------

  describe('Span attributes', () => {

    it('root span carries gen_ai.agent.id and gen_ai.conversation.id', async () => {
      // arrange
      const agent = makeAgent(mockClaude, store)
      const handle = agent.run({}, { observer: otelObserver })
      const sessionId = handle.sessionId
      await handle

      // act
      const spans = exporter.getFinishedSpans()
      const rootSpan = spans.find(s => s.name === 'invoke_agent e2e-otel-agent')

      // assert
      expect(rootSpan).toBeDefined()
      expect(rootSpan!.attributes['gen_ai.agent.id']).toBe('e2e-otel-agent')
      expect(rootSpan!.attributes['gen_ai.conversation.id']).toBe(sessionId)
    })

    it('step span carries gen_ai.step.name equal to run', async () => {
      // arrange
      const agent = makeAgent(mockClaude, store)
      await agent.run({}, { observer: otelObserver })

      // act
      const spans = exporter.getFinishedSpans()
      const stepSpan = spans.find(s => s.name === 'harness.step run')

      // assert
      expect(stepSpan).toBeDefined()
      expect(stepSpan!.attributes['gen_ai.step.name']).toBe('run')
    })

    it('inference span carries gen_ai.request.model and gen_ai.provider.name', async () => {
      // arrange
      const agent = makeAgent(mockClaude, store)
      await agent.run({}, { observer: otelObserver })

      // act
      const spans = exporter.getFinishedSpans()
      const inferenceSpan = spans.find(s => s.name === 'chat mock')

      // assert
      expect(inferenceSpan).toBeDefined()
      expect(inferenceSpan!.attributes['gen_ai.request.model']).toBe('mock')
      expect(inferenceSpan!.attributes['gen_ai.provider.name']).toBe('mock')
    })

  })

  // -----------------------------------------------------------------------
  // Group 4: Span hierarchy and lifecycle
  // -----------------------------------------------------------------------

  describe('Span hierarchy and lifecycle', () => {

    it('step span is a child of root span and inference span is a child of step span', async () => {
      // arrange
      const agent = makeAgent(mockClaude, store)
      await agent.run({}, { observer: otelObserver })

      // act
      const spans = exporter.getFinishedSpans()
      const rootSpan = spans.find(s => s.name === 'invoke_agent e2e-otel-agent')
      const stepSpan = spans.find(s => s.name === 'harness.step run')
      const inferenceSpan = spans.find(s => s.name === 'chat mock')

      // assert
      expect(rootSpan).toBeDefined()
      expect(stepSpan).toBeDefined()
      expect(inferenceSpan).toBeDefined()
      expect(stepSpan!.parentSpanContext?.spanId).toBe(rootSpan!.spanContext().spanId)
      expect(inferenceSpan!.parentSpanContext?.spanId).toBe(stepSpan!.spanContext().spanId)
    })

    it('all finished spans have endTime[0] greater than 0', async () => {
      // arrange
      const agent = makeAgent(mockClaude, store)
      await agent.run({}, { observer: otelObserver })

      // act
      const spans = exporter.getFinishedSpans()

      // assert
      expect(spans.length).toBeGreaterThanOrEqual(3)
      spans.forEach(s => expect(s.endTime[0]).toBeGreaterThan(0))
    })

  })

  // -----------------------------------------------------------------------
  // Group 5: Observer lifecycle events
  // -----------------------------------------------------------------------

  describe('Observer lifecycle events', () => {

    let mockObserver: MockObserver
    let composedObserver: ReturnType<typeof composeObservers>

    beforeEach(() => {
      exporter.reset()
      mockClaude.enqueue({ text: 'ok', toolCalls: [], stopReason: 'end' })
      mockObserver = new MockObserver()
      composedObserver = composeObservers(otelObserver, mockObserver)
    })

    it('onRunStart fires exactly once during a complete run', async () => {
      // arrange
      const agent = makeAgent(mockClaude, store)

      // act
      await agent.run({}, { observer: composedObserver })

      // assert
      expect(mockObserver.calls.onRunStart).toHaveLength(1)
      expect(mockObserver.calls.onRunStart[0]!.ctx.sessionId).toEqual(expect.any(String))
    })

    it('onRunEnd fires exactly once during a complete run', async () => {
      // arrange
      const agent = makeAgent(mockClaude, store)

      // act
      await agent.run({}, { observer: composedObserver })

      // assert
      expect(mockObserver.calls.onRunEnd).toHaveLength(1)
      expect(mockObserver.calls.onRunEnd[0]!.event.signal).toEqual(expect.any(String))
    })

    it('onStepStart fires at least once during a complete run', async () => {
      // arrange
      const agent = makeAgent(mockClaude, store)

      // act
      await agent.run({}, { observer: composedObserver })

      // assert
      expect(mockObserver.calls.onStepStart.length).toBeGreaterThanOrEqual(1)
      expect(mockObserver.calls.onStepStart.some(c => c.ctx.stepName === 'run')).toBe(true)
    })

    it('onEvent fires at least once with an llm.response event', async () => {
      // arrange
      const agent = makeAgent(mockClaude, store)

      // act
      await agent.run({}, { observer: composedObserver })

      // assert
      expect(mockObserver.calls.onEvent.length).toBeGreaterThanOrEqual(1)
      const llmResponseCall = mockObserver.calls.onEvent.find(c => c.name === 'llm.response')
      expect(llmResponseCall).toBeDefined()
    })

  })

  // -----------------------------------------------------------------------
  // Group 6: Exporter isolation between tests
  // -----------------------------------------------------------------------

  describe('Exporter isolation between tests', () => {

    it('exporter starts empty at the beginning of each test after reset', () => {
      // arrange — beforeEach calls exporter.reset()

      // act
      const spansBefore = exporter.getFinishedSpans()

      // assert
      expect(spansBefore).toHaveLength(0)
    })

  })

})
