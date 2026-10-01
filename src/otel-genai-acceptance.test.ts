import { readFileSync } from 'node:fs'
import { describe, it, expect, beforeAll, afterAll, beforeEach, afterEach, vi } from 'vitest'
import { SpanKind, SpanStatusCode, type Attributes } from '@opentelemetry/api'
import { NodeTracerProvider } from '@opentelemetry/sdk-trace-node'
import { InMemorySpanExporter, SimpleSpanProcessor, SamplingDecision, type Sampler } from '@opentelemetry/sdk-trace-base'
import { MeterProvider, DataPointType, type MetricData } from '@opentelemetry/sdk-metrics'
import { Ajv } from 'ajv'
import { createHarness, createAgent, field, required, type StepDef } from '@noetaris/harness'
import { createOtelObserver, type OtelExtension } from '@noetaris/harness-otel'
import { genai, type GenAIOptions } from '@noetaris/harness-otel-genai'
import { MockClaude } from '@noetaris/harness-anthropic'
import { Ollama } from '@noetaris/harness-ollama'
import { runTool, type LLM, type Message, type Tool } from '@noetaris/harness-types'
import { PullMetricReader, spanFinder } from './otel-support.js'

// -----------------------------------------------------------------------
// Real SDK, registered: AsyncLocalStorageContextManager propagates context.
// -----------------------------------------------------------------------

const exporter = new InMemorySpanExporter()
const provider = new NodeTracerProvider({ spanProcessors: [new SimpleSpanProcessor(exporter)] })
const tracer = provider.getTracer('@noetaris/e2e')
const { spansNamed, spanNamed, parentOf } = spanFinder(exporter)

const RESPONSE = { text: 'the answer', toolCalls: [], stopReason: 'end' as const, usage: { inputTokens: 3, outputTokens: 2 } }
const OLLAMA_OK = { model: 'llama3.2', message: { role: 'assistant', content: 'ok' }, done: true, done_reason: 'stop', prompt_eval_count: 5, eval_count: 2 }

type StepCtx = Parameters<NonNullable<StepDef['run']>>[1] & { llm: LLM }

/** A one-step agent named `name` whose step `work` runs `work(ctx)` with `llm` as `ctx.llm`. */
function stepAgent(name: string, llm: LLM, work: (ctx: StepCtx) => Promise<void>) {
  const h = createHarness<{ llm: LLM }>()({ done: field<boolean>({ default: () => false }) })
    .provide('llm', required())
    .loop((loop) => {
      loop.start().step('work', {
        run: async (_state, ctx) => {
          await work(ctx as StepCtx) // as: the loop builder types ctx from the harness; the step needs its full ctx
          return { done: true }
        },
        route: () => 'done',
      }).on('done').end()
    })
  return createAgent(name, h, { llm })
}

const ask = (ctx: StepCtx, messages: Message[] = [{ role: 'user', content: 'hi' }], tools?: Tool[]) =>
  ctx.llm.invoke(messages, tools === undefined ? undefined : { tools })
const lookup = (ctx: StepCtx, fn: () => Promise<unknown> = async () => 'found') =>
  runTool(ctx, { id: 't1', name: 'lookup', input: { q: 'x' } }, fn)

const withGenai = (options?: GenAIOptions & { meterProvider?: MeterProvider; tracer?: typeof tracer }) =>
  createOtelObserver(options?.tracer ?? tracer, {
    ...(options?.meterProvider !== undefined ? { meterProvider: options.meterProvider } : {}),
    extensions: [genai(options)],
  })

const pointsOf = (metrics: MetricData[], name: string) => metrics.find((m) => m.descriptor.name === name)?.dataPoints ?? []

describe('GenAI extension acceptance', () => {

  beforeAll(() => {
    provider.register()
  })

  afterAll(async () => {
    await provider.shutdown()
  })

  beforeEach(() => {
    exporter.reset()
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  // -----------------------------------------------------------------------
  // Span shape and nesting
  // -----------------------------------------------------------------------

  describe('spans', () => {

    it('names the root invoke_agent with the agent and conversation', async () => {
      // arrange
      const agent = stepAgent('main', new MockClaude(RESPONSE), async (ctx) => { await ask(ctx) })
      const handle = agent.run({}, { observer: withGenai() })

      // act
      await handle

      // assert
      const root = spanNamed('invoke_agent main')
      expect(root.attributes).toMatchObject({
        'gen_ai.operation.name': 'invoke_agent',
        'gen_ai.agent.name': 'main',
        'gen_ai.conversation.id': handle.sessionId,
        'harness.agent.id': 'main',
      })
      expect(root.attributes['harness.run.id']).toEqual(expect.any(String))
    })

    it('opens chat as a CLIENT span under the step, with the sampling attributes at creation', async () => {
      // arrange — a second provider whose sampler records what it is asked at span start
      const seen = new Map<string, Attributes>()
      const sampler: Sampler = {
        shouldSample: (_ctx, _traceId, name, _kind, attributes) => {
          seen.set(name, { ...attributes })
          return { decision: SamplingDecision.RECORD_AND_SAMPLED }
        },
        toString: () => 'recording sampler',
      }
      const sampledExporter = new InMemorySpanExporter()
      const sampledProvider = new NodeTracerProvider({ sampler, spanProcessors: [new SimpleSpanProcessor(sampledExporter)] })
      const sampled = spanFinder(sampledExporter)
      const agent = stepAgent('main', new MockClaude(RESPONSE), async (ctx) => {
        await ask(ctx)
        await lookup(ctx)
      })

      // act
      await agent.run({}, { observer: withGenai({ tracer: sampledProvider.getTracer('@noetaris/e2e') }) })

      // assert
      const chat = sampled.spanNamed('chat mock')
      expect(chat.kind).toBe(SpanKind.CLIENT)
      expect(sampled.parentOf(chat)).toBe(sampled.spanNamed('harness.step work'))
      expect(seen.get('chat mock')).toMatchObject({ 'gen_ai.operation.name': 'chat', 'gen_ai.provider.name': 'mock', 'gen_ai.request.model': 'mock' })
      expect(seen.get('execute_tool lookup')).toMatchObject({ 'gen_ai.operation.name': 'execute_tool', 'gen_ai.tool.name': 'lookup', 'gen_ai.agent.name': 'main' })
      await sampledProvider.shutdown()
    })

    it('nests an LLM call made inside a tool under that tool, and the tool under the step', async () => {
      // arrange
      const agent = stepAgent('main', new MockClaude(RESPONSE), async (ctx) => { await lookup(ctx, () => ask(ctx)) })

      // act
      await agent.run({}, { observer: withGenai() })

      // assert
      const tool = spanNamed('execute_tool lookup')
      expect(parentOf(spanNamed('chat mock'))).toBe(tool)
      expect(parentOf(tool)).toBe(spanNamed('harness.step work'))
    })

    it('nests the chat spans of two concurrent fork branches sharing one adapter under their own branch steps', async () => {
      // arrange — fetch is a two-party barrier: both requests must be open before either answers
      let arrived = 0
      let maxOpen = 0
      let open = 0
      let release!: () => void
      const bothArrived = new Promise<void>((resolve) => { release = resolve })
      vi.stubGlobal('fetch', vi.fn(async () => {
        arrived++
        open++
        maxOpen = Math.max(maxOpen, open)
        if (arrived === 2) release()
        await Promise.race([bothArrived, new Promise((_, reject) => setTimeout(() => reject(new Error('second request never arrived')), 1000))])
        open--
        return { ok: true, json: async () => OLLAMA_OK }
      }))
      const llm = new Ollama('llama3.2')
      const h = createHarness<{ llm: LLM }>()({ done: field<boolean>({ default: () => false }) })
        .provide('llm', required())
        .loop((loop) => {
          loop.start()
            .fork('review')
            .branch('a', (b) => b.start().step('ca', { run: async (_s, ctx) => { await ctx.llm.invoke([]); return {} }, route: () => 'done' }).on('done').end())
            .branch('b', (b) => b.start().step('cb', { run: async (_s, ctx) => { await ctx.llm.invoke([]); return {} }, route: () => 'done' }).on('done').end())
            .step('decide', { run: async () => ({ done: true }), route: () => 'done' })
            .on('done').end()
        })

      // act
      await createAgent('main', h, { llm }).run({}, { observer: withGenai() })

      // assert
      expect(maxOpen).toBe(2)
      const chats = spansNamed('chat llama3.2')
      expect(chats).toHaveLength(2)
      expect(chats.map((c) => parentOf(c)?.name).sort()).toEqual(['harness.step ca', 'harness.step cb'])
      for (const chat of chats) expect(chat.attributes['gen_ai.usage.input_tokens']).toBe(5)
    })
  })

  // -----------------------------------------------------------------------
  // Errors
  // -----------------------------------------------------------------------

  describe('errors', () => {

    it('ends a failing provider call with ERROR, error.type and an error duration point', async () => {
      // arrange
      vi.stubGlobal('fetch', vi.fn(async () => ({ ok: false, status: 500, text: async () => 'boom' })))
      const reader = new PullMetricReader()
      const meterProvider = new MeterProvider({ readers: [reader] })
      const agent = stepAgent('main', new Ollama('llama3.2'), async (ctx) => { await ask(ctx) })

      // act
      const result = await agent.run({}, { observer: withGenai({ meterProvider }) })

      // assert
      expect(result.signal).toBe('$error')
      const chat = spanNamed('chat llama3.2')
      expect(chat.status.code).toBe(SpanStatusCode.ERROR)
      expect(chat.attributes['error.type']).toBe('OllamaApiError')
      const points = pointsOf(await reader.metrics(), 'gen_ai.client.operation.duration')
      expect(points).toHaveLength(1)
      expect(points[0]!.attributes['error.type']).toBe('OllamaApiError')
    })

    it.each([
      ['a step that throws, with no onError (the run resolves paused)', 'throw', 'TypeError'],
      ['a route that returns an unknown signal (the run rejects)', 'unknown-signal', 'UnknownSignalError'],
    ] as const)('marks the root ERROR with error.type for %s', async (_name, path, errorType) => {
      // arrange
      const h = createHarness<Record<string, never>>()({ done: field<boolean>({ default: () => false }) })
        .loop((loop) => {
          loop.start().step('work', {
            run: async () => { if (path === 'throw') throw new TypeError('t'); return {} },
            route: () => (path === 'throw' ? 'done' : 'nope'),
          }).on('done').end()
        })
      const agent = createAgent('main', h, {})

      // act
      const outcome = await agent.run({}, { observer: withGenai() }).then((r) => r.signal, (e: unknown) => e)

      // assert
      if (path === 'throw') expect(outcome).toBe('$error')
      else expect((outcome as Error).constructor.name).toBe('UnknownSignalError') // as: the run rejected with the loop's error
      const root = spanNamed('invoke_agent main')
      expect(root.status.code).toBe(SpanStatusCode.ERROR)
      expect(root.attributes['error.type']).toBe(errorType)
    })

    it('keeps the run and its root span when an extension throws, reporting to onObserverError', async () => {
      // arrange
      const onEventFailure = new Error('onEvent failed')
      const onRunEndFailure = new Error('onRunEnd failed')
      const throwing: OtelExtension = () => ({
        name: 'throwing',
        claims: ['custom.ping'],
        createState: () => ({}),
        onEvent: () => { throw onEventFailure },
        onRunEnd: () => { throw onRunEndFailure },
      })
      const onObserverError = vi.fn()
      const agent = stepAgent('main', new MockClaude(RESPONSE), async (ctx) => { ctx.emit('custom.ping', {}) })

      // act
      const result = await agent.run({}, { observer: createOtelObserver(tracer, { extensions: [throwing] }), onObserverError })

      // assert
      expect(result.signal).toBe('done')
      expect(spanNamed('harness.run main').endTime[0]).toBeGreaterThan(0)
      expect(onObserverError).toHaveBeenCalledWith(onEventFailure, { hookName: 'onEvent' })
      expect(onObserverError).toHaveBeenCalledWith(onRunEndFailure, { hookName: 'onRunEnd' })
    })
  })

  // -----------------------------------------------------------------------
  // Content capture against the semantic-convention schemas
  // -----------------------------------------------------------------------

  describe('captured content', () => {

    const ajv = new Ajv({ strict: false })
    const schema = (name: string) => ajv.compile(JSON.parse(readFileSync(new URL(`../test/fixtures/semconv/${name}.json`, import.meta.url), 'utf8')) as object)
    const validInput = schema('gen-ai-input-messages')
    const validOutput = schema('gen-ai-output-messages')
    const validTools = schema('gen-ai-tool-definitions')
    const IMAGE = 'iVBORw0KGgoAAAAN'
    const conversation: Message[] = [
      { role: 'user', content: [{ type: 'text', text: 'What is in this picture?' }, { type: 'image', data: IMAGE, mediaType: 'image/png' }] },
      { role: 'assistant', content: 'Let me look.', toolCalls: [{ id: 'tc1', name: 'lookup', input: { q: 'picture' } }] },
      { role: 'tool', toolCallId: 'tc1', content: 'a cat on a mat' },
    ]
    const tools: Tool[] = [{ name: 'lookup', description: 'Look something up', inputSchema: { type: 'object', properties: { q: { type: 'string' } } } }]
    const answer = { text: 'A cat.', toolCalls: [{ id: 'tc2', name: 'lookup', input: { q: 'cat' } }], stopReason: 'tool_use' as const, usage: { inputTokens: 1, outputTokens: 1 } }

    async function capture(maxContentLength?: number) {
      const agent = stepAgent('main', new MockClaude(answer, { captureIO: true }), async (ctx) => { await ask(ctx, conversation, tools) })
      await agent.run({}, { observer: withGenai({ captureInputs: true, captureOutputs: true, captureToolIO: true, ...(maxContentLength !== undefined ? { maxContentLength } : {}) }) })
      const chat = spanNamed('chat mock')
      const parse = (key: string): unknown => JSON.parse(String(chat.attributes[key]))
      return { input: parse('gen_ai.input.messages'), output: parse('gen_ai.output.messages'), tools: parse('gen_ai.tool.definitions') }
    }

    it('records inputs, outputs and tool definitions that validate against the schemas', async () => {
      // act
      const captured = await capture()

      // assert
      expect(validInput(captured.input), JSON.stringify(validInput.errors)).toBe(true)
      expect(validOutput(captured.output), JSON.stringify(validOutput.errors)).toBe(true)
      expect(validTools(captured.tools), JSON.stringify(validTools.errors)).toBe(true)
      expect(captured.input).toHaveLength(3)
    })

    it('still validates after every string is cut to a small maxContentLength', async () => {
      // act
      const captured = await capture(4)

      // assert
      expect(validInput(captured.input), JSON.stringify(validInput.errors)).toBe(true)
      expect(validOutput(captured.output), JSON.stringify(validOutput.errors)).toBe(true)
      expect(validTools(captured.tools), JSON.stringify(validTools.errors)).toBe(true)
      const [first] = captured.input as Array<{ parts: Array<{ type: string; content: string }> }>
      expect(first!.parts).toEqual([{ type: 'text', content: 'What…' }, { type: 'blob', modality: 'image', mime_type: 'image/png', content: '…' }])
    })
  })

  // -----------------------------------------------------------------------
  // Metrics
  // -----------------------------------------------------------------------

  describe('metrics', () => {

    const DURATION_S = [0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56, 5.12, 10.24, 20.48, 40.96, 81.92]
    const AGENT_S = [0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8, 25.6, 51.2, 102.4, 204.8, 409.6]
    const CALLS = [1, 2, 4, 8, 16, 32, 64, 128]
    const TOKENS = [1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216, 67108864]
    const CHAT = ['gen_ai.operation.name', 'gen_ai.provider.name', 'gen_ai.request.model']

    it.each([
      ['gen_ai.client.operation.duration', 's', CHAT, DURATION_S],
      ['gen_ai.client.inference.usage.input_tokens', '{token}', [...CHAT, 'gen_ai.token.modality'], undefined],
      ['gen_ai.client.inference.usage.output_tokens', '{token}', [...CHAT, 'gen_ai.token.modality'], undefined],
      ['gen_ai.client.inference.operation.input_tokens', '{token}', CHAT, TOKENS],
      ['gen_ai.client.inference.operation.output_tokens', '{token}', CHAT, TOKENS],
      ['gen_ai.invoke_agent.duration', 's', ['gen_ai.agent.name'], AGENT_S],
      ['gen_ai.execute_tool.duration', 's', ['gen_ai.tool.name', 'gen_ai.agent.name'], DURATION_S],
      ['gen_ai.invoke_agent.inference_calls', '{inference_call}', ['gen_ai.agent.name'], CALLS],
      ['gen_ai.invoke_agent.tool_calls', '{tool_call}', ['gen_ai.agent.name'], CALLS],
      ['harness.run.duration', 's', ['harness.agent.id', 'harness.run.signal'], null],
    ] as const)('exports %s in %s with its attributes and buckets', async (name, unit, keys, buckets) => {
      // arrange
      const reader = new PullMetricReader()
      const meterProvider = new MeterProvider({ readers: [reader] })
      const agent = stepAgent('main', new MockClaude(RESPONSE), async (ctx) => {
        await ask(ctx)
        await lookup(ctx)
      })

      // act
      await agent.run({}, { observer: withGenai({ meterProvider }) })

      // assert
      const metric = (await reader.metrics()).find((m) => m.descriptor.name === name)
      expect(metric, name).toBeDefined()
      expect(metric!.descriptor.unit).toBe(unit)
      expect(metric!.dataPoints).toHaveLength(1)
      const point = metric!.dataPoints[0]!
      expect(Object.keys(point.attributes).sort()).toEqual([...keys].sort())
      if (buckets === undefined) expect(metric!.dataPointType).toBe(DataPointType.SUM)
      else expect(metric!.dataPointType).toBe(DataPointType.HISTOGRAM)
      if (buckets !== undefined && buckets !== null) {
        expect((point.value as { buckets: { boundaries: number[] } }).buckets.boundaries).toEqual(buckets) // as: a histogram point's value
      }
    })

    it('records into each observer\'s own meter when one genai value is shared', async () => {
      // arrange
      const shared = genai()
      const readerA = new PullMetricReader()
      const readerB = new PullMetricReader()
      const observerA = createOtelObserver(tracer, { meterProvider: new MeterProvider({ readers: [readerA] }), extensions: [shared] })
      const observerB = createOtelObserver(tracer, { meterProvider: new MeterProvider({ readers: [readerB] }), extensions: [shared] })
      const agent = stepAgent('main', new MockClaude(RESPONSE), async (ctx) => { await ask(ctx) })
      const usage = async (reader: PullMetricReader) =>
        pointsOf(await reader.metrics(), 'gen_ai.client.inference.usage.input_tokens').map((p) => p.value)

      // act / assert
      await agent.run({}, { observer: observerA })
      expect(await usage(readerA)).toEqual([0])
      expect(await usage(readerB)).toEqual([])

      await agent.run({}, { observer: observerB })
      expect(await usage(readerB)).toEqual([0])
      expect(pointsOf(await readerA.metrics(), 'gen_ai.invoke_agent.duration').map((p) => (p.value as { count: number }).count)).toEqual([1]) // as: a histogram point's value
    })
  })
})
