import { readFileSync } from 'node:fs'
import { describe, it, expect, beforeAll, afterAll, beforeEach, vi } from 'vitest'
import { SpanStatusCode } from '@opentelemetry/api'
import { NodeTracerProvider } from '@opentelemetry/sdk-trace-node'
import { InMemorySpanExporter, SimpleSpanProcessor } from '@opentelemetry/sdk-trace-base'
import { MeterProvider, type MetricData } from '@opentelemetry/sdk-metrics'
import { Ajv } from 'ajv'
import { createHarness, createAgent, field, required, type Observer, type StepDef } from '@noetaris/harness'
import { createOtelObserver } from '@noetaris/harness-otel'
import { genai, type GenAIOptions } from '@noetaris/harness-otel-genai'
import { MockClaude } from '@noetaris/harness-anthropic'
import type { LLM, LLMResponse, Message } from '@noetaris/harness-types'
import { PullMetricReader, spanFinder } from './otel-support.js'

// -----------------------------------------------------------------------
// Call controls across packages: core's ctx.signal and run.stop(), the adapter mock's
// latency and abort handling, and the GenAI extension's cache, system and error records.
// -----------------------------------------------------------------------

const exporter = new InMemorySpanExporter()
const provider = new NodeTracerProvider({ spanProcessors: [new SimpleSpanProcessor(exporter)] })
const tracer = provider.getTracer('@noetaris/e2e')
const { spanNamed, parentOf } = spanFinder(exporter)

const answer = (usage: LLMResponse['usage'] = { inputTokens: 3, outputTokens: 2 }): LLMResponse =>
  ({ text: 'ok', toolCalls: [], stopReason: 'end', usage })

const MESSAGES: Message[] = [{ role: 'user', content: 'hi' }]

type StepCtx = Parameters<NonNullable<StepDef['run']>>[1] & { llm: LLM; signal: AbortSignal }

/** A one-step agent whose step runs `work(ctx)` with `llm` as `ctx.llm`. */
function stepAgent(llm: LLM, work: (ctx: StepCtx) => Promise<void>) {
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
  return createAgent('main', h, { llm })
}

const withGenai = (options?: GenAIOptions & { meterProvider?: MeterProvider }) =>
  createOtelObserver(tracer, {
    ...(options?.meterProvider !== undefined ? { meterProvider: options.meterProvider } : {}),
    extensions: [genai(options)],
  })

const pointsOf = (metrics: MetricData[], name: string) => metrics.find((m) => m.descriptor.name === name)?.dataPoints ?? []

const systemSchema = new Ajv({ strict: false }).compile(
  JSON.parse(readFileSync(new URL('../test/fixtures/semconv/gen-ai-system-instructions.json', import.meta.url), 'utf8')) as object,
)

describe('call controls across packages', () => {

  beforeAll(() => {
    provider.register()
  })

  afterAll(async () => {
    await provider.shutdown()
  })

  beforeEach(() => {
    exporter.reset()
  })

  describe('run.stop() and ctx.signal', () => {

    it('a step that forwards ctx.signal is cut by run.stop()', async () => {
      // arrange
      const llm = new MockClaude(answer(), { latencyMs: 60_000 })
      const agent = stepAgent(llm, async (ctx) => { await ctx.llm.invoke(MESSAGES, { signal: ctx.signal }) })

      // act
      const handle = agent.run({}, { observer: withGenai() })
      await vi.waitFor(() => expect(llm.lastOptions.signal).toBeDefined())
      handle.stop()
      const result = await handle

      // assert: a stop, not an error; only the model call itself reports the abort
      expect(result.signal).toBeNull()
      expect(result.state['$error']).toBeNull()
      expect(result.state['done']).toBe(false)
      expect(llm.lastOptions.signal?.aborted).toBe(true)
      const step = spanNamed('harness.step work')
      expect(step.attributes['harness.step.outcome']).toBe('stopped')
      expect(step.attributes['harness.step.next.kind']).toBe('pause')
      expect(step.status.code).not.toBe(SpanStatusCode.ERROR)
      const run = parentOf(step)!
      expect(run.attributes['harness.run.signal']).toBe('$stopped')
      expect(run.status.code).not.toBe(SpanStatusCode.ERROR)
      const chat = spanNamed('chat mock')
      expect(chat.status.code).toBe(SpanStatusCode.ERROR)
      expect(chat.attributes['error.type']).toBe('AbortError')
    })

    it('a step that does not forward ctx.signal finishes its call and stops at the step boundary', async () => {
      // arrange: a second step shows where the run stopped
      const llm = new MockClaude(answer(), { latencyMs: 500 })
      let calls = 0
      let nextRan = false
      const h = createHarness<{ llm: LLM }>()({ done: field<boolean>({ default: () => false }) })
        .provide('llm', required())
        .loop((loop) => {
          loop.start()
            .step('work', {
              run: async (_state, ctx) => {
                calls++
                await (ctx as StepCtx).llm.invoke(MESSAGES) // as: the loop builder types ctx from the harness; the step needs its llm slot
                return {}
              },
            }).next('after')
            .step('after', { run: async () => { nextRan = true; return { done: true } }, route: () => 'done' })
            .on('done').end()
        })
      const agent = createAgent('main', h, { llm })

      // act
      const handle = agent.run({}, {})
      await vi.waitFor(() => expect(llm.lastMessages).toBe(MESSAGES))
      handle.stop()
      const result = await handle

      // assert
      expect(result.signal).toBeNull()
      expect(result.state['$error']).toBeNull()
      expect(llm.lastOptions.signal).toBeUndefined()
      expect(calls).toBe(1)
      expect(nextRan).toBe(false)
    })

    it("a step's own timeout ends the run with TimeoutError on the chat span and the duration metric", async () => {
      // arrange
      const reader = new PullMetricReader()
      const meterProvider = new MeterProvider({ readers: [reader] })
      const llm = new MockClaude(answer(), { latencyMs: 60_000 })
      const agent = stepAgent(llm, async (ctx) => {
        await ctx.llm.invoke(MESSAGES, { signal: AbortSignal.any([ctx.signal, AbortSignal.timeout(20)]) })
      })

      // act
      const result = await agent.run({}, { observer: withGenai({ meterProvider }) })

      // assert
      expect(result.signal).toBe('$error')
      expect((result.state['$error'] as DOMException).name).toBe('TimeoutError') // as: the step rejected with the timeout's reason
      const chat = spanNamed('chat mock')
      expect(chat.status.code).toBe(SpanStatusCode.ERROR)
      expect(chat.attributes['error.type']).toBe('TimeoutError')
      const points = pointsOf(await reader.metrics(), 'gen_ai.client.operation.duration')
      expect(points).toHaveLength(1)
      expect(points[0]!.attributes['error.type']).toBe('TimeoutError')
    })
  })

  describe('GenAI records', () => {

    it('cache counts reach the chat span and the cache counters', async () => {
      // arrange
      const reader = new PullMetricReader()
      const meterProvider = new MeterProvider({ readers: [reader] })
      const llm = new MockClaude(answer({ inputTokens: 100, outputTokens: 5, cacheReadTokens: 60, cacheWriteTokens: 30 }))
      const agent = stepAgent(llm, async (ctx) => { await ctx.llm.invoke(MESSAGES) })

      // act
      await agent.run({}, { observer: withGenai({ meterProvider }) })

      // assert
      const chat = spanNamed('chat mock')
      expect(chat.attributes['gen_ai.usage.input_tokens']).toBe(100)
      expect(chat.attributes['gen_ai.usage.cache_read.input_tokens']).toBe(60)
      expect(chat.attributes['gen_ai.usage.cache_write.input_tokens']).toBe(30)
      const metrics = await reader.metrics()
      expect(pointsOf(metrics, 'gen_ai.client.inference.usage.cache_read.input_tokens').map((p) => p.value)).toEqual([60])
      expect(pointsOf(metrics, 'gen_ai.client.inference.usage.cache_write.input_tokens').map((p) => p.value)).toEqual([30])
    })

    it('system instructions reach the chat span only with captureInputs, in the schema shape', async () => {
      // arrange
      const llm = new MockClaude(answer(), { captureIO: true })
      const agent = stepAgent(llm, async (ctx) => {
        await ctx.llm.invoke(MESSAGES, { system: [{ type: 'text', text: 'Be brief.', cachePoint: true }] })
      })

      // act
      await agent.run({}, { observer: withGenai({ captureInputs: true }) })
      const captured = spanNamed('chat mock').attributes['gen_ai.system_instructions']
      exporter.reset()
      await agent.run({}, { observer: withGenai() })
      const uncaptured = spanNamed('chat mock').attributes['gen_ai.system_instructions']

      // assert
      expect(captured).toBe('[{"type":"text","content":"Be brief."}]')
      expect(systemSchema(JSON.parse(captured as string))).toBe(true)
      expect(uncaptured).toBeUndefined()
    })
  })

  describe('cache writes by TTL', () => {

    it('the TTL split reaches an observer unchanged through the run', async () => {
      // arrange
      const llm = new MockClaude(answer({ inputTokens: 100, outputTokens: 5, cacheWriteTokens: 30, cacheWriteTokensByTtl: { '5m': 10, '1h': 20 } }))
      const responses: unknown[] = []
      const observer: Observer = {
        onEvent: (_ctx, type, payload) => { if (type === 'llm.response') responses.push(payload) },
      }
      const agent = stepAgent(llm, async (ctx) => { await ctx.llm.invoke(MESSAGES) })

      // act
      await agent.run({}, { observer })

      // assert
      expect(responses).toHaveLength(1)
      expect((responses[0] as { tokens: unknown }).tokens).toEqual({ input: 100, output: 5, cacheWrite: 30, cacheWriteByTtl: { '5m': 10, '1h': 20 } })
    })

    it('the TTL split reaches the GenAI cache-write counter and chat span as one point per TTL', async () => {
      // arrange
      const reader = new PullMetricReader()
      const meterProvider = new MeterProvider({ readers: [reader] })
      const llm = new MockClaude(answer({ inputTokens: 100, outputTokens: 5, cacheWriteTokens: 30, cacheWriteTokensByTtl: { '5m': 10, '1h': 20 } }))
      const agent = stepAgent(llm, async (ctx) => { await ctx.llm.invoke(MESSAGES) })

      // act
      await agent.run({}, { observer: withGenai({ meterProvider }) })

      // assert
      const points = pointsOf(await reader.metrics(), 'gen_ai.client.inference.usage.cache_write.input_tokens')
      const byTtl = points.map((p) => [p.attributes['harness.cache.ttl'], p.value] as [unknown, number]).sort((a, b) => String(a[0]).localeCompare(String(b[0])))
      expect(byTtl).toEqual([['1h', 20], ['5m', 10]])
      expect(byTtl.reduce((sum, [, value]) => sum + value, 0)).toBe(30)
      const chat = spanNamed('chat mock')
      expect(chat.attributes['gen_ai.usage.cache_write.input_tokens']).toBe(30)
      expect(chat.attributes['harness.usage.cache_write.5m.input_tokens']).toBe(10)
      expect(chat.attributes['harness.usage.cache_write.1h.input_tokens']).toBe(20)
    })
  })
})
