import { describe, it, expect, beforeAll, afterAll, beforeEach, afterEach, vi } from 'vitest'
import { context, trace } from '@opentelemetry/api'
import { NodeTracerProvider } from '@opentelemetry/sdk-trace-node'
import { InMemorySpanExporter, SimpleSpanProcessor } from '@opentelemetry/sdk-trace-base'
import type { ReadableSpan } from '@opentelemetry/sdk-trace-base'
import { createHarness, createAgent, field, required, type StepDef } from '@noetaris/harness'
import { InMemorySessionStore } from '@noetaris/harness-store'
import { createOtelObserver, type OtelObserverOptions } from '@noetaris/harness-otel'
import { MockClaude } from '@noetaris/harness-anthropic'
import { Ollama } from '@noetaris/harness-ollama'
import { runTool } from '@noetaris/harness-types'

// -----------------------------------------------------------------------
// OTel SDK setup — one provider for the file. register() installs the real
// AsyncLocalStorageContextManager, so context propagation is not simulated.
// -----------------------------------------------------------------------

const exporter = new InMemorySpanExporter()
const provider = new NodeTracerProvider({ spanProcessors: [new SimpleSpanProcessor(exporter)] })

const RESPONSE = { text: 'the answer', toolCalls: [], stopReason: 'end' as const, usage: { inputTokens: 1, outputTokens: 1 } }

type StepCtx = Parameters<NonNullable<StepDef['run']>>[1]
type LlmCtx = { llm: MockClaude | Ollama }

// -----------------------------------------------------------------------
// Span helpers
// -----------------------------------------------------------------------

function spansNamed(name: string): ReadableSpan[] {
  return exporter.getFinishedSpans().filter((s) => s.name === name)
}

function spanNamed(name: string): ReadableSpan {
  const found = spansNamed(name)
  expect(found, `exactly one span named "${name}"`).toHaveLength(1)
  return found[0]!
}

const idOf = (span: ReadableSpan): string => span.spanContext().spanId

/** The exported span this span was started under. */
function parentOf(span: ReadableSpan): ReadableSpan | undefined {
  const parentId = span.parentSpanContext?.spanId
  return exporter.getFinishedSpans().find((s) => idOf(s) === parentId)
}

// -----------------------------------------------------------------------
// Agents
// -----------------------------------------------------------------------

/** A one-step agent that makes one LLM call. */
function subAgent(name: string, llm: MockClaude | Ollama = new MockClaude(RESPONSE)) {
  const h = createHarness<LlmCtx>()({ done: field<boolean>({ default: () => false }) })
    .provide('llm', required())
    .loop((loop) => {
      loop.start().step('run', {
        run: async (_state, ctx) => {
          await ctx.llm.invoke([{ role: 'user', content: 'hi' }])
          return { done: true }
        },
        route: () => 'done',
      }).on('done').end()
    })
  return createAgent(name, h, { llm })
}

/** A one-step agent whose step `work` runs `work(ctx)`. */
function callerAgent(name: string, work: (ctx: StepCtx) => Promise<void>) {
  const h = createHarness<Record<string, never>>()({ done: field<boolean>({ default: () => false }) })
    .store({ session: new InMemorySessionStore() })
    .loop((loop) => {
      loop.start().step('work', {
        run: async (_state, ctx) => {
          await work(ctx as StepCtx) // as: the loop builder types ctx from the harness; the step ctx type is what work needs
          return { done: true }
        },
        route: () => 'done',
      }).on('done').end()
    })
  return createAgent(name, h, {})
}

const newObserver = (options?: OtelObserverOptions) => createOtelObserver(provider.getTracer('@noetaris/e2e'), options)

describe('Active OTel context around step, tool and LLM execution', () => {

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
  // Sub agents started from user code nest under the span that is active there
  // -----------------------------------------------------------------------

  describe('sub agents', () => {

    it('two sub agents run in parallel from one step both nest under that step', async () => {
      // arrange
      const observer = newObserver()
      const subA = subAgent('sub-a')
      const subB = subAgent('sub-b')
      const caller = callerAgent('main', async () => {
        await Promise.all([subA.run({}, { observer }), subB.run({}, { observer })])
      })

      // act
      await caller.run({}, { observer })

      // assert
      const step = spanNamed('harness.step work')
      expect(parentOf(spanNamed('invoke_agent sub-a'))).toBe(step)
      expect(parentOf(spanNamed('invoke_agent sub-b'))).toBe(step)
      expect(parentOf(step)).toBe(spanNamed('invoke_agent main'))
      // each sub agent has its own step under its own root
      const subSteps = spansNamed('harness.step run')
      expect(subSteps.map((s) => parentOf(s)?.name).sort()).toEqual(['invoke_agent sub-a', 'invoke_agent sub-b'])
    })

    it('sub agents in separate fork branches each nest under their own branch step', async () => {
      // arrange
      const observer = newObserver()
      const subA = subAgent('sub-a')
      const subB = subAgent('sub-b')
      const h = createHarness<Record<string, never>>()({ done: field<boolean>({ default: () => false }) })
        .loop((loop) => {
          loop.start()
            .fork('f')
            .branch('a', (b) => b.start().step('sa', { run: async () => { await subA.run({}, { observer }); return {} }, route: () => 'done' }).on('done').end())
            .branch('b', (b) => b.start().step('sb', { run: async () => { await subB.run({}, { observer }); return {} }, route: () => 'done' }).on('done').end())
            .step('join', { run: async () => ({ done: true }), route: () => 'done' })
            .on('done').end()
        })
      const caller = createAgent('main', h, {})

      // act
      await caller.run({}, { observer })

      // assert
      const stepA = parentOf(spanNamed('invoke_agent sub-a'))
      const stepB = parentOf(spanNamed('invoke_agent sub-b'))
      expect(stepA?.name).toBe('harness.step sa')
      expect(stepB?.name).toBe('harness.step sb')
      expect(parentOf(stepA!)?.name).toBe('branch a')
      expect(parentOf(stepB!)?.name).toBe('branch b')
      expect(stepA).not.toBe(stepB)
    })

    it('a sub agent called through runTool nests under the tool span', async () => {
      // arrange
      const observer = newObserver()
      const sub = subAgent('sub')
      const caller = callerAgent('main', async (ctx) => {
        await runTool(ctx, { id: 't1', name: 'delegate', input: {} }, async () => sub.run({}, { observer }))
      })

      // act
      await caller.run({}, { observer })

      // assert
      const tool = spanNamed('execute_tool delegate')
      expect(parentOf(spanNamed('invoke_agent sub'))).toBe(tool)
      expect(parentOf(tool)).toBe(spanNamed('harness.step work'))
    })

    it('after a resume a sub agent nests under the resumed run\'s step span', async () => {
      // arrange
      const observer = newObserver()
      const sub = subAgent('sub')
      const caller = callerAgent('main', async (ctx) => {
        await ctx.interrupt('question', 'i1')
        await sub.run({}, { observer })
      })
      const paused = caller.run({}, { observer })
      await paused

      // act
      const resumed = paused.resume('yes', 'i1')
      await resumed

      // assert — two runs of the caller: the paused one and the resumed one
      const roots = spansNamed('invoke_agent main')
      const steps = spansNamed('harness.step work')
      expect(roots).toHaveLength(2)
      expect(steps).toHaveLength(2)
      const pausedStep = steps.find((s) => s.attributes['gen_ai.step.outcome'] === 'interrupt')!
      const resumedStep = steps.find((s) => s.attributes['gen_ai.step.outcome'] === 'ok')!
      expect(parentOf(spanNamed('invoke_agent sub'))).toBe(resumedStep)
      expect(parentOf(spanNamed('invoke_agent sub'))).not.toBe(pausedStep)
      expect(parentOf(resumedStep)).not.toBe(parentOf(pausedStep))
    })
  })

  // -----------------------------------------------------------------------
  // The provider request runs with the chat span active
  // -----------------------------------------------------------------------

  describe('adapter HTTP request', () => {

    it('runs with the chat span active, so an auto-instrumented call would nest under it', async () => {
      // arrange — a stubbed fetch records the active span at the moment the request is issued
      let activeAtRequest: string | undefined
      vi.stubGlobal('fetch', vi.fn(async () => {
        activeAtRequest = trace.getSpan(context.active())?.spanContext().spanId
        return {
          ok: true,
          json: async () => ({ model: 'llama3.2', message: { role: 'assistant', content: 'ok' }, done: true, done_reason: 'stop', prompt_eval_count: 1, eval_count: 1 }),
        }
      }))
      const observer = newObserver()
      const agent = subAgent('main', new Ollama('llama3.2'))

      // act
      await agent.run({}, { observer })

      // assert
      const chat = spanNamed('chat llama3.2')
      expect(activeAtRequest).toBe(idOf(chat))
      expect(activeAtRequest).not.toBe(idOf(spanNamed('harness.step run')))
    })
  })

  // -----------------------------------------------------------------------
  // A sub agent sharing the caller's observer does not disturb the caller's spans
  // -----------------------------------------------------------------------

  describe('shared observer', () => {

    async function runWithParallelSubAgents() {
      const observer = newObserver()
      const subA = subAgent('sub-a')
      const subB = subAgent('sub-b')
      let after: { spanId: string | undefined; recording: boolean | undefined } = { spanId: undefined, recording: undefined }
      const caller = callerAgent('main', async () => {
        await Promise.all([subA.run({}, { observer }), subB.run({}, { observer })])
        const active = trace.getSpan(context.active())
        after = { spanId: active?.spanContext().spanId, recording: active?.isRecording() }
      })
      await caller.run({}, { observer })
      return after
    }

    it('keeps the caller\'s step span active and recording after its sub agents return', async () => {
      // act
      const after = await runWithParallelSubAgents()

      // assert
      expect(after.spanId).toBe(idOf(spanNamed('harness.step work')))
      expect(after.recording).toBe(true)
    })

    it('exports the caller\'s spans once, after its sub agents\' spans', async () => {
      // act
      await runWithParallelSubAgents()

      // assert — SimpleSpanProcessor exports on end(), so export order is end order (span timestamps
      // are not comparable across spans at sub-millisecond precision in this SDK)
      const exported = exporter.getFinishedSpans().map(idOf)
      const root = spanNamed('invoke_agent main')
      const step = spanNamed('harness.step work')
      expect(step.attributes['gen_ai.step.outcome']).toBe('ok')
      for (const subRoot of [spanNamed('invoke_agent sub-a'), spanNamed('invoke_agent sub-b')]) {
        expect(exported.indexOf(idOf(subRoot))).toBeLessThan(exported.indexOf(idOf(step)))
        expect(exported.indexOf(idOf(subRoot))).toBeLessThan(exported.indexOf(idOf(root)))
      }
    })
  })

  // -----------------------------------------------------------------------
  // Content reaches the chat span only when the adapter and the observer both allow it
  // -----------------------------------------------------------------------

  describe('content capture gates', () => {

    const cases = [
      { name: 'adapter captureIO on and both observer flags on', adapter: true, inputs: true, outputs: true, prompt: true, completion: true },
      { name: 'adapter captureIO on and observer flags off', adapter: true, inputs: false, outputs: false, prompt: false, completion: false },
      { name: 'adapter captureIO off and observer flags on', adapter: false, inputs: true, outputs: true, prompt: false, completion: false },
      { name: 'adapter captureIO off and observer flags off', adapter: false, inputs: false, outputs: false, prompt: false, completion: false },
      { name: 'adapter captureIO on and only captureInputs on', adapter: true, inputs: true, outputs: false, prompt: true, completion: false },
    ]

    it.each(cases)('$name', async ({ adapter, inputs, outputs, prompt, completion }) => {
      // arrange
      const observer = newObserver({ captureInputs: inputs, captureOutputs: outputs })
      const agent = subAgent('main', new MockClaude(RESPONSE, { captureIO: adapter }))

      // act
      await agent.run({}, { observer })

      // assert
      const chat = spanNamed('chat mock')
      const promptEvent = chat.events.find((e) => e.name === 'gen_ai.content.prompt')
      const completionEvent = chat.events.find((e) => e.name === 'gen_ai.content.completion')
      expect(promptEvent !== undefined).toBe(prompt)
      expect(completionEvent !== undefined).toBe(completion)
      if (promptEvent) expect(String(promptEvent.attributes?.['gen_ai.prompt'])).toContain('hi')
      if (completionEvent) expect(String(completionEvent.attributes?.['gen_ai.completion'])).toContain('the answer')
    })
  })
})
