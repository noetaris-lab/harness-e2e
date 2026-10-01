import { describe, it, expect, beforeAll, afterAll, beforeEach } from 'vitest'
import { context, trace } from '@opentelemetry/api'
import { NodeTracerProvider } from '@opentelemetry/sdk-trace-node'
import { InMemorySpanExporter, SimpleSpanProcessor } from '@opentelemetry/sdk-trace-base'
import { createHarness, createAgent, field, required } from '@noetaris/harness'
import { createOtelObserver } from '@noetaris/harness-otel'
import { genai } from '@noetaris/harness-otel-genai'
import { MockClaude } from '@noetaris/harness-anthropic'
import { runTool, type LLM } from '@noetaris/harness-types'
import { spanFinder } from './otel-support.js'

// -----------------------------------------------------------------------
// No context manager: the provider is never registered and any global one is disabled, so
// context.active() is always ROOT_CONTEXT and nesting can only come from the observer itself.
// -----------------------------------------------------------------------

const exporter = new InMemorySpanExporter()
const provider = new NodeTracerProvider({ spanProcessors: [new SimpleSpanProcessor(exporter)] })
const { spansNamed, spanNamed, parentOf } = spanFinder(exporter)

const RESPONSE = { text: 'the answer', toolCalls: [], stopReason: 'end' as const, usage: { inputTokens: 1, outputTokens: 1 } }

/** A one-step agent that calls the LLM, then calls it again from inside a tool. */
function agentWithToolCall(seen: { ambient: boolean[] }) {
  const h = createHarness<{ llm: LLM }>()({ done: field<boolean>({ default: () => false }) })
    .provide('llm', required())
    .loop((loop) => {
      loop.start().step('work', {
        run: async (_state, ctx) => {
          seen.ambient.push(trace.getSpan(context.active()) !== undefined)
          await ctx.llm.invoke([{ role: 'user', content: 'hi' }])
          await runTool(ctx, { id: 't1', name: 'lookup', input: {} }, () => ctx.llm.invoke([{ role: 'user', content: 'more' }]))
          return { done: true }
        },
        route: () => 'done',
      }).on('done').end()
    })
  return createAgent('main', h, { llm: new MockClaude(RESPONSE) })
}

const newObserver = () => createOtelObserver(provider.getTracer('@noetaris/e2e'), { extensions: [genai()] })

describe('GenAI spans without a context manager', () => {

  beforeAll(() => {
    context.disable()
  })

  afterAll(async () => {
    await provider.shutdown()
  })

  beforeEach(() => {
    exporter.reset()
  })

  it('nests chat and tool spans under the step span', async () => {
    // arrange
    const seen = { ambient: [] as boolean[] }

    // act
    await agentWithToolCall(seen).run({}, { observer: newObserver() })

    // assert
    expect(seen.ambient).toEqual([false])
    const step = spanNamed('harness.step work')
    const chats = spansNamed('chat mock')
    expect(chats).toHaveLength(2)
    for (const chat of chats) expect(parentOf(chat)).toBe(step)
    expect(parentOf(spanNamed('execute_tool lookup'))).toBe(step)
  })

  it('starts every root without a parent', async () => {
    // arrange
    const observer = newObserver()
    const agent = agentWithToolCall({ ambient: [] })

    // act
    await agent.run({}, { observer })
    await agent.run({}, { observer })

    // assert
    const roots = spansNamed('invoke_agent main')
    expect(roots).toHaveLength(2)
    for (const root of roots) expect(root.parentSpanContext).toBeUndefined()
  })
})
