import { describe, it, expect, beforeAll, afterAll, beforeEach } from 'vitest'
import { context } from '@opentelemetry/api'
import { NodeTracerProvider } from '@opentelemetry/sdk-trace-node'
import { InMemorySpanExporter, SimpleSpanProcessor } from '@opentelemetry/sdk-trace-base'
import { createOtelObserver } from '@noetaris/harness-otel'
import { spanFinder, expectLinkedTo, subAgent, callerAgent } from './otel-support.js'

// -----------------------------------------------------------------------
// No context manager: the provider is never registered and any global one is disabled, so
// context.active() is always ROOT_CONTEXT and nothing nests through ambient context.
// -----------------------------------------------------------------------

const exporter = new InMemorySpanExporter()
const provider = new NodeTracerProvider({ spanProcessors: [new SimpleSpanProcessor(exporter)] })
const { parentOf, rootSpans } = spanFinder(exporter)

describe('Span links without a context manager', () => {

  beforeAll(() => {
    context.disable()
  })

  afterAll(async () => {
    await provider.shutdown()
  })

  beforeEach(() => {
    exporter.reset()
  })

  it('a resumed sub agent still links to its own earlier run, with no ambient parent', async () => {
    // arrange
    const observer = createOtelObserver(provider.getTracer('@noetaris/e2e'))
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
    expect(parentOf(sub1!)).toBeUndefined()
  })
})
