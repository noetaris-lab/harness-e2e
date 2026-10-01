import { describe, it, expect, vi } from 'vitest'
import { MockClaude, MockClaudeEmptyQueueError } from './mock-claude.js'
import { passthroughWithin } from './test-support.js'

const stepCtx = { agentId: 'a1', sessionId: 's1', runId: 'r', stepName: 'callModel' }
type Call = [unknown, string, Record<string, unknown>]
const response = { text: 'x', toolCalls: [], stopReason: 'end_turn' }

describe('e2e MockClaude — per-call telemetry', () => {
  it('emits llm.request then llm.response on telemetry.stepContext, sharing one callId', async () => {
    const onEvent = vi.fn()
    const mock = new MockClaude(response)

    await mock.invoke([{ role: 'user', content: 'hi' }], { telemetry: { observer: { onEvent }, stepContext: stepCtx, within: passthroughWithin } })

    const calls = onEvent.mock.calls as Call[]
    expect(calls.map(c => c[1])).toEqual(['llm.request', 'llm.response'])
    expect(calls.map(c => c[0])).toEqual([stepCtx, stepCtx])
    expect(typeof calls[0]![2].callId).toBe('string')
    expect(calls[1]![2].callId).toBe(calls[0]![2].callId)
  })

  it('answers inside the llm.request scope for its callId', async () => {
    const onEvent = vi.fn()
    const scopes: Array<{ type: string; payload: unknown }> = []
    const within = <T>(type: string, payload: unknown, fn: () => Promise<T>): Promise<T> => { scopes.push({ type, payload }); return fn() }
    const mock = new MockClaude(response)

    await mock.invoke([], { telemetry: { observer: { onEvent }, stepContext: stepCtx, within } })

    const request = (onEvent.mock.calls as Call[])[0]![2]
    expect(scopes).toEqual([{ type: 'llm.request', payload: { callId: request.callId } }])
  })

  it('emits llm.error with the same callId and rethrows when its queue is empty', async () => {
    const onEvent = vi.fn()
    const mock = new MockClaude()

    const thrown = await mock.invoke([], { telemetry: { observer: { onEvent }, stepContext: stepCtx, within: passthroughWithin } }).catch((e: unknown) => e)

    const calls = onEvent.mock.calls as Call[]
    expect(thrown).toBeInstanceOf(MockClaudeEmptyQueueError)
    expect(calls.map(c => c[1])).toEqual(['llm.request', 'llm.error'])
    expect(calls[1]![2]).toEqual({ callId: calls[0]![2].callId, modelId: 'mock', providerName: 'mock', error: thrown })
  })

  it('telemetry-less invoke returns the queued response without throwing', async () => {
    const mock = new MockClaude(response)
    await expect(mock.invoke([{ role: 'user', content: 'hi' }])).resolves.toMatchObject({ text: 'x' })
  })

  it('withTelemetry(tc).invoke(m) forwards telemetry', async () => {
    const onEvent = vi.fn()
    const mock = new MockClaude(response)

    await mock.withTelemetry({ observer: { onEvent }, stepContext: stepCtx, within: passthroughWithin }).invoke([{ role: 'user', content: 'hi' }])

    const calls = onEvent.mock.calls as Call[]
    expect(calls.map(c => c[1])).toEqual(['llm.request', 'llm.response'])
    expect(calls[1]![0]).toEqual(stepCtx)
  })

  it('does not throw when telemetry.observer has no onEvent', async () => {
    const mock = new MockClaude(response)
    await expect(
      mock.invoke([{ role: 'user', content: 'hi' }], { telemetry: { observer: {}, stepContext: stepCtx, within: passthroughWithin } }),
    ).resolves.toBeDefined()
  })
})
