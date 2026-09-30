import { describe, it, expect, vi } from 'vitest'
import { MockClaude } from './mock-claude.js'
import { passthroughWithin } from './test-support.js'

const stepCtx = { agentId: 'a1', sessionId: 's1', runId: 'r', stepName: 'callModel' }
type Call = [unknown, string, Record<string, unknown>]

describe('e2e MockClaude — per-call telemetry (MK, response-only)', () => {
  it('emits llm.response on telemetry.stepContext with a callId', async () => {
    const onEvent = vi.fn()
    const mock = new MockClaude({ text: 'x', toolCalls: [], stopReason: 'end_turn' })

    await mock.invoke([{ role: 'user', content: 'hi' }], { telemetry: { observer: { onEvent }, stepContext: stepCtx, within: passthroughWithin } })

    const calls = onEvent.mock.calls as Call[]
    expect(calls.map(c => c[1])).toEqual(['llm.response'])
    expect(calls[0]![0]).toEqual(stepCtx)
    expect(typeof calls[0]![2].callId).toBe('string')
  })

  it('telemetry-less invoke returns the queued response without throwing', async () => {
    const mock = new MockClaude({ text: 'x', toolCalls: [], stopReason: 'end_turn' })
    await expect(mock.invoke([{ role: 'user', content: 'hi' }])).resolves.toMatchObject({ text: 'x' })
  })

  it('withTelemetry(tc).invoke(m) forwards telemetry', async () => {
    const onEvent = vi.fn()
    const mock = new MockClaude({ text: 'x', toolCalls: [], stopReason: 'end_turn' })

    await mock.withTelemetry({ observer: { onEvent }, stepContext: stepCtx, within: passthroughWithin }).invoke([{ role: 'user', content: 'hi' }])

    const calls = onEvent.mock.calls as Call[]
    expect(calls.map(c => c[1])).toEqual(['llm.response'])
    expect(calls[0]![0]).toEqual(stepCtx)
  })

  it('does not throw when telemetry.observer has no onEvent', async () => {
    const mock = new MockClaude({ text: 'x', toolCalls: [], stopReason: 'end_turn' })
    await expect(
      mock.invoke([{ role: 'user', content: 'hi' }], { telemetry: { observer: {}, stepContext: stepCtx, within: passthroughWithin } }),
    ).resolves.toBeDefined()
  })
})
