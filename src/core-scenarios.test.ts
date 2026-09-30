import { describe, it, expect, beforeEach } from 'vitest'
import { createHarness, createAgent, field, required } from '@noetaris/harness'
import { InMemorySessionStore } from '@noetaris/harness-store'
import { MockObserver } from '@noetaris/harness-testing'
import { MockClaude, MockClaudeEmptyQueueError } from './mock-claude.js'
import type { Agent } from '@noetaris/harness'
import type { StepContext } from '@noetaris/harness'
import { passthroughWithin } from './test-support.js'

// -----------------------------------------------------------------------
// Shared response shape (structural, no import from harness-types)
// -----------------------------------------------------------------------

type LLMResponse = {
  text: string | null
  toolCalls: []
  stopReason: string
}

// -----------------------------------------------------------------------
// Group 1: MockClaude queue mechanics
// -----------------------------------------------------------------------

describe('MockClaude', () => {

  describe('queue mechanics', () => {

    it('returns the same response on every call when only one response is enqueued', async () => {
      // arrange
      const response: LLMResponse = { text: 'hello', toolCalls: [], stopReason: 'end_turn' }
      const claude = new MockClaude(response)

      // act
      const first = await claude.invoke([])
      const second = await claude.invoke([])
      const third = await claude.invoke([])

      // assert
      expect(first).toEqual(response)
      expect(second).toEqual(response)
      expect(third).toEqual(response)
    })

    it('returns R1 then R2 when two responses are enqueued and called twice', async () => {
      // arrange
      const r1: LLMResponse = { text: 'first', toolCalls: [], stopReason: 'end_turn' }
      const r2: LLMResponse = { text: 'second', toolCalls: [], stopReason: 'end_turn' }
      const claude = new MockClaude([r1, r2])

      // act
      const first = await claude.invoke([])
      const second = await claude.invoke([])

      // assert
      expect(first).toEqual(r1)
      expect(second).toEqual(r2)
    })

    it('returns R2 on the third call when only two responses were enqueued (sticky-last)', async () => {
      // arrange
      const r1: LLMResponse = { text: 'first', toolCalls: [], stopReason: 'end_turn' }
      const r2: LLMResponse = { text: 'second', toolCalls: [], stopReason: 'end_turn' }
      const claude = new MockClaude([r1, r2])

      // act
      const first = await claude.invoke([])
      const second = await claude.invoke([])
      const third = await claude.invoke([])

      // assert
      expect(first).toEqual(r1)
      expect(second).toEqual(r2)
      expect(third).toEqual(r2)
    })

    it('throws MockClaudeEmptyQueueError when no responses are enqueued', async () => {
      // arrange
      const claude = new MockClaude()

      // act / assert
      await expect(claude.invoke([])).rejects.toThrow(MockClaudeEmptyQueueError)
    })

  })

  // -----------------------------------------------------------------------
  // Group 2: MockClaude observer and message capture
  // -----------------------------------------------------------------------

  describe('observer and message capture', () => {

    it('emits llm.response event with correct payload on successful invoke', async () => {
      // arrange
      const response: LLMResponse = { text: 'hello', toolCalls: [], stopReason: 'end_turn' }
      const claude = new MockClaude(response)
      const observer = new MockObserver()
      const stepCtx: StepContext = { sessionId: 's1', agentId: 'a1', runId: 'r', stepName: 'step1' }

      // act
      await claude.invoke([], { telemetry: { observer, stepContext: stepCtx, within: passthroughWithin } })

      // assert
      expect(observer.calls.onEvent).toHaveLength(1)
      expect(observer.calls.onEvent[0]?.name).toBe('llm.response')
      expect(observer.calls.onEvent[0]?.payload).toMatchObject({
        tokens: { input: 0, output: 0 },
        modelId: 'mock',
        providerName: 'mock',
        stopReason: 'end_turn',
      })
    })

    it('passes the stored StepContext as first argument to observer.onEvent', async () => {
      // arrange
      const response: LLMResponse = { text: 'hi', toolCalls: [], stopReason: 'end_turn' }
      const claude = new MockClaude(response)
      const observer = new MockObserver()
      const stepCtx: StepContext = { sessionId: 'ctx-session', agentId: 'ctx-agent', runId: 'r', stepName: 'step1' }

      // act
      await claude.invoke([], { telemetry: { observer, stepContext: stepCtx, within: passthroughWithin } })

      // assert
      expect(observer.calls.onEvent[0]?.ctx).toBe(stepCtx)
    })

    it('updates lastMessages to the messages array passed to invoke', async () => {
      // arrange
      const claude = new MockClaude({ text: 'ok', toolCalls: [], stopReason: 'end_turn' })
      const messages = [{ role: 'user' as const, content: 'Hello' }]

      // act
      await claude.invoke(messages)

      // assert
      expect(claude.lastMessages).toBe(messages)
    })

  })

})

// -----------------------------------------------------------------------
// Group 3: Full loop scenario
// -----------------------------------------------------------------------

describe('Full loop scenario', () => {

  let store: InMemorySessionStore
  let mockClaude: MockClaude
  let agent: Agent

  beforeEach(() => {
    store = new InMemorySessionStore()
    const h = createHarness()(
      { phase: field<string | null>({ default: () => null }), result: field<string | null>({ default: () => null }) },
    )
      .provide('llm', required())
      .store({ session: store })
      .loop((loop) => {
        loop.start().step('think', {
          run: async (_state, _ctx) => ({ phase: 'act' }),
          route: (state) => state.phase ?? 'act',
        }).on('act').to('act')

        loop.step('act', {
          run: async (_state, _ctx) => ({ result: 'done' }),
          route: (state) => state.result ?? 'done',
        }).on('done').end()
      })
    mockClaude = new MockClaude({ text: null, toolCalls: [], stopReason: 'end_turn' })
    agent = createAgent('e2e-full-loop', h, { llm: mockClaude })
  })

  it('resolves with signal done and merged final state after two steps', async () => {
    // arrange — fresh store, mockClaude, and agent from beforeEach

    // act
    const { signal, state } = await agent.run({}, {})
    const typedState = state as { phase: string; result: string | null } // as: RunOutcome.state is Record<string,unknown>; narrow for assertion

    // assert
    expect(signal).toBe('done')
    expect(typedState.phase).toBe('act')
    expect(typedState.result).toBe('done')
  })

  it('fires both steps and records full lifecycle events in MockObserver', async () => {
    // arrange
    const observer = new MockObserver()

    // act
    await agent.run({}, { observer })

    // assert
    expect(observer.calls.onRunStart).toHaveLength(1)
    expect(observer.calls.onRunEnd).toHaveLength(1)
    expect(observer.calls.onRunEnd[0]?.event.signal).toBe('done')
    expect(observer.calls.onStepStart.length).toBeGreaterThanOrEqual(2)
  })

})

// -----------------------------------------------------------------------
// Group 4: Interrupt / resume scenario
// -----------------------------------------------------------------------

describe('Interrupt / resume scenario', () => {

  let store: InMemorySessionStore
  let mockClaude: MockClaude
  let agent: Agent

  beforeEach(() => {
    store = new InMemorySessionStore()
    const h = createHarness()(
      { name: field<string | null>({ default: () => null }) },
    )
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
    mockClaude = new MockClaude({ text: null, toolCalls: [], stopReason: 'end_turn' })
    agent = createAgent('e2e-interrupt', h, { llm: mockClaude })
  })

  it('first run resolves with signal $interrupt and truthy state.$interrupt', async () => {
    // arrange — fresh store, mockClaude, and agent from beforeEach

    // act
    const result = await agent.run({ name: null }, {})

    // assert
    expect(result.signal).toBe('$interrupt')
    const interruptMeta = result.state['$interrupt'] as { interruptId: string; prompt: unknown } // as: $interrupt is framework-managed; narrow for shape assertion
    expect(interruptMeta.interruptId).toBe('name-prompt')
    expect(interruptMeta.prompt).toEqual({ prompt: 'What is your name?' })
  })

  it('resume resolves with signal done and final state reflects resume value and merged turn-1 state', async () => {
    // arrange
    const turn1Handle = agent.run({ name: null }, {})
    await turn1Handle
    const sessionId = turn1Handle.sessionId

    // act
    const resumed = await agent.resume('Alice', sessionId, 'name-prompt')

    // assert
    expect(resumed.signal).toBe('done')
    const resumedState = resumed.state as { name: string | null } // as: RunOutcome.state is Record<string,unknown>; narrow for assertion
    expect(resumedState.name).toBe('Alice')
  })

  it('MockObserver records onInterrupt with correct interruptId during the first run', async () => {
    // arrange
    const observer = new MockObserver()

    // act
    await agent.run({ name: null }, { observer })

    // assert
    expect(observer.calls.onInterrupt).toHaveLength(1)
    expect(observer.calls.onInterrupt[0]?.event.interruptId).toBe('name-prompt')
  })

})
