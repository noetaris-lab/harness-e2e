import { describe, it, expect } from 'vitest'
import { createHarness, createAgent, field, required } from '@noetaris/harness'
import { InMemorySessionStore } from '@noetaris/harness-store'
import { MockObserver } from '@noetaris/harness-testing'
import { MockClaude } from './mock-claude.js'
import { MockClaude as AnthropicMockClaude } from '@noetaris/harness-anthropic'
import type { Agent } from '@noetaris/harness'
import { passthroughWithin } from './test-support.js'

// -----------------------------------------------------------------------
// Per-call telemetry, proven through the real assembled stack: a fork whose
// two branches share ONE adapter instance and each invoke the model. The
// harness scopes ctx.llm per step/branch, so each branch's telemetry must
// carry its own branchPath — no cross-attribution. callId pairing and the
// direct-call (no-harness) path are proven with the anthropic package mock,
// which emits both llm.request and llm.response with one shared callId.
//
// LLM/response shapes are re-declared structurally (e2e does not import
// @noetaris/harness-types), matching the convention in mock-claude.ts.
// -----------------------------------------------------------------------

// The branch steps reach the injected adapter through ctx.llm.
type ForkCtx = { llm: { invoke(messages: unknown[]): Promise<unknown> } }

// A 2-branch fork ('A', 'B'), each a single step that invokes the shared
// adapter, joined by a 'decide' step that does not invoke.
function makeForkAgent(llm: ForkCtx['llm'], store: InMemorySessionStore): Agent {
  const h = createHarness<ForkCtx>()({
    a:       field<boolean>({ default: () => false }),
    b:       field<boolean>({ default: () => false }),
    decided: field<boolean>({ default: () => false }),
  })
    .provide('llm', required())
    .store({ session: store })
    .loop((loop) => {
      loop.start()
        .fork('review')
        .branch('A', (br) => br.start().step('callA', {
          run: async (_state, ctx) => { await ctx.llm.invoke([]); return { a: true } },
          route: () => 'done',
        }).on('done').end())
        .branch('B', (br) => br.start().step('callB', {
          run: async (_state, ctx) => { await ctx.llm.invoke([]); return { b: true } },
          route: () => 'done',
        }).on('done').end())
        .step('decide', {
          run: async () => ({ decided: true }),
          route: () => 'done',
        }).on('done').end()
    })
  return createAgent('e2e-telemetry-fork', h, { llm })
}

const callIdOf = (payload: unknown): unknown => (payload as { callId?: unknown }).callId

describe('Per-call telemetry — fork attribution and pairing', () => {

  it('two branches sharing one adapter each carry their own branchPath on llm telemetry', async () => {
    // arrange — one shared response-only adapter for the whole run
    const store = new InMemorySessionStore()
    const shared = new MockClaude({ text: 'ok', toolCalls: [], stopReason: 'end_turn' })
    const agent = makeForkAgent(shared, store)
    const observer = new MockObserver()

    // act
    await agent.run({}, { observer })

    // assert — exactly one llm.response per branch, each tagged with its own branch
    const responses = observer.calls.onEvent.filter((c) => c.name === 'llm.response')
    const paths = responses.map((c) => c.ctx.branchPath?.join('/')).sort()
    expect(responses).toHaveLength(2)
    expect(paths).toEqual(['A', 'B'])
  })

  it('pairs llm.request with llm.response by callId within a branch and differs across branches', async () => {
    // arrange — the anthropic package mock emits both request and response
    const store = new InMemorySessionStore()
    const shared = new AnthropicMockClaude({ text: 'ok', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } })
    const agent = makeForkAgent(shared, store)
    const observer = new MockObserver()

    // act
    await agent.run({}, { observer })

    // assert
    const branchEvents = (path: string) =>
      observer.calls.onEvent.filter((c) => c.ctx.branchPath?.join('/') === path)
    const a = branchEvents('A')
    const b = branchEvents('B')

    for (const branch of [a, b]) {
      const req = branch.find((c) => c.name === 'llm.request')
      const res = branch.find((c) => c.name === 'llm.response')
      expect(req).toBeDefined()
      expect(res).toBeDefined()
      const reqId = callIdOf(req!.payload)
      expect(typeof reqId).toBe('string')
      expect(reqId).toBe(callIdOf(res!.payload))
    }

    const aId = callIdOf(a.find((c) => c.name === 'llm.request')!.payload)
    const bId = callIdOf(b.find((c) => c.name === 'llm.request')!.payload)
    expect(aId).not.toBe(bId)
  })

  it('a direct invoke outside agent.run carries its telemetry', async () => {
    // arrange — no harness in the call path; a plain recorder + hand-built stepContext
    const mock = new AnthropicMockClaude({ text: 'ok', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } })
    const recorded: Array<{ ctx: unknown; name: string; payload: unknown }> = []
    const observer = {
      onEvent: (ctx: unknown, name: string, payload: unknown) => { recorded.push({ ctx, name, payload }) },
    }
    const stepContext = { agentId: 'a1', sessionId: 's1', runId: 'r', stepName: 'direct' }

    // act
    await mock.invoke([{ role: 'user', content: 'hi' }], { telemetry: { observer, stepContext, within: passthroughWithin } })

    // assert — request then response, both on the passed stepContext, sharing one callId
    expect(recorded.map((r) => r.name)).toEqual(['llm.request', 'llm.response'])
    expect(recorded[0]!.ctx).toBe(stepContext)
    expect(recorded[1]!.ctx).toBe(stepContext)
    expect(callIdOf(recorded[0]!.payload)).toBe(callIdOf(recorded[1]!.payload))
  })

})
