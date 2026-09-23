import { describe, it, expect, beforeEach } from 'vitest'
import { createHarness, createAgent, field, required } from '@noetaris/harness'
import { InMemorySessionStore } from '@noetaris/harness-store'
import { MockObserver } from '@noetaris/harness-testing'
import { MockClaude } from './mock-claude.js'
import type { Agent } from '@noetaris/harness'

// -----------------------------------------------------------------------
// Fork/join scenario — a 2-branch fork ("review") with a multi-step branch
// ("credit": checkCredit -> scoreCredit) and a single-step branch ("fraud":
// checkFraud), joined by an ordinary step ("decide") that merges both
// branches' contributions. Exercises the full public API surface added
// across Phases 1-10: agent.run/resume/status, MockObserver branchPath
// attribution, and pause/resume through a paused fork's own interrupt.
// -----------------------------------------------------------------------

describe('Fork/join scenario', () => {

  let store: InMemorySessionStore
  let mockClaude: MockClaude
  let agent: Agent

  beforeEach(() => {
    store = new InMemorySessionStore()
    const h = createHarness()(
      {
        creditApproved: field<boolean | null>({ default: () => null }),
        creditScore:    field<number | null>({ default: () => null }),
        fraudFlag:      field<boolean | null>({ default: () => null }),
        decision:       field<string | null>({ default: () => null }),
      },
    )
      .provide('llm', required())
      .store({ session: store })
      .loop((loop) => {
        loop.start()
          .fork('review')
          .branch('credit', (b) => b.start()
            .step('checkCredit', {
              run: async (_state, ctx) => {
                const approved = await ctx.interrupt('Approve this applicant?', 'credit-approval')
                return { creditApproved: approved as boolean }
              },
              route: () => 'scored',
            }).on('scored').to('scoreCredit')
            .step('scoreCredit', {
              run: async (state) => ({ creditScore: (state as { creditApproved: boolean | null }).creditApproved ? 700 : 400 }),
              route: () => 'done',
            }).on('done').end())
          .branch('fraud', (b) => b.start().step('checkFraud', {
            run: async () => ({ fraudFlag: false }),
            route: () => 'done',
          }).on('done').end())
          .step('decide', {
            run: async (state) => {
              const s = state as { creditApproved: boolean | null; fraudFlag: boolean | null }
              return { decision: s.creditApproved && !s.fraudFlag ? 'approved' : 'declined' }
            },
            route: () => 'done',
          }).on('done').end()
      })
    mockClaude = new MockClaude({ text: null, toolCalls: [], stopReason: 'end_turn' })
    agent = createAgent('e2e-fork-join', h, { llm: mockClaude })
  })

  it('pauses with signal $interrupt while the credit branch waits and the fraud branch has already settled', async () => {
    // arrange — fresh store, mockClaude, and agent from beforeEach

    // act
    const result = await agent.run({}, {})

    // assert
    expect(result.signal).toBe('$interrupt')
  })

  it('status() reports paused with exactly one pending interrupt carrying a fork/branch/step breadcrumb', async () => {
    // arrange
    const handle = agent.run({}, {})
    await handle

    // act
    const phase = await agent.status(handle.sessionId)

    // assert
    expect(phase.phase).toBe('paused')
    const paused = phase as unknown as { pendingInterrupts: Array<{ interruptId: string; step: string }> }
    expect(paused.pendingInterrupts).toHaveLength(1)
    expect(paused.pendingInterrupts[0]?.interruptId).toBe('credit-approval')
    expect(paused.pendingInterrupts[0]?.step).toBe('review/credit/checkCredit')
  })

  it('resume continues the credit branch through its second step, joins, and merges both branches into final state', async () => {
    // arrange
    const handle = agent.run({}, {})
    await handle
    const sessionId = handle.sessionId

    // act
    const resumed = await agent.resume(true, sessionId, 'credit-approval')

    // assert
    expect(resumed.signal).toBe('done')
    const state = resumed.state as {
      creditApproved: boolean | null
      creditScore: number | null
      fraudFlag: boolean | null
      decision: string | null
    }
    expect(state.creditApproved).toBe(true)
    expect(state.creditScore).toBe(700)
    expect(state.fraudFlag).toBe(false)
    expect(state.decision).toBe('approved')
  })

  it('resume with a declined response propagates through scoreCredit and decide correctly', async () => {
    // arrange
    const handle = agent.run({}, {})
    await handle

    // act
    const resumed = await agent.resume(false, handle.sessionId, 'credit-approval')

    // assert
    const state = resumed.state as { creditScore: number | null; decision: string | null }
    expect(state.creditScore).toBe(400)
    expect(state.decision).toBe('declined')
  })

  it('after status() reports completed once the fork has fully resolved', async () => {
    // arrange
    const handle = agent.run({}, {})
    await handle
    await agent.resume(true, handle.sessionId, 'credit-approval')

    // act
    const phase = await agent.status(handle.sessionId)

    // assert
    expect(phase.phase).toBe('completed')
  })

  it('MockObserver tags each branch\'s own steps with distinct branchPath and leaves the join step untagged', async () => {
    // arrange
    const observer = new MockObserver()
    const handle = agent.run({}, { observer })
    await handle
    await agent.resume(true, handle.sessionId, 'credit-approval', { observer })

    // act
    const creditStarts = observer.calls.onStepStart.filter((c) => c.ctx.branchPath?.join('/') === 'credit')
    const fraudStarts = observer.calls.onStepStart.filter((c) => c.ctx.branchPath?.join('/') === 'fraud')
    const decideStarts = observer.calls.onStepStart.filter((c) => c.ctx.stepName === 'decide')

    // assert
    expect(creditStarts.length).toBeGreaterThanOrEqual(2) // checkCredit (paused run + resume) + scoreCredit
    expect(fraudStarts).toHaveLength(1)
    expect(decideStarts).toHaveLength(1)
    expect('branchPath' in decideStarts[0]!.ctx).toBe(false)
  })

})
