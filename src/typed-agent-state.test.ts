import { describe, it, expect, expectTypeOf } from 'vitest'
import {
  createHarness,
  createAgent,
  field,
  runtime,
  type Agent,
  type ErrorInfo,
  type RunHandle,
  type RunInput,
  type RunOutcome,
  type RunState,
} from '@noetaris/harness'
import { InMemorySessionStore } from '@noetaris/harness-store'

// The built package carries the state type of a harness to the agent: no cast on outcome.state,
// and a wrong field does not compile. `pnpm typecheck` is the gate for the type assertions.

interface Ctx { greeting: string }
type State = { name: string | null; lines: string[] }

function makeAgent() {
  const h = createHarness<Ctx>()({
    name: field<string | null>({ default: () => null }),
    lines: field<string[]>({ default: () => [], reduce: (a, b) => [...a, ...b] }),
  })
    .provide('greeting', runtime())
    .store({ session: new InMemorySessionStore() })
    .loop((l) => {
      l.start()
        .step('ask', {
          run: async (state, ctx) => ({ name: state.name ?? String(await ctx.interrupt('name?', 'q1')) }),
          route: () => 'named',
        })
        .on('named').to('greet')
        .step('greet', {
          run: (state, ctx) => ({ lines: [`${ctx.greeting} ${state.name}`] }),
          route: () => 'done',
        })
        .on('done').end()
    })
  return createAgent('typed-state', h, {})
}

describe('typed agent state through the built package', () => {
  it('reads outcome.state fields without a cast', async () => {
    const agent = makeAgent()

    const { state, signal } = await agent.run({ name: 'Ada' }, { greeting: 'hello' })

    expectTypeOf(state.name).toEqualTypeOf<string | null>()
    expectTypeOf(state.lines).toEqualTypeOf<string[]>()
    expectTypeOf(state.$error).toEqualTypeOf<ErrorInfo | null>()
    expect(signal).toBe('done')
    expect(state.lines.join('|')).toBe('hello Ada')
    expect(state.name?.length).toBe(3)
    expect(state.$error).toBeNull()
  })

  it('does not compile for a field the schema does not declare', async () => {
    const agent = makeAgent()

    // @ts-expect-error — 'nmae' is not a field of the state
    const misspelledInput = await agent.run({ nmae: 'Ada' }, { greeting: 'hello', sessionId: 's-typo' })
    // @ts-expect-error — lines is a string[]
    const wrongType = agent.run({ lines: 'one' }, { greeting: 'hello' })
    wrongType.stop()
    await wrongType

    // @ts-expect-error — 'line' is not a field of the state
    expect(misspelledInput.state.line).toBeUndefined()
    expect(misspelledInput.signal).toBe('$interrupt')
  })

  it('keeps the state type across handle.resume() and agent.resume()', async () => {
    const agent = makeAgent()

    const first = agent.run({}, { greeting: 'hi', sessionId: 's1' })
    const paused = await first
    const resumed = await first.resume('Bo', paused.state.$interrupt?.interruptId ?? '')
    const second = await agent.run({}, { greeting: 'hi', sessionId: 's2' })
    const other = await agent.resume('Cy', 's2', second.state.$interrupt?.interruptId ?? '', { greeting: 'hey' })

    expectTypeOf(resumed.state.lines).toEqualTypeOf<string[]>()
    expectTypeOf(other.state.name).toEqualTypeOf<string | null>()
    expect(resumed.state.lines).toEqual(['hi Bo'])
    expect(other.state.lines).toEqual(['hey Cy'])
  })

  it('a typed agent is an Agent; the names of the types are exported', async () => {
    const typed = makeAgent()
    const loose: Agent = typed
    const named: Agent<State> = typed

    expectTypeOf(typed.run).returns.toEqualTypeOf<RunHandle<RunState<State>>>()
    expectTypeOf(typed.run).parameter(0).toEqualTypeOf<RunInput<State>>()
    expectTypeOf(loose.run).returns.toEqualTypeOf<RunHandle>()
    const outcome: RunOutcome = await loose.run({ name: 'Di' }, { greeting: 'yo' })
    // @ts-expect-error — a plain-record state does not promise the fields of State
    const back: Agent<State> = loose

    expect(outcome.state['lines']).toEqual(['yo Di'])
    expect(named.id).toBe('typed-state')
    expect(back.id).toBe('typed-state')
  })
})
