import { describe, it, expect, expectTypeOf } from 'vitest'
import {
  createHarness,
  createAgent,
  field,
  runtime,
  LoopValidationError,
  UnknownSignalError,
  NoNextStepError,
  MissingReducerError,
  MissingLoopError,
  MissingSlotError,
  RuntimeSlotInAgentError,
  UnknownSlotError,
  MissingStoreSlotError,
  UnexpectedStoreSlotError,
  MissingRuntimeSlotError,
  RequiredSlotInRunError,
  UnknownRunSlotError,
  type Agent,
  type ErrorAwareRouteFn,
  type FieldOptions,
  type KeepAliveFn,
  type KeepAliveOptions,
  type LoopBuilder,
  type OnChain,
  type RunEvents,
  type RunHandle,
  type RunOutcome,
  type SessionPendingInterrupt,
  type SessionPhase,
  type SlotResourcesCall,
  type StepOptions,
  type StopFn,
} from '@noetaris/harness'
import { InMemorySessionStore } from '@noetaris/harness-store'

// -----------------------------------------------------------------------
// A harness written with the exported names only, as a user's module would be.
// -----------------------------------------------------------------------

interface Ctx { user: string }
interface State { notes: string[]; route: string }

const notes: FieldOptions<string[]> = { default: () => [], reduce: (a, b) => [...a, ...b] }

const greet: StepOptions<State, Ctx> = {
  run: async (state, ctx) => ({ notes: [`hello ${ctx.user}`], route: state.route }),
  route: (state) => state.route,
}

function declareLoop(l: LoopBuilder<State, Ctx>): void {
  const onDone: OnChain<State, Ctx> = l.start().step('greet', greet).on('done')
  onDone.end()
}

function makeAgent(): Agent {
  const h = createHarness<Ctx>()({ notes: field<string[]>(notes), route: field<string>({ default: () => 'done' }) })
    .provide('user', runtime())
    .loop(declareLoop)
  return createAgent('public-exports-e2e', h, {})
}

async function settle(handle: RunHandle): Promise<RunOutcome | Error> {
  try {
    return await handle
  } catch (err) {
    return err as Error // as: the framework rejects with Error objects
  }
}

// -----------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------

describe('Names exported by the built @noetaris/harness package', () => {
  it.each([
    ['LoopValidationError', LoopValidationError],
    ['UnknownSignalError', UnknownSignalError],
    ['NoNextStepError', NoNextStepError],
    ['MissingReducerError', MissingReducerError],
    ['MissingLoopError', MissingLoopError],
    ['MissingSlotError', MissingSlotError],
    ['RuntimeSlotInAgentError', RuntimeSlotInAgentError],
    ['UnknownSlotError', UnknownSlotError],
    ['MissingStoreSlotError', MissingStoreSlotError],
    ['UnexpectedStoreSlotError', UnexpectedStoreSlotError],
    ['MissingRuntimeSlotError', MissingRuntimeSlotError],
    ['RequiredSlotInRunError', RequiredSlotInRunError],
    ['UnknownRunSlotError', UnknownRunSlotError],
  ])('%s is a class that extends Error', (name, exported: unknown) => {
    // assert
    expect(typeof exported).toBe('function')
    expect((exported as { prototype: unknown }).prototype).toBeInstanceOf(Error) // as: a function, checked on the line above
    expect((exported as { name: string }).name).toBe(name) // as: same
  })

  it('a harness typed with the exported names runs, and its outcome and status have the exported types', async () => {
    // arrange
    const seen: string[] = []
    const events: RunEvents = { onAfterStep: (step) => { seen.push(step) } }
    const agent = makeAgent()

    // act
    const handle: RunHandle = agent.run({}, { user: 'Ann', sessionId: 's1', events })
    const outcome = await settle(handle)
    const phase: SessionPhase = await agent.status('s1')
    const pending: readonly SessionPendingInterrupt[] = phase.phase === 'paused' ? phase.pendingInterrupts : []

    // assert
    expect(outcome).toMatchObject({ signal: 'done', state: { notes: ['hello Ann'] } })
    expect(seen).toEqual(['greet'])
    expect(pending).toEqual([])
    expectTypeOf<Awaited<RunHandle>>().toEqualTypeOf<RunOutcome>()
  })

  it('a run that rejects on an unknown signal gives an UnknownSignalError the caller can test with instanceof', async () => {
    // arrange
    const agent = makeAgent()

    // act
    const outcome = await settle(agent.run({ route: 'nowhere' }, { user: 'Ann' }))

    // assert
    expect(outcome).toBeInstanceOf(UnknownSignalError)
    expect(outcome).toMatchObject({ step: 'greet', signal: 'nowhere' })
  })

  it('agent.run() and agent.resume() throw slot errors the caller can test with instanceof', () => {
    // arrange
    const agent = makeAgent()
    const resources = (value: Record<string, unknown>): { user: string } => value as { user: string } // as: wrong resources on purpose
    const thrownBy = (fn: () => unknown): unknown => { try { fn() } catch (err) { return err } return undefined }
    const call: SlotResourcesCall = 'agent.resume()'

    // act
    const missing = thrownBy(() => agent.run({}, resources({})))
    const unknown = thrownBy(() => agent.run({}, resources({ user: 'Ann', other: 1 })))
    const missingOnResume = thrownBy(() => agent.resume('answer', 's1', 'q1', resources({})))

    // assert
    expect(missing).toBeInstanceOf(MissingRuntimeSlotError)
    expect(unknown).toBeInstanceOf(UnknownRunSlotError)
    expect(missingOnResume).toBeInstanceOf(MissingRuntimeSlotError)
    expect((missingOnResume as MissingRuntimeSlotError).message).toContain(call) // as: checked on the line above
  })

  it('createAgent() throws store slot errors the caller can test with instanceof', () => {
    // arrange
    const h = createHarness<Record<string, never>>()({})
      .loop((l) => { l.start().step('only', { run: async () => ({}), route: () => 'done' }).on('done').end() })

    // act
    let thrown: unknown
    try { createAgent('a', h, {}, { stores: { session: new InMemorySessionStore() } }) } catch (err) { thrown = err }

    // assert
    expect(thrown).toBeInstanceOf(UnexpectedStoreSlotError)
  })

  it('the step ctx and the error-aware route have the exported types', () => {
    // arrange
    const every: KeepAliveOptions = { every: 1000 }
    const route: ErrorAwareRouteFn<State> = (state) => (state.$error === null ? 'done' : 'failed')

    // assert
    expectTypeOf<KeepAliveFn>().toBeCallableWith(every)
    expectTypeOf<StopFn>().toEqualTypeOf<() => void>()
    expect(route({ notes: [], route: 'done', $error: null, $interrupt: null })).toBe('done')
  })
})
