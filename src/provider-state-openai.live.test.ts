import { describe, it, expect } from 'vitest'
import { OpenAI } from '@noetaris/harness-openai'
import type { LLMResponse, Message, Tool, ToolCall } from '@noetaris/harness-types'

// -----------------------------------------------------------------------
// Live tests of the OpenAI adapter on the Responses API: a tool loop on a model that reasons
// while it calls tools, with the reasoning items kept on each tool call (`providerState.openai`)
// and sent back. Run with `pnpm test:live` (never part of `pnpm test`).
//
//   OPENAI_API_KEY + LIVE_OPENAI_TOOL_REASONING_MODEL  (a model that needs the Responses API for
//                                                       tools with reasoning on, e.g. gpt-6.2-sol)
//   OPENAI_API_KEY + LIVE_OPENAI_MODEL                 (a non-reasoning model, e.g. gpt-4o-mini)
//
// Each group runs only when its variables are set, in the shell or in the gitignored e2e/.env.
// -----------------------------------------------------------------------

function needs(...names: string[]): string | null {
  const missing = names.filter((n) => !process.env[n])
  return missing.length === 0 ? null : `set ${missing.join(' and ')}`
}

const weather: Tool = {
  name: 'get_weather',
  description: 'Get the current weather for a city.',
  inputSchema: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
}

// A small puzzle, so the model reasons before it calls the tool.
const PUZZLE: Message[] = [{
  role: 'user',
  content: 'Let n be the smallest integer above 100 such that n^2 + 1 is divisible by 1105. ' +
    'Call get_weather for the city named "City-" followed by n, then tell me the weather in one sentence.',
}]

const RESULT = '{"tempC": 31, "sky": "sunny"}'

// The history after the first reply: the user turn, the assistant turn as returned, one result per call.
function historyAfter(first: LLMResponse, calls: ToolCall[] = first.toolCalls): Message[] {
  return [
    ...PUZZLE,
    { role: 'assistant', ...(first.text !== '' ? { content: first.text } : {}), toolCalls: calls },
    ...calls.map((c): Message => ({ role: 'tool', toolCallId: c.id, content: RESULT })),
  ]
}

// The model sometimes answers without calling the tool. The first call only sets up the history,
// so it is retried a few times until a tool call comes back.
async function firstToolCall(llm: OpenAI): Promise<LLMResponse> {
  let res: LLMResponse | undefined
  for (let attempt = 0; attempt < 3; attempt++) {
    res = await llm.invoke(PUZZLE, { tools: [weather] })
    if (res.stopReason === 'tool_use') return res
  }
  return res!
}

const strip = (calls: ToolCall[]): ToolCall[] => calls.map(({ id, name, input }) => ({ id, name, input }))

const reasoningModel = process.env['LIVE_OPENAI_TOOL_REASONING_MODEL']
const reasoningSkip = needs('OPENAI_API_KEY', 'LIVE_OPENAI_TOOL_REASONING_MODEL')

describe.skipIf(reasoningSkip !== null)(reasoningSkip === null ? 'OpenAI tool loop with reasoning' : `OpenAI tool loop with reasoning (skipped: ${reasoningSkip})`, () => {

  it('returns a tool call with reasoningEffort, keeps the reasoning items, and reads them back after a JSON round trip on a new instance', async () => {
    // arrange
    const first = await firstToolCall(new OpenAI(reasoningModel!, { reasoningEffort: 'high' }))
    expect(first.stopReason, JSON.stringify(first)).toBe('tool_use')
    expect(first.toolCalls.length).toBeGreaterThan(0)
    expect(first.usage.reasoningTokens).toBeGreaterThan(0)
    const state = first.toolCalls[0]!.providerState?.openai as { items: Array<{ type: string; encrypted_content: string }> } | undefined
    expect(state?.items.length).toBeGreaterThan(0)
    expect(state!.items[0]!.type).toBe('reasoning')
    expect(typeof state!.items[0]!.encrypted_content).toBe('string')

    // act: the same second call with the items and without them, each from a new adapter instance
    const kept = JSON.parse(JSON.stringify(historyAfter(first))) as Message[]
    const withItems = await new OpenAI(reasoningModel!, { reasoningEffort: 'high' }).invoke(kept, { tools: [weather] })
    const withoutItems = await new OpenAI(reasoningModel!, { reasoningEffort: 'high' }).invoke(historyAfter(first, strip(first.toolCalls)), { tools: [weather] })
    console.log(`[OpenAI reasoning items] second call inputTokens with items ${withItems.usage.inputTokens}, without ${withoutItems.usage.inputTokens}`)

    // assert
    expect(withItems.stopReason).toBe('end')
    expect(withItems.text.length).toBeGreaterThan(0)
    expect(withItems.usage.inputTokens).toBeGreaterThan(withoutItems.usage.inputTokens)
  })

  it('maps a reply cut by maxTokens to max_tokens with no tool calls', async () => {
    // act
    const res = await new OpenAI(reasoningModel!, { reasoningEffort: 'high', maxTokens: 16 }).invoke(PUZZLE, { tools: [weather] })

    // assert
    expect(res.stopReason).toBe('max_tokens')
    expect(res.providerStopReason).toBe('max_output_tokens')
    expect(res.toolCalls).toEqual([])
  })

  it('accepts a history that holds other providers\' state', async () => {
    // arrange
    const first = await firstToolCall(new OpenAI(reasoningModel!, { reasoningEffort: 'low' }))
    expect(first.stopReason).toBe('tool_use')
    const foreign = first.toolCalls.map((c) => ({ ...c, providerState: { ...c.providerState, gemini: { thoughtSignature: 'c2ln' }, anthropic: { blocks: [] } } }))

    // act
    const res = await new OpenAI(reasoningModel!, { reasoningEffort: 'low' }).invoke(historyAfter(first, foreign), { tools: [weather] })

    // assert
    expect(res.stopReason).toBe('end')
  })
})

const plainModel = process.env['LIVE_OPENAI_MODEL']
const plainSkip = needs('OPENAI_API_KEY', 'LIVE_OPENAI_MODEL')

describe.skipIf(plainSkip !== null)(plainSkip === null ? 'OpenAI tool loop without reasoning' : `OpenAI tool loop without reasoning (skipped: ${plainSkip})`, () => {

  it('returns the text and the tool calls of one reply, then answers the tool results', async () => {
    // arrange
    const llm = new OpenAI(plainModel!)
    const ask: Message[] = [{ role: 'user', content: 'Weather in Hanoi and Paris? First write one short sentence telling me what you are going to do, then call the tool for each city.' }]

    // act
    const first = await llm.invoke(ask, { tools: [weather] })
    const second = await llm.invoke([
      ...ask,
      { role: 'assistant', content: first.text, toolCalls: first.toolCalls },
      // each result names its city, so the model has no reason to ask again
      ...first.toolCalls.map((c): Message => ({ role: 'tool', toolCallId: c.id, content: JSON.stringify({ ...(c.input as object), tempC: 31, sky: 'sunny' }) })),
    ], { tools: [weather] })

    // assert
    expect(first.stopReason).toBe('tool_use')
    expect(first.text.length).toBeGreaterThan(0)
    expect(first.toolCalls.length).toBe(2)
    expect(first.toolCalls.every((c) => c.providerState === undefined)).toBe(true)
    expect(second.stopReason).toBe('end')
    expect(second.text.length).toBeGreaterThan(0)
  })
})

const crossSkip = needs('OPENAI_API_KEY', 'LIVE_OPENAI_TOOL_REASONING_MODEL', 'LIVE_OPENAI_MODEL')

describe.skipIf(crossSkip !== null)(crossSkip === null ? 'OpenAI reasoning items on another model' : `OpenAI reasoning items on another model (skipped: ${crossSkip})`, () => {

  it('sends a reasoning model\'s tool calls, items included, to a model without reasoning', async () => {
    // arrange
    const first = await firstToolCall(new OpenAI(reasoningModel!, { reasoningEffort: 'high' }))
    expect(first.stopReason).toBe('tool_use')
    expect(first.toolCalls[0]!.providerState?.openai).toBeDefined()

    // act
    const res = await new OpenAI(plainModel!).invoke(historyAfter(first), { tools: [weather] })

    // assert: the call is accepted; a weaker model may call the tool again
    expect(['end', 'tool_use']).toContain(res.stopReason)
  })
})
