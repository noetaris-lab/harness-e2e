import { describe, it, expect } from 'vitest'
import { Claude, type ClaudeOptions } from '@noetaris/harness-anthropic'
import type { Message, Tool, ToolCall } from '@noetaris/harness-types'

// -----------------------------------------------------------------------
// Live checks that Claude's thinking blocks go back to the API in the tool loop.
// Run with `pnpm test:live` (never part of `pnpm test`). Needs ANTHROPIC_API_KEY,
// in the shell or in the gitignored e2e/.env.
//
// The models are fixed on purpose: each check needs a model that behaves a
// certain way (claude-opus-4-7 thinks before its tool calls with this prompt;
// claude-sonnet-4-5 answers the test string with a redacted_thinking block).
// -----------------------------------------------------------------------

const skip = !process.env['ANTHROPIC_API_KEY']

const OPUS = 'claude-opus-4-7'
const OPUS_OPTIONS: ClaudeOptions = { thinking: { type: 'adaptive' }, maxTokens: 8000 }
const SONNET = 'claude-sonnet-4-5'
const SONNET_OPTIONS: ClaudeOptions = { thinking: { type: 'enabled', budgetTokens: 1024 }, maxTokens: 4000 }

// Anthropic's documented test string: the model answers it with a redacted_thinking block.
const REDACTED_TRIGGER = 'ANTHROPIC_MAGIC_STRING_TRIGGER_REDACTED_THINKING_46C9A13E193C177646C7398A98432ECCCE4C1253D5E2D82641AC0E52CC2876CB'

const tools: Tool[] = [{
  name: 'get_weather',
  description: 'Weather for a city',
  inputSchema: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
}]

const PLAN_PROMPT = 'Plan carefully which cities matter: I fly Paris -> Tokyo with a stop in the city whose name is an anagram of "Iabdu". Say one sentence, then get the weather for every city on the route.'

/** The kinds of the stored thinking blocks on a list of tool calls. */
function storedKinds(calls: ToolCall[]): string[] {
  return calls.flatMap((tc) => {
    const state = tc.providerState?.['anthropic'] as { blocks?: Array<{ type: string }> } | undefined
    return (state?.blocks ?? []).map((b) => b.type)
  })
}

/** The history after one tool turn: the user prompt, the reply as given, and a result per call. */
function toolTurn(prompt: string, text: string, calls: ToolCall[]): Message[] {
  return [
    { role: 'user', content: prompt },
    { role: 'assistant', content: text, toolCalls: calls },
    ...calls.map((tc): Message => ({ role: 'tool', toolCallId: tc.id, content: 'sunny, 22 C' })),
  ]
}

/** A copy of the history with every tool call's providerState removed. */
function withoutState(messages: Message[]): Message[] {
  return messages.map((m) => m.role === 'assistant' && m.toolCalls !== undefined
    ? { ...m, toolCalls: m.toolCalls.map(({ id, name, input }) => ({ id, name, input })) }
    : m)
}

const roundTrip = (messages: Message[]): Message[] => JSON.parse(JSON.stringify(messages)) as Message[]

describe.skipIf(skip)('Claude thinking blocks in the live tool loop', () => {

  it(`${OPUS}: the stored blocks are sent back after a JSON round trip, and the input grows by them`, async () => {
    const first = await new Claude(OPUS, OPUS_OPTIONS).invoke([{ role: 'user', content: PLAN_PROMPT }], { tools })
    expect(first.stopReason).toBe('tool_use')
    expect(storedKinds(first.toolCalls)).toContain('thinking')

    const history = roundTrip(toolTurn(PLAN_PROMPT, first.text, first.toolCalls))
    // a new instance, as after a resume in another process
    const kept = await new Claude(OPUS, OPUS_OPTIONS).invoke(history, { tools })
    const dropped = await new Claude(OPUS, OPUS_OPTIONS).invoke(withoutState(history), { tools })

    console.log(`${OPUS} second call input tokens: kept ${kept.usage.inputTokens}, dropped ${dropped.usage.inputTokens}`)
    expect(kept.usage.inputTokens).toBeGreaterThan(dropped.usage.inputTokens)
  })

  it(`${SONNET}: a redacted_thinking block is kept and sent back`, async () => {
    const prompt = `${REDACTED_TRIGGER} Get the weather in Paris.`
    const first = await new Claude(SONNET, SONNET_OPTIONS).invoke([{ role: 'user', content: prompt }], { tools })
    expect(first.stopReason).toBe('tool_use')
    expect(storedKinds(first.toolCalls)).toContain('redacted_thinking')

    const second = await new Claude(SONNET, SONNET_OPTIONS).invoke(roundTrip(toolTurn(prompt, first.text, first.toolCalls)), { tools })

    expect(['end', 'tool_use']).toContain(second.stopReason)
  })

  it(`${OPUS}: history that holds only other providers' state is accepted`, async () => {
    const calls: ToolCall[] = [
      { id: 'call_1', name: 'get_weather', input: { city: 'Paris' }, providerState: { gemini: { thoughtSignature: 'c2tpcA==' } } },
      { id: 'call_2', name: 'get_weather', input: { city: 'Tokyo' }, providerState: { openai: { items: [{ type: 'reasoning', encrypted_content: 'gAAAA', summary: [] }] } } },
    ]

    const res = await new Claude(OPUS, OPUS_OPTIONS).invoke(toolTurn('Weather in Paris and Tokyo?', 'Checking both.', calls), { tools })

    expect(['end', 'tool_use']).toContain(res.stopReason)
  })
})
