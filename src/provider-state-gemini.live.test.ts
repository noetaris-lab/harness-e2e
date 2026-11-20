import { describe, it, expect } from 'vitest'
import { Gemini } from '@noetaris/harness-google'
import type { Message, Tool } from '@noetaris/harness-types'

// -----------------------------------------------------------------------
// Live thought-signature tests: the tool loop goes on from a new Gemini instance, after the
// history went through JSON as a session store does. Run with `pnpm test:live`.
//
// Needs GEMINI_API_KEY + LIVE_GEMINI_MODEL. Gemini 3 and later require signatures, so a
// Gemini 3+ model (for example gemini-3.8-flash) is the case that matters; a Gemini 2.5
// model must keep working too. When the variables are set, a failure fails the run.
// -----------------------------------------------------------------------

const model = process.env['LIVE_GEMINI_MODEL']
const skip = !process.env['GEMINI_API_KEY'] || !model

const weather: Tool = {
  name: 'get_weather',
  description: 'Get the current weather for a city.',
  inputSchema: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
}

const ask: Message = { role: 'user', content: 'What is the weather in Hanoi? Use the tool.' }

describe.skipIf(skip)(`Gemini thought signatures, live (${model})`, () => {

  it('a new instance finishes the tool loop from a history that went through JSON', async () => {
    const first = await new Gemini(model!).invoke([ask], { tools: [weather] })
    expect(first.stopReason).toBe('tool_use')
    const call = first.toolCalls[0]!

    const history = JSON.parse(JSON.stringify([
      ask,
      { role: 'assistant', content: first.text, toolCalls: first.toolCalls },
      { role: 'tool', toolCallId: call.id, content: '{"tempC": 31, "sky": "sunny"}' },
    ])) as Message[]
    const stored = await new Gemini(model!).invoke(history, { tools: [weather] })

    // the same history with the stored state dropped, so the adapter sends the dummy signature
    const bare = history.map((m): Message => m.role === 'assistant' && m.toolCalls !== undefined
      ? { ...m, toolCalls: m.toolCalls.map(({ id, name, input }) => ({ id, name, input })) }
      : m)
    const dummy = await new Gemini(model!).invoke(bare, { tools: [weather] })

    console.log(`[${model}] signature stored: ${call.providerState !== undefined}; prompt tokens with it ${stored.usage.inputTokens}, with the dummy ${dummy.usage.inputTokens}`)
    expect(stored.stopReason).toBe('end')
    expect(stored.text).not.toBe('')
    expect(dummy.stopReason).toBe('end')
  })

  it('accepts a tool loop from another provider, with no Gemini state on the calls', async () => {
    const history: Message[] = [
      ask,
      {
        role: 'assistant',
        content: 'I will check the weather.',
        toolCalls: [{
          id: 'toolu_01A2B3C4D5E6F7G8H9',
          name: 'get_weather',
          input: { city: 'Hanoi' },
          providerState: { anthropic: { blocks: [{ type: 'thinking', thinking: 'Use the tool.', signature: 'not-a-gemini-signature' }] } },
        }],
      },
      { role: 'tool', toolCallId: 'toolu_01A2B3C4D5E6F7G8H9', content: '{"tempC": 31, "sky": "sunny"}' },
    ]

    const res = await new Gemini(model!).invoke(history, { tools: [weather] })

    expect(res.stopReason).toBe('end')
    expect(res.text).not.toBe('')
  })

})
