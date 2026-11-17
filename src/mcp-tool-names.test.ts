import { describe, it, expect, afterAll } from 'vitest'
import { fileURLToPath } from 'node:url'
import { createHarness, createAgent, field, required } from '@noetaris/harness'
import { MCPManager } from '@noetaris/harness-mcp'
import { MockClaude } from '@noetaris/harness-anthropic'
import type { LLM, LLMResponse } from '@noetaris/harness-types'

// -----------------------------------------------------------------------
// The names of prefixed MCP tools, as an agent hands them to the model and
// gets them back in tool calls. Anthropic and OpenAI accept only names that
// match ^[a-zA-Z0-9_-]{1,64}$.
// -----------------------------------------------------------------------

const PROVIDER_TOOL_NAME = /^[a-zA-Z0-9_-]{1,64}$/

const fixture = fileURLToPath(new URL('../fixtures/echo-server.js', import.meta.url))
const usage = { inputTokens: 1, outputTokens: 1 }

const managers: MCPManager[] = []

/** Two echo servers, `alpha` and `beta`, each added with `separator` (or with the default). */
async function twoServers(separator?: string): Promise<MCPManager> {
  const manager = new MCPManager([])
  managers.push(manager)
  for (const prefix of ['alpha', 'beta']) {
    await manager.addServer({
      command: 'node',
      args: [fixture, `from-${prefix}`],
      prefix,
      ...(separator !== undefined && { prefixSeparator: separator }),
    })
  }
  return manager
}

/**
 * Runs an agent that gives the model `manager.tools()` and executes the tool
 * calls the model answers with through `manager.callTool()`. The model calls
 * every tool it was given, by the name it was given.
 */
async function runAgent(manager: MCPManager): Promise<{ llm: MockClaude; given: string[]; results: string[] }> {
  const toolCalls = manager.tools().map((tool, i) => ({ id: `tc-${i}`, name: tool.name, input: { message: 'hello' } }))
  const responses: LLMResponse[] = [
    { text: '', toolCalls, stopReason: 'tool_use', usage },
    { text: 'done', toolCalls: [], stopReason: 'end', usage },
  ]
  const llm = new MockClaude(responses)
  const given: string[] = []

  const h = createHarness<{ llm: LLM; mcp: MCPManager }>()({ results: field<string[]>({ default: () => [] }) })
    .provide('llm', required())
    .provide('mcp', required())
    .loop((loop) => {
      loop.start().step('call-tools', {
        run: async (_state, ctx) => {
          const tools = ctx.mcp.tools()
          const response = await ctx.llm.invoke([{ role: 'user', content: 'echo hello on every server' }], { tools })
          given.push(...(llm.lastOptions.tools ?? []).map(t => t.name))
          const toolMessages = await Promise.all(response.toolCalls.map(async (toolCall) => {
            const result = await ctx.mcp.callTool({
              name: toolCall.name,
              arguments: toolCall.input as Record<string, unknown>, // as: ToolCall.input is unknown; echo expects a string-keyed record
            })
            return { role: 'tool' as const, toolCallId: toolCall.id, content: result.content[0]?.text ?? '' }
          }))
          await ctx.llm.invoke(toolMessages, { tools })
          return { results: toolMessages.map(m => m.content) }
        },
        route: () => 'done',
      }).on('done').end()
    })

  const outcome = await createAgent('e2e-mcp-tool-names', h, { llm, mcp: manager }).run({}, {})
  return { llm, given, results: outcome.state.results }
}

describe('names of prefixed MCP tools', () => {

  afterAll(async () => {
    for (const manager of managers) {
      await manager.removeServer('node')
      await manager.removeServer('node')
    }
  })

  it('gives the model names that Anthropic and OpenAI accept when no separator is set', async () => {
    // arrange
    const manager = await twoServers()

    // act
    const { given } = await runAgent(manager)

    // assert
    expect(given).toEqual(['alpha__echo', 'beta__echo'])
    for (const name of given) expect(name).toMatch(PROVIDER_TOOL_NAME)
  })

  it('executes the tool calls the model makes with those names on the right server', async () => {
    // arrange
    const manager = await twoServers()

    // act
    const { llm, results } = await runAgent(manager)

    // assert
    expect(results).toEqual(['from-alpha:hello', 'from-beta:hello'])
    expect(llm.lastMessages.map(m => (m.role === 'tool' ? m.toolCallId : null))).toEqual(['tc-0', 'tc-1'])
  })

  it('gives the model the names with "/" when prefixSeparator is "/", and executes them', async () => {
    // arrange
    const manager = await twoServers('/')

    // act
    const { given, results } = await runAgent(manager)

    // assert
    expect(given).toEqual(['alpha/echo', 'beta/echo'])
    for (const name of given) expect(name).not.toMatch(PROVIDER_TOOL_NAME)
    expect(results).toEqual(['from-alpha:hello', 'from-beta:hello'])
  })

  it('mixes servers with and without the option in one manager', async () => {
    // arrange
    const manager = new MCPManager([])
    managers.push(manager)
    await manager.addServer({ command: 'node', args: [fixture, 'from-alpha'], prefix: 'alpha' })
    await manager.addServer({ command: 'node', args: [fixture, 'from-beta'], prefix: 'beta', prefixSeparator: '-' })

    // act
    const { given, results } = await runAgent(manager)

    // assert
    expect(given).toEqual(['alpha__echo', 'beta-echo'])
    for (const name of given) expect(name).toMatch(PROVIDER_TOOL_NAME)
    expect(results).toEqual(['from-alpha:hello', 'from-beta:hello'])
  })

})
