import { describe, it, expect, beforeAll, afterAll } from 'vitest'
import { fileURLToPath } from 'node:url'
import { Client } from '@modelcontextprotocol/sdk/client/index.js'
import { StdioClientTransport } from '@modelcontextprotocol/sdk/client/stdio.js'
import { createHarness, createAgent, field, required } from '@noetaris/harness'
import { InMemorySessionStore } from '@noetaris/harness-store'
import { MCPClient, MCPManager, MCPNotConnectedError, MCPToolNotFoundError } from '@noetaris/harness-mcp'
import { MockClaude } from './mock-claude.js'

// -----------------------------------------------------------------------
// Group 1: Fixture Server Protocol (raw SDK client, independent of MCPManager)
// -----------------------------------------------------------------------

describe('MCPScenario', () => {

  describe('Fixture Server Protocol', () => {

    let sdkClient: Client

    beforeAll(async () => {
      const fixtureAbsPath = fileURLToPath(new URL('../fixtures/echo-server.js', import.meta.url))
      sdkClient = new Client({ name: 'e2e-test-fixture', version: '0.0.1' })
      const transport = new StdioClientTransport({ command: 'node', args: [fixtureAbsPath] })
      await sdkClient.connect(transport)
    })

    afterAll(async () => {
      await sdkClient.close()
    })

    it('returns exactly one tool named echo with required message field when listTools() is called', async () => {
      // arrange — sdkClient connected in beforeAll

      // act
      const result = await sdkClient.listTools()

      // assert
      expect(result.tools).toHaveLength(1)
      expect(result.tools[0]?.name).toBe('echo')
      expect(result.tools[0]?.inputSchema.required).toContain('message')
    })

    it('returns content[0].text equals hello when callTool echo is called with message hello', async () => {
      // arrange — same sdkClient connected in beforeAll

      // act
      const raw = await sdkClient.callTool({ name: 'echo', arguments: { message: 'hello' } })
      // as: SDK callTool returns [x: string]: unknown index signature which conflicts with noUncheckedIndexedAccess
      const result = raw as { content: Array<{ type: string; text?: string }> }

      // assert
      expect(result.content).toHaveLength(1)
      expect(result.content[0]?.type).toBe('text')
      expect((result.content[0] as { type: 'text'; text: string }).text).toBe('hello') // as: content items are typed as union; discriminate to text variant for assertion
    })

  })

  // -----------------------------------------------------------------------
  // Groups 2–4: Integration — MCPManager, agent dispatch, teardown
  // -----------------------------------------------------------------------

  describe('Integration', () => {

    type ToolCall = { id: string; name: string; input: unknown }
    type E2ECtx = { llm: MockClaude; mcp: MCPManager; mcpClient: MCPClient }

    let mcpClient: MCPClient
    let manager: MCPManager
    let sdkClient: MCPClient
    let disconnected: boolean

    beforeAll(async () => {
      const fixtureAbsPath = fileURLToPath(new URL('../fixtures/echo-server.js', import.meta.url))

      // MCPClient + MCPManager for tool discovery and callTool()
      mcpClient = await MCPClient.fromStdio({ command: 'node', args: [fixtureAbsPath] })
      manager = new MCPManager([mcpClient])

      // sdkClient is the same MCPClient — used for callTool() via ctx.mcpClient and
      // for the disconnect teardown in Case 4.1 (manager.tools() must throw after disconnect)
      sdkClient = mcpClient

      disconnected = false
    })

    afterAll(async () => {
      if (!disconnected) {
        await mcpClient.disconnect()
      }
    })

    // -----------------------------------------------------------------------
    // Group 2: MCPManager Tool Discovery
    // -----------------------------------------------------------------------

    it('returns array containing a tool named echo when manager.tools() is called after connection', () => {
      // arrange — manager established in beforeAll

      // act
      const tools = manager.tools()

      // assert
      expect(tools.some(t => t.name === 'echo')).toBe(true)
    })

    // -----------------------------------------------------------------------
    // Group 3: Agent Tool Dispatch (Integration)
    // -----------------------------------------------------------------------

    describe('Agent Tool Dispatch', () => {

      let mockClaude: MockClaude
      let agentResult: { signal: string; state: Record<string, unknown> }

      beforeAll(async () => {
        // Two-invocation pattern: first response returns tool call, second ends turn
        mockClaude = new MockClaude([
          { toolCalls: [{ id: 'tc-1', name: 'echo', input: { message: 'hello' } }], stopReason: 'tool_use', text: null },
          { toolCalls: [], stopReason: 'end', text: 'done' },
        ])

        const schema = {
          toolResult: field<string | null>({ default: () => null }),
        }

        const h = createHarness<E2ECtx>()(schema)
          .provide('llm', required())
          .provide('mcp', required())
          .provide('mcpClient', required())
          .store({ session: new InMemorySessionStore() })
          .loop((loop) => {
            loop.start().step('call-tool', {
              run: async (_state, ctx) => {
                const tools = ctx.mcp.tools()
                const response = await ctx.llm.invoke([], { tools })
                const toolCall = response.toolCalls[0] as ToolCall // as: toolCalls is unknown[]; MockClaude guarantees this element matches ToolCall shape
                const result = await ctx.mcpClient.callTool({
                  name: toolCall.name,
                  arguments: toolCall.input as Record<string, unknown>, // as: ToolCall.input is unknown; echo tool expects a string-keyed record
                })
                const resultText = (result.content[0] as { type: 'text'; text: string }).text // as: content items are typed as union; discriminate to text variant
                // Second invocation with tool-result message (two-invocation pattern)
                await ctx.llm.invoke(
                  [{ role: 'tool' as const, toolCallId: toolCall.id, content: resultText }],
                  { tools },
                )
                return { toolResult: resultText }
              },
              route: () => 'done',
            }).on('done').end()
          })

        const agent = createAgent('e2e-mcp-scenario', h, {
          llm: mockClaude,
          mcp: manager,
          mcpClient: sdkClient,
        })

        agentResult = await agent.run({}, {}) as { signal: string; state: Record<string, unknown> } // as: RunOutcome<S> is generic; cast to concrete shape for assertion access
      })

      it('resolves with signal done and state.toolResult equals hello after a full tool dispatch cycle', () => {
        // arrange — agentResult captured in beforeAll

        // act
        const { signal, state } = agentResult

        // assert
        expect(signal).toBe('done')
        expect(state['toolResult']).toBe('hello')
      })

      it('includes a tool-result message for tc-1 in MockClaude.lastMessages after the run', () => {
        // arrange — same mockClaude from beforeAll

        // act
        const messages = mockClaude.lastMessages

        // assert
        expect(messages.some(m => m.role === 'tool' && 'toolCallId' in m && m.toolCallId === 'tc-1')).toBe(true)
      })

    })

    // -----------------------------------------------------------------------
    // Group 4: Connection Teardown (placed last to avoid affecting prior groups)
    // -----------------------------------------------------------------------

    it('skips the client in manager.tools() and rejects a call to its tool with MCPNotConnectedError after sdkClient.disconnect()', async () => {
      // arrange — sdkClient from outer beforeAll; this it() is last in the integration describe

      // act
      await sdkClient.disconnect()
      disconnected = true
      const listed = manager.tools()
      const attempt = manager.callTool({ name: 'echo', arguments: { message: 'hello' } })

      // assert
      expect(listed).toEqual([])
      await expect(attempt).rejects.toBeInstanceOf(MCPNotConnectedError)
    })

  })

  // -----------------------------------------------------------------------
  // Two servers with a tool of the same bare name: the manager executes the
  // model's tool calls by the full name
  // -----------------------------------------------------------------------

  describe('Tool calls through MCPManager with two servers', () => {

    type ToolCall = { id: string; name: string; input: unknown }
    type ManagerCtx = { llm: MockClaude; mcp: MCPManager }

    let alpha: MCPClient
    let beta: MCPClient
    let manager: MCPManager
    let mockClaude: MockClaude
    let agentResult: { signal: string; state: Record<string, unknown> }

    beforeAll(async () => {
      const fixtureAbsPath = fileURLToPath(new URL('../fixtures/echo-server.js', import.meta.url))
      alpha = await MCPClient.fromStdio({ command: 'node', args: [fixtureAbsPath, 'from-alpha'], prefix: 'alpha' })
      beta = await MCPClient.fromStdio({ command: 'node', args: [fixtureAbsPath, 'from-beta'], prefix: 'beta' })
      manager = new MCPManager([alpha, beta])

      const [alphaTool, betaTool] = manager.tools()

      // The model answers with one call per server, by the names it was given
      mockClaude = new MockClaude([
        {
          toolCalls: [
            { id: 'tc-alpha', name: alphaTool!.name, input: { message: 'hello' } },
            { id: 'tc-beta', name: betaTool!.name, input: { message: 'hello' } },
          ],
          stopReason: 'tool_use',
          text: null,
        },
        { toolCalls: [], stopReason: 'end', text: 'done' },
      ])

      const schema = {
        toolResults: field<string[]>({ default: () => [] }),
      }

      const h = createHarness<ManagerCtx>()(schema)
        .provide('llm', required())
        .provide('mcp', required())
        .store({ session: new InMemorySessionStore() })
        .loop((loop) => {
          loop.start().step('call-tools', {
            run: async (_state, ctx) => {
              const tools = ctx.mcp.tools()
              const response = await ctx.llm.invoke([], { tools })
              const toolCalls = response.toolCalls as ToolCall[] // as: toolCalls is unknown[]; MockClaude guarantees the ToolCall shape
              const toolMessages = await Promise.all(toolCalls.map(async (toolCall) => {
                const result = await ctx.mcp.callTool({
                  name: toolCall.name,
                  arguments: toolCall.input as Record<string, unknown>, // as: ToolCall.input is unknown; echo expects a string-keyed record
                })
                return { role: 'tool' as const, toolCallId: toolCall.id, content: result.content[0]?.text ?? '' }
              }))
              await ctx.llm.invoke(toolMessages, { tools })
              return { toolResults: toolMessages.map(m => m.content) }
            },
            route: () => 'done',
          }).on('done').end()
        })

      const agent = createAgent('e2e-mcp-manager-call-tool', h, { llm: mockClaude, mcp: manager })

      agentResult = await agent.run({}, {}) as { signal: string; state: Record<string, unknown> } // as: RunOutcome<S> is generic; cast to concrete shape for assertion access
    })

    afterAll(async () => {
      await alpha.disconnect()
      await beta.disconnect()
    })

    it('lists the echo tool of each server under its own full name', () => {
      // arrange — manager established in beforeAll

      // act
      const names = manager.tools().map(t => t.name)

      // assert
      expect(names).toHaveLength(2)
      expect(new Set(names).size).toBe(2)
      expect(names.every(n => n.startsWith('alpha') || n.startsWith('beta'))).toBe(true)
    })

    it('executes each tool call of the model on the server that owns the full name', () => {
      // arrange — agentResult captured in beforeAll

      // act
      const { signal, state } = agentResult

      // assert
      expect(signal).toBe('done')
      expect(state['toolResults']).toEqual(['from-alpha:hello', 'from-beta:hello'])
    })

    it('gives the model one tool-result message per tool call', () => {
      // arrange — same mockClaude from beforeAll

      // act
      const ids = mockClaude.lastMessages.flatMap(m => (m.role === 'tool' && 'toolCallId' in m ? [m.toolCallId] : []))

      // assert
      expect(ids).toEqual(['tc-alpha', 'tc-beta'])
    })

    it('rejects a bare name that both servers have', async () => {
      // arrange — manager established in beforeAll

      // act
      const attempt = manager.callTool({ name: 'echo', arguments: { message: 'hello' } })

      // assert
      await expect(attempt).rejects.toBeInstanceOf(MCPToolNotFoundError)
    })

  })

})
