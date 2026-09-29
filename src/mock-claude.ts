import { randomUUID } from 'node:crypto'
import type { TelemetryContext } from '@noetaris/harness'

// LLM and LLMResponse shapes — re-declared structurally to avoid importing @noetaris/harness-types
// (not linked in e2e; structural typing in TypeScript makes the implements clause unnecessary)

type Message =
  | { role: 'user'; content: string }
  | { role: 'assistant'; content: string; toolCalls?: ToolCall[] }
  | { role: 'tool'; toolCallId: string; content: string }

type ToolCall = { id: string; name: string; input: unknown }

type Tool = { name: string; description: string; inputSchema: Record<string, unknown> }

type LLMResponse = {
  text: string | null
  toolCalls: ToolCall[]
  stopReason: string
}

export class MockClaudeEmptyQueueError extends Error {
  constructor() {
    super('MockClaude has no responses configured — call enqueue() before invoke')
    this.name = 'MockClaudeEmptyQueueError'
  }
}

export class MockClaude {
  lastMessages: Message[]
  private queue: LLMResponse[]

  constructor(responses?: LLMResponse | LLMResponse[]) {
    this.lastMessages = []
    this.queue = []

    if (responses !== undefined) {
      this.enqueue(responses)
    }
  }

  enqueue(response: LLMResponse | LLMResponse[]): void {
    if (Array.isArray(response)) {
      this.queue.push(...response)
    } else {
      this.queue.push(response)
    }
  }

  withTelemetry(tc: TelemetryContext): { invoke: MockClaude['invoke'] } {
    return { invoke: (messages, options) => this.invoke(messages, { ...options, telemetry: tc }) }
  }

  async invoke(messages: Message[], options?: { tools?: Tool[]; telemetry?: TelemetryContext }): Promise<LLMResponse> {
    if (this.queue.length === 0) {
      throw new MockClaudeEmptyQueueError()
    }

    this.lastMessages = messages

    // Sticky-last: dequeue only when more than one response remains
    const response = this.queue.length > 1 ? this.queue.shift()! : this.queue[0]!

    const tc = options?.telemetry
    tc?.observer.onEvent?.(tc.stepContext, 'llm.response', {
      tokens: { input: 0, output: 0 },
      modelId: 'mock',
      providerName: 'mock',
      stopReason: response.stopReason,
      callId: randomUUID(),
    })

    return response
  }
}
