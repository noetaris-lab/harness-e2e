import { randomUUID } from 'node:crypto'
import type { TelemetryContext } from '@noetaris/harness'

// LLM shapes re-declared structurally on purpose: tests enqueue partial responses (no `usage`,
// free-form `stopReason`) that the strict `@noetaris/harness-types` LLMResponse would reject.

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

const MODEL_ID = 'mock'
const PROVIDER_NAME = 'mock'

export class MockClaudeEmptyQueueError extends Error {
  constructor() {
    super('MockClaude has no responses configured — call enqueue() before invoke')
    this.name = 'MockClaudeEmptyQueueError'
  }
}

/**
 * A test LLM with a response queue. Each `invoke` reports like a real adapter: `llm.request`,
 * then the answer inside the request's scope, then `llm.response` — or `llm.error` when it
 * throws (e.g. an empty queue), with the same callId, before the error propagates.
 */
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
    const tc = options?.telemetry
    const callId = randomUUID()
    tc?.observer.onEvent?.(tc.stepContext, 'llm.request', { callId, modelId: MODEL_ID, providerName: PROVIDER_NAME })

    const respond = async (): Promise<LLMResponse> => {
      if (this.queue.length === 0) {
        throw new MockClaudeEmptyQueueError()
      }
      // Sticky-last: dequeue only when more than one response remains
      return this.queue.length > 1 ? this.queue.shift()! : this.queue[0]!
    }

    let response: LLMResponse
    try {
      response = tc !== undefined ? await tc.within('llm.request', { callId }, respond) : await respond()
      this.lastMessages = messages
    } catch (error) {
      tc?.observer.onEvent?.(tc.stepContext, 'llm.error', { callId, modelId: MODEL_ID, providerName: PROVIDER_NAME, error })
      throw error
    }

    tc?.observer.onEvent?.(tc.stepContext, 'llm.response', {
      callId,
      tokens: { input: 0, output: 0 },
      modelId: MODEL_ID,
      providerName: PROVIDER_NAME,
      stopReason: response.stopReason,
    })

    return response
  }
}
