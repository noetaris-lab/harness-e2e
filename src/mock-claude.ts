import type { Observer, StepContext } from '@noetaris/harness'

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
  private observer: Observer | null
  private stepCtx: StepContext | null

  constructor(responses?: LLMResponse | LLMResponse[]) {
    this.lastMessages = []
    this.queue = []
    this.observer = null
    this.stepCtx = null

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

  bindObserver(observer: Observer): void {
    this.observer = observer
  }

  setStepContext(ctx: StepContext): void {
    this.stepCtx = ctx
  }

  async invoke(messages: Message[], _options?: { tools?: Tool[] }): Promise<LLMResponse> {
    if (this.queue.length === 0) {
      throw new MockClaudeEmptyQueueError()
    }

    this.lastMessages = messages

    // Sticky-last: dequeue only when more than one response remains
    const response = this.queue.length > 1 ? this.queue.shift()! : this.queue[0]!

    if (this.observer !== null) {
      if (this.stepCtx === null) {
        throw new Error('MockClaude: observer is set but setStepContext() was never called')
      }
      this.observer.onEvent?.(this.stepCtx, 'llm.response', {
        tokens: { input: 0, output: 0 },
        modelId: 'mock',
        providerName: 'mock',
        stopReason: response.stopReason,
      })
    }

    return response
  }
}
