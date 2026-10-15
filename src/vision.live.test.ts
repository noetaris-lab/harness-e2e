import { describe, it, expect } from 'vitest'
import { readFileSync } from 'node:fs'
import { Claude } from '@noetaris/harness-anthropic'
import { OpenAI } from '@noetaris/harness-openai'
import { Gemini } from '@noetaris/harness-google'
import { Ollama } from '@noetaris/harness-ollama'

// -----------------------------------------------------------------------
// Live vision tests: send a real image to a real provider and check that the
// model read it. Run with `pnpm test:live` (never part of `pnpm test`).
//
// Each provider runs only when its variables are set, in the shell or in the
// gitignored e2e/.env. Model names have no default on purpose (they go stale).
//
//   Anthropic  ANTHROPIC_API_KEY + LIVE_ANTHROPIC_MODEL
//   OpenAI     OPENAI_API_KEY    + LIVE_OPENAI_MODEL
//   Gemini     GEMINI_API_KEY    + LIVE_GEMINI_MODEL
//   Ollama     LIVE_OLLAMA_MODEL (a vision model) and a reachable server
//              (OLLAMA_API_BASE, default http://localhost:11434)
//
// A provider that is enabled and fails FAILS the run; it is never skipped.
//
// Fixture: fixtures/digits-358.png, 256x128, black "358" on white (Python PIL,
// DejaVuSans-Bold 96 px).
// -----------------------------------------------------------------------

type Invoke = Claude['invoke']
type Msgs = Parameters<Invoke>[0]
type Tools = NonNullable<NonNullable<Parameters<Invoke>[1]>['tools']>
type Llm = { invoke: Invoke }

const IMAGE_DATA = readFileSync(new URL('../fixtures/digits-358.png', import.meta.url)).toString('base64')
const OLLAMA_BASE = process.env['OLLAMA_API_BASE'] ?? 'http://localhost:11434'

async function ollamaReachable(): Promise<boolean> {
  try {
    const res = await fetch(`${OLLAMA_BASE}/api/version`, { signal: AbortSignal.timeout(2000) })
    return res.ok
  } catch {
    return false
  }
}

interface Provider {
  name: string
  // why the provider is skipped, or null when it is enabled
  skipReason: string | null
  make: () => Llm
}

function needs(...names: string[]): string | null {
  const missing = names.filter((n) => !process.env[n])
  return missing.length === 0 ? null : `set ${missing.join(' and ')}`
}

const ollamaModel = process.env['LIVE_OLLAMA_MODEL']
const ollamaSkip =
  needs('LIVE_OLLAMA_MODEL') ?? ((await ollamaReachable()) ? null : `Ollama server not reachable at ${OLLAMA_BASE}`)

const providers: Provider[] = [
  {
    name: 'Anthropic',
    skipReason: needs('ANTHROPIC_API_KEY', 'LIVE_ANTHROPIC_MODEL'),
    // no temperature: newer Claude models reject it
    make: () => new Claude(process.env['LIVE_ANTHROPIC_MODEL']!),
  },
  {
    name: 'OpenAI',
    skipReason: needs('OPENAI_API_KEY', 'LIVE_OPENAI_MODEL'),
    make: () => new OpenAI(process.env['LIVE_OPENAI_MODEL']!, { temperature: 0 }),
  },
  {
    name: 'Gemini',
    skipReason: needs('GEMINI_API_KEY', 'LIVE_GEMINI_MODEL'),
    make: () => new Gemini(process.env['LIVE_GEMINI_MODEL']!, { temperature: 0 }),
  },
  {
    name: 'Ollama',
    skipReason: ollamaSkip,
    // maxTokens leaves room for a thinking model
    make: () => new Ollama(ollamaModel!, { baseUrl: OLLAMA_BASE, temperature: 0, maxTokens: 2000 }),
  },
]

const ENTRY_CODE_TOOL: Tools = [
  {
    name: 'get_entry_code',
    description: 'Returns the entry code for the current request.',
    inputSchema: { type: 'object', properties: {} },
  },
]

const imageBlock = { type: 'image' as const, data: IMAGE_DATA, mediaType: 'image/png' }

describe('Vision (live)', () => {
  for (const p of providers) {
    describe.skipIf(p.skipReason !== null)(p.skipReason === null ? p.name : `${p.name} (skipped: ${p.skipReason})`, () => {

      it('T1 sees the image', async () => {
        // arrange
        const llm = p.make()
        const messages: Msgs = [
          {
            role: 'user',
            content: [
              { type: 'text', text: 'What number is shown in the image? Answer with just the number.' },
              imageBlock,
            ],
          },
        ]

        // act
        const res = await llm.invoke(messages)

        // assert
        expect(res.text, `reply was: ${res.text}`).toContain('358')
      })

      it('T2 keeps the image through a tool round trip', async () => {
        // arrange
        const llm = p.make()
        const userTurn: Msgs[number] = {
          role: 'user',
          content: [
            {
              type: 'text',
              text: 'Look at the image. First call the tool get_entry_code. After it answers, reply in one line with the number shown in the image and the entry code.',
            },
            imageBlock,
          ],
        }

        // act: step 1, the model asks for the tool
        const step1 = await llm.invoke([userTurn], { tools: ENTRY_CODE_TOOL })

        // assert
        expect(step1.stopReason, `step 1 reply was: ${step1.text}`).toBe('tool_use')
        expect(step1.toolCalls[0]?.name).toBe('get_entry_code')

        // act: step 2. The history is built here, not echoed: the assistant content is empty and the
        // tool takes no arguments, so the image is the only place "358" can come from.
        const step2 = await llm.invoke(
          [
            userTurn,
            { role: 'assistant', content: '', toolCalls: step1.toolCalls },
            { role: 'tool', toolCallId: step1.toolCalls[0]!.id, content: 'entry 907' },
          ],
          { tools: ENTRY_CODE_TOOL },
        )

        // assert
        expect(step2.stopReason, `step 2 reply was: ${step2.text}`).toBe('end')
        expect(step2.text, `step 2 reply was: ${step2.text}`).toContain('907')
        expect(step2.text, `step 2 reply was: ${step2.text}`).toContain('358')
      })
    })
  }
})
