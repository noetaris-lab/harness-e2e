import { expect } from 'vitest'
import type { InMemorySpanExporter, ReadableSpan } from '@opentelemetry/sdk-trace-base'
import { MetricReader, type MetricData } from '@opentelemetry/sdk-metrics'
import { createHarness, createAgent, field, type StepDef } from '@noetaris/harness'
import { InMemorySessionStore } from '@noetaris/harness-store'

/** Lookups over the spans an in-memory exporter has received. */
export function spanFinder(exporter: InMemorySpanExporter) {
  const spansNamed = (name: string): ReadableSpan[] => exporter.getFinishedSpans().filter((s) => s.name === name)
  const spanNamed = (name: string): ReadableSpan => {
    const found = spansNamed(name)
    expect(found, `exactly one span named "${name}"`).toHaveLength(1)
    return found[0]!
  }
  const idOf = (span: ReadableSpan): string => span.spanContext().spanId
  /** The exported span this span was started under. */
  const parentOf = (span: ReadableSpan): ReadableSpan | undefined => {
    const parentId = span.parentSpanContext?.spanId
    return exporter.getFinishedSpans().find((s) => idOf(s) === parentId)
  }
  /** Every root span of an agent's runs, in start order. */
  const rootSpans = (agentId: string): ReadableSpan[] =>
    spansNamed(`harness.run ${agentId}`).sort((a, b) => a.startTime[0] - b.startTime[0] || a.startTime[1] - b.startTime[1])
  return { spansNamed, spanNamed, idOf, parentOf, rootSpans }
}

/** What a later root span should point back to. */
export type RunLinkRef =
  | { readonly type: 'resumed_from'; readonly runId: string }
  | { readonly type: 'branched_from'; readonly sessionId: string; readonly runId: string }
  | { readonly type: 'continued_from'; readonly runId: string }

/**
 * `later` is a root span in its own trace with exactly one link, to `earlier`'s span context,
 * typed `ref.type`, and carries the matching `harness.resumed_from.*` / `harness.branched_from.*` attributes.
 */
export function expectLinkedTo(later: ReadableSpan, earlier: ReadableSpan, ref: RunLinkRef): void {
  expect(later.links, `${later.name} has exactly one link`).toHaveLength(1)
  const link = later.links[0]!
  expect(link.context.traceId).toBe(earlier.spanContext().traceId)
  expect(link.context.spanId).toBe(earlier.spanContext().spanId)
  expect(link.attributes?.['harness.link.type']).toBe(ref.type)
  expect(later.spanContext().traceId, 'each segment is its own trace').not.toBe(earlier.spanContext().traceId)
  if (ref.type === 'resumed_from') {
    expect(later.attributes['harness.resumed_from.run_id']).toBe(ref.runId)
  } else if (ref.type === 'continued_from') {
    expect(later.attributes['harness.continued_from.run_id']).toBe(ref.runId)
    expect(later.attributes).not.toHaveProperty('harness.resumed_from.run_id')
  } else {
    expect(later.attributes['harness.branched_from.session_id']).toBe(ref.sessionId)
    expect(later.attributes['harness.branched_from.run_id']).toBe(ref.runId)
    expect(later.attributes).not.toHaveProperty('harness.resumed_from.run_id')
  }
}

/** A metric reader the test pulls from with `metrics()`; no timers. */
export class PullMetricReader extends MetricReader {
  protected override async onForceFlush(): Promise<void> {}
  protected override async onShutdown(): Promise<void> {}

  async metrics(): Promise<MetricData[]> {
    const { resourceMetrics } = await this.collect()
    return resourceMetrics.scopeMetrics.flatMap((s) => s.metrics)
  }
}

// -----------------------------------------------------------------------
// A caller that resumes a sub agent across its own runs
// -----------------------------------------------------------------------

type StepCtx = Parameters<NonNullable<StepDef['run']>>[1]

/** A sub agent that interrupts (q1) and then ends. */
export function subAgent() {
  const h = createHarness<Record<string, never>>()({ done: field<boolean>({ default: () => false }) })
    .store({ session: new InMemorySessionStore() })
    .loop((loop) => {
      loop.start()
        .step('ask', { run: async (_s, ctx) => { await ctx.interrupt('sub?', 'q1'); return {} } })
        .step('finish', { run: async () => ({ done: true }), route: () => 'done' })
        .on('done').end()
    })
  return createAgent('sub', h, {})
}

/** A one-step agent whose step `work` runs `work(ctx)`. */
export function callerAgent(work: (ctx: StepCtx) => Promise<void>) {
  const h = createHarness<Record<string, never>>()({ done: field<boolean>({ default: () => false }) })
    .loop((loop) => {
      loop.start().step('work', {
        run: async (_state, ctx) => {
          await work(ctx as StepCtx) // as: the loop builder types ctx from the harness; the step ctx type is what work needs
          return { done: true }
        },
        route: () => 'done',
      }).on('done').end()
    })
  return createAgent('main', h, {})
}
