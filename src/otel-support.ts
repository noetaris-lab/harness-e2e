import { expect } from 'vitest'
import type { InMemorySpanExporter, ReadableSpan } from '@opentelemetry/sdk-trace-base'
import { MetricReader, type MetricData } from '@opentelemetry/sdk-metrics'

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
  return { spansNamed, spanNamed, idOf, parentOf }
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
