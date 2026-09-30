// A TelemetryContext `within` with no observer scope: runs the callback directly.
export const passthroughWithin = <T>(_type: string, _payload: unknown, fn: () => Promise<T>): Promise<T> => fn()
