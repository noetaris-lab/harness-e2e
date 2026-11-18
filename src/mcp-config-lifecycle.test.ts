import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest'
import { execFileSync } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { MCPManager } from '@noetaris/harness-mcp'

const ECHO_SERVER = fileURLToPath(new URL('../fixtures/echo-server.js', import.meta.url))
const LIST_FAILS_SERVER = fileURLToPath(new URL('../fixtures/list-fails-server.js', import.meta.url))

/** Process ids of the processes that have `tag` in their command line. */
function processesTagged(tag: string): number[] {
  try {
    return execFileSync('pgrep', ['-f', tag], { encoding: 'utf8' }).split('\n').filter(line => line !== '').map(Number)
  } catch {
    return [] // pgrep ends with status 1 when it finds nothing
  }
}

describe('MCP config files with stdio servers', () => {

  let dir: string
  let tag: string

  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), 'e2e-mcp-config-'))
    tag = `e2e-mcp-${randomUUID()}`
  })

  afterEach(() => {
    for (const pid of processesTagged(tag)) process.kill(pid, 'SIGKILL')
    rmSync(dir, { recursive: true, force: true })
  })

  it('MCPManager.fromConfig() leaves no child process when one of the servers fails to list its tools', async () => {
    // arrange
    const configPath = join(dir, 'mcp.config.json')
    writeFileSync(configPath, JSON.stringify({
      servers: [
        { transport: 'stdio', command: process.execPath, args: [ECHO_SERVER, tag], prefix: 'good' },
        { transport: 'stdio', command: process.execPath, args: [LIST_FAILS_SERVER, tag] },
      ],
    }))

    // act
    const attempt = MCPManager.fromConfig(configPath)

    // assert
    await expect(attempt).rejects.toThrow(/tool listing is broken/)
    expect(processesTagged(tag)).toEqual([])
  }, 20_000)

  it('watch() applies a change of a .mjs config file', async () => {
    // arrange
    const configPath = join(dir, 'mcp.config.mjs')
    const config = (prefix: string): string =>
      `export default { servers: [{ transport: 'stdio', command: ${JSON.stringify(process.execPath)}, args: [${JSON.stringify(ECHO_SERVER)}, '${tag}'], prefix: '${prefix}' }] }\n`
    writeFileSync(configPath, config('one'))
    const manager = await MCPManager.fromConfig(configPath)
    const errors: Error[] = []
    const stopWatching = await manager.watch(configPath, { onError: (err) => { errors.push(err) } })

    try {
      // act
      writeFileSync(configPath, config('two'))

      // assert
      await vi.waitFor(() => expect(manager.tools().map(t => t.name)).toEqual(['two__echo']), { timeout: 10_000, interval: 50 })
      const result = await manager.callTool({ name: 'two__echo', arguments: { message: 'hello' } })
      expect(result.content[0]?.text).toBe(`${tag}:hello`)
      // the server of the first load is closed: one child process is left
      await vi.waitFor(() => expect(processesTagged(tag)).toHaveLength(1), { timeout: 10_000, interval: 50 })
      expect(errors).toEqual([])
    } finally {
      await stopWatching()
      await manager.removeServer(process.execPath)
    }
    expect(processesTagged(tag)).toEqual([])
  }, 30_000)

})
