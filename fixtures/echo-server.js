import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js'
import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js'
import { z } from 'zod'

// Optional first argument: a tag put before every echoed message (`<tag>:<message>`),
// so that a test with several echo servers can tell which one answered.
const tag = process.argv[2]

const server = new McpServer({ name: 'echo-fixture', version: '0.1.0' })

server.registerTool(
  'echo',
  { description: 'Echoes the input back', inputSchema: { message: z.string() } },
  ({ message }) => ({ content: [{ type: 'text', text: tag === undefined ? message : `${tag}:${message}` }] }),
)

const transport = new StdioServerTransport()
await server.connect(transport)
