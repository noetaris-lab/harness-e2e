import { Server } from '@modelcontextprotocol/sdk/server/index.js'
import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js'
import { ListToolsRequestSchema } from '@modelcontextprotocol/sdk/types.js'

// An MCP stdio server that connects, and then fails every tools/list request.
// Arguments are not read: a test passes a tag to find the process by its command line.

const server = new Server({ name: 'list-fails-fixture', version: '0.1.0' }, { capabilities: { tools: {} } })

server.setRequestHandler(ListToolsRequestSchema, async () => {
  throw new Error('tool listing is broken')
})

await server.connect(new StdioServerTransport())
