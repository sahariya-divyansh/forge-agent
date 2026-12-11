# Model Context Protocol

MCP is an open protocol for connecting models to tools. Forge implements it by
hand in `forge/mcp.py` as JSON-RPC 2.0 messages, one per line, over a
subprocess's stdin and stdout.

## Forge as an MCP server

`forge mcp-serve` answers `initialize`, `tools/list` and `tools/call`, exposing the
file and search tools to any MCP client such as Claude Desktop or an IDE.
The shell tool is hidden unless `--allow-dangerous` is passed.

## Forge as an MCP client

`forge chat --mcp "COMMAND"` starts an MCP server, performs the initialize
handshake, lists its tools and registers each one in the tool registry with the
server's name as a prefix. Remote tools are treated as dangerous, so they need
approval, because their behaviour is outside Forge's control.
