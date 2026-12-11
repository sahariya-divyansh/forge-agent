"""Model Context Protocol (MCP), implemented by hand over stdio JSON-RPC.

- serve_stdio: expose Forge's tools to any MCP client (Claude Desktop, IDEs...)
- MCPClient:  connect to any MCP server and use its tools inside Forge
"""
from __future__ import annotations

import json
import subprocess
import sys
from typing import IO, Any

from .tools import Tool, ToolRegistry

PROTOCOL_VERSION = "2025-06-18"


def _send(out: IO[str], msg: dict) -> None:
    out.write(json.dumps(msg) + "\n")
    out.flush()


def serve_stdio(registry: ToolRegistry, name: str = "forge", version: str = "0.1.0",
                stdin: IO[str] | None = None, stdout: IO[str] | None = None) -> None:
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    for line in stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            _send(stdout, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
            continue
        rid, method, params = req.get("id"), req.get("method"), req.get("params") or {}
        if rid is None:
            continue  # notification (e.g. notifications/initialized): no reply
        if method == "initialize":
            result: Any = {
                "protocolVersion": params.get("protocolVersion", PROTOCOL_VERSION),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": name, "version": version},
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": [{"name": t.name, "description": t.description, "inputSchema": t.parameters}
                                for t in registry]}
        elif method == "tools/call":
            text, is_error = registry.call(params.get("name", ""), params.get("arguments") or {})
            result = {"content": [{"type": "text", "text": text}], "isError": is_error}
        else:
            _send(stdout, {"jsonrpc": "2.0", "id": rid,
                           "error": {"code": -32601, "message": f"Method not found: {method}"}})
            continue
        _send(stdout, {"jsonrpc": "2.0", "id": rid, "result": result})


class MCPError(RuntimeError):
    pass


class MCPClient:
    def __init__(self, command: list[str], env: dict[str, str] | None = None):
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, env=env, bufsize=1)
        self._id = 0
        self.server_info = self.request("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "forge", "version": "0.1.0"},
        })
        _send(self.proc.stdin, {"jsonrpc": "2.0", "method": "notifications/initialized"})

    def request(self, method: str, params: dict | None = None) -> Any:
        self._id += 1
        rid = self._id
        _send(self.proc.stdin, {"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise MCPError(f"MCP server exited while waiting for '{method}'")
            msg = json.loads(line)
            if msg.get("id") != rid:
                continue  # server notification or unrelated message
            if "error" in msg:
                raise MCPError(msg["error"].get("message", str(msg["error"])))
            return msg["result"]

    def list_tools(self) -> list[dict]:
        return self.request("tools/list")["tools"]

    def call_tool(self, name: str, arguments: dict) -> tuple[str, bool]:
        res = self.request("tools/call", {"name": name, "arguments": arguments})
        text = "\n".join(c.get("text", "") for c in res.get("content", []) if c.get("type") == "text")
        return text, bool(res.get("isError"))

    def register_into(self, registry: ToolRegistry, prefix: str = "", dangerous: bool = True) -> list[str]:
        """Add every remote tool to a registry. Remote tools need approval by default."""
        names = []
        for t in self.list_tools():
            def fn(_remote: str = t["name"], **kwargs: Any) -> str:
                text, is_error = self.call_tool(_remote, kwargs)
                if is_error:
                    raise MCPError(text)
                return text

            schema = t.get("inputSchema") or {"type": "object", "properties": {}}
            registry.add(Tool(prefix + t["name"], t.get("description", ""), schema, fn, dangerous))
            names.append(prefix + t["name"])
        return names

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
