"""Tool registry: turn plain Python functions into LLM-callable tools.

JSON schemas are generated from type hints and the docstring's Args: section,
so adding a tool is just writing a typed, documented function.
"""
from __future__ import annotations

import inspect
import json
import re
import typing
from dataclasses import dataclass
from typing import Any, Callable

_TYPE_MAP: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def _json_type(tp: Any) -> dict[str, Any]:
    origin = typing.get_origin(tp)
    if origin is typing.Union or str(origin) == "<class 'types.UnionType'>":
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        return _json_type(args[0]) if args else {"type": "string"}
    if origin in (list, tuple):
        args = typing.get_args(tp)
        schema: dict[str, Any] = {"type": "array"}
        if args:
            schema["items"] = _json_type(args[0])
        return schema
    if origin is dict:
        return {"type": "object"}
    return {"type": _TYPE_MAP.get(tp, "string")}


def _parse_docstring(doc: str) -> tuple[str, dict[str, str]]:
    lines = doc.strip().splitlines()
    desc_lines, params, in_args = [], {}, False
    for line in lines:
        stripped = line.strip()
        if stripped.lower() in ("args:", "arguments:", "parameters:"):
            in_args = True
            continue
        if in_args:
            m = re.match(r"(\w+)\s*(?:\(.*?\))?:\s*(.*)", stripped)
            if m:
                params[m.group(1)] = m.group(2)
            elif stripped and params:
                last = list(params)[-1]
                params[last] += " " + stripped
        elif stripped:
            desc_lines.append(stripped)
    return " ".join(desc_lines), params


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any]
    dangerous: bool = False  # requires user approval before running

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }

    @classmethod
    def from_function(cls, fn: Callable[..., Any], name: str | None = None, dangerous: bool = False) -> "Tool":
        description, param_docs = _parse_docstring(inspect.getdoc(fn) or fn.__name__)
        hints = typing.get_type_hints(fn)
        props: dict[str, Any] = {}
        required = []
        for pname, param in inspect.signature(fn).parameters.items():
            schema = _json_type(hints.get(pname, str))
            if pname in param_docs:
                schema["description"] = param_docs[pname]
            if param.default is inspect.Parameter.empty:
                required.append(pname)
            else:
                schema["default"] = param.default
            props[pname] = schema
        params = {"type": "object", "properties": props, "required": required}
        return cls(name or fn.__name__, description, params, fn, dangerous)


class ToolRegistry:
    def __init__(self, max_output_chars: int = 8000):
        self._tools: dict[str, Tool] = {}
        self.max_output_chars = max_output_chars

    def add(self, tool: Tool) -> Tool:
        self._tools[tool.name] = tool
        return tool

    def register(self, fn: Callable | None = None, *, name: str | None = None, dangerous: bool = False):
        """Use as @registry.register or @registry.register(dangerous=True)."""

        def wrap(f: Callable) -> Callable:
            self.add(Tool.from_function(f, name=name, dangerous=dangerous))
            return f

        return wrap(fn) if fn is not None else wrap

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __iter__(self):
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self._tools.values()]

    def call(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        """Run a tool. Returns (output, is_error). Never raises: errors go back to the model."""
        tool = self._tools.get(name)
        if tool is None:
            return f"Error: unknown tool '{name}'. Available tools: {', '.join(self._tools)}", True
        if "_invalid_json" in arguments:
            return f"Error: arguments were not valid JSON: {arguments['_invalid_json'][:200]}", True
        try:
            result = tool.fn(**arguments)
        except TypeError as e:
            return f"Error: bad arguments for {name}: {e}", True
        except Exception as e:  # noqa: BLE001 - surface every failure to the model
            return f"Error: {type(e).__name__}: {e}", True
        text = result if isinstance(result, str) else json.dumps(result, default=str, indent=1)
        if len(text) > self.max_output_chars:
            cut = len(text) - self.max_output_chars
            text = text[: self.max_output_chars] + f"\n... [truncated {cut} characters]"
        return text, False
