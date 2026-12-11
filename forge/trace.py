"""Observability: nested spans with timings, token counts and errors.

Spans are written as JSON lines so a run can be inspected afterwards with
`forge trace`, or loaded into any analysis tool.
"""
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


class Tracer:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.events: list[dict[str, Any]] = []
        self._stack: list[int] = []
        self._next_id = 1

    @contextmanager
    def span(self, name: str, /, **attrs: Any) -> Iterator[dict[str, Any]]:
        sid = self._next_id
        self._next_id += 1
        rec: dict[str, Any] = {
            "id": sid,
            "parent": self._stack[-1] if self._stack else None,
            "name": name,
            "start": time.time(),
            "attrs": attrs,
        }
        self._stack.append(sid)
        t0 = time.perf_counter()
        try:
            yield rec["attrs"]
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
            raise
        finally:
            rec["duration_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            self._stack.pop()
            self.events.append(rec)
            if self.path:
                with self.path.open("a") as f:
                    f.write(json.dumps(rec, default=str) + "\n")

    def summary(self) -> dict[str, Any]:
        return summarize(self.events)


def summarize(events: list[dict[str, Any]]) -> dict[str, Any]:
    llm = [e for e in events if e["name"] == "llm"]
    tools = [e for e in events if e["name"] == "tool"]
    roots = [e for e in events if e["parent"] is None]
    return {
        "llm_calls": len(llm),
        "tool_calls": len(tools),
        "tool_errors": sum(1 for e in tools if e["attrs"].get("error")),
        "input_tokens": sum(e["attrs"].get("input_tokens", 0) for e in llm),
        "output_tokens": sum(e["attrs"].get("output_tokens", 0) for e in llm),
        "llm_ms": round(sum(e["duration_ms"] for e in llm), 1),
        "total_ms": round(sum(e["duration_ms"] for e in roots), 1),
    }


def load_events(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def render_tree(events: list[dict[str, Any]]) -> str:
    children: dict[Any, list[dict]] = {}
    for e in events:
        children.setdefault(e["parent"], []).append(e)
    lines: list[str] = []

    def walk(parent: Any, depth: int) -> None:
        for e in sorted(children.get(parent, []), key=lambda x: x["start"]):
            attrs = ", ".join(f"{k}={str(v)[:60]}" for k, v in e["attrs"].items())
            err = f"  ERROR {e['error']}" if e.get("error") else ""
            lines.append(f"{'  ' * depth}- {e['name']} [{e['duration_ms']} ms] {attrs}{err}")
            walk(e["id"], depth + 1)

    walk(None, 0)
    return "\n".join(lines)
