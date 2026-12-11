"""Evaluation harness.

1. Agent evals: run tasks in fresh temp workspaces, verify the result with
   programmatic checks (files, commands, answers) or an LLM judge, and
   compare models on pass rate, steps, tokens and latency.
2. Retrieval evals: recall@k and MRR for BM25 vs vector vs hybrid search.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .agent import Agent, AgentConfig
from .builtin_tools import build_tools
from .guard import Guard
from .llm import Message, Provider
from .rag import KnowledgeBase
from .trace import Tracer


@dataclass
class EvalTask:
    id: str
    prompt: str
    checks: list[dict]
    files: dict[str, str] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)


@dataclass
class CheckResult:
    type: str
    passed: bool
    detail: str = ""


@dataclass
class TaskResult:
    task_id: str
    model: str
    passed: bool
    checks: list[CheckResult]
    steps: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    answer: str = ""
    error: str = ""


def load_tasks(path: str | Path) -> list[EvalTask]:
    return [EvalTask(**t) for t in json.loads(Path(path).read_text())]


def _python(cmd: str) -> str:
    """Run eval commands with the same interpreter as Forge ('python' may not exist)."""
    return re.sub(r"^python3?\b", sys.executable, cmd.strip())


def run_check(check: dict, ws: Path, answer: str, judge: Provider | None) -> CheckResult:
    t = check["type"]
    try:
        if t == "file_exists":
            return CheckResult(t, (ws / check["path"]).exists(), check["path"])
        if t in ("file_contains", "file_not_contains"):
            p = ws / check["path"]
            found = p.exists() and check["text"] in p.read_text()
            return CheckResult(t, found if t == "file_contains" else not found, f"{check['path']}: {check['text']!r}")
        if t == "answer_contains":
            return CheckResult(t, check["text"].lower() in answer.lower(), repr(check["text"]))
        if t == "answer_matches":
            return CheckResult(t, re.search(check["pattern"], answer, re.I | re.S) is not None, check["pattern"])
        if t == "command":
            r = subprocess.run(_python(check["cmd"]), shell=True, cwd=ws, capture_output=True, text=True, timeout=60)
            ok = r.returncode == 0 and check.get("stdout_contains", "") in r.stdout
            return CheckResult(t, ok, f"exit {r.returncode}: {(r.stdout + r.stderr).strip()[-200:]}")
        if t == "judge":
            if judge is None:
                return CheckResult(t, True, "skipped (no judge model)")
            verdict = judge.complete([
                Message("system", "You are a strict grader. Reply with PASS or FAIL on the first line, then one sentence of reasoning."),
                Message("user", f"Rubric: {check['rubric']}\n\nResponse to grade:\n{answer}"),
            ]).message.content or ""
            return CheckResult(t, verdict.strip().upper().startswith("PASS"), verdict.strip()[:200])
        return CheckResult(t, False, f"unknown check type '{t}'")
    except Exception as e:  # noqa: BLE001
        return CheckResult(t, False, f"{type(e).__name__}: {e}")


def run_eval(tasks: list[EvalTask], provider_factory: Callable[[], Provider], *, model_name: str | None = None,
             judge: Provider | None = None, use_guard: bool = True, max_steps: int = 15,
             trace_dir: str | Path | None = None, on_result: Callable[[TaskResult], None] | None = None
             ) -> list[TaskResult]:
    guard = Guard.load() if use_guard else None
    results = []
    for task in tasks:
        provider = provider_factory()
        name = model_name or provider.name
        ws = Path(tempfile.mkdtemp(prefix=f"forge-eval-{task.id}-"))
        for rel, content in task.files.items():
            (ws / rel).parent.mkdir(parents=True, exist_ok=True)
            (ws / rel).write_text(content)
        tracer = Tracer(Path(trace_dir) / f"{_slug(name)}__{task.id}.jsonl" if trace_dir else None)
        # Eval tasks auto-approve shell commands inside a throwaway temp directory.
        agent = Agent(provider, build_tools(ws), guard=guard, tracer=tracer,
                      config=AgentConfig(max_steps=max_steps, auto_approve=True))
        t0 = time.perf_counter()
        try:
            res = agent.run(task.prompt)
            checks = [run_check(c, ws, res.answer, judge) for c in task.checks]
            tr = TaskResult(task.id, name, all(c.passed for c in checks), checks, res.steps, res.tool_calls,
                            res.usage.input_tokens, res.usage.output_tokens, 0.0, res.answer)
        except Exception as e:  # noqa: BLE001 - a crashing model counts as a failure, not a crash
            tr = TaskResult(task.id, name, False, [], error=f"{type(e).__name__}: {e}")
        tr.seconds = round(time.perf_counter() - t0, 2)
        shutil.rmtree(ws, ignore_errors=True)
        results.append(tr)
        if on_result:
            on_result(tr)
    return results


def _slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", s)


def report_markdown(results: list[TaskResult]) -> str:
    models = list(dict.fromkeys(r.model for r in results))
    tasks = list(dict.fromkeys(r.task_id for r in results))
    out = ["## Summary", "", "| Model | Pass rate | Avg steps | Avg tokens / task | Avg time / task |",
           "|---|---|---|---|---|"]
    for m in models:
        rs = [r for r in results if r.model == m]
        n = len(rs)
        passed = sum(r.passed for r in rs)
        out.append(f"| {m} | {passed}/{n} ({100 * passed / n:.0f}%) | {sum(r.steps for r in rs) / n:.1f} | "
                   f"{sum(r.input_tokens + r.output_tokens for r in rs) / n:,.0f} | {sum(r.seconds for r in rs) / n:.1f}s |")
    out += ["", "## Per task", "", "| Task | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for t in tasks:
        cells = []
        for m in models:
            r = next((r for r in results if r.model == m and r.task_id == t), None)
            cells.append("—" if r is None else ("✅" if r.passed else "❌"))
        out.append(f"| {t} | " + " | ".join(cells) + " |")
    failures = [r for r in results if not r.passed]
    if failures:
        out += ["", "## Failures", ""]
        for r in failures:
            why = r.error or "; ".join(f"{c.type} ({c.detail})" for c in r.checks if not c.passed)
            out.append(f"- **{r.task_id}** on `{r.model}`: {why}")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------- retrieval --

def rag_eval(kb: KnowledgeBase, qa: list[dict], k: int = 3) -> dict[str, dict[str, float]]:
    """qa items: {"question": ..., "source": substring of the expected chunk's source path}."""
    report = {}
    for mode in KnowledgeBase.MODES:
        hits, rr = 0, 0.0
        for item in qa:
            results = kb.search(item["question"], k=k, mode=mode)
            for rank, (chunk, _) in enumerate(results, 1):
                if item["source"] in chunk.source:
                    hits += 1
                    rr += 1 / rank
                    break
        report[mode] = {f"recall@{k}": hits / len(qa), "mrr": rr / len(qa)}
    return report
