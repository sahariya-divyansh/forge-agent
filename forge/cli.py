"""Command-line interface: `forge <command>`."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time
from pathlib import Path

from .agent import Agent, AgentConfig
from .builtin_tools import build_tools
from .guard import DEFAULT_MODEL, Guard, train
from .llm import ToolCall, make_provider
from .memory import Memory
from .rag import HashingEmbedder, KnowledgeBase, OllamaEmbedder
from .trace import load_events, render_tree, summarize

DEFAULT_SPEC = os.environ.get("FORGE_MODEL", "ollama")
DIM, BOLD, CYAN, YELLOW, RED, RESET = "\033[2m", "\033[1m", "\033[36m", "\033[33m", "\033[31m", "\033[0m"
if not sys.stdout.isatty():
    DIM = BOLD = CYAN = YELLOW = RED = RESET = ""


def _embedder(args):
    return OllamaEmbedder() if getattr(args, "ollama_embeddings", False) else HashingEmbedder()


def _state(ws: Path) -> Path:
    return ws / ".forge"


def _print_event(kind: str, d: dict) -> None:
    if kind == "assistant":
        print(f"\n{BOLD}{d['text']}{RESET}" if d["final"] else f"{DIM}{d['text']}{RESET}")
    elif kind == "tool_call":
        args = json.dumps(d["arguments"])
        print(f"{CYAN}→ {d['name']}({args[:160]}{'…' if len(args) > 160 else ''}){RESET}")
    elif kind == "tool_result":
        first = d["output"].strip().splitlines()[0][:150] if d["output"].strip() else ""
        print(f"{RED if d['error'] else DIM}  {first}{RESET}")
    elif kind == "guard":
        print(f"{YELLOW}⚠ guard flagged {d['where']} (score {d['score']}, rules {d['rules']}){RESET}")
    elif kind == "compact":
        print(f"{YELLOW}⟳ compacted {d['removed']} old messages into a summary{RESET}")


def _approver():
    always: set[str] = set()

    def ask(tc: ToolCall) -> bool:
        if tc.name in always:
            return True
        ans = input(f"{YELLOW}Allow {tc.name}({json.dumps(tc.arguments)})? [y]es / [n]o / [a]lways: {RESET}").strip().lower()
        if ans == "a":
            always.add(tc.name)
        return ans in ("y", "yes", "a")

    return ask


def _build_agent(args) -> tuple[Agent, list]:
    ws = Path(args.workspace).resolve()
    state = _state(ws)
    kb = None
    if (state / "index.json").exists():
        kb = KnowledgeBase.load(state / "index.json", _embedder(args))
    memory = Memory(state / "memory.db")
    tools = build_tools(ws, kb=kb, memory=memory)
    clients = []
    for cmd in args.mcp or []:
        from .mcp import MCPClient
        client = MCPClient(shlex.split(cmd))
        prefix = client.server_info.get("serverInfo", {}).get("name", "mcp").replace("-", "_") + "__"
        names = client.register_into(tools, prefix=prefix)
        print(f"{DIM}MCP: attached {len(names)} tools from '{cmd}'{RESET}")
        clients.append(client)
    from .trace import Tracer
    tracer = Tracer(state / "traces" / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    agent = Agent(
        make_provider(args.model),
        tools,
        config=AgentConfig(max_steps=args.max_steps, auto_approve=args.yes),
        tracer=tracer,
        guard=None if args.no_guard else Guard.load(),
        memory=memory,
        approver=_approver(),
        on_event=_print_event,
    )
    return agent, clients


def _footer(agent: Agent) -> None:
    s = agent.tracer.summary()
    print(f"{DIM}[{s['llm_calls']} LLM calls · {s['tool_calls']} tool calls · "
          f"{s['input_tokens']:,} in / {s['output_tokens']:,} out tokens · {s['total_ms'] / 1000:.1f}s · "
          f"trace {agent.tracer.path}]{RESET}")


def cmd_run(args) -> int:
    agent, clients = _build_agent(args)
    try:
        res = agent.run(args.task)
        _footer(agent)
        return 0 if res.stopped_reason == "done" else 1
    finally:
        for c in clients:
            c.close()


def cmd_chat(args) -> int:
    agent, clients = _build_agent(args)
    print(f"{BOLD}Forge{RESET} · {agent.provider.name} · {len(agent.tools)} tools · type /exit to quit")
    try:
        while True:
            try:
                task = input(f"\n{BOLD}you>{RESET} ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if task in ("/exit", "/quit"):
                break
            if task:
                agent.run(task)
                _footer(agent)
    finally:
        for c in clients:
            c.close()
    return 0


def cmd_index(args) -> int:
    ws = Path(args.workspace).resolve()
    kb = KnowledgeBase(_embedder(args))
    for p in args.paths or ["."]:
        n = kb.index_directory(ws / p)
        print(f"Indexed {n} chunks from {p}")
    kb.save(_state(ws) / "index.json")
    print(f"Saved {len(kb)} chunks to {_state(ws) / 'index.json'}")
    return 0


def cmd_search(args) -> int:
    ws = Path(args.workspace).resolve()
    kb = KnowledgeBase.load(_state(ws) / "index.json", _embedder(args))
    for chunk, score in kb.search(args.query, k=args.k, mode=args.mode):
        print(f"{CYAN}{chunk.source}:{chunk.start_line}{RESET}  {DIM}score {score:.4f}{RESET}")
        print("  " + chunk.text[:300].replace("\n", "\n  ") + "\n")
    return 0


def cmd_eval(args) -> int:
    from .evals import load_tasks, report_markdown, run_eval
    tasks = load_tasks(args.tasks)
    if args.only:
        tasks = [t for t in tasks if t.id in args.only]
    judge = make_provider(args.judge) if args.judge else None
    results = []
    for spec in args.model or [DEFAULT_SPEC]:
        print(f"{BOLD}Evaluating {spec} on {len(tasks)} tasks{RESET}")
        results += run_eval(
            tasks, lambda s=spec: make_provider(s), judge=judge, use_guard=not args.no_guard,
            max_steps=args.max_steps, trace_dir=args.trace_dir,
            on_result=lambda r: print(f"  {'✅' if r.passed else '❌'} {r.task_id:<24} {r.steps} steps  {r.seconds}s"
                                      f"{('  ' + r.error) if r.error else ''}"),
        )
    md = report_markdown(results)
    print("\n" + md)
    if args.out:
        Path(args.out).write_text(md)
        Path(args.out).with_suffix(".json").write_text(json.dumps([r.__dict__ for r in results], default=lambda o: o.__dict__, indent=1))
        print(f"Wrote {args.out}")
    return 0


def cmd_eval_rag(args) -> int:
    from .evals import rag_eval
    kb = KnowledgeBase(_embedder(args))
    kb.index_directory(args.docs, patterns=("*.md",))
    qa = json.loads(Path(args.qa).read_text())
    report = rag_eval(kb, qa, k=args.k)
    print(f"Retrieval eval: {len(qa)} questions, {len(kb)} chunks, embedder {kb.embedder.name}\n")
    print(f"| Mode | recall@{args.k} | MRR |\n|---|---|---|")
    for mode, m in report.items():
        print(f"| {mode} | {m[f'recall@{args.k}']:.2f} | {m['mrr']:.2f} |")
    return 0


def cmd_train_guard(args) -> int:
    model, report = train(args.data)
    t = report["test"]
    print(f"Trained on {report['train_size']}, tested on {report['test_size']} held-out examples")
    print(f"loss curve: {report['loss_curve']}")
    print(f"accuracy {t['accuracy']:.2f} · precision {t['precision']:.2f} · recall {t['recall']:.2f} · F1 {t['f1']:.2f}")
    print(f"confusion: TP {t['tp']} FP {t['fp']} FN {t['fn']} TN {t['tn']}")
    for e in report["errors"]:
        print(f"  miss: label={e['label']} p={e['prob']}  {e['text'][:90]}")
    out = Path(args.out or DEFAULT_MODEL)
    out.write_text(json.dumps(model.to_dict()))
    print(f"Saved model (refit on all data) to {out}")
    return 0


def cmd_guard(args) -> int:
    r = Guard.load().check(args.text)
    print(json.dumps(r.__dict__))
    return 1 if r.flagged else 0


def cmd_mcp_serve(args) -> int:
    from .mcp import serve_stdio
    tools = build_tools(Path(args.workspace).resolve())
    if not args.allow_dangerous:
        for name in [t.name for t in tools if t.dangerous]:
            tools._tools.pop(name)
    serve_stdio(tools)
    return 0


def cmd_trace(args) -> int:
    path = Path(args.file) if args.file else None
    if path is None:
        files = sorted((_state(Path(args.workspace).resolve()) / "traces").glob("*.jsonl"))
        if not files:
            print("No traces yet.")
            return 1
        path = files[-1]
    events = load_events(path)
    print(f"{BOLD}{path}{RESET}\n{render_tree(events)}\n\n{json.dumps(summarize(events), indent=1)}")
    return 0


def cmd_memory(args) -> int:
    mem = Memory(_state(Path(args.workspace).resolve()) / "memory.db")
    if args.forget:
        print("Forgot." if mem.forget(args.forget) else "No such memory.")
    for mid, content in mem.recent(50):
        print(f"#{mid}  {content}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="forge", description="An AI agent harness built from first principles.")
    p.add_argument("-w", "--workspace", default=".", help="workspace directory (default: current)")
    sub = p.add_subparsers(dest="cmd", required=True)

    def agent_opts(sp):
        sp.add_argument("-m", "--model", default=DEFAULT_SPEC, help="provider[:model], e.g. ollama:qwen2.5:7b, groq, gemini")
        sp.add_argument("-y", "--yes", action="store_true", help="auto-approve dangerous tools (shell)")
        sp.add_argument("--no-guard", action="store_true", help="disable the prompt-injection guard")
        sp.add_argument("--max-steps", type=int, default=25)
        sp.add_argument("--mcp", action="append", help="attach an MCP server, e.g. --mcp 'npx -y @modelcontextprotocol/server-memory'")
        sp.add_argument("--ollama-embeddings", action="store_true")

    sp = sub.add_parser("run", help="run one task")
    sp.add_argument("task")
    agent_opts(sp)
    sp.set_defaults(fn=cmd_run)

    sp = sub.add_parser("chat", help="interactive session")
    agent_opts(sp)
    sp.set_defaults(fn=cmd_chat)

    sp = sub.add_parser("index", help="index files for RAG")
    sp.add_argument("paths", nargs="*")
    sp.add_argument("--ollama-embeddings", action="store_true")
    sp.set_defaults(fn=cmd_index)

    sp = sub.add_parser("search", help="search the index")
    sp.add_argument("query")
    sp.add_argument("-k", type=int, default=5)
    sp.add_argument("--mode", choices=KnowledgeBase.MODES, default="hybrid")
    sp.add_argument("--ollama-embeddings", action="store_true")
    sp.set_defaults(fn=cmd_search)

    sp = sub.add_parser("eval", help="benchmark models on agent tasks")
    sp.add_argument("--tasks", default=str(Path(__file__).parent.parent / "evals" / "tasks.json"))
    sp.add_argument("-m", "--model", action="append", help="repeat to compare models")
    sp.add_argument("--judge", help="model used for LLM-as-judge checks")
    sp.add_argument("--only", nargs="*", help="task ids to run")
    sp.add_argument("--max-steps", type=int, default=15)
    sp.add_argument("--no-guard", action="store_true")
    sp.add_argument("--trace-dir")
    sp.add_argument("--out", help="write a markdown report (and .json) here")
    sp.set_defaults(fn=cmd_eval)

    sp = sub.add_parser("eval-rag", help="compare BM25 / vector / hybrid retrieval")
    sp.add_argument("--docs", default=str(Path(__file__).parent.parent / "docs"))
    sp.add_argument("--qa", default=str(Path(__file__).parent.parent / "evals" / "rag_qa.json"))
    sp.add_argument("-k", type=int, default=3)
    sp.add_argument("--ollama-embeddings", action="store_true")
    sp.set_defaults(fn=cmd_eval_rag)

    sp = sub.add_parser("train-guard", help="train the prompt-injection classifier")
    sp.add_argument("--data", default=str(Path(__file__).parent / "data" / "injection.jsonl"))
    sp.add_argument("--out")
    sp.set_defaults(fn=cmd_train_guard)

    sp = sub.add_parser("guard", help="score a piece of text for prompt injection")
    sp.add_argument("text")
    sp.set_defaults(fn=cmd_guard)

    sp = sub.add_parser("mcp-serve", help="expose Forge's tools as an MCP server over stdio")
    sp.add_argument("--allow-dangerous", action="store_true", help="also expose run_shell")
    sp.set_defaults(fn=cmd_mcp_serve)

    sp = sub.add_parser("trace", help="show a run's trace tree (latest by default)")
    sp.add_argument("file", nargs="?")
    sp.set_defaults(fn=cmd_trace)

    sp = sub.add_parser("memory", help="list (or --forget ID) long-term memories")
    sp.add_argument("--forget", type=int)
    sp.set_defaults(fn=cmd_memory)

    args = p.parse_args(argv)
    try:
        return args.fn(args)
    except Exception as e:  # noqa: BLE001
        if os.environ.get("FORGE_DEBUG"):
            raise
        print(f"{RED}error: {e}{RESET}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
