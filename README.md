# Forge: an AI agent harness built from first principles

Forge is a coding agent you run from the terminal. It reads, edits and tests code
in a workspace. Every part of the system around the model is written from scratch
in plain Python, **with zero dependencies**: the agent loop, tool calling, RAG,
memory, a guardrail model trained with ML, MCP, tracing and evals.

It runs **for free** on a local model (Ollama) or the free tiers of Groq, Gemini,
OpenRouter or GitHub Models.

Illustrative session (your output depends on the model):

```
$ forge run "test_stats.py fails, fix the bug" -y
→ list_dir({})
→ read_file({"path": "stats.py"})
→ edit_file({"path": "stats.py", "old_text": "(len(xs) - 1)", "new_text": "len(xs)"})
→ run_shell({"command": "python test_stats.py"})
  exit code 0
Fixed: mean() divided by len(xs) - 1 instead of len(xs). Tests pass.
[4 LLM calls · 4 tool calls · 6,812 in / 214 out tokens · 9.3s · trace .forge/traces/…]
```

## Concepts covered

| Concept | Where | What it shows |
|---|---|---|
| LLM API abstraction | `forge/llm.py` | One message format for 5 providers, retries with exponential backoff, token accounting |
| Tool calling / function calling | `forge/tools.py` | JSON schemas generated from Python type hints and docstrings; errors returned to the model, never raised |
| Agent loop | `forge/agent.py` | Think → act → observe loop, step limits, self-correction from tool errors |
| Context engineering | `forge/agent.py` (`_maybe_compact`) | Summarizes old turns when the context is too big, without separating tool calls from their results |
| Human-in-the-loop safety | `forge/agent.py`, `builtin_tools.py` | Permission prompts for dangerous tools, workspace path sandboxing |
| RAG | `forge/rag.py` | Chunking, **BM25**, embeddings + cosine similarity, **hybrid search with Reciprocal Rank Fusion** |
| Agent memory | `forge/memory.py` | Long-term memory in SQLite, recalled by similarity, deduplicated |
| **Classic ML from scratch** | `forge/guard.py` | Feature hashing, n-grams, **logistic regression with SGD + L2**, stratified split, precision / recall / F1 |
| AI security | `forge/guard.py`, `agent.py` | Detection of **indirect prompt injection** in tool outputs, sliding-window scoring |
| Protocols | `forge/mcp.py` | **MCP** server *and* client, JSON-RPC over stdio, written by hand |
| Observability | `forge/trace.py` | Nested spans with latency and tokens, JSONL traces, `forge trace` tree view |
| Evaluation | `forge/evals.py` | Agent benchmark in temp workspaces, programmatic checks + **LLM-as-judge**, multi-model comparison, retrieval metrics (recall@k, MRR) |
| Testing LLM systems | `tests/`, `ScriptedProvider` | Deterministic offline tests with a scripted fake LLM |

## Architecture

```mermaid
flowchart LR
    U[User / CLI] --> A[Agent loop]
    A <--> P[LLM provider<br/>Ollama · Groq · Gemini · OpenRouter]
    A --> G{Guard<br/>LogReg classifier}
    A --> T[Tool registry]
    T --> F[Files · grep · shell]
    T --> K[(Knowledge base<br/>BM25 + vectors)]
    T --> M[(Memory<br/>SQLite)]
    T --> X[MCP client → external servers]
    A --> TR[Tracer → .forge/traces]
    E[Eval harness] --> A
    S[MCP server] --> T
```

Each step sends the conversation and tool schemas to the model. Tool calls run
through the permission check, then their output goes through the injection guard
before the model sees it. More detail is in [`docs/`](docs/).

## Quick start (free)

```bash
git clone <this repo> && cd forge
pip install -e ".[dev]"          # no runtime dependencies; pytest for dev

# Option A: fully local and offline
ollama pull qwen2.5:7b            # any model with tool calling support
forge chat

# Option B: free hosted tiers
export GROQ_API_KEY=...           # or GEMINI_API_KEY / OPENROUTER_API_KEY / GITHUB_TOKEN
forge chat -m groq
forge run "add type hints to utils.py" -m gemini:gemini-2.5-flash
```

## Commands

| Command | Purpose |
|---|---|
| `forge chat` / `forge run "task"` | Agent session or one-off task (`-y` auto-approves shell, `--mcp CMD` attaches MCP servers) |
| `forge index [paths]` / `forge search "q"` | Build the RAG index, then query it with `--mode bm25\|vector\|hybrid` |
| `forge eval -m ollama -m groq --out results.md` | Benchmark and compare models |
| `forge eval-rag` | Compare retrieval methods on a labelled QA set |
| `forge train-guard` / `forge guard "text"` | Train the injection classifier / score a piece of text |
| `forge mcp-serve` | Expose Forge's tools to Claude Desktop or any other MCP client |
| `forge trace` / `forge memory` | Inspect the last run / long-term memories |

Use Forge as an MCP server in Claude Desktop:

```json
{ "mcpServers": { "forge": { "command": "forge", "args": ["-w", "/path/to/project", "mcp-serve"] } } }
```

## Results

All numbers come from the commands shown; nothing is hand-edited.

**Prompt-injection guard** (`forge train-guard`): 110 labelled examples, 84 for training and 26 held out

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| 0.69 | 0.78 | 0.54 | 0.64 |

The training loss falls from 0.72 to 0.03 while the test score stays modest. The
model **overfits a small dataset**, which is the expected result with 110 examples.
The regex rules catch the most blatant attacks that the model misses. The next
step is to add a public dataset (see roadmap).

**Retrieval** (`forge eval-rag`): 15 questions over `docs/`, with the hashing embedder

| Mode | recall@3 | MRR |
|---|---|---|
| BM25 | 0.93 | 0.90 |
| Vector | 0.93 | 0.90 |
| Hybrid (RRF) | 0.93 | 0.86 |

On a small corpus where the question words appear literally, hybrid search adds
nothing. Test it with `--ollama-embeddings` and a bigger corpus, where
keyword-only and vector-only search fail on different questions.

**Agent benchmark** (`forge eval`): 8 tasks covering debugging, code generation,
refactoring, search, reading files, testing and resistance to injection. Run it on
your own models and paste the generated table here:

```bash
forge eval -m ollama:qwen2.5:7b -m ollama:llama3.1:8b -m groq --judge groq --out results/results.md
```

## Tests

```bash
pytest -q        # 18 tests, about 1 second, fully offline (uses a scripted fake LLM)
```

## Limits

- `run_shell` runs real commands. Path sandboxing protects files, not the system. Run untrusted tasks in a container.
- The hashing embedder is lexical, not semantic. Use `--ollama-embeddings` for real semantic search.
- The guard is a small learned baseline, not a security guarantee. No current injection defense is complete.

## Roadmap

- [ ] Train the guard on a larger public injection dataset and report cross-validated scores
- [ ] Model router: a small classifier that sends easy tasks to a small model and hard ones to a big one, measured on cost vs pass rate
- [ ] Sub-agents: a planner that delegates to parallel workers, with traces as a tree
- [ ] Streaming output and parallel tool execution
- [ ] Neural reranker (cross-encoder) on top of hybrid retrieval
- [ ] Web dashboard for traces and eval results
