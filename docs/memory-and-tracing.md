# Memory and tracing

## Long-term memory

Memories live in a SQLite database at `.forge/memory.db`. The agent saves facts
with the `remember` tool and searches them with `recall`. At the start of every
task, the three memories most similar to the request (cosine similarity above
0.15) are attached to the user message automatically, so preferences such as
"always use type hints" carry over between sessions. Near-duplicate memories
(similarity above 0.95) are not stored twice. `forge memory --forget ID` deletes one.

## Tracing

Every run writes a JSON-lines trace to `.forge/traces/`. Spans are nested:
`agent.run` contains `llm` and `tool` spans, each with its duration in
milliseconds. LLM spans record input and output token counts; tool spans record
the arguments, errors, permission denials and guard scores. `forge trace` prints
the latest run as a tree with totals for LLM calls, tool calls, tokens and latency.
