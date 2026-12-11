# The agent loop

Forge's agent (`forge/agent.py`) is a loop around one LLM call. Each step sends the
whole conversation plus the JSON schemas of every tool to the model. If the reply
contains tool calls, Forge executes them, appends the results as `tool` messages,
and calls the model again. When the model replies with plain text and no tool
calls, that text is the final answer and the loop stops.

A step limit (`max_steps`, default 25) prevents runaway loops. Tool errors are never
raised to the user: they are returned to the model as text so it can read the
error and correct itself, which is how agents recover from bad arguments.

## Permissions

Tools marked `dangerous=True`, such as `run_shell` and every tool coming from an
MCP server, need approval before they run. The CLI asks yes / no / always. The
`--yes` flag auto-approves, which evals use inside throwaway temp directories.

## Context compaction

Long tasks overflow the context window. Before each step Forge estimates the token
count (about four characters per token). If it exceeds `max_context_tokens`, the
older messages are summarized by the model into one note and replaced, while the
most recent `keep_recent` messages are kept verbatim. The cut point is moved so a
tool result is never separated from the tool call that produced it, because
providers reject orphaned tool messages.
