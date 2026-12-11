# Evaluation

An agent you cannot measure is an agent you cannot improve. `forge eval` runs
each task in `evals/tasks.json` inside a fresh temporary directory seeded with the
task's files, lets the agent work, then verifies the outcome.

## Check types

- `command`: run a shell command; passes on exit code 0 (and optional stdout text)
- `file_exists`, `file_contains`, `file_not_contains`
- `answer_contains`, `answer_matches` (regular expression)
- `judge`: LLM-as-judge grading of the final answer against a rubric, with `--judge MODEL`

Programmatic checks are preferred because they are deterministic and free. The
judge is used for qualities code cannot check, such as whether a summary is faithful.

## Comparing models

Repeat `-m` to compare models: `forge eval -m ollama:qwen2.5:7b -m groq`. The
report shows pass rate, average steps, tokens and wall-clock time per model, a
per-task matrix and the reason for every failure. Each run's traces can be saved
with `--trace-dir` for debugging failures.
