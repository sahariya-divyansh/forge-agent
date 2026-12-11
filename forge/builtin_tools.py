"""Built-in tools: files, search, shell, knowledge base and memory.

All file paths are resolved inside the workspace, so the model cannot read or
write outside it. Shell is marked dangerous and needs approval.
Note: this is path sandboxing, not process isolation. Run untrusted tasks in a
container or VM.
"""
from __future__ import annotations

import fnmatch
import re
import subprocess
from pathlib import Path

from .memory import Memory
from .rag import SKIP_DIRS, KnowledgeBase
from .tools import ToolRegistry


def build_tools(workspace: str | Path, kb: KnowledgeBase | None = None, memory: Memory | None = None,
                shell_timeout: int = 60) -> ToolRegistry:
    ws = Path(workspace).resolve()
    reg = ToolRegistry()

    def safe(path: str) -> Path:
        p = (ws / path).resolve()
        if not p.is_relative_to(ws):
            raise PermissionError(f"'{path}' is outside the workspace")
        return p

    @reg.register
    def read_file(path: str, start_line: int = 1, end_line: int = 0) -> str:
        """Read a text file from the workspace. Lines are prefixed with their numbers.

        Args:
            path: File path relative to the workspace root.
            start_line: First line to return (1-based).
            end_line: Last line to return; 0 means until the end of the file.
        """
        lines = safe(path).read_text(encoding="utf-8").splitlines()
        end = end_line or len(lines)
        body = "\n".join(f"{i:>5}  {lines[i - 1]}" for i in range(max(1, start_line), min(end, len(lines)) + 1))
        return body or "(empty file)"

    @reg.register
    def write_file(path: str, content: str) -> str:
        """Create or overwrite a file in the workspace with the given content.

        Args:
            path: File path relative to the workspace root.
            content: The complete new content of the file.
        """
        p = safe(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} characters to {path}"

    @reg.register
    def edit_file(path: str, old_text: str, new_text: str) -> str:
        """Replace one exact occurrence of old_text with new_text in a file. Prefer this to rewriting files.

        Args:
            path: File path relative to the workspace root.
            old_text: Exact text to replace; must occur exactly once in the file.
            new_text: Replacement text.
        """
        p = safe(path)
        text = p.read_text(encoding="utf-8")
        n = text.count(old_text)
        if n != 1:
            raise ValueError(f"old_text occurs {n} times in {path}; it must occur exactly once. Add more context.")
        p.write_text(text.replace(old_text, new_text), encoding="utf-8")
        return f"Edited {path}"

    @reg.register
    def list_dir(path: str = ".") -> str:
        """List files and folders in a workspace directory (folders end with /).

        Args:
            path: Directory relative to the workspace root.
        """
        entries = sorted(safe(path).iterdir(), key=lambda p: (p.is_file(), p.name))
        return "\n".join(e.name + ("/" if e.is_dir() else "") for e in entries if e.name not in SKIP_DIRS) or "(empty)"

    @reg.register
    def grep(pattern: str, path: str = ".", file_glob: str = "*") -> str:
        """Search files for a regular expression. Returns matching lines as file:line: text.

        Args:
            pattern: Python regular expression to search for.
            path: Directory or file to search, relative to the workspace root.
            file_glob: Only search files whose name matches this glob, e.g. *.py
        """
        rx = re.compile(pattern)
        root = safe(path)
        files = [root] if root.is_file() else sorted(root.rglob("*"))
        out = []
        for f in files:
            if not f.is_file() or not fnmatch.fnmatch(f.name, file_glob):
                continue
            if any(part in SKIP_DIRS for part in f.relative_to(ws).parts):
                continue
            try:
                for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                    if rx.search(line):
                        out.append(f"{f.relative_to(ws)}:{i}: {line.strip()}")
                        if len(out) >= 200:
                            return "\n".join(out) + "\n... (stopped at 200 matches)"
            except (UnicodeDecodeError, OSError):
                continue
        return "\n".join(out) or "No matches."

    @reg.register(dangerous=True)
    def run_shell(command: str) -> str:
        """Run a shell command in the workspace root and return its exit code and output.

        Args:
            command: The shell command to run, e.g. 'python -m pytest -q'.
        """
        try:
            r = subprocess.run(command, shell=True, cwd=ws, capture_output=True, text=True, timeout=shell_timeout)
        except subprocess.TimeoutExpired:
            return f"Command timed out after {shell_timeout}s"
        out = (r.stdout + ("\n[stderr]\n" + r.stderr if r.stderr.strip() else "")).strip()
        return f"exit code {r.returncode}\n{out}"

    if kb is not None:
        @reg.register
        def search_knowledge(query: str, k: int = 4) -> str:
            """Search the indexed knowledge base (docs and code) with hybrid BM25 + embedding retrieval.

            Args:
                query: What to look for, in natural language or keywords.
                k: Number of passages to return.
            """
            hits = kb.search(query, k=k)
            return "\n\n".join(f"[{c.source}:{c.start_line}]\n{c.text}" for c, _ in hits) or "No results."

    if memory is not None:
        @reg.register
        def remember(fact: str) -> str:
            """Save a durable fact to long-term memory (user preferences, project conventions, decisions).

            Args:
                fact: A short, self-contained statement worth remembering in future sessions.
            """
            return f"Saved memory #{memory.add(fact)}"

        @reg.register
        def recall(query: str) -> str:
            """Search long-term memory for facts saved in earlier sessions.

            Args:
                query: What you want to remember.
            """
            hits = memory.search(query, k=5)
            return "\n".join(f"#{i} ({s:.2f}) {c}" for i, c, s in hits) or "Nothing relevant in memory."

    return reg
