"""Long-term memory: facts that persist across sessions, stored in SQLite.

Memories are retrieved by embedding similarity, so the agent gets the few
facts relevant to the current task instead of its whole history.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

from .rag import Embedder, HashingEmbedder, cosine


class Memory:
    def __init__(self, path: str | Path = ":memory:", embedder: Embedder | None = None):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.embedder = embedder or HashingEmbedder()
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS memories ("
            "id INTEGER PRIMARY KEY, content TEXT NOT NULL, kind TEXT, created REAL, vector TEXT)"
        )
        self.db.commit()

    def add(self, content: str, kind: str = "fact", dedupe_threshold: float = 0.95) -> int:
        vec = self.embedder.embed(content)
        for mid, _, score in self.search(content, k=1, min_score=dedupe_threshold):
            return mid  # near-duplicate already stored
        cur = self.db.execute(
            "INSERT INTO memories (content, kind, created, vector) VALUES (?, ?, ?, ?)",
            (content, kind, time.time(), json.dumps([round(x, 5) for x in vec])),
        )
        self.db.commit()
        return int(cur.lastrowid)

    def search(self, query: str, k: int = 5, min_score: float = 0.12) -> list[tuple[int, str, float]]:
        qv = self.embedder.embed(query)
        scored = []
        for mid, content, vec in self.db.execute("SELECT id, content, vector FROM memories"):
            s = cosine(qv, json.loads(vec))
            if s >= min_score:
                scored.append((mid, content, s))
        scored.sort(key=lambda x: -x[2])
        return scored[:k]

    def recent(self, n: int = 10) -> list[tuple[int, str]]:
        return list(self.db.execute("SELECT id, content FROM memories ORDER BY created DESC LIMIT ?", (n,)))

    def forget(self, memory_id: int) -> bool:
        cur = self.db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        self.db.commit()
        return cur.rowcount > 0

    def __len__(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
