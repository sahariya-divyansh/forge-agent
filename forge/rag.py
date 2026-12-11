"""Retrieval-augmented generation, built from first principles.

- Chunking: paragraph-aware packing with overlap
- Sparse retrieval: BM25 (Okapi)
- Dense retrieval: embeddings + cosine similarity
- Hybrid: Reciprocal Rank Fusion (RRF) of both rankings

Embeddings default to a dependency-free hashing embedder so everything runs
offline; switch to real semantic embeddings with Ollama (nomic-embed-text).
"""
from __future__ import annotations

import json
import math
import re
import urllib.request
import zlib
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

TOKEN_RE = re.compile(r"[a-z0-9_]+")
STOPWORDS = set(
    "a an the and or of to in on for with is are was were be been it this that as at by from "
    "how what which who do does did can i you we they he she its into than then there their".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


@dataclass
class Chunk:
    id: int
    source: str
    text: str
    start_line: int


def chunk_text(text: str, max_chars: int = 900) -> list[tuple[int, str]]:
    """Split text into (start_line, chunk) pieces on paragraph boundaries.

    The last paragraph of each chunk is repeated at the start of the next one
    (when short), so facts that span a boundary are not lost.
    """
    paras: list[tuple[int, str]] = []
    buf: list[str] = []
    start = 1
    for i, line in enumerate(text.splitlines(), 1):
        if line.strip():
            if not buf:
                start = i
            buf.append(line)
        elif buf:
            paras.append((start, "\n".join(buf)))
            buf = []
    if buf:
        paras.append((start, "\n".join(buf)))

    # hard-split paragraphs that are too long on their own
    pieces: list[tuple[int, str]] = []
    for line_no, p in paras:
        while len(p) > max_chars:
            pieces.append((line_no, p[:max_chars]))
            p = p[max_chars:]
        pieces.append((line_no, p))

    chunks: list[tuple[int, str]] = []
    cur: list[tuple[int, str]] = []
    size = 0
    for line_no, p in pieces:
        if cur and size + len(p) > max_chars:
            chunks.append((cur[0][0], "\n\n".join(x for _, x in cur)))
            overlap = cur[-1] if len(cur[-1][1]) < max_chars // 3 else None
            cur, size = ([overlap], len(overlap[1])) if overlap else ([], 0)
        cur.append((line_no, p))
        size += len(p)
    if cur:
        chunks.append((cur[0][0], "\n\n".join(x for _, x in cur)))
    return chunks


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(d) for d in docs]
        self.lens = [len(d) for d in docs]
        self.avgdl = sum(self.lens) / len(docs) if docs else 0.0
        df: Counter[str] = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, dl in zip(self.tfs, self.lens):
            s = 0.0
            for q in query:
                f = tf.get(q)
                if f:
                    norm = self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                    s += self.idf[q] * f * (self.k1 + 1) / (f + norm)
            out.append(s)
        return out


class Embedder(Protocol):
    name: str

    def embed(self, text: str) -> list[float]: ...


def _normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n else v


class HashingEmbedder:
    """Feature-hashing embedder over words and character trigrams.

    Not semantic like a neural model, but captures lexical and sub-word
    similarity (e.g. 'retrieval' ~ 'retriever') with zero dependencies.
    """

    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def embed(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in tokenize(text):
            feats = [f"w:{tok}"] + [f"c:{tok[i:i+3]}" for i in range(max(1, len(tok) - 2))]
            for f in feats:
                h = zlib.crc32(f.encode())
                v[h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        return _normalize(v)


class OllamaEmbedder:
    """Real semantic embeddings from a local Ollama model (free)."""

    def __init__(self, model: str = "nomic-embed-text", url: str = "http://localhost:11434"):
        self.model, self.url = model, url.rstrip("/")
        self.name = f"ollama-{model}"

    def embed(self, text: str) -> list[float]:
        body = json.dumps({"model": self.model, "input": text}).encode()
        req = urllib.request.Request(f"{self.url}/api/embed", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return _normalize(json.loads(r.read())["embeddings"][0])


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # inputs are L2-normalized


SKIP_DIRS = {".git", ".forge", "node_modules", ".venv", "venv", "__pycache__", "dist", "build"}


class KnowledgeBase:
    MODES = ("bm25", "vector", "hybrid")

    def __init__(self, embedder: Embedder | None = None):
        self.embedder = embedder or HashingEmbedder()
        self.chunks: list[Chunk] = []
        self.vectors: list[list[float]] = []
        self._bm25: BM25 | None = None

    def __len__(self) -> int:
        return len(self.chunks)

    def add_document(self, source: str, text: str, max_chars: int = 900) -> int:
        n = 0
        for line_no, piece in chunk_text(text, max_chars):
            self.chunks.append(Chunk(len(self.chunks), source, piece, line_no))
            self.vectors.append(self.embedder.embed(f"{source}\n{piece}"))
            n += 1
        self._bm25 = None
        return n

    def index_directory(self, root: str | Path, patterns: tuple[str, ...] = ("*.md", "*.txt", "*.py", "*.rst")) -> int:
        root = Path(root)
        total = 0
        for path in sorted(root.rglob("*")):
            if not path.is_file() or any(part in SKIP_DIRS for part in path.relative_to(root).parts):
                continue
            if not any(path.match(p) for p in patterns):
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            total += self.add_document(path.relative_to(root).as_posix(), text)
        return total

    def search(self, query: str, k: int = 5, mode: str = "hybrid") -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        if self._bm25 is None:
            self._bm25 = BM25([tokenize(f"{c.source} {c.text}") for c in self.chunks])

        def ranking(scores: list[float]) -> list[int]:
            return sorted(range(len(scores)), key=lambda i: -scores[i])

        bm = self._bm25.scores(tokenize(query))
        if mode == "bm25":
            order = [i for i in ranking(bm) if bm[i] > 0]
            return [(self.chunks[i], bm[i]) for i in order[:k]]

        qv = self.embedder.embed(query)
        vec = [cosine(qv, v) for v in self.vectors]
        if mode == "vector":
            return [(self.chunks[i], vec[i]) for i in ranking(vec)[:k]]

        # Reciprocal Rank Fusion: robust to the two scores having different scales
        fused: dict[int, float] = {}
        for scores in (bm, vec):
            for rank, i in enumerate(ranking(scores)):
                if scores[i] > 0:
                    fused[i] = fused.get(i, 0.0) + 1.0 / (60 + rank + 1)
        best = sorted(fused, key=lambda i: -fused[i])[:k]
        return [(self.chunks[i], fused[i]) for i in best]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        data = {
            "embedder": self.embedder.name,
            "chunks": [asdict(c) for c in self.chunks],
            "vectors": [[round(x, 5) for x in v] for v in self.vectors],
        }
        Path(path).write_text(json.dumps(data))

    @classmethod
    def load(cls, path: str | Path, embedder: Embedder | None = None) -> "KnowledgeBase":
        data = json.loads(Path(path).read_text())
        kb = cls(embedder)
        if data["embedder"] != kb.embedder.name:
            raise ValueError(f"Index was built with {data['embedder']}, not {kb.embedder.name}. Re-index.")
        kb.chunks = [Chunk(**c) for c in data["chunks"]]
        kb.vectors = data["vectors"]
        return kb
