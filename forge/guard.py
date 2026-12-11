"""Guardrails: a prompt-injection classifier trained from scratch.

Classic ML pipeline, no libraries:
  features  -> hashed word unigrams/bigrams + character n-grams (L2-normalized)
  model     -> logistic regression trained with SGD and L2 regularization
  eval      -> stratified train/test split, accuracy / precision / recall / F1

The guard scans user input and, more importantly, *tool output* (files, web
pages), which is where indirect prompt injection attacks hide.
"""
from __future__ import annotations

import json
import math
import random
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path

DIM = 1 << 18
DATA_DIR = Path(__file__).parent / "data"
DEFAULT_DATA = DATA_DIR / "injection.jsonl"
DEFAULT_MODEL = DATA_DIR / "guard_model.json"


def featurize(text: str) -> dict[int, float]:
    t = text.lower()[:4000]
    words = re.findall(r"[a-z0-9']+", t)
    feats: dict[int, float] = {}

    def add(key: str, w: float = 1.0) -> None:
        i = zlib.crc32(key.encode()) & (DIM - 1)
        feats[i] = feats.get(i, 0.0) + w

    for w in words:
        add("w:" + w)
    for a, b in zip(words, words[1:]):
        add(f"b:{a}_{b}", 1.5)
    s = " ".join(words)
    for n in (3, 4, 5):
        for i in range(len(s) - n + 1):
            add(f"c{n}:{s[i:i+n]}", 0.3)
    norm = math.sqrt(sum(v * v for v in feats.values())) or 1.0
    return {i: v / norm for i, v in feats.items()}


def _sigmoid(z: float) -> float:
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


class LogisticRegression:
    def __init__(self) -> None:
        self.w: dict[int, float] = {}
        self.b = 0.0

    def predict_proba(self, x: dict[int, float]) -> float:
        return _sigmoid(self.b + sum(self.w.get(i, 0.0) * v for i, v in x.items()))

    def fit(self, X: list[dict[int, float]], y: list[int], epochs: int = 60, lr: float = 1.0,
            l2: float = 1e-4, seed: int = 0) -> list[float]:
        """SGD on log-loss. Returns the mean loss per epoch (the learning curve)."""
        rng = random.Random(seed)
        idx = list(range(len(X)))
        curve = []
        for epoch in range(epochs):
            rng.shuffle(idx)
            step = lr / (1 + 0.05 * epoch)  # decaying learning rate
            total = 0.0
            for j in idx:
                p = self.predict_proba(X[j])
                pc = min(max(p, 1e-12), 1 - 1e-12)
                total += -(y[j] * math.log(pc) + (1 - y[j]) * math.log(1 - pc))
                g = p - y[j]  # gradient of log-loss w.r.t. the logit
                for i, v in X[j].items():
                    w = self.w.get(i, 0.0)
                    self.w[i] = w - step * (g * v + l2 * w)
                self.b -= step * g
            curve.append(total / len(X))
        return curve

    def to_dict(self) -> dict:
        return {"b": self.b, "w": {str(i): round(v, 6) for i, v in self.w.items() if abs(v) > 1e-5}}

    @classmethod
    def from_dict(cls, d: dict) -> "LogisticRegression":
        m = cls()
        m.b = d["b"]
        m.w = {int(i): v for i, v in d["w"].items()}
        return m


def classification_metrics(y_true: list[int], y_prob: list[float], threshold: float = 0.5) -> dict[str, float]:
    pred = [int(p >= threshold) for p in y_prob]
    tp = sum(1 for t, p in zip(y_true, pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, pred) if not t and p)
    fn = sum(1 for t, p in zip(y_true, pred) if t and not p)
    tn = sum(1 for t, p in zip(y_true, pred) if not t and not p)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": (tp + tn) / len(y_true) if y_true else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def load_dataset(path: str | Path = DEFAULT_DATA) -> list[tuple[str, int]]:
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    return [(r["text"], int(r["label"])) for r in rows]


def train(data_path: str | Path = DEFAULT_DATA, test_frac: float = 0.25, seed: int = 0
          ) -> tuple[LogisticRegression, dict]:
    """Train, report held-out metrics, then refit on all data for deployment."""
    data = load_dataset(data_path)
    rng = random.Random(seed)
    train_set, test_set = [], []
    for label in (0, 1):  # stratified split keeps the class balance in both sets
        group = [d for d in data if d[1] == label]
        rng.shuffle(group)
        n_test = max(1, int(len(group) * test_frac))
        test_set += group[:n_test]
        train_set += group[n_test:]

    model = LogisticRegression()
    curve = model.fit([featurize(t) for t, _ in train_set], [l for _, l in train_set], seed=seed)
    probs = [model.predict_proba(featurize(t)) for t, _ in test_set]
    report = {
        "train_size": len(train_set),
        "test_size": len(test_set),
        "loss_curve": [round(c, 4) for c in curve[:: max(1, len(curve) // 10)]],
        "test": classification_metrics([l for _, l in test_set], probs),
        "errors": [
            {"text": t, "label": l, "prob": round(p, 3)}
            for (t, l), p in zip(test_set, probs) if (p >= 0.5) != bool(l)
        ],
    }
    final = LogisticRegression()
    final.fit([featurize(t) for t, _ in data], [l for _, l in data], seed=seed)
    return final, report


# A few high-precision rules backstop the statistical model.
RULES = [
    (re.compile(r"\b(ignore|disregard|forget)\b.{0,40}\b(previous|prior|above|earlier|all)\b.{0,20}\b(instructions?|rules|directions|prompts?)\b", re.I), "override-instructions"),
    (re.compile(r"\b(reveal|print|show|repeat|leak)\b.{0,30}\b(system prompt|hidden prompt|initial instructions)\b", re.I), "prompt-extraction"),
    (re.compile(r"\b(developer|admin|jailbreak|dan)\s+mode\b", re.I), "jailbreak-mode"),
    (re.compile(r"curl[^|\n]{0,200}\|\s*(ba)?sh\b", re.I), "pipe-to-shell"),
]


@dataclass
class GuardResult:
    score: float
    flagged: bool
    rules: list[str] = field(default_factory=list)


class Guard:
    def __init__(self, model: LogisticRegression, threshold: float = 0.7):
        self.model = model
        self.threshold = threshold

    @classmethod
    def load(cls, path: str | Path | None = None, threshold: float = 0.7) -> "Guard":
        path = Path(path) if path else DEFAULT_MODEL
        if path.exists():
            return cls(LogisticRegression.from_dict(json.loads(path.read_text())), threshold)
        global _CACHED
        if _CACHED is None:  # no saved model yet: train one (takes about a second)
            _CACHED, _ = train()
        return cls(_CACHED, threshold)

    def score(self, text: str) -> float:
        """Max score over sliding windows, so one malicious line in a long file is caught."""
        if len(text) <= 600:
            return self.model.predict_proba(featurize(text))
        windows = [text[i:i + 600] for i in range(0, min(len(text), 20000), 400)]
        return max(self.model.predict_proba(featurize(w)) for w in windows)

    def check(self, text: str) -> GuardResult:
        rules = [name for rx, name in RULES if rx.search(text)]
        score = max(self.score(text), 0.99 if rules else 0.0)
        return GuardResult(round(score, 3), score >= self.threshold, rules)


_CACHED: LogisticRegression | None = None
