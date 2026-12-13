"""Zero-dependency Brain-to-RAG: implicit neural retrieval over local notes & codebases.

Bridges neural embeddings (from `SpatiotemporalNeuralEncoder` or Meta Universal Brain Model)
into a local text vector space so live brain states can proactively surface relevant notes
and code snippets for local LLM inference.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from neurolang.calibration.protocol import extract_calibration_features
from neurolang.encoder.spatiotemporal import NeuralState


_WORD_RE = re.compile(r"[a-zA-Z0-9_\u4e00-\u9fff]+")


def _l2_normalize(vec: Sequence[float]) -> List[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm < 1e-12:
        return [0.0] * len(vec)
    return [x / norm for x in vec]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def text_to_embedding(text: str, dim: int = 64) -> List[float]:
    """Deterministic zero-dependency feature-hashing text embedding (unigrams + bigrams)."""
    vec = [0.0] * dim
    tokens = [t.lower() for t in _WORD_RE.findall(text)]
    if not tokens:
        return vec

    features: List[str] = list(tokens)
    for i in range(len(tokens) - 1):
        features.append(f"{tokens[i]}_{tokens[i + 1]}")

    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest[:4], "little")
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[h % dim] += sign

    return _l2_normalize(vec)


@dataclass
class KnowledgeChunk:
    """Single indexed snippet from a local note, document, or source file."""

    chunk_id: str
    source: str
    text: str
    embedding: List[float] = field(default_factory=list)


@dataclass
class RetrievedMemory:
    """Scored local memory retrieved by Brain-to-RAG."""

    chunk: KnowledgeChunk
    score: float


class LocalKnowledgeStore:
    """Lightweight local vector store indexing Markdown, text, Python, and `.nlang` files."""

    SUPPORTED_SUFFIXES = {".md", ".txt", ".py", ".nlang"}

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.chunks: List[KnowledgeChunk] = []

    def add_text(self, text: str, *, source: str = "memory", chunk_id: Optional[str] = None) -> KnowledgeChunk:
        cid = chunk_id or f"{source}#{len(self.chunks)}"
        chunk = KnowledgeChunk(
            chunk_id=cid,
            source=source,
            text=text.strip(),
            embedding=text_to_embedding(text, dim=self.dim),
        )
        self.chunks.append(chunk)
        return chunk

    def index_directory(self, directory: str | Path, *, max_chunk_chars: int = 420) -> int:
        """Recursively index local notes/code files into paragraph chunks."""
        root = Path(directory)
        if not root.exists():
            return 0
        added = 0
        files = [root] if root.is_file() else sorted(root.rglob("*"))
        for p in files:
            if not p.is_file() or p.suffix.lower() not in self.SUPPORTED_SUFFIXES:
                continue
            if any(part.startswith(".") or part == "__pycache__" for part in p.parts):
                continue
            try:
                content = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            # Split by blank lines into coherent paragraphs
            paragraphs = [blk.strip() for blk in re.split(r"\n\s*\n", content) if blk.strip()]
            for idx, para in enumerate(paragraphs):
                snippet = para[:max_chunk_chars]
                rel = str(p.relative_to(root)) if root.is_dir() else p.name
                self.add_text(snippet, source=rel, chunk_id=f"{rel}:{idx}")
                added += 1
        return added

    def search_vector(self, query_vec: Sequence[float], *, top_k: int = 3) -> List[RetrievedMemory]:
        if not self.chunks:
            return []
        q = _l2_normalize(query_vec)
        scored = [
            RetrievedMemory(chunk=c, score=round(_cosine(q, c.embedding), 4))
            for c in self.chunks
        ]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[: max(1, top_k)]

    def search_text(self, query: str, *, top_k: int = 3) -> List[RetrievedMemory]:
        return self.search_vector(text_to_embedding(query, dim=self.dim), top_k=top_k)


class BrainToTextAligner:
    """Linear projection mapping neural embeddings -> text vector space (L2-regularized GD).

    Can be trained on paired `(neural_embedding, concept_text)` calibration pairs—works
    equally well with 11D `SpatiotemporalNeuralEncoder` features or high-dimensional
    Meta Universal Brain Model embeddings.
    """

    def __init__(self, neural_dim: int = 11, text_dim: int = 64) -> None:
        self.neural_dim = neural_dim
        self.text_dim = text_dim
        # Deterministic orthogonal-like initialization before supervised alignment
        self.weights: List[List[float]] = [
            [
                math.sin((i + 1) * (j + 1) * 0.73) / math.sqrt(max(1, neural_dim))
                for j in range(neural_dim)
            ]
            for i in range(text_dim)
        ]
        self.is_trained: bool = False

    def project(self, neural_vec: Sequence[float]) -> List[float]:
        n_vec = list(neural_vec[: self.neural_dim])
        if len(n_vec) < self.neural_dim:
            n_vec.extend([0.0] * (self.neural_dim - len(n_vec)))
        raw = [sum(w * x for w, x in zip(row, n_vec)) for row in self.weights]
        return _l2_normalize(raw)

    def fit(
        self,
        neural_vecs: Sequence[Sequence[float]],
        target_text_vecs: Sequence[Sequence[float]],
        *,
        lr: float = 0.25,
        l2: float = 0.01,
        epochs: int = 150,
    ) -> float:
        """Fit linear projection `W @ x_neural ≈ y_text` and return mean cosine similarity."""
        if not neural_vecs or len(neural_vecs) != len(target_text_vecs):
            raise ValueError("neural_vecs and target_text_vecs must be non-empty and aligned")
        self.neural_dim = len(neural_vecs[0])
        self.text_dim = len(target_text_vecs[0])
        self.weights = [[0.0] * self.neural_dim for _ in range(self.text_dim)]

        xs = [_l2_normalize(v) for v in neural_vecs]
        ys = [_l2_normalize(v) for v in target_text_vecs]
        n = len(xs)
        inv_n = 1.0 / n

        for _ in range(epochs):
            for out_d in range(self.text_dim):
                row = self.weights[out_d]
                grad = [0.0] * self.neural_dim
                for x, y in zip(xs, ys):
                    pred = sum(w * xi for w, xi in zip(row, x))
                    err = pred - y[out_d]
                    for in_d in range(self.neural_dim):
                        grad[in_d] += err * x[in_d]
                for in_d in range(self.neural_dim):
                    row[in_d] -= lr * (grad[in_d] * inv_n + l2 * row[in_d])

        self.is_trained = True
        sims = [_cosine(self.project(x), y) for x, y in zip(xs, ys)]
        return sum(sims) / len(sims)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(
                {
                    "neural_dim": self.neural_dim,
                    "text_dim": self.text_dim,
                    "is_trained": self.is_trained,
                    "weights": [[round(v, 6) for v in row] for row in self.weights],
                }
            ),
            encoding="utf-8",
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> "BrainToTextAligner":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        obj = cls(neural_dim=int(data["neural_dim"]), text_dim=int(data["text_dim"]))
        obj.weights = [[float(v) for v in row] for row in data["weights"]]
        obj.is_trained = bool(data.get("is_trained", True))
        return obj


class BrainRAG:
    """Implicit neural RAG combining live brain embeddings with optional text query fusion."""

    def __init__(
        self,
        store: LocalKnowledgeStore,
        aligner: Optional[BrainToTextAligner] = None,
        *,
        neural_weight: float = 0.45,
    ) -> None:
        self.store = store
        self.aligner = aligner or BrainToTextAligner(neural_dim=11, text_dim=store.dim)
        self.neural_weight = max(0.0, min(1.0, neural_weight))

    def retrieve(
        self,
        *,
        neural_state: Optional[NeuralState] = None,
        neural_vec: Optional[Sequence[float]] = None,
        query_text: Optional[str] = None,
        top_k: int = 3,
    ) -> List[RetrievedMemory]:
        """Retrieve top-k local notes using neural embedding, text query, or fused vector."""
        n_proj: Optional[List[float]] = None
        if neural_vec is not None:
            n_proj = self.aligner.project(neural_vec)
        elif neural_state is not None:
            n_proj = self.aligner.project(extract_calibration_features(neural_state))

        t_vec = text_to_embedding(query_text, dim=self.store.dim) if query_text else None

        if n_proj is not None and t_vec is not None:
            w = self.neural_weight
            fused = [w * n + (1.0 - w) * t for n, t in zip(n_proj, t_vec)]
            return self.store.search_vector(fused, top_k=top_k)
        if n_proj is not None:
            return self.store.search_vector(n_proj, top_k=top_k)
        if t_vec is not None:
            return self.store.search_vector(t_vec, top_k=top_k)
        return []

    def augment_prompt(
        self,
        prompt: str,
        *,
        neural_state: Optional[NeuralState] = None,
        top_k: int = 2,
    ) -> Tuple[str, List[RetrievedMemory]]:
        """Retrieve relevant local context and prepend it to the LLM prompt."""
        memories = self.retrieve(neural_state=neural_state, query_text=prompt, top_k=top_k)
        if not memories:
            return prompt, []
        ctx_lines = [f"- [{m.chunk.source} | sim={m.score:.2f}] {m.chunk.text}" for m in memories]
        augmented = (
            "Relevant local context retrieved via Brain-to-RAG:\n"
            + "\n".join(ctx_lines)
            + f"\n\nUser request:\n{prompt}"
        )
        return augmented, memories
