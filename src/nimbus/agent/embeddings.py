"""Text embedders: fastembed (ONNX, CPU, multilingual) for the service, hashing for offline tests."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

TOKEN_RE = re.compile(r"[\w-]+", re.UNICODE)


class Embedder(Protocol):
    dim: int
    model_id: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashingEmbedder:
    """Deterministic bag-of-hashed-char-trigrams embedder. Offline, used by `make test` only."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.model_id = f"hashing-{dim}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            v = [0.0] * self.dim
            for tok in TOKEN_RE.findall(text.lower()):
                padded = f"#{tok}#"
                for i in range(max(1, len(padded) - 2)):
                    h = int.from_bytes(hashlib.blake2b(padded[i:i + 3].encode(), digest_size=4).digest(), "little")
                    v[h % self.dim] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


class FastEmbedder:
    def __init__(self, model: str, dim: int, cache_dir: str | None = None) -> None:
        from fastembed import TextEmbedding  # heavy import kept lazy

        self._model = TextEmbedding(model_name=model, cache_dir=cache_dir)
        self.dim = dim
        self.model_id = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._model.embed(texts)]


def make_embedder(kind: str, model: str, dim: int, cache_dir: str | None = None) -> Embedder:
    if kind == "hashing":
        return HashingEmbedder(dim)
    return FastEmbedder(model, dim, cache_dir)
