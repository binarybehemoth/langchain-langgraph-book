"""Two small embedding models that need no download.

`LsaEmbeddings` is latent semantic analysis: TF-IDF weights of
words, word pairs and character n-grams, reduced by a truncated
singular value decomposition (SVD) to `dims` numbers. Words that
occur in the same documents end up close together, so it shows
real (if modest) semantic behavior once fitted on a corpus.
`LsaEmbeddings.for_handbook()` returns the model fitted on the
Larch & Lantern handbook; fitted models are cached on disk.

`HashEmbeddings` is the baseline: the same features hashed into
a fixed number of buckets, with no fitting and no semantics.
Both return unit-length vectors and work with any LangChain
vector store, such as `InMemoryVectorStore`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import zlib
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
from langchain_core.embeddings import Embeddings

_WORD = re.compile(r"[a-z0-9]+")
CHAR_WEIGHT = 0.5   # character n-grams count half as much


def _stem(word: str) -> str:
    """returns/returned/returning -> return (crude, fast)."""
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            word = word[: -len(suffix)]
            if len(word) > 3 and word[-1] == word[-2]:
                word = word[:-1]
            break
    return word


def features(text: str) -> Counter[str]:
    """Counts of the features of a text.

    w:<stem> for words, b:<stem>_<stem> for neighbor pairs and
    c:<n-gram> for 3- and 4-letter pieces of words (so that
    "refunded" and "refund" share most of their features).
    """
    stems = [_stem(w) for w in _WORD.findall(text.lower())]
    out: Counter[str] = Counter()
    for i, s in enumerate(stems):
        out["w:" + s] += 1
        if i:
            out[f"b:{stems[i - 1]}_{s}"] += 1
        if len(s) > 2 and not s.isdigit():
            padded = f"#{s}#"
            for n in (3, 4):
                for j in range(len(padded) - n + 1):
                    out["c:" + padded[j:j + n]] += 1
    return out


def _weight(name: str, tf: int) -> float:
    w = 1.0 + math.log(tf)           # sublinear term frequency
    return w * CHAR_WEIGHT if name[0] == "c" else w


def _unit(v: np.ndarray) -> list[float]:
    norm = float(np.linalg.norm(v))
    if norm == 0.0:
        return [0.0] * len(v)
    return (v / norm).astype(float).tolist()


def cache_dir() -> Path:
    """BOOK\\build\\cache, or LARCH_CACHE_DIR / LARCH_CACHE."""
    env = os.environ.get("LARCH_CACHE_DIR") or os.environ.get(
        "LARCH_CACHE")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[3] / "build" / "cache"


class LsaEmbeddings(Embeddings):
    """TF-IDF plus truncated SVD, fitted on a corpus."""

    def __init__(self, vocab: Sequence[str], idf: np.ndarray,
                 components: np.ndarray, dims: int) -> None:
        self.vocab = list(vocab)
        self.index = {f: i for i, f in enumerate(self.vocab)}
        self.idf = np.asarray(idf, dtype=np.float32)
        self.components = np.asarray(components, dtype=np.float32)
        self.dims = dims

    def __repr__(self) -> str:
        return (f"LsaEmbeddings(dims={self.dims}, "
                f"features={len(self.vocab)})")

    # --- fitting ------------------------------------------------

    @classmethod
    def fit(cls, texts: Sequence[str], dims: int = 128,
            seed: int = 0, max_features: int = 20000,
            cache: bool = True) -> LsaEmbeddings:
        """Fit on a corpus (cached on disk by content)."""
        key = hashlib.sha256(json.dumps(
            [list(texts), dims, seed, max_features, CHAR_WEIGHT,
             "lsa-v1"]).encode("utf-8")).hexdigest()[:16]
        path = cache_dir() / f"lsa-{key}.npz"
        if cache and path.exists():
            data = np.load(path, allow_pickle=False)
            return cls(data["vocab"].tolist(), data["idf"],
                       data["components"], dims)
        model = cls._fit(texts, dims, seed, max_features)
        if cache:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    path, vocab=np.array(model.vocab),
                    idf=model.idf, components=model.components)
            except OSError:
                pass  # a read-only disk: just do not cache
        return model

    @classmethod
    def _fit(cls, texts: Sequence[str], dims: int, seed: int,
             max_features: int) -> LsaEmbeddings:
        docs = [features(t) for t in texts]
        df: Counter[str] = Counter()
        for d in docs:
            df.update(d.keys())
        n = len(docs)
        # keep every word; pairs and n-grams seen in 2+ texts
        kept = [f for f, c in df.items() if c >= 2 or f[0] == "w"]
        kept.sort(key=lambda f: (-df[f], f))
        vocab = sorted(kept[:max_features])
        index = {f: i for i, f in enumerate(vocab)}
        idf = np.array([math.log((1 + n) / (1 + df[f])) + 1.0
                        for f in vocab], dtype=np.float64)
        x = np.zeros((n, len(vocab)), dtype=np.float64)
        for r, d in enumerate(docs):
            for f, tf in d.items():
                if f in index:
                    j = index[f]
                    x[r, j] = _weight(f, tf) * idf[j]
            norm = np.linalg.norm(x[r])
            if norm:
                x[r] /= norm
        comps = _top_components(x, dims, seed)
        return cls(vocab, idf, comps, dims)

    @classmethod
    def for_handbook(cls, dims: int = 128) -> LsaEmbeddings:
        """The model fitted on the handbook's chunks."""
        return _handbook_model(dims)

    # --- embedding ----------------------------------------------

    def _vector(self, text: str) -> np.ndarray:
        q = np.zeros(self.components.shape[1], dtype=np.float64)
        weights = []
        rows = []
        for f, tf in features(text).items():
            j = self.index.get(f)
            if j is not None:
                rows.append(j)
                weights.append(_weight(f, tf) * self.idf[j])
        if rows:
            w = np.array(weights)
            w /= np.linalg.norm(w)
            q = w @ self.components[rows].astype(np.float64)
        out = np.zeros(self.dims)
        out[: len(q)] = q[: self.dims]
        return out

    def embed_documents(
        self, texts: list[str]
    ) -> list[list[float]]:
        """Unit vectors for documents."""
        return [_unit(self._vector(t)) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        """Unit vector for a query."""
        return _unit(self._vector(text))

    async def aembed_documents(
        self, texts: list[str]
    ) -> list[list[float]]:
        """Async twin of embed_documents."""
        return self.embed_documents(texts)

    async def aembed_query(self, text: str) -> list[float]:
        """Async twin of embed_query."""
        return self.embed_query(text)


def _top_components(x: np.ndarray, k: int, seed: int
                    ) -> np.ndarray:
    """Right singular vectors (features x k) of x, signs fixed.

    For a few thousand texts the small Gram matrix x x^T is
    decomposed exactly; larger corpora use a seeded randomized
    range finder first.
    """
    n = x.shape[0]
    if n > 4000:
        rng = np.random.default_rng(seed)
        omega = rng.standard_normal((x.shape[1], k + 10))
        q, _ = np.linalg.qr(x @ omega)
        x_small = q.T @ x
    else:
        x_small = x
    gram = x_small @ x_small.T
    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(values)[::-1][:k]
    values, vectors = values[order], vectors[:, order]
    keep = values > 1e-10
    values, vectors = values[keep], vectors[:, keep]
    comps = (x_small.T @ vectors) / np.sqrt(values)
    # make each component's largest entry positive (stable signs)
    big = np.argmax(np.abs(comps), axis=0)
    signs = np.sign(comps[big, np.arange(comps.shape[1])])
    return (comps * signs).astype(np.float32)


def handbook_chunks(size: int = 900) -> list[tuple[str, str]]:
    """(doc id, text) chunks of the handbook, about `size` chars.

    Paragraphs are packed into chunks; each chunk starts with
    its document's title.
    """
    from larch.shop import handbook

    out: list[tuple[str, str]] = []
    for doc in handbook.load():
        paras = [p.strip() for p in re.split(r"\n\s*\n", doc.text)
                 if p.strip()]
        buf = ""
        for p in paras:
            if buf and len(buf) + len(p) > size:
                out.append((doc.id, f"{doc.title}\n{buf}"))
                buf = ""
            buf = f"{buf}\n\n{p}" if buf else p
        if buf:
            out.append((doc.id, f"{doc.title}\n{buf}"))
    return out


@lru_cache(maxsize=4)
def _handbook_model(dims: int) -> LsaEmbeddings:
    texts = [t for _, t in handbook_chunks()]
    return LsaEmbeddings.fit(texts, dims=dims, seed=0)


class HashEmbeddings(Embeddings):
    """Feature hashing: no fitting, no semantics (a baseline)."""

    def __init__(self, dims: int = 256) -> None:
        self.dims = dims

    def __repr__(self) -> str:
        return f"HashEmbeddings(dims={self.dims})"

    def _vector(self, text: str) -> np.ndarray:
        v = np.zeros(self.dims)
        for f, tf in features(text).items():
            h = zlib.crc32(f.encode("utf-8"))
            sign = 1.0 if h & 1 else -1.0  # spreads collisions
            v[(h >> 1) % self.dims] += sign * _weight(f, tf)
        return v

    def embed_documents(
        self, texts: list[str]
    ) -> list[list[float]]:
        """Unit vectors for documents."""
        return [_unit(self._vector(t)) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        """Unit vector for a query."""
        return _unit(self._vector(text))

    async def aembed_documents(
        self, texts: list[str]
    ) -> list[list[float]]:
        """Async twin of embed_documents."""
        return self.embed_documents(texts)

    async def aembed_query(self, text: str) -> list[float]:
        """Async twin of embed_query."""
        return self.embed_query(text)
