"""The shop's handbook: 60 Markdown documents with front matter.

load() reads them into Doc records, as_documents() turns them
into LangChain Documents, and search() is a small BM25 keyword
search in pure Python (the baseline of the retrieval chapters).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from langchain_core.documents import Document

HANDBOOK_DIR = (Path(__file__).resolve().parent.parent
                / "data" / "handbook")

STOPWORDS = frozenset("""
a an and are as at be been but by can do does for from has have
how i if in into is it its me my no not of on or our so that the
their them then there these they this to was we what when where
which who why will with you your
""".split())


@dataclass(frozen=True)
class Doc:
    """One handbook document."""
    id: str
    title: str
    text: str        # the Markdown body, without front matter
    metadata: dict   # every front-matter key, as strings
    path: Path

    @property
    def words(self) -> int:
        """Number of words in the body."""
        return len(self.text.split())


def parse(raw: str) -> tuple[dict, str]:
    """Split '---' front matter (key: value lines) from a body."""
    lines = raw.split("\n")
    if not lines or lines[0].strip() != "---":
        return {}, raw
    end = lines.index("---", 1)
    meta = {}
    for line in lines[1:end]:
        key, _, value = line.partition(":")
        value = value.strip()
        if len(value) > 1 and value[0] == value[-1] == '"':
            value = value[1:-1]        # a quoted title
        meta[key.strip()] = value
    return meta, "\n".join(lines[end + 1:]).strip() + "\n"


@lru_cache(maxsize=4)
def _load(folder: str) -> tuple[Doc, ...]:
    docs = []
    for path in sorted(Path(folder).glob("*.md")):
        meta, body = parse(path.read_text("utf-8"))
        docs.append(Doc(meta["id"], meta["title"], body, meta,
                        path))
    return tuple(sorted(docs, key=lambda d: d.id))


def load(folder: str | Path = HANDBOOK_DIR) -> list[Doc]:
    """All documents, sorted by id."""
    return list(_load(str(folder)))


def get(doc_id: str) -> Doc:
    """One document by id, for example get('hb-001')."""
    for doc in _load(str(HANDBOOK_DIR)):
        if doc.id == doc_id:
            return doc
    raise KeyError(doc_id)


def as_documents(audience: str | None = None,
                 current_only: bool = False) -> list[Document]:
    """The handbook as LangChain Documents (id = document id).

    audience='public' keeps public documents only; current_only
    drops documents whose status is superseded.
    """
    out = []
    for doc in load():
        meta = doc.metadata
        if audience and meta.get("audience") != audience:
            continue
        if current_only and meta.get("status") != "current":
            continue
        metadata = dict(meta, source=f"handbook/{doc.path.name}")
        out.append(Document(page_content=doc.text,
                            metadata=metadata, id=doc.id))
    return out


def sections() -> list[dict]:
    """Every '## ' section of every document, as small dicts.

    Keys: id ('hb-001#2'), doc_id, title, heading, text. The text
    of each section starts with its heading line.
    """
    out = []
    for doc in load():
        parts = re.split(r"(?m)^(?=## )", doc.text)
        for n, part in enumerate(p for p in parts if p.strip()):
            first = part.strip().split("\n", 1)[0]
            heading = first.lstrip("#").strip()
            out.append({"id": f"{doc.id}#{n}", "doc_id": doc.id,
                        "title": doc.title, "heading": heading,
                        "text": part.strip()})
    return out


# ---------------------------------------------------------------
# BM25 keyword search
# ---------------------------------------------------------------

def tokenize(text: str) -> list[str]:
    """Lowercase word tokens; SKUs and amounts stay whole.

    'Returns' and 'return' match: a trailing s is dropped from
    words longer than three letters (a crude stemmer).
    """
    words = re.findall(r"[a-z0-9]+(?:[.-][a-z0-9]+)*",
                       text.lower())
    out = []
    for w in words:
        if w in STOPWORDS:
            continue
        if len(w) > 3 and w.endswith("s") and w.isalpha():
            w = w[:-1]
        out.append(w)
    return out


class BM25:
    """Okapi BM25 over a list of texts (k1=1.5, b=0.75)."""

    def __init__(self, texts: list[str], k1: float = 1.5,
                 b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lengths) / max(len(self.docs), 1)
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        # The usual idf with +1 inside the log: never negative.
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5))
                    for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        """One score per text; 0.0 when no query word occurs."""
        terms = tokenize(query)
        out = []
        for d, length in zip(self.docs, self.lengths):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * length
                              / self.avg)
            for t in terms:
                tf = d.get(t, 0)
                if tf:
                    s += self.idf[t] * tf * (self.k1 + 1) / (
                        tf + norm)
            out.append(s)
        return out


@lru_cache(maxsize=1)
def _index() -> tuple[tuple[Doc, ...], BM25]:
    docs = _load(str(HANDBOOK_DIR))
    return docs, BM25([d.title + "\n" + d.text for d in docs])


def snippet(text: str, query: str, width: int = 320) -> str:
    """The sentence or line that shares most words with query,
    and the one after it: a "Q:" line brings its answer.
    At most width characters."""
    terms = set(tokenize(query))
    plain = re.sub(r"[#*|`>]+", " ", text)
    pieces = [" ".join(p.split()) for p in
              re.split(r"(?<=[.!?])\s+|\n+", plain)]
    pieces = [p for p in pieces if len(p) >= 20]
    best, best_score = 0, -1
    for i, piece in enumerate(pieces):
        score = len(terms & set(tokenize(piece)))
        if score > best_score:
            best, best_score = i, score
    if not pieces:
        return ""
    out = pieces[best]
    if best + 1 < len(pieces):
        out += " " + pieces[best + 1]
    if len(out) > width:
        out = out[:width - 3].rsplit(" ", 1)[0] + "..."
    return out


def search(query: str, k: int = 4) -> list[dict]:
    """The k best documents for query by BM25.

    Each hit: id, title, snippet, score, audience, status,
    updated. Documents that share no word with the query are
    never returned.
    """
    docs, bm25 = _index()
    scored = sorted(zip(bm25.scores(query), range(len(docs))),
                    key=lambda p: (-p[0], p[1]))
    hits = []
    for score, i in scored[:k]:
        if score <= 0:
            break
        d = docs[i]
        hits.append({"id": d.id, "title": d.title,
                     "snippet": snippet(d.text, query),
                     "score": round(score, 3),
                     "audience": d.metadata.get("audience"),
                     "status": d.metadata.get("status"),
                     "updated": d.metadata.get("updated")})
    return hits
