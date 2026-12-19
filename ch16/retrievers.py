"""Retrievers over the handbook chunks, for later chapters."""
from collections.abc import Callable, Sequence

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import VectorStore
from larch.shop import handbook

from ch14.split import handbook_chunks
from ch15.index import handbook_store


def scored(doc: Document, score: float) -> Document:
    meta = {**doc.metadata, "score": round(score, 4)}   # a copy
    return Document(doc.page_content, id=doc.id, metadata=meta)


class DenseRetriever(BaseRetriever):
    """Vector search that keeps the score of every hit."""
    store: VectorStore
    k: int = 4
    filter: Callable[[Document], bool] | None = None

    def _get_relevant_documents(self, query, *, run_manager):
        extra = {"filter": self.filter} if self.filter else {}
        hits = self.store.similarity_search_with_score(
            query, k=self.k, **extra)
        return [scored(doc, s) for doc, s in hits]


class KeywordRetriever(BaseRetriever):
    """Okapi BM25 over the texts of the chunks."""
    chunks: list[Document]
    k: int = 4
    _bm25: handbook.BM25            # private: built from chunks

    def model_post_init(self, context) -> None:
        texts = [c.page_content for c in self.chunks]
        self._bm25 = handbook.BM25(texts)

    def _get_relevant_documents(self, query, *, run_manager):
        scores = self._bm25.scores(query)
        top = sorted(range(len(scores)),
                     key=lambda i: -scores[i])[: self.k]
        return [scored(self.chunks[i], scores[i])
                for i in top if scores[i] > 0]


def rrf(rankings: Sequence[Sequence[Document]], k: int = 4,
        c: int = 60, weights: Sequence[float] | None = None
        ) -> list[Document]:
    """Reciprocal rank fusion: each list adds w / (c + rank)."""
    weights = weights or [1.0] * len(rankings)
    total: dict[str, float] = {}
    first: dict[str, Document] = {}
    for w, ranking in zip(weights, rankings):
        for rank, doc in enumerate(ranking, start=1):
            total[doc.id] = total.get(doc.id, 0) + w / (c + rank)
            first.setdefault(doc.id, doc)
    top = sorted(total, key=lambda i: -total[i])[:k]
    return [scored(first[i], total[i]) for i in top]


class HybridRetriever(BaseRetriever):
    """Several retrievers, fused by reciprocal rank."""
    parts: list[BaseRetriever]
    k: int = 4
    c: int = 60
    weights: list[float] | None = None

    def _get_relevant_documents(self, query, *, run_manager):
        config = {"callbacks": run_manager.get_child()}
        rankings = [part.invoke(query, config=config)
                    for part in self.parts]
        return rrf(rankings, self.k, self.c, self.weights)


_CHUNKS: list[Document] = []


def _assets() -> tuple[list[Document], VectorStore]:
    """The 432 default chunks and the handbook store of 15.7."""
    if not _CHUNKS:
        _CHUNKS.extend(handbook_chunks())
    return _CHUNKS, handbook_store()        # built once, shared


def current(doc: Document) -> bool:
    return doc.metadata["status"] == "current"


def keyword(k: int = 4, *, current_only: bool = False
            ) -> BaseRetriever:
    chunks = _assets()[0]
    if current_only:
        chunks = [c for c in chunks if current(c)]
    return KeywordRetriever(chunks=chunks, k=k)


def dense(k: int = 4, *, current_only: bool = False
          ) -> BaseRetriever:
    flt = current if current_only else None
    return DenseRetriever(store=_assets()[1], k=k, filter=flt)


def hybrid(k: int = 4, *, current_only: bool = False,
           fetch: int = 20) -> BaseRetriever:
    parts = [keyword(fetch, current_only=current_only),
             dense(fetch, current_only=current_only)]
    return HybridRetriever(parts=parts, k=k)


def best(k: int = 4) -> BaseRetriever:
    """16.8's choice: hybrid search over current documents."""
    return hybrid(k, current_only=True)
