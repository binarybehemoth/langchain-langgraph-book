"""Retrieval metrics over the gold questions (Chapter 20).

recall_at_k, mrr and ndcg_at_k score one question; evaluate
averages them over a gold set. Chapters 51 and 62 import them.
"""
import math
from collections.abc import Collection, Sequence

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from larch.shop import gold

Ids = Sequence[str]           # document ids, best first
Gold = Collection[str]        # the relevant document ids


def recall_at_k(retrieved: Ids, relevant: Gold, k: int = 4
                ) -> float:
    """Share of the relevant ids among the first k retrieved."""
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & set(relevant)) / len(relevant)


def mrr(retrieved: Ids, relevant: Gold) -> float:
    """1 / rank of the first relevant id; 0.0 if there is none."""
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1 / rank
    return 0.0


def ndcg_at_k(retrieved: Ids, relevant: Gold, k: int = 4
              ) -> float:
    """Gain 1 / log2(rank + 1) per relevant id, over the best."""
    top = list(retrieved[:k])
    dcg = sum(1 / math.log2(rank + 1)
              for rank, doc_id in enumerate(top, start=1)
              if doc_id in relevant
              and doc_id not in top[:rank - 1])     # count once
    ideal = sum(1 / math.log2(rank + 1)
                for rank in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def doc_ids(docs: Sequence[Document]) -> list[str]:
    """Document ids of ranked chunks, in order, no repeats."""
    return list(dict.fromkeys(d.metadata["doc_id"] for d in docs))


def evaluate(retriever: BaseRetriever, questions=None, *,
             k: int = 4) -> dict[str, float]:
    """Mean recall@k, MRR and nDCG@k over the answerable gold
    questions, and the share of traps that were retrieved."""
    qs = [q for q in questions or gold.questions if q.doc_ids]
    runs = [(doc_ids(retriever.invoke(q.question)[:k]), q)
            for q in qs]
    traps = [q.trap in ids for ids, q in runs if q.trap]
    n = len(runs)
    return {"recall": sum(recall_at_k(i, q.doc_ids, k)
                          for i, q in runs) / n,
            "mrr": sum(mrr(i, q.doc_ids) for i, q in runs) / n,
            "ndcg": sum(ndcg_at_k(i, q.doc_ids, k)
                        for i, q in runs) / n,
            "stale": sum(traps) / len(traps) if traps else 0.0,
            "n": n}
