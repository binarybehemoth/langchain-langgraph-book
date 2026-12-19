"""Search quality on the 72 answerable gold questions."""
from larch import tokens
from larch.shop import gold

QUESTIONS = [q for q in gold.questions if q.doc_ids]   # 72


def measure(retriever, k: int = 4) -> dict:
    """hit@k, MRR, fact@k, stale hits and tokens per question."""
    hits, rr, facts, stale, toks = set(), 0.0, 0, 0, 0
    for q in QUESTIONS:
        docs = retriever.invoke(q.question)[:k]
        ids = list(dict.fromkeys(d.metadata["doc_id"]
                                 for d in docs))   # no repeats
        ranks = [n for n, i in enumerate(ids, 1) if i in q.doc_ids]
        if ranks:
            hits.add(q.id)
            rr += 1 / ranks[0]
        text = "\n".join(d.page_content for d in docs).lower()
        facts += all(f.lower() in text for f in q.facts)
        stale += q.trap in ids
        toks += tokens.count(text)
    n = len(QUESTIONS)
    return dict(hit=len(hits) / n, mrr=rr / n, fact=facts / n,
                stale=stale, tokens=round(toks / n), hits=hits)
