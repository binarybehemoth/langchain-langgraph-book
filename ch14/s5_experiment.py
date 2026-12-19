"""Chunk size against recall and tokens, on 72 gold questions."""
from langchain_core.vectorstores import InMemoryVectorStore
from larch import tokens
from larch.embed import LsaEmbeddings
from larch.shop import gold
from larch.show import table

from ch14.split import handbook_chunks

ANSWERABLE = [q for q in gold.questions
              if q.type != "unanswerable"]           # 72 of 80


def measure(chunks, embeddings=None, k=4) -> dict:
    store = InMemoryVectorStore(embeddings
                                or LsaEmbeddings.for_handbook())
    store.add_documents(chunks)
    doc = fact = toks = stale = 0
    for q in ANSWERABLE:
        hits = store.similarity_search(q.question, k=k)
        ids = {h.metadata["doc_id"] for h in hits}
        text = "\n".join(h.page_content for h in hits)
        doc += bool(ids & set(q.doc_ids))     # a gold document
        fact += all(f.lower() in text.lower() for f in q.facts)
        toks += tokens.count(text)
        stale += q.trap in ids                # the outdated one
    n = len(ANSWERABLE)
    return {"chunks": len(chunks), f"doc@{k}": doc / n,
            f"fact@{k}": fact / n, "tok/q": round(toks / n),
            "stale": stale}


if __name__ == "__main__":
    plain = {"headings": False, "context": False}
    rows = [{"size": size, "split": "plain",
             **measure(handbook_chunks(size, size // 8, **plain))}
            for size in (200, 400, 800, 1600, 3200)]
    rows.append({"size": "whole", "split": "none",
                 **measure(handbook_chunks(10**6, 0, **plain))})
    rows.append({"size": 800, "split": "headings, header",
                 **measure(handbook_chunks())})
    table(rows, floatfmt=".3f")
