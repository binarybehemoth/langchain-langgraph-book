import re

from langchain_core.runnables import RunnableLambda as Fn
from larch.shop.handbook import tokenize

from ch14.split import handbook_chunks
from ch15.index import handbook_store
from ch16.measure import measure
from ch16.retrievers import DenseRetriever, hybrid

small = handbook_chunks(300, 40)                  # 918 chunks
store = handbook_store(chunks=small)              # a new store
search_small = DenseRetriever(store=store, k=12)
section = {(c.metadata["doc_id"], c.metadata["section"]): c
           for c in handbook_chunks(100_000, 0)}  # 356 sections

def parents(question):
    keys = [(d.metadata["doc_id"], d.metadata["section"])
            for d in search_small.invoke(question)]
    return [section[key] for key in dict.fromkeys(keys)][:4]

def compressed(question, keep=3):
    words, out = set(tokenize(question)), []
    for doc in hybrid().invoke(question):
        parts = re.split(r"(?<=[.!?])\s+|\n+", doc.page_content)
        best = sorted(range(len(parts)), key=lambda i: -len(
            words & set(tokenize(parts[i]))))[:keep]
        text = " ".join(parts[i] for i in sorted(best))
        out.append(doc.model_copy(update={"page_content": text}))
    return out

for name, retriever in [("chunks of 300", search_small),
                        ("their sections", Fn(parents)),
                        ("3 sentences each", Fn(compressed))]:
    m = measure(retriever)
    print(f"{name:16} hit@4 {m['hit']:.3f} fact@4 {m['fact']:.3f}"
          f" tokens {m['tokens']:5}")
