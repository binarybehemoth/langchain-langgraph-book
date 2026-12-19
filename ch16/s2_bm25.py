from larch.shop import gold

from ch16.retrievers import dense, keyword

parts = {"keyword": keyword(20), "dense": dense(20)}
for g in [q for q in gold.questions if q.id in ("q18", "q40")]:
    print(g.id, g.doc_ids[0], g.question[:47] + "...")
    for name, retriever in parts.items():
        docs = retriever.invoke(g.question)
        rank = next(n for n, d in enumerate(docs, 1)
                    if d.metadata["doc_id"] in g.doc_ids)
        first = docs[0]
        print(f"  {name:8}rank {rank:2}, first {first.id} "
              f"{first.metadata['score']:.2f}")
