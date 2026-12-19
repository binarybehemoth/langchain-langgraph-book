import larch

from ch15.index import handbook_store

larch.reset()
store = handbook_store()                 # 432 chunks, LSA vectors
retriever = store.as_retriever(search_kwargs={"k": 4})
q = "How long until my refund reaches my card?"
docs = retriever.invoke(q)
print([d.id for d in docs], "score" in docs[0].metadata)
print([len(x) for x in retriever.batch([q, "tent"], k=2)])
ids = retriever | (lambda ds: [d.metadata["doc_id"] for d in ds])
print(ids.invoke(q))
