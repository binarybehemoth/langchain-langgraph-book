from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from larch.embed import LsaEmbeddings

from ch14.split import handbook_chunks

store = InMemoryVectorStore(LsaEmbeddings.for_handbook())
ids = store.add_documents(handbook_chunks())  # ids: Document.id
print(len(ids), ids[:3])
question = "Is there a restocking fee on opened electronics?"
hits = store.similarity_search_with_score(question, k=3)
for doc, score in hits:
    print(f"{score:.3f}", doc.id, doc.metadata["status"])
memo = store.get_by_ids(["hb-011#00"])[0]      # the draft memo
store.add_documents([Document("Withdrawn.", id=memo.id,
                              metadata=memo.metadata)])
new = store.get_by_ids([memo.id])
print(len(store.store), new[0].page_content)
store.delete(ids=[memo.id])
print(len(store.store), store.get_by_ids([memo.id]))


def current(doc: Document) -> bool:            # a metadata filter
    return doc.metadata["status"] == "current"


found = store.similarity_search(question, k=3, filter=current)
print("filtered:", [doc.id for doc in found])

question = "Can I put my tent in the washing machine?"
plain = store.similarity_search(question, k=4)
mmr = store.max_marginal_relevance_search(
    question, k=4, fetch_k=12, lambda_mult=0.5)
for name, docs in (("similarity", plain), ("mmr", mmr)):
    print(f"{name:10}", *(doc.id for doc in docs))
