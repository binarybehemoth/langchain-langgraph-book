"""Duplicates, leftovers and orphans after a plain re-run."""
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from larch.embed import LsaEmbeddings

V1 = {"hb-001": ["Returns within 30 days.", "Refunds in 5 days."],
      "hb-002": ["Returns within 14 days. Restocking fee 10%."],
      "hb-007": ["Standard USD 5.95.", "Free from USD 75.00."]}
V2 = {"hb-001": ["Returns within 30 days, refunds in 5 days."],
      "hb-007": V1["hb-007"]}   # hb-001 shorter, hb-002 withdrawn

def chunks(source: dict, ids: bool = True) -> list[Document]:
    return [Document(text, metadata={"doc_id": doc},
                     id=f"{doc}#{n:02d}" if ids else None)
            for doc, texts in source.items()
            for n, text in enumerate(texts)]

if __name__ == "__main__":
    for ids, runs in ((False, [V1, V1]), (True, [V1, V1, V2])):
        store = InMemoryVectorStore(LsaEmbeddings.for_handbook())
        for source in runs:
            store.add_documents(chunks(source, ids))
        print(len(store.store), "chunks:",
              *(sorted(store.store) if ids else ["random ids"]))
